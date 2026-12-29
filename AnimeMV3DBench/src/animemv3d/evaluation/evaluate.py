# -*- coding: utf-8 -*-
"""对单个重建结果做统一评测（图像指标 + 几何指标）。

原则
----
- **输入视角**与**未见视角**分开报告，互不混淆；
- 没有真实三维 GT / 未见视角参考图时，对应指标为 None（报告显示 N/A），并写明原因，绝不凭空生成 GT；
- 输入视角相似度只说明“对输入的复现程度”，不代表三维几何精度；
- 纹理评估使用 unlit 渲染，避免光照干扰；官方纹理（native）与统一投影纹理（projected）分别评估。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ..geometry.cameras import Camera
from ..geometry.mesh import MeshData, load_mesh, normalize_mesh
from ..rendering.renderer import render_mesh
from . import image_metrics as IM
from .geometry_metrics import evaluate_geometry

GT_MESH_NAMES = ("ground_truth.glb", "ground_truth.obj", "ground_truth.ply", "mesh.glb", "mesh.obj")


def find_gt_mesh(gt_dir: Optional[str]) -> Optional[Path]:
    if not gt_dir:
        return None
    for n in GT_MESH_NAMES:
        p = Path(gt_dir) / n
        if p.exists():
            return p
    return None


def load_gt_novel_views(gt_dir: Optional[str]) -> Dict[str, Dict[str, Any]]:
    """读取未见视角参考图与相机：``<gt_dir>/novel_views/{name}.png + cameras.json``。"""
    if not gt_dir:
        return {}
    d = Path(gt_dir) / "novel_views"
    cj = d / "cameras.json"
    if not cj.exists():
        return {}
    from PIL import Image

    cams = json.loads(cj.read_text(encoding="utf-8"))
    out = {}
    for name, cd in cams.items():
        p = d / f"{name}.png"
        if p.exists():
            out[name] = {"camera": Camera.from_dict(cd), "image": np.asarray(Image.open(p).convert("RGBA"))}
    return out


def _eval_views(mesh: MeshData, refs: Dict[str, Dict[str, Any]], resolution: int, cfg: Dict[str, Any],
                supersample: int) -> Dict[str, Any]:
    per_view = {}
    for name, ref in refs.items():
        cam = ref["camera"].resized(resolution, resolution) if ref["camera"].width != resolution else ref["camera"]
        pred = render_mesh(mesh, cam, "unlit", supersample=supersample, background=None)
        ref_img = IM.resize_rgba(ref["image"], (cam.width, cam.height))
        per_view[name] = IM.compare_images(pred, ref_img, cfg)
    return {"mean": IM.aggregate(per_view), "per_view": per_view}


def evaluate_result(result, prepared, cfg: Optional[Dict[str, Any]] = None, deep: bool = True,
                    gt_dir: Optional[str] = None) -> Dict[str, Any]:
    """评测一个 ReconstructionResult。返回可写入 metrics.json 的字典。"""
    ecfg = dict((cfg or {}).get("evaluation", {}))
    res_px = int(ecfg.get("resolution", 512))
    ss = int(ecfg.get("supersample", 2))
    mcfg = dict(ecfg)
    if not deep:
        mcfg["deep_metrics"] = []
    out: Dict[str, Any] = {"method": result.method_name, "status": result.status, "notes": {}}
    if not result.ok:
        out["notes"]["skipped"] = f"方法未成功（{result.status}）：{result.error_message}"
        return out

    # ---- 输入视角 ----------------------------------------------------------
    refs_in = {n: {"camera": v.camera, "image": v.image} for n, v in prepared.views.items()}
    variants: Dict[str, MeshData] = {}
    if result.textured_mesh_path and Path(result.textured_mesh_path).exists():
        variants["native"] = load_mesh(result.textured_mesh_path)
    if result.projected_mesh_path and Path(result.projected_mesh_path).exists():
        variants["projected"] = load_mesh(result.projected_mesh_path)
    geo = load_mesh(result.mesh_path) if result.mesh_path and Path(result.mesh_path).exists() else None
    out["input_views"] = {k: _eval_views(m, refs_in, res_px, mcfg, ss) for k, m in variants.items()}
    if geo is not None:
        # 轮廓 IoU 只依赖几何，对没有任何纹理的方法也能计算
        sil = {}
        for n, ref in refs_in.items():
            cam = ref["camera"].resized(res_px, res_px)
            a = render_mesh(geo, cam, "silhouette", supersample=1, return_float=True)[..., 3]
            b = IM.alpha_of(IM.resize_rgba(ref["image"], (res_px, res_px)))
            sil[n] = IM.mask_iou(a, b)
        out["input_silhouette_iou"] = {"mean": float(np.nanmean(list(sil.values()))), "per_view": sil}
    out["notes"]["input_views"] = "输入视角指标衡量对输入图的复现程度，不能代替真实三维几何精度"

    # ---- 未见视角 ----------------------------------------------------------
    gt_dir = gt_dir or result.metadata.get("ground_truth_dir")
    refs_nv = load_gt_novel_views(gt_dir)
    if refs_nv:
        out["unseen_views"] = {k: _eval_views(m, refs_nv, res_px, mcfg, ss) for k, m in variants.items()}
    else:
        out["unseen_views"] = None
        out["notes"]["unseen_views"] = "N/A：没有未见视角参考图（ground_truth/<角色>/novel_views/）"

    # ---- 可选：面部区域（用户在 cameras.json 的 regions.face 中给出预处理后图像上的像素框） ----
    face = (ecfg.get("regions") or {}).get("face")
    if face and "front" in refs_in and variants:
        scale = res_px / refs_in["front"]["image"].shape[0]
        box = [int(round(v * scale)) for v in face]
        out["face_region"] = {}
        for k, m in variants.items():
            cam = refs_in["front"]["camera"].resized(res_px, res_px)
            pred = render_mesh(m, cam, "unlit", supersample=ss, background=None)
            ref_img = IM.resize_rgba(refs_in["front"]["image"], (res_px, res_px))
            out["face_region"][k] = IM.compare_images(pred, ref_img, mcfg, region=box)
    else:
        out["face_region"] = None
        out["notes"]["face_region"] = "N/A：未提供面部区域（evaluation.regions.face）"

    # ---- 三维几何 ----------------------------------------------------------
    gt_path = find_gt_mesh(gt_dir)
    if gt_path is not None and geo is not None:
        gt = load_mesh(gt_path)
        if ecfg.get("gt_normalize", True):
            gt, _ = normalize_mesh(gt, target_height=float((cfg or {}).get("standardize", {}).get("target_height", 1.0)))
        sil_cams = {n: r["camera"].resized(256, 256) for n, r in {**refs_in, **refs_nv}.items()}
        out["geometry"] = evaluate_geometry(
            geo, gt, n_points=int(ecfg.get("n_points", 100_000)), seed=int(ecfg.get("seed", 0)),
            thresholds=tuple(ecfg.get("fscore_thresholds", (0.01, 0.02, 0.05))),
            with_icp=bool(ecfg.get("with_icp", True)),
            voxel_resolution=int(ecfg.get("voxel_resolution", 128)), silhouette_cameras=sil_cams,
        )
        out["geometry"]["gt_mesh"] = str(gt_path)
    else:
        out["geometry"] = None
        out["notes"]["geometry"] = "N/A：没有真实三维 GT 网格（ground_truth/<角色>/ground_truth.glb）"
    reasons = IM.unavailable_reasons()
    if reasons:
        out["notes"]["deep_metrics_unavailable"] = reasons
    if not deep:
        out["notes"]["deep_metrics"] = "本次未计算 LPIPS/CLIP/DINOv2（deep=False）；运行 runner.evaluate() 补全"
    return out


# 报告表格里使用的列：键 → (中文名, 是否越大越好)
FLAT_COLUMNS = {
    "in_psnr_fg": ("输入视角 PSNR(前景)↑", True),
    "in_ssim_fg": ("输入视角 SSIM(前景)↑", True),
    "in_lpips_fg": ("输入视角 LPIPS(前景)↓", False),
    "in_clip_sim": ("输入视角 CLIP↑", True),
    "in_dino_sim": ("输入视角 DINOv2↑", True),
    "in_mask_iou": ("输入视角 Mask IoU↑", True),
    "nv_psnr_fg": ("未见视角 PSNR(前景)↑", True),
    "nv_ssim_fg": ("未见视角 SSIM(前景)↑", True),
    "nv_lpips_fg": ("未见视角 LPIPS(前景)↓", False),
    "nv_clip_sim": ("未见视角 CLIP↑", True),
    "nv_dino_sim": ("未见视角 DINOv2↑", True),
    "nv_mask_iou": ("未见视角 Mask IoU↑", True),
    "geo_chamfer_l1": ("Chamfer-L1↓", False),
    "geo_chamfer_l2sq": ("Chamfer-L2²↓", False),
    "geo_fscore@0.01": ("F-score@0.01↑", True),
    "geo_fscore@0.02": ("F-score@0.02↑", True),
    "geo_precision@0.02": ("Precision@0.02↑", True),
    "geo_recall@0.02": ("Recall@0.02↑", True),
    "geo_normal_consistency": ("法线一致性↑", True),
    "geo_volumetric_iou": ("体积 IoU↑", True),
    "geo_silhouette_iou": ("GT 轮廓 IoU↑", True),
    "proj_in_psnr_fg": ("[投影纹理] 输入视角 PSNR↑", True),
    "proj_nv_psnr_fg": ("[投影纹理] 未见视角 PSNR↑", True),
    "proj_nv_lpips_fg": ("[投影纹理] 未见视角 LPIPS↓", False),
    "texture_coverage": ("纹理可见覆盖率", True),
}


def flatten_metrics(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """把 metrics.json 展平成一行（主纹理口径：有官方纹理用 native，否则用 projected）。"""
    row: Dict[str, Any] = {}
    iv = metrics.get("input_views") or {}
    nv = metrics.get("unseen_views") or {}
    main = "native" if "native" in iv else ("projected" if "projected" in iv else None)
    row["texture_source"] = main

    def put(prefix: str, block: Optional[Dict[str, Any]]):
        m = (block or {}).get("mean") or {}
        row[f"{prefix}psnr_fg"] = m.get("psnr_fg")
        row[f"{prefix}ssim_fg"] = m.get("ssim_fg")
        row[f"{prefix}lpips_fg"] = m.get("lpips_fg")
        row[f"{prefix}clip_sim"] = m.get("clip_sim_fg")
        row[f"{prefix}dino_sim"] = m.get("dino_sim_fg")
        row[f"{prefix}mask_iou"] = m.get("mask_iou")

    put("in_", iv.get(main) if main else None)
    put("nv_", nv.get(main) if main else None)
    put("proj_in_", iv.get("projected"))
    put("proj_nv_", nv.get("projected"))
    sil = metrics.get("input_silhouette_iou") or {}
    if row.get("in_mask_iou") is None:
        row["in_mask_iou"] = sil.get("mean")
    g = metrics.get("geometry") or {}
    for k in ("chamfer_l1", "chamfer_l2sq", "fscore@0.01", "fscore@0.02", "fscore@0.05", "precision@0.02",
              "recall@0.02", "normal_consistency", "volumetric_iou", "icp_chamfer_l1", "icp_fscore@0.02"):
        row[f"geo_{k}"] = g.get(k)
    row["geo_silhouette_iou"] = g.get("gt_silhouette_iou_mean")
    return row
