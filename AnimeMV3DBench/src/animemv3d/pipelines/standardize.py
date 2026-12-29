# -*- coding: utf-8 -*-
"""所有方法共用的后处理：标准化坐标 → 导出 → 统一投影纹理 → 统一渲染 → 转台 → 预览 → 评测。

标准化规范：+Y 上、右手系、角色正面朝 +Z、包围盒中心在原点、高度 = ``standardize.target_height``。
只做相似变换：保留原始拓扑与原始纹理，不简化、不删除小连通域。
原始输出始终保留在 ``raw/``，原始坐标 → 标准坐标的矩阵写入 ``standardization.json``。
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from ..cache import write_json
from ..config import to_plain
from ..geometry.cameras import COMPARISON_VIEWS, Camera, make_camera, view_azimuth
from ..geometry.coordinates import rotation_y
from ..geometry.mesh import MeshData, load_mesh, mesh_stats, normalization_transform, save_mesh
from ..rendering.renderer import rasterize_mesh, render_mesh, render_silhouette
from ..texture.projection import ProjectionView

GEOMETRY_MODES = ("clay", "normal", "depth", "silhouette", "wireframe")


def render_cameras(prepared, size: int, names=COMPARISON_VIEWS, elevation: float = 0.0) -> Dict[str, Camera]:
    """统一渲染相机：与输入相同的相机类型和取景范围，所有方法完全一致。"""
    conv = prepared.camera_cfg.get("left_right_convention", "camera")
    return {
        n: make_camera(view_azimuth(n, conv), elevation, prepared.camera_type, size, size,
                       ortho_scale=prepared.ortho_scale, fov_y_deg=float(prepared.camera_cfg.get("fov_y_deg", 30.0)),
                       name=n)
        for n in names
    }


def orientation_check(mesh: MeshData, prepared, size: int = 192) -> Dict[str, Any]:
    """用输入轮廓检查朝向：分别绕 Y 轴转 0/90/180/270°，计算与输入 mask 的平均 IoU。"""
    from ..evaluation.image_metrics import mask_iou

    refs = {}
    for n, v in prepared.views.items():
        m = np.asarray(Image.fromarray(v.mask).resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0
        refs[n] = (v.camera.resized(size, size), m)
    scores = {}
    for yaw in (0, 90, 180, 270):
        m2 = mesh if yaw == 0 else mesh.transformed(rotation_y(yaw))
        ious = [mask_iou(render_silhouette(m2, cam), ref) for cam, ref in refs.values()]
        scores[yaw] = float(np.nanmean(ious))
    best = max(scores, key=scores.get)
    return {"iou_by_yaw_deg": scores, "best_yaw_deg": int(best),
            "canonical_is_best": bool(scores[0] >= scores[best] - 0.02)}


def _save_textures(mesh: MeshData, tex_dir: Path, prefix: str) -> List[str]:
    paths = []
    for i, t in enumerate(mesh.textures):
        if t is None:
            continue
        p = tex_dir / f"{prefix}_{i}.png"
        tex_dir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(t).save(p)
        paths.append(str(p))
    return paths


def make_preview(display: MeshData, geometry: MeshData, cams: Dict[str, Camera], title: str, ss: int) -> np.ndarray:
    from ..rendering.visualization import label_image

    tiles = [
        render_mesh(display, cams["front"], "textured", supersample=ss)[..., :3],
        render_mesh(display, cams["front_left"], "textured", supersample=ss)[..., :3],
        render_mesh(display, cams["back"], "textured", supersample=ss)[..., :3],
        render_mesh(geometry, cams["front_left"], "clay", supersample=ss)[..., :3],
        render_mesh(geometry, cams["front_left"], "normal", supersample=ss)[..., :3],
    ]
    return label_image(np.concatenate(tiles, axis=1), title)


def standardize_and_render(pipe, raw, prepared, ctx, result) -> None:
    cfg = ctx.cfg
    out: Path = ctx.output_dir
    std = cfg.get("standardize", {})
    rcfg = cfg.get("render", {})
    tcfg = cfg.get("texture_projection", {})
    size = int(rcfg.get("resolution", 512))
    ss = int(rcfg.get("supersample", 2))

    # ---- 1. 收集原始输出（内存中的网格先落盘到 raw/） -----------------------------
    if raw.mesh is not None and not raw.mesh_path:
        raw.mesh_path = str(save_mesh(raw.mesh, ctx.raw_dir / ("mesh_raw.glb" if raw.mesh.has_appearance else "mesh_raw.ply")))
    if raw.textured_mesh is not None and not raw.textured_mesh_path:
        raw.textured_mesh_path = str(save_mesh(raw.textured_mesh, ctx.raw_dir / "textured_raw.glb"))
    geo_raw = raw.mesh if raw.mesh is not None else (load_mesh(raw.mesh_path) if raw.mesh_path else None)
    tex_raw = raw.textured_mesh if raw.textured_mesh is not None else (
        load_mesh(raw.textured_mesh_path) if raw.textured_mesh_path else None)
    if geo_raw is None and tex_raw is None:
        raise RuntimeError("方法没有产出任何网格（raw.mesh_path 与 raw.textured_mesh_path 都为空）")
    final = tex_raw if tex_raw is not None else geo_raw
    if final.n_faces == 0:
        raise RuntimeError("方法产出的网格没有任何三角面")
    R_final = np.eye(4) if raw.raw_to_canonical is None else np.asarray(raw.raw_to_canonical, dtype=np.float64)
    R_geo = R_final if raw.raw_mesh_to_canonical is None else np.asarray(raw.raw_mesh_to_canonical, dtype=np.float64)
    result.raw_mesh_path = raw.mesh_path
    result.raw_textured_mesh_path = raw.textured_mesh_path
    result.gaussian_path = raw.gaussian_path

    # ---- 2. 标准化变换 ------------------------------------------------------------
    ctx.stage("standardize")
    target_h = float(std.get("target_height", 1.0))
    if pipe.output_in_world_frame:
        T = R_final.copy()
    else:
        T = normalization_transform(final, target_h, std.get("mode", "height"), R_final)
    final_std = final.transformed(T)
    orient: Dict[str, Any] = {}
    auto_orient = std.get("auto_orient", "warn")
    if auto_orient in ("warn", "apply") and not pipe.output_in_world_frame:
        orient = orientation_check(final_std, prepared)
        if not orient["canonical_is_best"]:
            if auto_orient == "apply":
                Ry = rotation_y(orient["best_yaw_deg"])
                T = Ry @ T
                final_std = final.transformed(T)
                orient["applied_yaw_deg"] = orient["best_yaw_deg"]
                ctx.log(f"auto_orient=apply：按输入轮廓把模型绕 Y 轴旋转 {orient['best_yaw_deg']}°")
            else:
                ctx.log(f"警告：按输入轮廓判断，模型朝向可能有误（各偏航角 IoU={orient['iou_by_yaw_deg']}）。"
                        "如确认是该模型坐标约定的问题，可设 standardize.auto_orient: apply。")

    geo_dir, tex_dir = out / "geometry", out / "textured"
    geometry = final_std.geometry_only()
    result.mesh_path = str(save_mesh(geometry, geo_dir / "mesh.obj", with_visual=False))
    save_mesh(geometry, geo_dir / "mesh.ply", with_visual=False)
    transforms = {"raw_to_standard": T.tolist(), "raw_to_canonical_rotation": R_final.tolist(),
                  "target_height": target_h, "output_in_world_frame": bool(pipe.output_in_world_frame),
                  "orientation_check": orient}
    if geo_raw is not None and tex_raw is not None:
        # 同时存在“官方后处理前的原始几何”与“最终带纹理模型”：原始几何单独标准化后保存
        Tg = R_geo.copy() if pipe.output_in_world_frame else normalization_transform(
            geo_raw, target_h, std.get("mode", "height"), R_geo)
        save_mesh(geo_raw.transformed(Tg).geometry_only(), geo_dir / "mesh_raw.ply", with_visual=False)
        transforms["raw_geometry_to_standard"] = Tg.tolist()
        result.metadata["raw_geometry_stats"] = {"vertex_count": geo_raw.n_vertices, "face_count": geo_raw.n_faces}
    write_json(out / "standardization.json", transforms)

    # ---- 3. 官方纹理（native_texture） --------------------------------------------
    views = [ProjectionView(n, v.image, v.camera) for n, v in prepared.views.items()]
    native: Optional[MeshData] = None
    if final_std.has_appearance:
        native = final_std
        result.textured_mesh_path = str(save_mesh(native, tex_dir / "model.glb"))
        result.texture_paths += _save_textures(native, tex_dir / "textures", "native")

    # ---- 4. 统一多视图投影纹理（projected_texture） --------------------------------
    projected: Optional[MeshData] = None
    if tcfg.get("enabled", True) and pipe.generate_texture:
        ctx.stage("texture_projection")
        from ..texture.fusion import project_texture

        projected, pinfo, extras = project_texture(
            geometry, views, int(tcfg.get("texture_size", 1024)), tcfg.get("params"),
            int(tcfg.get("max_faces_for_uv", 400_000)), tcfg.get("mode", "auto"))
        result.projected_mesh_path = str(save_mesh(projected, tex_dir / "model_projected.glb"))
        result.texture_paths += _save_textures(projected, tex_dir / "textures", "projected")
        for k, img in extras.items():
            (tex_dir / "textures").mkdir(parents=True, exist_ok=True)
            Image.fromarray(img).save(tex_dir / "textures" / f"projected_{k}.png")
        result.metadata["texture_projection"] = to_plain(pinfo)
        ctx.log(f"统一投影纹理: 模式={pinfo.get('mode')} 可见覆盖率={pinfo.get('visible_coverage'):.3f}")
    display = native if native is not None else (projected if projected is not None else geometry)
    result.metadata["display_texture"] = "native" if native is not None else ("projected" if projected is not None else "none")

    # ---- 5. 统一渲染 --------------------------------------------------------------
    ctx.stage("render")
    cams = render_cameras(prepared, size)
    ren = out / "renders"
    input_dirs = {"front", "back", "left", "right"}
    paths: Dict[str, Dict[str, str]] = {m: {} for m in ("textured", "unlit", *GEOMETRY_MODES)}
    for vname, cam in cams.items():
        buf_d = rasterize_mesh(display, cam, ss)
        buf_g = rasterize_mesh(geometry, cam, ss)
        for mode in ("textured", "unlit"):
            img = render_mesh(display, cam, mode, supersample=ss, buffers=buf_d)
            if mode == "textured":
                p = (ren if vname in input_dirs else ren / "novel_views") / f"{vname}.png"
            else:
                p = ren / mode / f"{vname}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(img).save(p)
            paths[mode][vname] = str(p)
        for mode in GEOMETRY_MODES:
            img = render_mesh(geometry, cam, mode, supersample=ss, buffers=buf_g)
            p = ren / mode / f"{vname}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(img).save(p)
            paths[mode][vname] = str(p)
        if projected is not None and native is not None:
            p = ren / "projected" / f"{vname}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(render_mesh(projected, cam, "unlit", supersample=ss)).save(p)
            paths.setdefault("projected", {})[vname] = str(p)
    # 俯视 / 仰视等额外视角
    for el in rcfg.get("extra_elevations", [30.0, -20.0]):
        for base in rcfg.get("extra_elevation_views", ["front", "back_left"]):
            n = f"{base}_el{int(el):+d}"
            cam = render_cameras(prepared, size, [base], float(el))[base]
            p = ren / "novel_views" / f"{n}.png"
            Image.fromarray(render_mesh(display, cam, "textured", supersample=ss)).save(p)
            paths["textured"][n] = str(p)
    result.render_paths = paths

    # 法线预测图等附加产物
    if raw.normal_paths:
        ndir = out / "normals"
        ndir.mkdir(parents=True, exist_ok=True)
        for p in raw.normal_paths:
            if p and Path(p).exists():
                dst = ndir / Path(p).name
                if Path(p).resolve() != dst.resolve():
                    shutil.copy2(p, dst)
                result.normal_paths.append(str(dst))

    # ---- 6. 转台视频与预览图 -------------------------------------------------------
    ctx.stage("turntable")
    if rcfg.get("turntable", True):
        from ..rendering.turntable import render_turntable

        try:
            result.turntable_path = str(render_turntable(
                display, out / "turntable.mp4", int(rcfg.get("turntable_frames", 36)), int(rcfg.get("turntable_fps", 12)),
                int(rcfg.get("turntable_resolution", size)), "textured", camera_type=prepared.camera_type,
                ortho_scale=prepared.ortho_scale, fov_y_deg=float(prepared.camera_cfg.get("fov_y_deg", 30.0)),
                convention=prepared.camera_cfg.get("left_right_convention", "camera"), supersample=ss))
        except Exception as e:  # 视频编码器不可用不应导致整个方法失败
            ctx.log(f"转台视频写出失败（不影响其它产物）: {type(e).__name__}: {e}")
    prev = make_preview(display, geometry, cams, f"{pipe.display_name or pipe.name}  |  {prepared.name}", ss)
    Image.fromarray(prev).save(out / "preview.png")
    result.preview_path = str(out / "preview.png")

    # ---- 7. 统计、性能与评测 -------------------------------------------------------
    stats = mesh_stats(geometry)
    result.vertex_count = stats["vertex_count"]
    result.face_count = stats["face_count"]
    result.metadata["mesh_stats"] = stats
    result.timings.update({k: float(v) for k, v in (raw.timings or {}).items()})
    result.metadata.update(to_plain(raw.metadata or {}))
    result.metadata["extra_files"] = to_plain(raw.extra_files)
    alloc = result.metadata.get("peak_vram_allocated_mb")
    proc = result.metadata.get("peak_vram_process_mb")
    cands = [x for x in (alloc, proc, result.metadata.get("peak_vram_reserved_mb")) if x]
    result.peak_vram_mb = float(max(cands)) if cands else None

    if cfg.get("evaluation", {}).get("on_run", True):
        ctx.stage("evaluate")
        from ..evaluation.evaluate import evaluate_result, flatten_metrics
        from ..evaluation.performance import performance_summary

        result.status = "success"      # evaluate_result 只评测成功的结果；此处所有产物均已生成
        metrics = evaluate_result(result, prepared, cfg, deep=False)
        result.runtime_seconds = ctx.elapsed()
        metrics["performance"] = performance_summary(result)
        write_json(out / "metrics.json", metrics)
        result.metrics = {**flatten_metrics(metrics), **{k: v for k, v in metrics["performance"].items()}}
