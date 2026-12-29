# -*- coding: utf-8 -*-
"""法线引导网格优化的公共基类（供 normal_remesh 与 generative_refine 复用）。

两步都在独立的 ``normal`` 环境里通过 ``workers/normal_worker.py`` 完成：

1. ``stage="normals"``：官方 StableNormal 预测各输入视图的相机空间法线；
2. ``stage="optimize"``：官方 continuous-remeshing ``MeshOptimizer`` + 可微渲染，
   最小化 ``λ_normal·L_normal + λ_mask·L_silhouette + λ_lap·L_laplacian + λ_edge·L_edge``。

说明：这是本项目自己组合的 **实验性基线**，不是任何论文的官方实现。
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..cache import file_hash, git_commit, write_json
from ..config import stable_hash, to_plain
from ..geometry.mesh import MeshData, load_mesh, sample_surface
from ..paths import PROJECT_ROOT, THIRD_PARTY_DIR, WORKER_DIR, resolve
from .base import RawOutput, RunContext
from .worker_base import WorkerError, WorkerPipeline


class NormalGuidedPipeline(WorkerPipeline):
    """StableNormal + 轮廓约束的网格优化。子类只需提供初始网格。"""

    requires_cuda = True
    allow_cpu = True                 # 无 CUDA 时走 CPU 后备（软件光栅化 + SDF 轮廓损失），速度慢
    output_in_world_frame = True     # 初始网格与优化结果都在输入相机定义的 canonical 世界系中
    min_views = 2

    # ------------------------------------------------------------------ 配置
    @property
    def remeshing_repo(self) -> Path:
        for r in self.mcfg.get("repos") or []:
            if "continuous-remeshing" in str(r.get("dir", "")):
                return resolve(r["dir"])
        return THIRD_PARTY_DIR / "continuous-remeshing"

    def cache_payload(self, sample, prepared) -> Dict[str, Any]:
        payload = super().cache_payload(sample, prepared)
        payload.update({
            "optimize_hash": file_hash(WORKER_DIR / "normal_optimize.py"),
            "remeshing_commit": git_commit(self.remeshing_repo),
            "rasterizer_hash": file_hash(PROJECT_ROOT / "src" / "animemv3d" / "rendering" / "rasterizer.py"),
        })
        return payload

    # ------------------------------------------------------------------ 第 1 步：法线
    def predict_normals(self, prepared, ctx: RunContext) -> Tuple[Dict[str, str], List[str], Dict[str, Any]]:
        """返回 ({视图: npy 路径}, [法线 PNG 路径], worker 响应)。

        结果按（输入内容、法线参数、官方仓库 commit、seed、设备）共享缓存在
        ``outputs/<sample>/_shared/``，normal_remesh 与 generative_refine 因此使用完全相同的法线图。
        """
        nparams = dict(self.params.get("normal") or {})
        key = stable_hash({
            "views": {n: file_hash(ctx.input_dir / f"{n}.png") for n in prepared.views},
            "params": nparams, "seed": int(ctx.seed), "device": self.device(),
            "repo_commit": git_commit(self.repo_dir) if self.repo_dir else None,
            "worker_hash": file_hash(self.worker_path),
        })[:16]
        shared = ctx.output_dir.parent / "_shared" / f"stablenormal_{key}"
        resp_file = shared / "response_normals.json"
        resp: Optional[Dict[str, Any]] = None
        if resp_file.exists():
            cand = json.loads(resp_file.read_text(encoding="utf-8"))
            files = list((cand.get("extra_files") or {}).values())
            if cand.get("status") == "success" and files and all(Path(f).exists() for f in files):
                resp = cand
                resp["_from_shared_cache"] = True
                ctx.log(f"复用已缓存的 StableNormal 法线: {shared}")
        if resp is None:
            resp = self.call_worker(prepared, ctx, "normals", params=nparams, output_dir=shared, tag="normals")
            resp["_from_shared_cache"] = False
        files = resp.get("extra_files") or {}
        npy = {n: files[f"normal_cam_npy_{n}"] for n in prepared.views if f"normal_cam_npy_{n}" in files}
        if not npy:
            raise WorkerError("StableNormal 阶段没有返回任何法线图（extra_files 中缺少 normal_cam_npy_*）")
        pngs = [files[k] for k in sorted(files) if k.startswith(("normal_png_", "normal_vis_png_"))]
        return npy, pngs, resp

    # ------------------------------------------------------------------ 第 2 步：优化
    def optimize_mesh(self, prepared, ctx: RunContext, init_mesh: Path, normal_maps: Dict[str, str]) -> Dict[str, Any]:
        extra = {
            "init_mesh": str(init_mesh),
            "normal_maps": normal_maps,
            "remeshing_repo_dir": str(self.remeshing_repo),
            "rasterizer_path": str(PROJECT_ROOT / "src" / "animemv3d" / "rendering" / "rasterizer.py"),
        }
        return self.call_worker(prepared, ctx, "optimize", extra=extra,
                                params=dict(self.params.get("optimize") or {}),
                                output_dir=ctx.raw_dir / "optimize", tag="optimize")

    def refine(self, prepared, ctx: RunContext, init_mesh: Path, init_info: Dict[str, Any]) -> RawOutput:
        """法线预测 + 网格优化，组装 RawOutput。"""
        ctx.stage("normals")
        normal_maps, normal_pngs, r_n = self.predict_normals(prepared, ctx)
        ctx.stage("optimize")
        r_o = self.optimize_mesh(prepared, ctx, init_mesh, normal_maps)

        t_n, t_o = dict(r_n.get("timings") or {}), dict(r_o.get("timings") or {})
        timings = {
            "model_load": float(t_n.get("model_load", 0.0)),
            "normal_prediction": float(t_n.get("normals", 0.0)),
            "optimize": float(t_o.get("optimize", 0.0)),
            "inference": float(t_n.get("normals", 0.0)) + float(t_o.get("optimize", 0.0)),
            "worker_wall_normals": 0.0 if r_n.get("_from_shared_cache") else float(r_n.get("_wall_seconds") or 0.0),
            "worker_wall_optimize": float(r_o.get("_wall_seconds") or 0.0),
        }

        def _max(*vals):
            vals = [v for v in vals if v]
            return max(vals) if vals else None

        md_o = dict(r_o.get("metadata") or {})
        metadata = {
            "implementation_note": "实验性基线：StableNormal（官方）+ continuous-remeshing MeshOptimizer（官方）+ "
                                   "本项目编写的损失与渲染封装；不是任何论文的官方实现",
            "init": to_plain(init_info),
            "normal_prediction": to_plain(r_n.get("metadata") or {}),
            "normals_from_shared_cache": bool(r_n.get("_from_shared_cache")),
            "optimize": to_plain(md_o),
            "camera_model_used": md_o.get("camera_model_used"),
            "views_used": md_o.get("views_used"),
            "peak_vram_allocated_mb": _max(r_n.get("peak_vram_allocated_mb"), r_o.get("peak_vram_allocated_mb")),
            "peak_vram_reserved_mb": _max(r_n.get("peak_vram_reserved_mb"), r_o.get("peak_vram_reserved_mb")),
            "peak_vram_process_mb": _max(r_n.get("_peak_vram_process_mb"), r_o.get("_peak_vram_process_mb")),
            "gpu_name": r_o.get("gpu_name") or r_n.get("gpu_name"),
            "device": self.device(),
        }
        extra_files = {"init_mesh": str(init_mesh)}
        extra_files.update(r_n.get("extra_files") or {})
        extra_files.update(r_o.get("extra_files") or {})
        return RawOutput(mesh_path=r_o["raw_mesh_path"], raw_to_canonical=np.eye(4), extra_files=extra_files,
                         normal_paths=normal_pngs, timings=timings, metadata=metadata)

    # ------------------------------------------------------------------ 后处理：优化前后对比
    def postprocess(self, raw: RawOutput, prepared, ctx: RunContext, result) -> None:
        super().postprocess(raw, prepared, ctx, result)
        try:
            self._export_refine_artifacts(raw, prepared, ctx, result)
        except Exception as e:  # noqa: BLE001  可视化失败不应让整个方法失败
            ctx.log(f"优化前后对比图生成失败（不影响主结果）: {type(e).__name__}: {e}")

    def _export_refine_artifacts(self, raw: RawOutput, prepared, ctx: RunContext, result) -> None:
        from PIL import Image
        from scipy.spatial import cKDTree

        from ..rendering.renderer import render_mesh
        from ..rendering.visualization import label_image
        from .standardize import render_cameras

        out = ctx.output_dir / "refine"
        out.mkdir(parents=True, exist_ok=True)
        files = raw.extra_files or {}
        before = load_mesh(files["init_mesh"]).geometry_only()
        after = load_mesh(raw.mesh_path).geometry_only()
        shutil.copy2(files["init_mesh"], out / ("before" + Path(files["init_mesh"]).suffix))
        shutil.copy2(raw.mesh_path, out / ("after" + Path(raw.mesh_path).suffix))
        for k in ("loss_curve_json", "loss_curve_png"):
            if files.get(k) and Path(files[k]).exists():
                shutil.copy2(files[k], out / Path(files[k]).name)
        inter = sorted(v for k, v in files.items() if k.startswith("intermediate_") and Path(v).exists())
        if inter:
            (out / "intermediate").mkdir(exist_ok=True)
            for p in inter:
                shutil.copy2(p, out / "intermediate" / Path(p).name)

        # 位移热力图：优化后每个顶点到优化前表面的最近距离（单位：角色高度）
        pts, _, _ = sample_surface(before, 200_000, seed=0)
        dist, _ = cKDTree(pts).query(after.vertices, k=1)
        vmax = max(float(np.percentile(dist, 99)), 1e-6)
        t = np.clip(dist / vmax, 0.0, 1.0)[:, None]
        cold, hot = np.array([[0.93, 0.93, 0.93]]), np.array([[0.85, 0.10, 0.10]])
        heat = MeshData(vertices=after.vertices, faces=after.faces,
                        vertex_colors=np.concatenate([(cold * (1 - t) + hot * t), np.ones((len(t), 1))], axis=1))
        rcfg = ctx.cfg.get("render", {})
        size, ss = int(rcfg.get("resolution", 512)), int(rcfg.get("supersample", 2))
        names = ["front", "front_left", "left", "back", "right"]
        cams = render_cameras(prepared, size, names)
        rows = []
        for label, mesh, mode in (("before / clay", before, "clay"), ("after / clay", after, "clay"),
                                  ("before / normal", before, "normal"), ("after / normal", after, "normal"),
                                  (f"displacement (red = {vmax:.3f})", heat, "unlit")):
            tiles = [render_mesh(mesh, cams[n], mode, supersample=ss)[..., :3] for n in names]
            rows.append(label_image(np.concatenate(tiles, axis=1), label))
        img = np.concatenate(rows, axis=0)
        Image.fromarray(img).save(out / "before_after.png")
        stats = {
            "before": {"vertices": before.n_vertices, "faces": before.n_faces},
            "after": {"vertices": after.n_vertices, "faces": after.n_faces},
            "vertex_displacement": {"mean": float(dist.mean()), "median": float(np.median(dist)),
                                    "p95": float(np.percentile(dist, 95)), "max": float(dist.max()),
                                    "unit": "character height (=1.0)"},
            "loss_first": (result.metadata.get("optimize") or {}).get("loss_first"),
            "loss_final": (result.metadata.get("optimize") or {}).get("loss_final"),
        }
        write_json(out / "refine_stats.json", stats)
        result.metadata["refine"] = {"before_after_image": str(out / "before_after.png"),
                                     "before_mesh": str(out / ("before" + Path(files["init_mesh"]).suffix)),
                                     "after_mesh": str(out / ("after" + Path(raw.mesh_path).suffix)),
                                     "loss_curve": str(out / "loss_curve.png") if (out / "loss_curve.png").exists() else None,
                                     "intermediate_meshes": [str(out / "intermediate" / Path(p).name) for p in inter],
                                     **stats}
