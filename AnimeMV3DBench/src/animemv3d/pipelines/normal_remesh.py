# -*- coding: utf-8 -*-
"""B7 Normal-Remesh：StableNormal + Continuous Remeshing 的实验性基线。

流程：输入视图 → StableNormal 法线图 → Visual Hull 初始网格 → 可微渲染 + 连续重网格化优化 → 统一纹理投影。

**不是任何论文的官方实现**，只是把两个官方开源组件按上述流程组合起来的研究基线。
"""
from __future__ import annotations

import time

from ..geometry.mesh import save_mesh
from ..geometry.visual_hull import visual_hull
from ..registry import register_pipeline
from .base import RawOutput, RunContext
from .normal_guided import NormalGuidedPipeline


@register_pipeline("normal_remesh")
class NormalRemeshPipeline(NormalGuidedPipeline):
    display_name = "Normal-Remesh (exp.)"
    adapter_version = "1"

    def reconstruct(self, prepared, ctx: RunContext) -> RawOutput:
        p = dict(self.params.get("init") or {})
        ctx.stage("init_visual_hull")
        t0 = time.perf_counter()
        masks = {n: v.mask for n, v in prepared.views.items()}
        mesh, info = visual_hull(
            masks, prepared.cameras, resolution=int(p.get("resolution", 192)), mode=p.get("mode", "strict"),
            max_violations=int(p.get("max_violations", 1)), tolerance_px=float(p.get("tolerance_px", 0.0)),
            smooth_iterations=int(p.get("smooth_iterations", 10)), chunk_voxels=int(p.get("chunk_voxels", 4_000_000)))
        dt = time.perf_counter() - t0
        init_path = save_mesh(mesh, ctx.raw_dir / "init_visual_hull.ply", with_visual=False)
        ctx.log(f"初始网格（Visual Hull）: V={mesh.n_vertices} F={mesh.n_faces} 用时 {dt:.2f}s")
        raw = self.refine(prepared, ctx, init_path, {"method": "visual_hull", "params": p, "info": info,
                                                     "vertices": mesh.n_vertices, "faces": mesh.n_faces})
        raw.timings["init_visual_hull"] = dt
        raw.timings["inference"] = raw.timings.get("inference", 0.0) + dt
        return raw
