# -*- coding: utf-8 -*-
"""B6 Visual Hull：不依赖预训练模型的传统空间雕刻基线。"""
from __future__ import annotations

import time

from ..geometry.visual_hull import visual_hull
from ..registry import register_pipeline
from .base import BasePipeline, RawOutput, RunContext


@register_pipeline("visual_hull")
class VisualHullPipeline(BasePipeline):
    display_name = "Visual Hull"
    adapter_version = "1"
    requires_cuda = False
    output_in_world_frame = True     # 网格直接位于输入相机定义的世界坐标中
    min_views = 2

    def reconstruct(self, prepared, ctx: RunContext) -> RawOutput:
        p = self.params
        masks = {n: v.mask for n, v in prepared.views.items()}
        t0 = time.perf_counter()
        ctx.stage("geometry")
        mesh, info = visual_hull(
            masks, prepared.cameras,
            resolution=int(p.get("resolution", 256)), mode=p.get("mode", "strict"),
            max_violations=int(p.get("max_violations", 1)), tolerance_px=float(p.get("tolerance_px", 0.0)),
            smooth_iterations=int(p.get("smooth_iterations", 0)), chunk_voxels=int(p.get("chunk_voxels", 4_000_000)),
            mask_threshold=float(p.get("mask_threshold", 0.5)),
        )
        dt = time.perf_counter() - t0
        ctx.log(f"Visual Hull: 网格 {info['grid_dims']}，体素 {info['voxel_size']:.5f}，"
                f"V={mesh.n_vertices} F={mesh.n_faces}，用时 {dt:.2f}s")
        return RawOutput(
            mesh=mesh,
            timings={"model_load": 0.0, "geometry": dt, "inference": dt},
            metadata={"visual_hull": info, "camera_model_used": prepared.camera_type,
                      "n_views": len(masks), "views_used": list(masks)},
        )
