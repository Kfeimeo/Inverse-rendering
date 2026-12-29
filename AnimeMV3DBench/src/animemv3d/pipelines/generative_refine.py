# -*- coding: utf-8 -*-
"""B8 Generative-Refine：生成模型初始化 + 法线 / 轮廓引导细化。

流程：生成式初始网格 → StableNormal 法线 + 轮廓约束的网格优化 → 统一纹理投影。

初始网格来源（``params.init_method``）：
``pixal3d_mv`` | ``hunyuan3d_2mv`` | ``trellis`` | ``instantmesh`` | ``lgm`` | ``visual_hull`` | ``mesh``
（``mesh`` 表示用户自己提供的网格，路径写在 ``params.init_mesh_path``，需已在 canonical 朝向）。

初始化方法通过同一套缓存运行：如果 ``outputs/<sample>/<init_method>/`` 里已有相同实验哈希的结果，
直接复用，不会重复推理。优化前后的网格都会保存，并导出差异可视化（refine/before_after.png）。
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from ..cache import file_hash, make_cache_key
from ..geometry.mesh import load_mesh, normalize_mesh, save_mesh
from ..paths import resolve
from ..registry import PipelineRegistry, register_pipeline
from ..types import ReconstructionInput
from .base import RawOutput, RunContext
from .normal_guided import NormalGuidedPipeline

INIT_CHOICES = ("pixal3d_mv", "hunyuan3d_2mv", "trellis", "instantmesh", "lgm", "visual_hull", "mesh")


@register_pipeline("generative_refine")
class GenerativeRefinePipeline(NormalGuidedPipeline):
    display_name = "Generative-Refine (exp.)"
    adapter_version = "1"

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._sample: Optional[ReconstructionInput] = None
        self.init_method = str(self.params.get("init_method", "visual_hull"))
        if self.init_method not in INIT_CHOICES and not PipelineRegistry.has(self.init_method):
            raise ValueError(f"generative_refine.params.init_method={self.init_method!r} 无效，可选 {INIT_CHOICES} "
                             "或任何已注册的 Pipeline 名称")

    # ------------------------------------------------------------------ 初始化方法
    def _init_pipeline(self):
        if self.runner is not None:
            return self.runner.create_pipeline(self.init_method)
        return PipelineRegistry.create(self.init_method, config=self.overrides or None, low_vram=self.low_vram,
                                       generate_texture=self.generate_texture, verbose=self.verbose)

    def _user_mesh(self) -> Path:
        mp = self.params.get("init_mesh_path")
        if not mp:
            raise ValueError("init_method=mesh 需要 params.init_mesh_path")
        path = resolve(mp)
        if not path.exists():
            raise FileNotFoundError(f"params.init_mesh_path 不存在: {path}")
        return path

    def check_available(self) -> Tuple[bool, str]:
        ok, reason = super().check_available()
        if not ok:
            return ok, reason
        if self.init_method == "mesh":
            try:
                self._user_mesh()
            except Exception as e:  # noqa: BLE001
                return False, str(e)
            return True, reason
        init = self._init_pipeline()
        ok_i, reason_i = init.check_available()
        if not ok_i:
            return False, f"初始化方法 {self.init_method} 不可用：{reason_i}"
        return True, reason

    def validate_input(self, sample: ReconstructionInput) -> Tuple[bool, str]:
        ok, reason = super().validate_input(sample)
        if not ok or self.init_method == "mesh":
            return ok, reason
        ok_i, reason_i = self._init_pipeline().validate_input(sample)
        return (True, "") if ok_i else (False, f"初始化方法 {self.init_method} 不支持该输入：{reason_i}")

    def cache_payload(self, sample, prepared) -> Dict[str, Any]:
        payload = super().cache_payload(sample, prepared)
        payload["init_method"] = self.init_method
        if self.init_method == "mesh":
            payload["init_mesh_hash"] = file_hash(self._user_mesh())
        else:
            init = self._init_pipeline()
            payload["init_cache_key"] = make_cache_key(init.cache_payload(sample, prepared))
        return payload

    def run(self, sample: ReconstructionInput, *args: Any, **kwargs: Any):
        self._sample = sample
        return super().run(sample, *args, **kwargs)

    # ------------------------------------------------------------------ 主体
    def reconstruct(self, prepared, ctx: RunContext) -> RawOutput:
        ctx.stage("init")
        init_info: Dict[str, Any] = {"method": self.init_method}
        init_time = 0.0
        if self.init_method == "mesh":
            src = self._user_mesh()
            mesh = load_mesh(src).geometry_only()
            if bool(self.params.get("init_mesh_normalize", True)):
                # 用户网格按与其它方法相同的规范标准化（高度 1、包围盒居中），朝向需已是 canonical
                mesh, _ = normalize_mesh(mesh, float(ctx.cfg.get("standardize", {}).get("target_height", 1.0)))
            init_info.update({"source": str(src), "normalized": bool(self.params.get("init_mesh_normalize", True))})
        else:
            init = self._init_pipeline()
            out_dir = ctx.output_dir.parent / self.init_method
            ctx.log(f"初始化方法 {self.init_method}：输出目录 {out_dir}（存在相同哈希的缓存时直接复用）")
            res = init.run(self._sample, output_dir=out_dir, use_cache=True)
            if not res.ok or not res.mesh_path:
                raise RuntimeError(f"初始化方法 {self.init_method} 未成功（status={res.status}）：{res.error_message}"
                                   f"；日志 {res.log_path}")
            mesh = load_mesh(res.mesh_path).geometry_only()      # 已标准化到 canonical 空间的几何
            init_time = float((res.timings or {}).get("method_total") or 0.0)
            init_info.update({"result_dir": res.output_dir, "from_cache": bool(res.from_cache),
                              "cache_key": res.cache_key, "method_total_seconds": init_time,
                              "display_name": res.display_name})
            ctx.log(f"初始化结果: from_cache={res.from_cache} V={mesh.n_vertices} F={mesh.n_faces}")
        init_path = save_mesh(mesh, ctx.raw_dir / "init_mesh.ply", with_visual=False)
        init_info.update({"vertices": mesh.n_vertices, "faces": mesh.n_faces})
        raw = self.refine(prepared, ctx, init_path, init_info)
        # 初始化方法自身的耗时单独记录（缓存命中时本次运行并没有真正花这段时间）
        raw.timings["init_method_total"] = init_time
        raw.metadata["init_method"] = self.init_method
        return raw
