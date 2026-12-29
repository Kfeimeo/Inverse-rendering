# -*- coding: utf-8 -*-
"""自定义算法接入模板 + 外部网格导入。

=====================  如何接入你自己的算法  =====================

方式一（推荐）：写一个 Adapter 并注册。只需实现 ``reconstruct``，缓存 / 标准化 /
统一渲染 / 投影纹理 / 评测 / 报告全部自动复用::

    from animemv3d.registry import register_pipeline
    from animemv3d.pipelines.base import BasePipeline, RawOutput

    @register_pipeline("ours")
    class MyPipeline(BasePipeline):
        display_name = "Ours"
        adapter_version = "1"          # 改了算法就改版本号，缓存会自动失效
        min_views = 4

        def prepare(self, prepared, ctx):
            # 加载模型等一次性准备工作
            self.model = ...

        def reconstruct(self, prepared, ctx):
            # prepared.views[name].image  : (S,S,4) uint8 预处理后的 RGBA
            # prepared.views[name].mask   : (S,S)   uint8 前景 mask
            # prepared.views[name].camera : animemv3d.geometry.cameras.Camera（canonical 世界坐标）
            # ctx.raw_dir                 : 存放原始输出的目录；ctx.log("...") 写日志；ctx.stage("...") 汇报阶段
            mesh_path = my_algorithm(prepared, out_dir=ctx.raw_dir, seed=ctx.seed, **self.params)
            return RawOutput(textured_mesh_path=mesh_path,      # 或 mesh_path=（无纹理几何）/ mesh=MeshData(...)
                             raw_to_canonical=None)             # 输出不是 +Y 上 / 正面朝 +Z 时给出 4×4 旋转

        def cleanup(self):
            # 释放 GPU 显存
            self.model = None

    然后在 Notebook 里： METHODS.append("ours")

    参数放在 configs/ours.yaml 的 params 节（可选），会自动读入 self.params 并参与实验哈希。
    若你的算法输出已经位于输入相机定义的世界坐标（如基于优化的方法），设类属性
    ``output_in_world_frame = True``，标准化时就不会再按包围盒重新归一化。
    若你的算法需要独立的 Python 环境，继承 ``animemv3d.pipelines.worker_base.WorkerPipeline``
    并按 docs/WORKER_PROTOCOL.md 写一个 worker。

方式二：算法尚未集成，只有结果网格。直接导入即可参与统一渲染与评价::

    result = runner.import_mesh(method_name="ours", mesh_path="my_method/result.glb")
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from ..cache import file_hash
from ..geometry.mesh import MeshData, load_mesh
from ..paths import resolve
from .base import BasePipeline, RawOutput, RunContext


class ExternalMeshPipeline(BasePipeline):
    """把一个已有网格包装成 Pipeline（不注册到全局表，由 runner.import_mesh 直接构造）。"""

    adapter_version = "1"
    requires_cuda = False
    min_views = 1

    def __init__(self, method_name: str, mesh: Any, display_name: Optional[str] = None,
                 raw_to_canonical=None, in_world_frame: bool = False, **kwargs: Any):
        self.name = method_name
        self.display_name = display_name or method_name
        super().__init__(**kwargs)
        self.display_name = display_name or self.mcfg.get("display_name") or method_name
        self.output_in_world_frame = bool(in_world_frame)
        self._raw_to_canonical = None if raw_to_canonical is None else np.asarray(raw_to_canonical, dtype=np.float64)
        self._mesh_obj: Optional[MeshData] = mesh if isinstance(mesh, MeshData) else None
        self._mesh_path: Optional[Path] = None
        if self._mesh_obj is None:
            self._mesh_path = resolve(mesh)
            if not self._mesh_path.exists():
                raise FileNotFoundError(f"外部网格不存在: {self._mesh_path}")

    def cache_payload(self, sample, prepared) -> Dict[str, Any]:
        payload = super().cache_payload(sample, prepared)
        payload["external_mesh_hash"] = (file_hash(self._mesh_path) if self._mesh_path is not None
                                         else f"inmemory:{self._mesh_obj.n_vertices}:{self._mesh_obj.n_faces}:"
                                              f"{float(np.abs(self._mesh_obj.vertices).sum()):.6f}")
        payload["raw_to_canonical"] = None if self._raw_to_canonical is None else self._raw_to_canonical.tolist()
        payload["in_world_frame"] = self.output_in_world_frame
        return payload

    def reconstruct(self, prepared, ctx: RunContext) -> RawOutput:
        md = {"imported": True, "source_mesh": str(self._mesh_path) if self._mesh_path else "in-memory MeshData",
              "camera_model_used": "n/a (imported mesh)"}
        if self._mesh_obj is not None:
            m = self._mesh_obj
            return RawOutput(**({"textured_mesh": m} if m.has_appearance else {"mesh": m}),
                             raw_to_canonical=self._raw_to_canonical, metadata=md)
        m = load_mesh(self._mesh_path)
        ctx.log(f"导入外部网格 {self._mesh_path}: V={m.n_vertices} F={m.n_faces} 纹理={m.has_texture} 顶点色={m.has_vertex_colors}")
        key = "textured_mesh_path" if m.has_appearance else "mesh_path"
        return RawOutput(**{key: str(self._mesh_path)}, raw_to_canonical=self._raw_to_canonical, metadata=md)
