# -*- coding: utf-8 -*-
"""B2 Hunyuan3D-2mv：通过 workers/hunyuan_worker.py 调用官方多视图几何模型与（可选）Hunyuan3D-Paint。

``generate_texture=False`` 即 geometry-only 模式；``True`` 为 textured 模式（worker 内分阶段加载/释放模型）。
官方纹理阶段默认只以正面图为参考，不是多视图纹理融合；真实使用的视图记录在
``result.metadata['texture_conditioning_views']``。接口核对记录见 docs/adapters/hunyuan3d_2mv.md。"""
from __future__ import annotations

from ..registry import register_pipeline
from .worker_base import WorkerPipeline


@register_pipeline("hunyuan3d_2mv")
class Hunyuan3D2MVPipeline(WorkerPipeline):
    display_name = "Hunyuan3D-2mv"
    adapter_version = "1"
    requires_cuda = True
