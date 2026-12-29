# -*- coding: utf-8 -*-
"""B1 Pixal3D-MV：通过 workers/pixal3d_worker.py 调用官方 inference_mv.py 的多视图流程。

接口核对记录见 docs/adapters/pixal3d_mv.md。只使用官方多视图 checkpoint，不会退回单图模型。"""
from __future__ import annotations

from ..registry import register_pipeline
from .worker_base import WorkerPipeline


@register_pipeline("pixal3d_mv")
class Pixal3DMVPipeline(WorkerPipeline):
    display_name = "Pixal3D-MV"
    adapter_version = "1"
    requires_cuda = True
