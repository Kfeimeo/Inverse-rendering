# -*- coding: utf-8 -*-
"""B3 TRELLIS：通过 workers/trellis_worker.py 调用官方 ``TrellisImageTo3DPipeline.run_multi_image``。

多图条件不含相机；采样模式（stochastic / multidiffusion）、simplify、texture_size 见 configs/trellis.yaml。
接口核对记录见 docs/adapters/trellis.md。"""
from __future__ import annotations

from ..registry import register_pipeline
from .worker_base import WorkerPipeline


@register_pipeline("trellis")
class TrellisPipeline(WorkerPipeline):
    display_name = "TRELLIS"
    adapter_version = "1"
    requires_cuda = True
