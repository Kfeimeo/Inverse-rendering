# -*- coding: utf-8 -*-
"""B5 LGM-Adapted：跳过 ImageDream / MVDream，把四张真实视图送入官方 LGM 网络。

网络结构固定 4 个输入视图；少于 4 个时返回 unsupported，**绝不复制图片冒充缺失视角**。
输出同时保留 Gaussian PLY 与（官方 convert.py 提取的）网格。接口核对记录见 docs/adapters/lgm.md。"""
from __future__ import annotations

from ..registry import register_pipeline
from .worker_base import WorkerPipeline


@register_pipeline("lgm")
class LGMPipeline(WorkerPipeline):
    display_name = "LGM-Adapted"
    adapter_version = "1"
    requires_cuda = True
    min_views = 4
    required_views = ("front", "back", "left", "right")
