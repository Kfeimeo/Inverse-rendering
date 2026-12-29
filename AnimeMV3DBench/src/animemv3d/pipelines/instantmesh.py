# -*- coding: utf-8 -*-
"""B4 InstantMesh-Adapted：跳过 Zero123++，把真实多视图图像直接送入官方稀疏视图重建网络。

输入相机分布与官方不同（官方是 Zero123++ 的 6 个固定视角），因此在所有表格与图中标注为
“InstantMesh-Adapted”。接口核对记录见 docs/adapters/instantmesh.md。"""
from __future__ import annotations

from ..registry import register_pipeline
from .worker_base import WorkerPipeline


@register_pipeline("instantmesh")
class InstantMeshPipeline(WorkerPipeline):
    display_name = "InstantMesh-Adapted"
    adapter_version = "1"
    requires_cuda = True
    allow_cpu = False     # CPU 冒烟路径需显式在 configs/instantmesh.yaml 中设 allow_cpu: true 并调整 params
