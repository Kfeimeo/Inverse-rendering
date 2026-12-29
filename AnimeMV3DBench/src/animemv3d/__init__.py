# -*- coding: utf-8 -*-
"""AnimeMV3DBench：多视图二次元角色三维重建 Benchmark 框架。

常用入口::

    from animemv3d import ReconstructionInput, PipelineRegistry, BenchmarkRunner

    sample = ReconstructionInput.from_directory("data/inputs/character_001", seed=42)
    result = PipelineRegistry.create("visual_hull").run(sample)
    runner = BenchmarkRunner(methods=["visual_hull", "trellis"])
    results = runner.run(sample)
"""
__version__ = "0.1.0"

_LAZY = {
    "ReconstructionInput": ("animemv3d.types", "ReconstructionInput"),
    "ReconstructionResult": ("animemv3d.types", "ReconstructionResult"),
    "PipelineRegistry": ("animemv3d.registry", "PipelineRegistry"),
    "register_pipeline": ("animemv3d.registry", "register_pipeline"),
    "BenchmarkRunner": ("animemv3d.runner", "BenchmarkRunner"),
    "BasePipeline": ("animemv3d.pipelines.base", "BasePipeline"),
    "RawOutput": ("animemv3d.pipelines.base", "RawOutput"),
    "render_mesh": ("animemv3d.rendering.renderer", "render_mesh"),
    "render_multiview": ("animemv3d.rendering.renderer", "render_multiview"),
    "render_turntable": ("animemv3d.rendering.turntable", "render_turntable"),
    "render_comparison_grid": ("animemv3d.rendering.visualization", "render_comparison_grid"),
}

__all__ = ["__version__", *_LAZY]


def __getattr__(name):
    # 惰性导入：`import animemv3d` 本身保持轻量（numba / matplotlib 等在用到时才加载）
    if name in _LAZY:
        import importlib

        mod, attr = _LAZY[name]
        return getattr(importlib.import_module(mod), attr)
    raise AttributeError(f"module 'animemv3d' has no attribute {name!r}")
