# -*- coding: utf-8 -*-
"""Pipeline 注册表。新增算法只需写一个 Adapter 并用 ``@register_pipeline("名字")`` 注册。"""
from __future__ import annotations

import importlib
import pkgutil
from typing import Any, Callable, Dict, List, Type

_REGISTRY: Dict[str, type] = {}
_BUILTIN_LOADED = False


def register_pipeline(name: str) -> Callable[[type], type]:
    """类装饰器：把 Pipeline 类注册到给定 ID 下。重复注册同名 ID 会覆盖（方便在 Notebook 中反复调试）。"""

    def deco(cls: type) -> type:
        cls.name = name
        if not getattr(cls, "display_name", None):
            cls.display_name = name
        _REGISTRY[name] = cls
        return cls

    return deco


def _load_builtin() -> None:
    """惰性导入 animemv3d.pipelines 下的全部模块，触发各自的注册。"""
    global _BUILTIN_LOADED
    if _BUILTIN_LOADED:
        return
    _BUILTIN_LOADED = True
    from . import pipelines

    for m in pkgutil.iter_modules(pipelines.__path__):
        if not m.name.startswith("_"):
            importlib.import_module(f"{pipelines.__name__}.{m.name}")


class PipelineRegistry:
    """统一入口::

        pipeline = PipelineRegistry.create("pixal3d_mv")
        result = pipeline.run(sample, output_dir="outputs/character_001/pixal3d_mv")
    """

    @staticmethod
    def register(name: str) -> Callable[[type], type]:
        return register_pipeline(name)

    @staticmethod
    def names() -> List[str]:
        _load_builtin()
        return list(_REGISTRY.keys())

    @staticmethod
    def get(name: str) -> type:
        _load_builtin()
        if name not in _REGISTRY:
            raise KeyError(f"未注册的 Pipeline: {name!r}。已注册: {sorted(_REGISTRY)}")
        return _REGISTRY[name]

    @staticmethod
    def has(name: str) -> bool:
        _load_builtin()
        return name in _REGISTRY

    @staticmethod
    def create(name: str, **kwargs: Any):
        return PipelineRegistry.get(name)(**kwargs)

    @staticmethod
    def display_name(name: str) -> str:
        try:
            return PipelineRegistry.get(name).display_name
        except KeyError:
            return name
