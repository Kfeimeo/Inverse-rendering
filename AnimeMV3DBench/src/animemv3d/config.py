# -*- coding: utf-8 -*-
"""YAML 配置的读取与合并。

合并顺序（后者覆盖前者）::

    configs/default.yaml  →  configs/cameras.yaml(作为 camera 节)  →  configs/<method>.yaml  →  运行时 overrides
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from .paths import CONFIG_DIR


def load_yaml(path) -> Dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def save_yaml(path, data: Dict[str, Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(to_plain(data), f, allow_unicode=True, sort_keys=False)


def deep_merge(base: Dict[str, Any], override: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """递归合并字典，返回新字典（不修改入参）。"""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def to_plain(obj: Any) -> Any:
    """把 numpy / Path 等对象转成可 JSON/YAML 序列化的纯 Python 结构。"""
    import numpy as np

    if isinstance(obj, dict):
        return {str(k): to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def stable_hash(obj: Any, length: int = 16) -> str:
    """对任意可序列化对象计算稳定哈希（键排序、浮点原样）。"""
    s = json.dumps(to_plain(obj), sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:length]


def default_config() -> Dict[str, Any]:
    cfg = load_yaml(CONFIG_DIR / "default.yaml")
    cfg["camera"] = deep_merge(cfg.get("camera", {}), load_yaml(CONFIG_DIR / "cameras.yaml"))
    return cfg


def method_config(method: str, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """读取某个方法的完整配置：default + cameras + <method>.yaml + overrides。"""
    cfg = default_config()
    mcfg = load_yaml(CONFIG_DIR / f"{method}.yaml")
    cfg = deep_merge(cfg, {"method_config": mcfg})
    # 方法配置里可以覆盖全局节（preprocess/render/...），写在 overrides_global 下
    cfg = deep_merge(cfg, mcfg.get("overrides_global"))
    cfg = deep_merge(cfg, overrides)
    return cfg
