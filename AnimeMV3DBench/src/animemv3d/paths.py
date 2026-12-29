# -*- coding: utf-8 -*-
"""项目路径解析。所有相对路径都相对于项目根目录（AnimeMV3DBench/）。"""
from __future__ import annotations

import os
from pathlib import Path


def project_root() -> Path:
    """项目根目录。可用环境变量 ANIMEMV3D_ROOT 覆盖。"""
    env = os.environ.get("ANIMEMV3D_ROOT")
    if env:
        return Path(env).resolve()
    return Path(__file__).resolve().parents[2]


PROJECT_ROOT = project_root()
CONFIG_DIR = PROJECT_ROOT / "configs"
ENV_SPEC_DIR = PROJECT_ROOT / "environments"
ENVS_DIR = PROJECT_ROOT / "envs"            # 各模型独立环境的安装位置
THIRD_PARTY_DIR = PROJECT_ROOT / "third_party"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
LOG_DIR = PROJECT_ROOT / "logs"
WORKER_DIR = PROJECT_ROOT / "workers"
DATA_DIR = PROJECT_ROOT / "data"


def resolve(path) -> Path:
    """把相对路径解析为相对于项目根目录的绝对路径。"""
    p = Path(path).expanduser()
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()
