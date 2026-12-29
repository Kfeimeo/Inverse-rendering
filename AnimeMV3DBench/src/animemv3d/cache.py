# -*- coding: utf-8 -*-
"""实验缓存与复现信息。

每次实验的唯一哈希由以下内容决定：输入图片内容、方法名、模型权重版本、官方仓库 commit、
Adapter 版本（含 worker 源码哈希）、推理参数、相机参数、随机种子、预处理参数、以及影响结果的开关。
同一哈希的实验默认直接复用 ``result.json``；哈希变化时旧结果被**移动**到 ``_archive/`` 而不是删除。
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Optional

from .config import stable_hash, to_plain


def file_hash(path, length: int = 16) -> Optional[str]:
    p = Path(path)
    if not p.exists():
        return None
    return hashlib.sha256(p.read_bytes()).hexdigest()[:length]


def git_commit(repo_dir) -> Optional[str]:
    """读取仓库当前 commit（不联网、不更新）。"""
    p = Path(repo_dir)
    if not (p / ".git").exists():
        return None
    try:
        out = subprocess.run(["git", "-C", str(p), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except Exception:
        return None


def make_cache_key(payload: Dict[str, Any]) -> str:
    return stable_hash(payload, length=20)


def load_cached(output_dir, key: str):
    """命中缓存则返回 ReconstructionResult，否则 None。只复用 success / unsupported 的结果。"""
    from .types import STATUS_SUCCESS, STATUS_UNSUPPORTED, ReconstructionResult

    rj = Path(output_dir) / "result.json"
    if not rj.exists():
        return None
    try:
        res = ReconstructionResult.load(rj)
    except Exception:
        return None
    if res.cache_key != key or res.status not in (STATUS_SUCCESS, STATUS_UNSUPPORTED):
        return None
    # 关键文件仍然存在才算命中
    if res.status == STATUS_SUCCESS and not (res.mesh_path and Path(res.mesh_path).exists()):
        return None
    res.from_cache = True
    return res


def archive_existing(output_dir) -> Optional[Path]:
    """把已有输出目录的内容移到同级 ``_archive/<方法>_<旧哈希或时间戳>/``（不删除任何文件）。"""
    out = Path(output_dir)
    if not out.exists() or not any(out.iterdir()):
        return None
    tag = time.strftime("%Y%m%d_%H%M%S")
    rj = out / "result.json"
    if rj.exists():
        try:
            tag = (json.loads(rj.read_text(encoding="utf-8")).get("cache_key") or tag)[:10] + "_" + tag
        except Exception:
            pass
    base = out.parent / "_archive" / f"{out.name}_{tag}"
    dest, n = base, 1
    while dest.exists():          # 同一秒内多次归档：追加序号，绝不移进已有的归档目录
        n += 1
        dest = base.with_name(f"{base.name}_{n}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(out), str(dest))
    return dest


def write_json(path, data: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_plain(data), f, ensure_ascii=False, indent=2, default=str)
