#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""按需下载官方预训练权重到项目内的 checkpoints/（HuggingFace 缓存布局）。

用法::

    python scripts/download_weights.py --method trellis
    python scripts/download_weights.py --method all
    python scripts/download_weights.py --method all --dry-run        # 只列出将下载的仓库与体积
    python scripts/download_weights.py --method normal_remesh --include-optional

说明：

- 权重缓存目录是 ``checkpoints/<method>/hf_home/hub``（或配置里的 ``checkpoint_dir``），
  worker 运行时把 ``HF_HOME`` 指到同一位置，所以下载一次后可离线复用；
- 仓库与 revision 来自 ``configs/<method>.yaml`` 的 ``weights`` 列表（固定 commit，保证可复现）；
- 已存在的文件不会重复下载，也不会删除任何已有权重；
- 个别模型在首次运行时还会通过 torch.hub 下载辅助权重（如 DINOv2），见各 configs 的注释。
"""
from __future__ import annotations

import argparse
import sys
from fnmatch import fnmatch
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _bootstrap  # noqa: E402,F401  （缺依赖时自动改用 envs/main 的解释器）

from animemv3d.config import load_yaml  # noqa: E402
from animemv3d.environment import checkpoint_dir  # noqa: E402
from animemv3d.paths import CONFIG_DIR  # noqa: E402


def methods_with_weights() -> List[str]:
    out = []
    for p in sorted(CONFIG_DIR.glob("*.yaml")):
        if p.stem in ("default", "cameras"):
            continue
        if (load_yaml(p) or {}).get("weights"):
            out.append(p.stem)
    return out


def entries(mcfg: Dict[str, Any], include_optional: bool) -> List[Dict[str, Any]]:
    w = mcfg.get("weights") or []
    if isinstance(w, dict):
        w = [w]
    return [e for e in w if isinstance(e, dict) and e.get("hf_repo") and (include_optional or not e.get("optional"))]


def repo_size(api, e: Dict[str, Any]) -> float:
    info = api.model_info(e["hf_repo"], revision=e.get("revision"), files_metadata=True)
    pats = e.get("allow_patterns")
    total = 0
    for s in info.siblings:
        if pats and not any(fnmatch(s.rfilename, p) for p in pats):
            continue
        total += int(s.size or 0)
    return total / 1024 ** 3


def main() -> int:
    ap = argparse.ArgumentParser(description="下载官方预训练权重")
    ap.add_argument("--method", required=True, help="方法名 | all（逗号分隔可指定多个）")
    ap.add_argument("--include-optional", action="store_true", help="同时下载标记为 optional 的权重")
    ap.add_argument("--dry-run", action="store_true", help="只列出仓库与体积，不下载")
    args = ap.parse_args()

    from huggingface_hub import HfApi, snapshot_download

    names: List[str] = []
    for m in args.method.split(","):
        m = m.strip()
        names += methods_with_weights() if m == "all" else ([m] if m else [])
    api = HfApi()
    failed = 0
    done = set()
    for m in names:
        cfg_path = CONFIG_DIR / f"{m}.yaml"
        if not cfg_path.exists():
            print(f"[{m}] 没有配置文件 {cfg_path}")
            failed += 1
            continue
        mcfg = load_yaml(cfg_path) or {}
        cache = checkpoint_dir(m, mcfg) / "hf_home" / "hub"
        es = entries(mcfg, args.include_optional)
        if not es:
            print(f"[{m}] 不需要权重")
            continue
        for e in es:
            key = (str(cache), e["hf_repo"], e.get("revision"))
            if key in done:
                continue
            done.add(key)
            try:
                size = repo_size(api, e)
                print(f"[{m}] {e['hf_repo']} @ {str(e.get('revision') or 'main')[:12]}  约 {size:.2f} GB → {cache}", flush=True)
                if args.dry_run:
                    continue
                cache.mkdir(parents=True, exist_ok=True)
                path = snapshot_download(e["hf_repo"], revision=e.get("revision"), allow_patterns=e.get("allow_patterns"),
                                         cache_dir=str(cache))
                print(f"[{m}]   完成: {path}", flush=True)
            except Exception as ex:  # noqa: BLE001  单个仓库失败不影响其它
                failed += 1
                print(f"[{m}]   失败: {type(ex).__name__}: {ex}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
