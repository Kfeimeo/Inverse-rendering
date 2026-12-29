#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""运行单个方法。

用法::

    python scripts/run_pipeline.py --method visual_hull --input data/inputs/character_001
    python scripts/run_pipeline.py --method trellis --input data/inputs/character_001 --seed 42 --no-low-vram
    python scripts/run_pipeline.py --method visual_hull --input data/inputs/character_001 \
        --set params.resolution=512 --set render.resolution=768 --force
"""
from __future__ import annotations

import argparse
import json
import sys

import _bootstrap  # noqa: F401
import yaml

from animemv3d import BenchmarkRunner, ReconstructionInput


def parse_overrides(items):
    """--set a.b.c=值 → 嵌套字典；以 params. 开头的键属于方法参数，其余属于全局配置。"""
    glob, meth = {}, {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"--set 需要 key=value 形式，收到 {it!r}")
        key, val = it.split("=", 1)
        val = yaml.safe_load(val)
        parts = key.split(".")
        target = glob
        if parts[0] == "params":
            target, parts = meth.setdefault("params", {}), parts[1:]
        for p in parts[:-1]:
            target = target.setdefault(p, {})
        target[parts[-1]] = val
    return glob, meth


def add_common(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--camera-type", default=None, choices=["orthographic", "perspective"])
    ap.add_argument("--resolution", type=int, default=None, help="统一渲染 / 评测分辨率")
    ap.add_argument("--output-root", default=None, help="输出根目录（默认 outputs/）")
    ap.add_argument("--no-cache", action="store_true", help="不使用结果缓存")
    ap.add_argument("--force", action="store_true", help="强制重跑（旧结果会被移到 _archive/，不会删除）")
    ap.add_argument("--no-low-vram", action="store_true", help="关闭低显存模式")
    ap.add_argument("--no-texture", action="store_true", help="只做几何（geometry-only）")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="覆盖配置，例如 params.resolution=512 或 preprocess.canvas_size=768")
    ap.add_argument("--verbose", action="store_true")


def make_runner(args, methods, method_overrides=None) -> BenchmarkRunner:
    glob, meth = parse_overrides(args.set)
    mc = {m: {"method_config": meth} for m in methods} if meth else {}
    for m, o in (method_overrides or {}).items():
        mc[m] = o
    return BenchmarkRunner(methods=methods, seed=args.seed, use_cache=not args.no_cache, force_rerun=args.force,
                           continue_on_error=True, low_vram=not args.no_low_vram, generate_texture=not args.no_texture,
                           camera_type=args.camera_type, resolution=args.resolution, output_root=args.output_root,
                           config=glob or None, method_configs=mc, verbose=args.verbose)


def main() -> int:
    ap = argparse.ArgumentParser(description="运行单个重建方法")
    ap.add_argument("--method", required=True)
    ap.add_argument("--input", required=True, help="角色目录（含 front/back/left/right 图片）")
    add_common(ap)
    args = ap.parse_args()

    runner = make_runner(args, [args.method])
    sample = ReconstructionInput.from_directory(args.input, seed=args.seed)
    res = runner.run_one(args.method, sample)
    print(res.summary())
    print(json.dumps({"status": res.status, "output_dir": res.output_dir, "mesh": res.mesh_path,
                      "textured": res.textured_mesh_path, "projected": res.projected_mesh_path,
                      "log": res.log_path, "error": res.error_message}, ensure_ascii=False, indent=2))
    return 0 if res.status in ("success",) else (2 if res.status in ("unsupported", "unavailable") else 1)


if __name__ == "__main__":
    sys.exit(main())
