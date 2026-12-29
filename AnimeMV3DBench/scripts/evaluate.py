#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""对已有结果重新评测 / 导出报告（不重新运行任何模型）。

用法::

    python scripts/evaluate.py --input data/inputs/character_001                 # 读取 outputs/character_001/*/result.json
    python scripts/evaluate.py --input data/inputs/character_001 --methods visual_hull,trellis --deep
    python scripts/evaluate.py --input data/inputs/character_001 --mesh ours=path/to/mesh.glb

没有 Ground Truth 的指标显示为 N/A；失败的方法保留失败原因。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import _bootstrap  # noqa: F401

from animemv3d import BenchmarkRunner, ReconstructionInput, ReconstructionResult


def main() -> int:
    ap = argparse.ArgumentParser(description="评测已有结果")
    ap.add_argument("--input", required=True, help="角色目录")
    ap.add_argument("--methods", default=None, help="逗号分隔；默认该角色输出目录下的全部方法")
    ap.add_argument("--mesh", action="append", default=[], metavar="NAME=PATH", help="额外导入的外部网格")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-root", default=None)
    ap.add_argument("--deep", action="store_true", help="计算 LPIPS / CLIP / DINOv2（需要主环境的 torch 等可选依赖）")
    ap.add_argument("--report", action="store_true", help="同时导出完整报告")
    ap.add_argument("--sort-by", default=None)
    args = ap.parse_args()

    runner = BenchmarkRunner(methods=[], seed=args.seed, output_root=args.output_root)
    sample = ReconstructionInput.from_directory(args.input, seed=args.seed)
    runner.last_sample = sample
    root = runner.output_root / sample.name
    if args.methods:
        names = [m.strip() for m in args.methods.split(",")]
    else:
        names = sorted(d.name for d in root.iterdir() if d.is_dir() and not d.name.startswith("_")
                       and (d / "result.json").exists()) if root.exists() else []
    results = {}
    for n in names:
        rj = root / n / "result.json"
        if not rj.exists():
            print(f"[跳过] {n}: 没有 {rj}")
            continue
        results[n] = ReconstructionResult.load(rj)
    for item in args.mesh:
        name, path = item.split("=", 1)
        results[name] = runner.import_mesh(name, path, sample)
    if not results:
        print(f"{root} 下没有任何结果；请先运行 scripts/run_benchmark.py")
        return 1
    df = runner.evaluate(results, sample, deep=args.deep, sort_by=args.sort_by)
    print(df.to_string(index=False))
    out = runner.reports_dir(sample)
    df.to_csv(out / "results.csv", index=False)
    print(f"\n已写出 {out / 'results.csv'}")
    if args.report:
        for k, v in runner.export_report(results, sample).items():
            print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
