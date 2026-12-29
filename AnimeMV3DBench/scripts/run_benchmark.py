#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""批量运行多个方法并导出报告。

用法::

    python scripts/run_benchmark.py --input data/inputs/character_001
    python scripts/run_benchmark.py --input data/inputs/character_001 --methods visual_hull,trellis,lgm
    python scripts/run_benchmark.py --dataset data/inputs                # 多角色：均值 / 标准差 / 成功率
    python scripts/run_benchmark.py --input data/inputs/character_001 --import-mesh ours=path/to/mesh.glb

某个方法失败 / 不可用 / 不支持当前输入时不会中断，其状态与原因会写进结果表。
"""
from __future__ import annotations

import argparse
import sys

import _bootstrap  # noqa: F401

from animemv3d import ReconstructionInput
from animemv3d.runner import DEFAULT_METHODS

from run_pipeline import add_common, make_runner


def main() -> int:
    ap = argparse.ArgumentParser(description="运行 Benchmark")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--input", help="单个角色目录")
    g.add_argument("--dataset", help="包含多个角色子目录的目录")
    ap.add_argument("--methods", default=None, help="逗号分隔；默认全部 baseline")
    ap.add_argument("--import-mesh", action="append", default=[], metavar="NAME=PATH",
                    help="把外部网格作为一个方法加入对比（可多次给出，仅 --input 模式）")
    ap.add_argument("--no-deep-metrics", action="store_true", help="跳过 LPIPS / CLIP / DINOv2")
    ap.add_argument("--no-report", action="store_true")
    ap.add_argument("--no-video", action="store_true", help="报告中不合成多方法转台视频")
    add_common(ap)
    args = ap.parse_args()

    methods = [m.strip() for m in args.methods.split(",")] if args.methods else list(DEFAULT_METHODS)
    runner = make_runner(args, methods)

    if args.dataset:
        data = runner.run_dataset(args.dataset, methods)
        summary = runner.dataset_summary(data)
        out = runner.output_root / "_reports" / "dataset"
        out.mkdir(parents=True, exist_ok=True)
        summary.to_csv(out / "dataset_summary.csv", index=False)
        print(summary.to_string(index=False))
        if not args.no_report:
            for name, results in data.items():
                sample = ReconstructionInput.from_directory(f"{args.dataset}/{name}", seed=args.seed)
                runner.evaluate(results, sample, deep=not args.no_deep_metrics)
                runner.export_report(results, sample, video=not args.no_video)
        print(f"\n数据集统计: {out / 'dataset_summary.csv'}")
        return 0

    sample = ReconstructionInput.from_directory(args.input, seed=args.seed)
    results = runner.run(sample, methods)
    for item in args.import_mesh:
        name, path = item.split("=", 1)
        results[name] = runner.import_mesh(name, path, sample)
    df = runner.evaluate(results, sample, deep=not args.no_deep_metrics)
    cols = [c for c in ("method", "status", "in_psnr_fg", "in_ssim_fg", "in_mask_iou", "nv_psnr_fg",
                        "geo_chamfer_l1", "geo_fscore@0.02", "time_method_s", "peak_vram_mb", "face_count", "error")
            if c in df.columns]
    print(df[cols].to_string(index=False))
    if not args.no_report:
        files = runner.export_report(results, sample, video=not args.no_video)
        print("\n报告文件:")
        for k, v in files.items():
            print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
