#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""环境检测：系统 / GPU / 工具链 + 每个方法的安装与可用状态。

用法::

    python scripts/check_environment.py                  # 表格输出
    python scripts/check_environment.py --json out.json  # 同时保存 JSON
    python scripts/check_environment.py --methods trellis,lgm

``Available`` 只表示“可以尝试运行”（环境、仓库、CUDA 条件满足），不代表模型已经跑通；
是否真正跑通以 IMPLEMENTATION_STATUS.md 中基于真实运行的记录为准。
"""
from __future__ import annotations

import argparse
import json
import sys

import _bootstrap  # noqa: F401

from animemv3d.environment import detect_system, method_status, recommend
from animemv3d.registry import PipelineRegistry
from animemv3d.runner import DEFAULT_METHODS


def main() -> int:
    ap = argparse.ArgumentParser(description="AnimeMV3DBench 环境检测")
    ap.add_argument("--methods", default=None, help="逗号分隔；默认全部已注册方法")
    ap.add_argument("--json", default=None, help="把结果写到 JSON 文件")
    args = ap.parse_args()

    info = detect_system()
    print("================ 系统 ================")
    for k, v in info.items():
        if isinstance(v, (list, dict)):
            v = json.dumps(v, ensure_ascii=False)
        print(f"{k:22s} {v}")
    print("\n================ 建议 ================")
    for line in recommend(info):
        print("- " + line)

    methods = [m.strip() for m in args.methods.split(",")] if args.methods else \
        [m for m in DEFAULT_METHODS if PipelineRegistry.has(m)] + \
        [m for m in PipelineRegistry.names() if m not in DEFAULT_METHODS]
    rows = [method_status(m, refresh=True) for m in methods]
    print("\n================ 方法 ================")
    print(f"{'Method':20s} {'Installed':9s} {'Weights':8s} {'CUDA':5s} {'Available':9s} Reason")

    def f(v):
        return "-" if v is None else ("yes" if v is True else ("no" if v is False else str(v)))

    for r in rows:
        print(f"{r['Method']:20s} {f(r['Installed']):9s} {f(r['Weights']):8s} {f(r['CUDA']):5s} "
              f"{f(r['Available']):9s} {r['Reason']}")
    print("\nnova3d               blocked：没有公开预训练权重与许可证（详见 IMPLEMENTATION_STATUS.md）")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump({"system": info, "methods": rows}, fh, ensure_ascii=False, indent=2, default=str)
        print(f"\n已写出 {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
