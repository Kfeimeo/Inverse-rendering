# -*- coding: utf-8 -*-
"""给“已执行的 Notebook”瘦身，便于提交到版本库。

交互式查看器把所有网格内嵌进输出（约 20 MB），这里只把该单元的输出替换成一行说明
（查看器本身可随时由 `runner.viewer(...)` 或 `outputs/_reports/<角色>/viewer.html` 重新生成）。
其余表格、图片、日志输出原样保留。

用法：python tools/slim_notebook.py notebooks/benchmark_executed.ipynb [--max-mb 5]
"""
import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("notebook")
    ap.add_argument("--max-mb", type=float, default=5.0, help="单个输出超过该大小且为 HTML 时被替换")
    args = ap.parse_args()
    path = Path(args.notebook)
    nb = json.loads(path.read_text(encoding="utf-8"))
    n = 0
    for cell in nb["cells"]:
        if cell.get("cell_type") != "code":
            continue
        outs = []
        for o in cell.get("outputs", []):
            data = o.get("data", {}) if isinstance(o, dict) else {}
            size = len(json.dumps(o)) / 1e6
            if "text/html" in data and size > args.max_mb:
                outs.append({"output_type": "stream", "name": "stdout",
                             "text": [f"[为减小文件体积，这里的交互式输出（{size:.1f} MB）已被移除；重新运行本单元即可恢复]\n"]})
                n += 1
            else:
                outs.append(o)
        cell["outputs"] = outs
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已替换 {n} 个超大输出；文件大小 {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
