# -*- coding: utf-8 -*-
"""实验结果汇总与报告导出：DataFrame / CSV / JSON / XLSX / LaTeX / HTML。"""
from __future__ import annotations

import html
import json
import platform
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ..config import to_plain
from .evaluate import FLAT_COLUMNS

PERF_COLUMNS = ["time_method_s", "time_model_load_s", "time_inference_s", "time_geometry_s", "time_texture_s",
                "time_total_s", "peak_vram_mb", "peak_vram_torch_allocated_mb", "peak_vram_process_mb",
                "vertex_count", "face_count", "file_size_mb", "gpu_name"]
LOWER_BETTER_PERF = {"time_method_s", "time_inference_s", "time_total_s", "peak_vram_mb"}


def results_dataframe(results: Dict[str, Any]):
    """每个方法一行。失败的方法保留状态与失败原因，指标为 NaN（显示为 N/A）。"""
    import pandas as pd

    rows = []
    for name, res in results.items():
        row: Dict[str, Any] = {
            "method": name,
            "display_name": getattr(res, "display_name", None) or name,
            "status": res.status,
            "texture_source": (res.metrics or {}).get("texture_source"),
        }
        m = res.metrics or {}
        for k in list(FLAT_COLUMNS.keys()) + ["geo_fscore@0.05", "geo_icp_chamfer_l1", "geo_icp_fscore@0.02"]:
            row[k] = m.get(k)
        tp = (res.metadata or {}).get("texture_projection") or {}
        row["texture_coverage"] = tp.get("visible_coverage")
        for k in PERF_COLUMNS:
            row[k] = m.get(k)
        row["error"] = res.error_message
        row["log_path"] = res.log_path
        rows.append(row)
    df = pd.DataFrame(rows)
    for c in df.columns:
        if c in FLAT_COLUMNS or c.startswith(("geo_", "time_", "peak_")) or c in ("vertex_count", "face_count", "file_size_mb"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def metric_columns(df) -> List[str]:
    return [c for c in df.columns if c in FLAT_COLUMNS or c.startswith("geo_")]


def _direction(col: str) -> Optional[bool]:
    """True=越大越好，False=越小越好，None=不参与高亮。"""
    if col in FLAT_COLUMNS:
        return FLAT_COLUMNS[col][1]
    if col in LOWER_BETTER_PERF:
        return False
    if "chamfer" in col:
        return False
    if "fscore" in col:
        return True
    return None


def style_dataframe(df, columns: Optional[List[str]] = None):
    """高亮每个指标的最佳（深绿加粗）与次佳（浅绿）；NaN 显示为 N/A。"""
    cols = columns or (["method", "status", "texture_source"] + [c for c in metric_columns(df) if df[c].notna().any()]
                       + ["time_method_s", "peak_vram_mb", "face_count", "error"])
    cols = [c for c in cols if c in df.columns]
    sub = df[cols].copy()

    def highlight(col):
        styles = [""] * len(col)
        d = _direction(col.name)
        if d is None:
            return styles
        vals = col.astype(float)
        valid = vals.dropna()
        if len(valid) < 2:
            return styles
        order = valid.sort_values(ascending=not d).index.tolist()
        pos = {idx: i for i, idx in enumerate(col.index)}
        styles[pos[order[0]]] = "background-color:#b7e4c7;font-weight:bold"
        if len(order) > 1:
            styles[pos[order[1]]] = "background-color:#e9f5ec"
        return styles

    num_cols = [c for c in sub.columns if sub[c].dtype.kind == "f"]
    st = sub.style.apply(highlight, axis=0, subset=[c for c in sub.columns if _direction(c) is not None])
    st = st.format({c: (lambda v: "N/A" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.4g}") for c in num_cols},
                   na_rep="N/A")
    return st


def latex_table(df, columns: Optional[List[str]] = None, caption: str = "Quantitative comparison.",
                label: str = "tab:benchmark") -> str:
    """生成可直接用于论文的 LaTeX 表格（booktabs；最佳加粗，次佳下划线；缺失为 N/A）。"""
    cols = columns or [c for c in ("geo_chamfer_l1", "geo_fscore@0.02", "geo_normal_consistency", "nv_psnr_fg",
                                   "nv_ssim_fg", "nv_lpips_fg", "in_psnr_fg", "in_mask_iou", "time_method_s")
                       if c in df.columns]
    best: Dict[str, List[Any]] = {}
    for c in cols:
        d = _direction(c)
        valid = df[c].dropna()
        if d is None or len(valid) < 2:
            best[c] = []
            continue
        best[c] = valid.sort_values(ascending=not d).index.tolist()[:2]

    def esc(s: str) -> str:
        return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("@", r"@")

    def head(c: str) -> str:
        d = _direction(c)
        arrow = "" if d is None else (r"$\uparrow$" if d else r"$\downarrow$")
        return esc(c.replace("geo_", "").replace("nv_", "NV-").replace("in_", "In-")) + arrow

    lines = [r"\begin{table}[t]", r"\centering", r"\small", r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule",
             "Method & " + " & ".join(head(c) for c in cols) + r" \\", r"\midrule"]
    for idx, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if v is None or (isinstance(v, float) and np.isnan(v)):
                cells.append("N/A" if row.get("status") == "success" else "--")
                continue
            s = f"{v:.3f}" if abs(v) < 100 else f"{v:.1f}"
            if best[c][:1] == [idx]:
                s = r"\textbf{" + s + "}"
            elif best[c][1:2] == [idx]:
                s = r"\underline{" + s + "}"
            cells.append(s)
        name = esc(row.get("display_name") or row["method"])
        if row.get("status") != "success":
            name += r"$^\dagger$"
        lines.append(name + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{" + caption + r" $\dagger$: method did not run successfully (see report). "
              r"N/A: metric unavailable (no ground truth).}", r"\label{" + label + "}", r"\end{table}"]
    return "\n".join(lines)


def dataset_summary(dataset_results: Dict[str, Dict[str, Any]]):
    """多角色统计：Mean / Std / Success Rate / Failure Count。"""
    import pandas as pd

    frames = []
    for char, results in dataset_results.items():
        df = results_dataframe(results)
        df.insert(0, "character", char)
        frames.append(df)
    if not frames:
        return pd.DataFrame(), pd.DataFrame()
    allr = pd.concat(frames, ignore_index=True)
    rows = []
    for method, g in allr.groupby("method", sort=False):
        ok = g[g["status"] == "success"]
        row: Dict[str, Any] = {"method": method, "n_characters": len(g), "success_count": len(ok),
                               "failure_count": int(len(g) - len(ok)),
                               "success_rate": float(len(ok) / len(g)) if len(g) else float("nan")}
        for c in metric_columns(allr) + ["time_method_s", "peak_vram_mb", "face_count"]:
            vals = ok[c].dropna() if c in ok.columns else []
            row[f"{c}_mean"] = float(np.mean(vals)) if len(vals) else float("nan")
            row[f"{c}_std"] = float(np.std(vals, ddof=0)) if len(vals) else float("nan")
        rows.append(row)
    return pd.DataFrame(rows), allr


def _html_report(title: str, df, images: Dict[str, str], video: Optional[str], env: Dict[str, Any],
                 results: Dict[str, Any]) -> str:
    def cell(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "N/A"
        if isinstance(v, float):
            return f"{v:.4g}"
        return html.escape(str(v))

    show = [c for c in df.columns if c not in ("log_path",) and (df[c].notna().any() or c in ("status", "error"))]
    thead = "".join(f"<th>{html.escape(c)}</th>" for c in show)
    body = ""
    for _, r in df.iterrows():
        cls = "" if r["status"] == "success" else ' class="bad"'
        body += f"<tr{cls}>" + "".join(f"<td>{cell(r[c])}</td>" for c in show) + "</tr>"
    imgs = "".join(f'<h2>{html.escape(k)}</h2><img src="{html.escape(v)}" style="max-width:100%">' for k, v in images.items())
    vid = f'<h2>同步转台对比</h2><video src="{html.escape(video)}" controls loop muted style="max-width:100%"></video>' if video else ""
    fails = "".join(f"<li><b>{html.escape(n)}</b> — {html.escape(r.status)}: {html.escape(str(r.error_message))}"
                    f"（日志: {html.escape(str(r.log_path))}）</li>" for n, r in results.items() if not r.ok)
    envrows = "".join(f"<tr><td>{html.escape(str(k))}</td><td>{html.escape(str(v))}</td></tr>" for k, v in env.items())
    return f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>body{{font-family:system-ui,"Microsoft YaHei",sans-serif;margin:24px;color:#222}}
table{{border-collapse:collapse;font-size:12px}}td,th{{border:1px solid #ccc;padding:3px 7px;text-align:right}}
th{{background:#f0f0f0}}td:first-child,th:first-child{{text-align:left}}tr.bad td{{color:#a33;background:#fbf3f3}}
h1{{font-size:22px}}h2{{font-size:17px;margin-top:28px}}.note{{color:#666;font-size:13px}}</style></head><body>
<h1>{html.escape(title)}</h1>
<p class="note">生成时间 {time.strftime('%Y-%m-%d %H:%M:%S')}。N/A 表示该指标不可得（没有 GT 或可选依赖不可用），不是 0。
输入视角指标只衡量对输入图的复现程度，不能代替真实三维几何精度；输入视角与未见视角分开报告。</p>
<h2>定量结果</h2><div style="overflow-x:auto"><table><tr>{thead}</tr>{body}</table></div>
{('<h2>未成功的方法</h2><ul>' + fails + '</ul>') if fails else ''}
{imgs}{vid}
<h2>运行环境</h2><table>{envrows}</table>
</body></html>"""


def export_report(runner, results: Dict[str, Any], sample, out_dir: Path, video: bool = True) -> Dict[str, str]:
    """导出全部报告文件，返回 {名称: 路径}。"""
    from PIL import Image

    from ..environment import detect_system
    from ..rendering.visualization import render_comparison_grid, texture_comparison_grid

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prepared = sample.prepare(runner.cfg)
    df = results_dataframe(results)
    paths: Dict[str, str] = {}
    df.to_csv(out_dir / "results.csv", index=False, encoding="utf-8-sig")
    paths["results.csv"] = str(out_dir / "results.csv")
    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump({n: r.to_dict() for n, r in results.items()}, f, ensure_ascii=False, indent=2)
    paths["results.json"] = str(out_dir / "results.json")
    try:
        df.to_excel(out_dir / "results.xlsx", index=False)
        paths["results.xlsx"] = str(out_dir / "results.xlsx")
    except Exception as e:
        paths["results.xlsx"] = f"未生成: {type(e).__name__}: {e}"
    (out_dir / "results.tex").write_text(latex_table(df), encoding="utf-8")
    paths["results.tex"] = str(out_dir / "results.tex")

    render_comparison_grid(results, prepared, "textured", save_path=out_dir / "comparison.png", tile=320,
                           title=f"{sample.name} — textured")
    paths["comparison.png"] = str(out_dir / "comparison.png")
    geo = [render_comparison_grid(results, prepared, m, tile=224, include_input=(m == "clay"), extra_rows=(),
                                  title=f"{sample.name} — {m}") for m in ("clay", "normal", "depth", "silhouette", "wireframe")]
    w = max(g.shape[1] for g in geo)
    geo = [np.pad(g, ((0, 0), (0, w - g.shape[1]), (0, 0)), constant_values=255) for g in geo]
    Image.fromarray(np.concatenate(geo, axis=0)).save(out_dir / "geometry_comparison.png")
    paths["geometry_comparison.png"] = str(out_dir / "geometry_comparison.png")
    texture_comparison_grid(results, prepared, save_path=out_dir / "texture_comparison.png")
    paths["texture_comparison.png"] = str(out_dir / "texture_comparison.png")
    vid_rel = None
    if video:
        try:
            p = runner.combined_turntable(results, sample, show=False)
            if p is not None:
                if Path(p).parent.resolve() != out_dir.resolve():
                    import shutil

                    shutil.copy2(p, out_dir / "comparison.mp4")
                paths["comparison.mp4"] = str(out_dir / "comparison.mp4")
                vid_rel = "comparison.mp4"
        except Exception as e:
            paths["comparison.mp4"] = f"未生成: {type(e).__name__}: {e}"
    env = detect_system()
    env_flat = {k: (", ".join(f"{g['name']} ({g['memory_total_mb'] / 1024:.0f}GB)" for g in v) or "无" if k == "gpus" else v)
                for k, v in env.items()}
    doc = _html_report(f"AnimeMV3DBench 实验报告 — {sample.name}", df,
                       {"多视图对比（textured）": "comparison.png", "纯几何对比": "geometry_comparison.png",
                        "纹理对比": "texture_comparison.png"}, vid_rel, env_flat, results)
    (out_dir / "report.html").write_text(doc, encoding="utf-8")
    paths["report.html"] = str(out_dir / "report.html")
    with open(out_dir / "environment.json", "w", encoding="utf-8") as f:
        json.dump(to_plain(env), f, ensure_ascii=False, indent=2)
    paths["environment.json"] = str(out_dir / "environment.json")
    return paths
