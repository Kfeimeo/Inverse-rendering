# -*- coding: utf-8 -*-
"""可视化：输入展示、预处理对比、相机示意、多方法对比矩阵、性能图表。"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..geometry.cameras import COMPARISON_VIEWS, Camera

VIEW_LABELS = {
    "front": "Front", "front_left": "Front-Left 45°", "left": "Left", "back_left": "Back-Left 135°",
    "back": "Back", "back_right": "Back-Right 225°", "right": "Right", "front_right": "Front-Right 315°",
}

_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "C:/Windows/Fonts/msyh.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


@lru_cache(maxsize=32)
def get_font(size: int = 16) -> ImageFont.ImageFont:
    """优先使用支持中文的字体；找不到时退回 Pillow 默认字体。"""
    for p in _FONT_CANDIDATES:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    try:
        return ImageFont.load_default(size)
    except Exception:
        return ImageFont.load_default()


def setup_matplotlib_fonts() -> None:
    """让 matplotlib 尽量能显示中文（找不到中文字体时保持默认，不报错）。"""
    import matplotlib
    from matplotlib import font_manager

    for p in _FONT_CANDIDATES[:-1]:
        if Path(p).exists():
            try:
                font_manager.fontManager.addfont(p)
                name = font_manager.FontProperties(fname=p).get_name()
                matplotlib.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
                matplotlib.rcParams["axes.unicode_minus"] = False
                return
            except Exception:
                continue


def label_image(img: np.ndarray, text: str, height: int = 30, size: int = 17) -> np.ndarray:
    bar = Image.new("RGB", (img.shape[1], height), (255, 255, 255))
    ImageDraw.Draw(bar).text((8, 5), text, fill=(20, 20, 20), font=get_font(size))
    return np.concatenate([np.asarray(bar), img[..., :3]], axis=0)


def to_rgb_white(img: np.ndarray) -> np.ndarray:
    """RGBA → 白底 RGB uint8。"""
    if img.ndim == 2:
        return np.repeat(img[..., None], 3, axis=2)
    if img.shape[2] == 3:
        return img
    a = img[..., 3:4].astype(np.float32) / 255.0
    return (img[..., :3].astype(np.float32) * a + 255.0 * (1 - a) + 0.5).astype(np.uint8)


def fit_tile(img: Optional[np.ndarray], size: int) -> np.ndarray:
    """把图像等比例缩放后居中放进 size×size 的白色方格；None → 空白格。"""
    tile = np.full((size, size, 3), 255, dtype=np.uint8)
    if img is None:
        return tile
    im = Image.fromarray(to_rgb_white(img))
    s = min(size / im.width, size / im.height)
    im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
    x, y = (size - im.width) // 2, (size - im.height) // 2
    tile[y:y + im.height, x:x + im.width] = np.asarray(im)
    return tile


def text_tile(text: str, width: int, height: int, size: int = 16, fill=(20, 20, 20), bg=(255, 255, 255)) -> np.ndarray:
    im = Image.new("RGB", (width, height), bg)
    d = ImageDraw.Draw(im)
    font = get_font(size)
    lines = text.split("\n")
    lh = size + 4
    y = (height - lh * len(lines)) // 2
    for ln in lines:
        w = d.textlength(ln, font=font)
        d.text(((width - w) / 2, y), ln, fill=fill, font=font)
        y += lh
    return np.asarray(im)


def grid_image(rows: Sequence[Tuple[str, Sequence[Optional[np.ndarray]]]], col_labels: Sequence[str],
               tile: int = 256, label_w: int = 190, header_h: int = 34, title: Optional[str] = None,
               row_notes: Optional[Dict[str, str]] = None) -> np.ndarray:
    """通用网格：每行一个方法，每列一个固定视角。None 的格子留空（或显示 row_notes 中的说明）。"""
    out_rows = []
    header = [text_tile("", label_w, header_h)] + [text_tile(c, tile, header_h, 15) for c in col_labels]
    out_rows.append(np.concatenate(header, axis=1))
    for name, imgs in rows:
        cells = [text_tile(name, label_w, tile, 16)]
        note = (row_notes or {}).get(name)
        if note and all(i is None for i in imgs):
            cells.append(text_tile(note, tile * len(col_labels), tile, 15, fill=(150, 60, 60), bg=(250, 246, 246)))
        else:
            cells += [fit_tile(i, tile) for i in imgs]
        out_rows.append(np.concatenate(cells, axis=1))
    grid = np.concatenate(out_rows, axis=0)
    if title:
        grid = np.concatenate([text_tile(title, grid.shape[1], 40, 20), grid], axis=0)
    return grid


def _read(path: Optional[str]) -> Optional[np.ndarray]:
    if not path or not Path(path).exists():
        return None
    return np.asarray(Image.open(path).convert("RGBA"))


def render_comparison_grid(results: Dict[str, Any], prepared=None, mode: str = "textured",
                           views: Sequence[str] = COMPARISON_VIEWS, tile: int = 256,
                           save_path=None, include_input: bool = True, extra_rows: Sequence[str] = ("Ours (TBD)",),
                           title: Optional[str] = None) -> np.ndarray:
    """多方法 × 多视角对比矩阵。

    - 第一行是输入图（只有输入方向的列有图，其余留空）；
    - 每个方法一行，读取其 ``renders/<mode>/<view>.png``（所有方法使用同一套相机与灯光）；
    - 失败 / 不可用的方法整行显示原因；
    - ``extra_rows`` 用于给尚未接入的方法（如 Ours）预留空行。
    """
    rows: List[Tuple[str, List[Optional[np.ndarray]]]] = []
    notes: Dict[str, str] = {}
    if include_input and prepared is not None:
        rows.append(("Input", [prepared.views[v].image if v in prepared.views else None for v in views]))
    for name, res in results.items():
        label = getattr(res, "display_name", None) or name
        if getattr(res, "ok", False):
            paths = (res.render_paths or {}).get(mode, {})
            rows.append((label, [_read(paths.get(v)) for v in views]))
        else:
            rows.append((label, [None] * len(views)))
            notes[label] = f"{res.status}: {(res.error_message or '')[:110]}"
    present = {r[0] for r in rows}
    for name in extra_rows:
        if name not in present and not any(name.split(" ")[0].lower() in p.lower() for p in present):
            rows.append((name, [None] * len(views)))
    grid = grid_image(rows, [VIEW_LABELS.get(v, v) for v in views], tile, title=title, row_notes=notes)
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(grid).save(save_path)
    return grid


def texture_comparison_grid(results: Dict[str, Any], prepared, views: Sequence[str] = ("front", "left", "back", "right"),
                            tile: int = 256, save_path=None) -> np.ndarray:
    """纹理对比：输入参考 / 官方纹理（native）/ 统一投影纹理（projected），均为 unlit 渲染。"""
    rows: List[Tuple[str, List[Optional[np.ndarray]]]] = []
    notes: Dict[str, str] = {}
    rows.append(("Input (reference)", [prepared.views[v].image if v in prepared.views else None for v in views]))
    for name, res in results.items():
        label = getattr(res, "display_name", None) or name
        if not getattr(res, "ok", False):
            rows.append((label, [None] * len(views)))
            notes[label] = f"{res.status}: {(res.error_message or '')[:110]}"
            continue
        rp = res.render_paths or {}
        has_native = res.metadata.get("display_texture") == "native"
        if has_native:
            rows.append((f"{label}\nnative", [_read(rp.get("unlit", {}).get(v)) for v in views]))
        proj = rp.get("projected") if has_native else rp.get("unlit")
        if res.projected_mesh_path and proj:
            rows.append((f"{label}\nprojected", [_read(proj.get(v)) for v in views]))
        elif not has_native:
            rows.append((f"{label}\n(no texture)", [None] * len(views)))
    grid = grid_image(rows, [VIEW_LABELS.get(v, v) for v in views], tile, row_notes=notes,
                      title="Texture comparison (unlit): input / native / projected")
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(grid).save(save_path)
    return grid


# ----------------------------------------------------------------------------
# matplotlib 图
# ----------------------------------------------------------------------------
def show_inputs(sample, figsize_per: float = 3.2):
    """横向显示原始输入图（正面、左、背、右）。"""
    import matplotlib.pyplot as plt

    order = [v for v in ("front", "left", "back", "right") if v in sample.view_paths] + \
            [v for v in sample.view_paths if v not in ("front", "left", "back", "right")]
    fig, axes = plt.subplots(1, len(order), figsize=(figsize_per * len(order), figsize_per * 1.15), squeeze=False)
    for ax, name in zip(axes[0], order):
        img = Image.open(sample.view_paths[name])
        ax.imshow(to_rgb_white(np.asarray(img.convert("RGBA"))))
        ax.set_title(f"{name}  {img.width}×{img.height} {img.mode}", fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    return fig


def show_preprocessing(prepared, figsize_per: float = 2.8):
    """预处理前后对比：原图 RGB / Alpha Mask / 包围盒 / 对齐后图像。"""
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    names = prepared.view_names
    fig, axes = plt.subplots(4, len(names), figsize=(figsize_per * len(names), figsize_per * 4), squeeze=False)
    row_titles = ["RGB (original)", "Alpha mask", "Bounding box", "Aligned (processed)"]
    for j, n in enumerate(names):
        v = prepared.views[n]
        axes[0, j].imshow(to_rgb_white(v.original))
        axes[1, j].imshow(v.original[..., 3], cmap="gray", vmin=0, vmax=255)
        axes[2, j].imshow(to_rgb_white(v.original))
        x0, y0, x1, y1 = v.bbox_original
        axes[2, j].add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="red", linewidth=1.5))
        axes[3, j].imshow(to_rgb_white(v.image))
        s = v.image.shape[0]
        axes[3, j].axhline(s / 2, color="c", lw=0.5, alpha=0.6)
        axes[3, j].axvline(s / 2, color="c", lw=0.5, alpha=0.6)
        for i in range(4):
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
            axes[i, j].set_title(f"{n} — {row_titles[i]}", fontsize=9)
        axes[3, j].set_xlabel(f"scale={v.transform[0, 0]:.3f}  t=({v.transform[0, 2]:.1f},{v.transform[1, 2]:.1f})", fontsize=8)
    fig.tight_layout()
    return fig


def plot_cameras(cameras: Dict[str, Camera], mesh=None, frustum_depth: float = 0.6, figsize=(7, 7), title: str = ""):
    """三维相机示意：世界坐标轴、相机位置、视锥（正交相机画成长方体）、观察方向。

    绘图时把世界 Y（上）画在 matplotlib 的竖直轴上：图中坐标 (X, Z, Y)。
    """
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection="3d")

    def P(p):  # 世界 (x,y,z) → 绘图 (x,z,y)
        p = np.asarray(p)
        return p[..., 0], p[..., 2], p[..., 1]

    L = 0.6
    for vec, col, lab in (([L, 0, 0], "r", "+X (character's left)"), ([0, L, 0], "g", "+Y (up)"), ([0, 0, L], "b", "+Z (front)")):
        ax.plot(*[[0, c] for c in P(vec)], color=col, lw=2.5)
        ax.text(*P(np.asarray(vec) * 1.12), lab, color=col, fontsize=9)
    if mesh is not None:
        idx = np.linspace(0, mesh.n_vertices - 1, min(4000, mesh.n_vertices)).astype(int)
        v = mesh.vertices[idx]
        c = mesh.vertex_colors[idx] if mesh.vertex_colors is not None else "gray"
        ax.scatter(*P(v), s=1.5, c=c, alpha=0.6)
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for i, (name, cam) in enumerate(cameras.items()):
        col = colors[i % 10]
        pos = cam.position
        if cam.is_orthographic:      # 正交相机的位置只影响遮挡关系，示意时放在距原点 1.6 处
            pos = -cam.forward * 1.6
        hw = (cam.width / cam.fx) / 2.0
        hh = (cam.height / cam.fy) / 2.0
        r, u, f = cam.right, cam.up, cam.forward
        if cam.is_orthographic:
            near = [pos + sx * hw * r + sy * hh * u for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            far = [p + frustum_depth * f for p in near]
        else:
            near = [pos] * 4
            far = [pos + frustum_depth * (f + sx * hw * r + sy * hh * u) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        for k in range(4):
            ax.plot(*P(np.stack([near[k], far[k]])), color=col, lw=1)
            ax.plot(*P(np.stack([far[k], far[(k + 1) % 4]])), color=col, lw=1)
            ax.plot(*P(np.stack([near[k], near[(k + 1) % 4]])), color=col, lw=1)
        ax.scatter(*P(pos), color=[col], s=30)
        ax.quiver(*P(pos), *P(f * 0.45), color=col, lw=1.5, arrow_length_ratio=0.25)
        az = "" if cam.azimuth_deg is None else f" az={cam.azimuth_deg:.0f}°"
        ax.text(*P(pos - f * 0.12 + u * 0.1), f"{name}{az}\n{cam.type[:5]}", color=col, fontsize=9)
    ax.set_xlabel("X")
    ax.set_ylabel("Z (depth)")
    ax.set_zlabel("Y (up)")
    lim = 1.9
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim * 0.7, lim * 0.7)
    ax.set_box_aspect((1, 1, 0.7))
    ax.view_init(elev=22, azim=-58)
    ax.set_title(title or "Cameras in canonical world frame (right-handed, +Y up, character faces +Z)", fontsize=10)
    fig.tight_layout()
    return fig


def projection_test_figure(prepared, mesh, figsize_per: float = 3.0):
    """投影测试图：把网格顶点投影到各输入视图并叠加在图像上，用来肉眼确认相机约定。"""
    import matplotlib.pyplot as plt

    names = prepared.view_names
    fig, axes = plt.subplots(1, len(names), figsize=(figsize_per * len(names), figsize_per * 1.1), squeeze=False)
    idx = np.linspace(0, mesh.n_vertices - 1, min(6000, mesh.n_vertices)).astype(int)
    for ax, n in zip(axes[0], names):
        v = prepared.views[n]
        ax.imshow(to_rgb_white(v.image))
        uv, _ = v.camera.project(mesh.vertices[idx])
        ax.scatter(uv[:, 0], uv[:, 1], s=0.4, c="lime", alpha=0.5)
        ax.set_title(f"{n}: projected vertices", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    return fig


def performance_figure(df, save_path=None):
    """性能对比图：推理时间、显存、面数、文件大小（缺失数据的柱子标 N/A）。"""
    import matplotlib.pyplot as plt

    specs = [("time_method_s", "Method time (s, excl. shared post-processing)"), ("peak_vram_mb", "Peak GPU VRAM (MB)"),
             ("face_count", "Triangle count"), ("file_size_mb", "Model file size (MB)")]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))
    labels = list(df["method"]) if "method" in df.columns else list(df.index)
    for ax, (col, title) in zip(axes, specs):
        vals = [None if (col not in df.columns or v is None or (isinstance(v, float) and np.isnan(v))) else float(v)
                for v in (df[col] if col in df.columns else [None] * len(labels))]
        heights = [v if v is not None else 0.0 for v in vals]
        bars = ax.bar(range(len(labels)), heights, color="#4C78A8")
        top = max(heights) if any(heights) else 1.0
        for b, v in zip(bars, vals):
            txt = "N/A" if v is None else (f"{v:,.0f}" if v >= 100 else f"{v:.2f}")
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + top * 0.01, txt, ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=9)
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0, top * 1.15)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
    return fig


def quality_time_scatter(df, quality_col: str, save_path=None):
    """质量 - 时间散点图。没有有效质量指标时返回 None。"""
    import matplotlib.pyplot as plt

    if quality_col not in df.columns or "time_method_s" not in df.columns:
        return None
    sub = df[["method", quality_col, "time_method_s"]].dropna().rename(columns={"time_method_s": "time_total_s"})
    if len(sub) == 0:
        return None
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(sub["time_total_s"], sub[quality_col], s=60, color="#E45756")
    for _, r in sub.iterrows():
        ax.annotate(r["method"], (r["time_total_s"], r[quality_col]), textcoords="offset points", xytext=(6, 4), fontsize=9)
    ax.set_xlabel("Method time (s)")
    ax.set_ylabel(quality_col)
    ax.set_xscale("log")
    ax.grid(alpha=0.3)
    ax.set_title(f"Quality vs. time ({quality_col})")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig
