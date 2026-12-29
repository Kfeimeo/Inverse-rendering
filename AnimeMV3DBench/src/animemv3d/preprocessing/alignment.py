# -*- coding: utf-8 -*-
"""多视图对齐：统一人物高度、居中、统一画布，同时保持每张图的真实宽高比。

关键约束：
- 每张图只做**各向同性**缩放 + 平移（不改变身体比例）；
- 各视图的**高度**统一（正交投影下同一角色在 front/back/left/right 中的高度相同），
  宽度随真实比例变化，**绝不**把不同视图的宽度分别拉到同一尺寸；
- 若某个视图按统一高度缩放后宽度超出画布，则**所有视图一起**缩小，保证不裁剪头发/鞋子/饰品。
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from PIL import Image


def foreground_bbox(alpha: np.ndarray, threshold: float = 0.5) -> Tuple[int, int, int, int]:
    """前景包围盒 (x0, y0, x1, y1)，右下为开区间。threshold 为 [0,1] 的 alpha 阈值。"""
    m = alpha.astype(np.float32) / (255.0 if alpha.dtype == np.uint8 else 1.0) > threshold
    if not m.any():
        raise ValueError("图像中没有前景像素（alpha 全为 0），无法计算包围盒")
    ys = np.nonzero(m.any(axis=1))[0]
    xs = np.nonzero(m.any(axis=0))[0]
    return int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1


def compute_alignment(
    bboxes: Dict[str, Tuple[int, int, int, int]],
    canvas_size: int,
    foreground_ratio: float = 0.85,
    max_width_ratio: float = 0.96,
    unify_height: bool = True,
) -> Tuple[Dict[str, np.ndarray], float]:
    """计算每个视图的 3×3 仿射矩阵（原图像素 → 画布像素）。

    返回 (矩阵字典, 实际人物高度像素)。矩阵形如 ``[[s,0,tx],[0,s,ty],[0,0,1]]``。
    """
    heights = {k: b[3] - b[1] for k, b in bboxes.items()}
    widths = {k: b[2] - b[0] for k, b in bboxes.items()}
    target_h = canvas_size * foreground_ratio
    if unify_height:
        scales = {k: target_h / heights[k] for k in bboxes}
    else:
        s = target_h / max(heights.values())
        scales = {k: s for k in bboxes}
    # 宽度溢出检查：所有视图统一缩小，保持各视图之间的高度一致
    max_w = max(widths[k] * scales[k] for k in bboxes)
    limit = canvas_size * max_width_ratio
    shrink = min(1.0, limit / max_w)
    target_h *= shrink
    mats: Dict[str, np.ndarray] = {}
    for k, (x0, y0, x1, y1) in bboxes.items():
        s = scales[k] * shrink
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        tx = canvas_size / 2.0 - s * cx
        ty = canvas_size / 2.0 - s * cy
        mats[k] = np.array([[s, 0.0, tx], [0.0, s, ty], [0.0, 0.0, 1.0]])
    return mats, float(target_h)


def warp_rgba(rgba: np.ndarray, M: np.ndarray, canvas_size: int) -> np.ndarray:
    """按仿射矩阵 M（原图 → 画布）重采样 RGBA。使用预乘 alpha 避免边缘出现背景色渗色。"""
    arr = rgba.astype(np.float32) / 255.0
    premult = np.concatenate([arr[..., :3] * arr[..., 3:4], arr[..., 3:4]], axis=2)
    Minv = np.linalg.inv(M)
    s = M[0, 0]
    resample = Image.BICUBIC if s >= 1.0 else Image.LANCZOS
    chans = []
    for c in range(4):
        im = Image.fromarray(np.ascontiguousarray(premult[..., c], dtype=np.float32))
        if s < 1.0:
            # 缩小：先用高质量 resize，再平移贴到画布（transform 对缩小没有抗锯齿）
            new_w = max(1, int(round(im.width * s)))
            new_h = max(1, int(round(im.height * s)))
            small = im.resize((new_w, new_h), Image.LANCZOS)
            sx, sy = new_w / im.width, new_h / im.height
            # 画布坐标 → small 坐标：x_small = (x_canvas - tx) / s * sx
            coeffs = (sx / s, 0.0, -M[0, 2] * sx / s, 0.0, sy / s, -M[1, 2] * sy / s)
            out = small.transform((canvas_size, canvas_size), Image.AFFINE, coeffs, resample=Image.BILINEAR)
        else:
            coeffs = (Minv[0, 0], Minv[0, 1], Minv[0, 2], Minv[1, 0], Minv[1, 1], Minv[1, 2])
            out = im.transform((canvas_size, canvas_size), Image.AFFINE, coeffs, resample=resample)
        chans.append(np.asarray(out, dtype=np.float32))
    pm = np.stack(chans, axis=2)
    a = np.clip(pm[..., 3:4], 0.0, 1.0)
    rgb = np.where(a > 1e-4, pm[..., :3] / np.maximum(a, 1e-4), 0.0)
    out = np.concatenate([np.clip(rgb, 0, 1), a], axis=2)
    return (out * 255.0 + 0.5).astype(np.uint8)
