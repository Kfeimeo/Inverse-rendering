# -*- coding: utf-8 -*-
"""人设图（多个视图横向排列在一张图里）的切分。"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
from PIL import Image

from .background import extract_alpha


def split_sheet(
    image,
    view_names: Sequence[str] = ("front", "left", "back", "right"),
    boundaries: Optional[Sequence[int]] = None,
    mode: str = "equal",
    remove_background: str = "auto",
) -> Dict[str, Image.Image]:
    """把横向排列的人设图切成独立视图。

    参数
    ----
    view_names : 从左到右每个视图的名字；
    boundaries : 用户指定的分割位置（像素 x 坐标，长度 = 视图数 − 1）；给出时忽略 mode；
    mode       : ``equal`` 等宽切分；``gap`` 自动在前景的空白列处切分（要求视图之间有空隙）。

    不做任何生成式补全：切出几个视图就是几个视图。
    """
    img = Image.open(image) if not isinstance(image, Image.Image) else image
    w, h = img.size
    n = len(view_names)
    if boundaries is not None:
        if len(boundaries) != n - 1:
            raise ValueError(f"boundaries 长度应为 {n - 1}，收到 {len(boundaries)}")
        cuts = [0] + [int(b) for b in boundaries] + [w]
        if any(cuts[i] >= cuts[i + 1] for i in range(n)):
            raise ValueError(f"分割位置必须严格递增且位于 (0, {w}) 内: {boundaries}")
    elif mode == "equal":
        cuts = [round(i * w / n) for i in range(n + 1)]
    elif mode == "gap":
        cuts = _gap_cuts(img, n, remove_background)
    else:
        raise ValueError(f"未知切分模式: {mode}")
    return {name: img.crop((cuts[i], 0, cuts[i + 1], h)) for i, name in enumerate(view_names)}


def _gap_cuts(img: Image.Image, n: int, remove_background: str) -> List[int]:
    rgba, _ = extract_alpha(img, remove_background)
    occupied = (rgba[..., 3] > 127).any(axis=0)
    w = len(occupied)
    # 找出所有空白列区间
    gaps = []
    start = None
    for x in range(w):
        if not occupied[x] and start is None:
            start = x
        if occupied[x] and start is not None:
            gaps.append((start, x))
            start = None
    if start is not None:
        gaps.append((start, w))
    inner = [(a, b) for a, b in gaps if a > 0 and b < w]
    if len(inner) < n - 1:
        raise ValueError(
            f"自动切分失败：只找到 {len(inner)} 个视图间空隙，需要 {n - 1} 个。"
            "请改用 boundaries 手动指定分割位置，或使用 mode='equal'。"
        )
    inner.sort(key=lambda g: g[1] - g[0], reverse=True)
    chosen = sorted(inner[: n - 1])
    return [0] + [int((a + b) // 2) for a, b in chosen] + [w]
