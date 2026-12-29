# -*- coding: utf-8 -*-
"""前景 Alpha 的获取：读取 Alpha 通道 / 纯色背景移除 / 可选 rembg。"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from PIL import Image


def has_meaningful_alpha(rgba: np.ndarray, min_transparent_ratio: float = 0.001) -> bool:
    """图像是否带有“有意义”的 Alpha 通道（存在一定比例的透明像素）。"""
    if rgba.ndim != 3 or rgba.shape[2] < 4:
        return False
    return float((rgba[..., 3] < 250).mean()) > min_transparent_ratio


def solid_background_alpha(rgb: np.ndarray, tolerance: float = 18.0, feather: float = 10.0,
                           enclosed_hole_min_area: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """移除纯色（如白色）背景。

    做法：用图像四周边框像素的中位数估计背景色；与背景色接近、且**与边框连通**的区域判为背景。
    默认只移除与边框连通的区域，因此角色内部的白色衣服/眼白不会被误删；代价是被手臂、头发等
    围住的背景空洞会保留为前景。``enclosed_hole_min_area > 0`` 时，面积不小于该像素数的封闭背景色区域
    也判为背景（白色衣服可能被误删，需要自己确认，默认关闭）。
    返回 (alpha uint8 (H,W), 背景色 (3,))。
    """
    from scipy import ndimage

    rgbf = rgb[..., :3].astype(np.float32)
    border = np.concatenate([rgbf[0], rgbf[-1], rgbf[:, 0], rgbf[:, -1]], axis=0)
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(rgbf - bg, axis=2)
    cand = dist <= tolerance
    labels, _ = ndimage.label(cand)
    edge_labels = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    edge_labels = edge_labels[edge_labels != 0]
    background = np.isin(labels, edge_labels)
    if enclosed_hole_min_area and enclosed_hole_min_area > 0:
        areas = np.bincount(labels.ravel())
        big = np.flatnonzero(areas >= int(enclosed_hole_min_area))
        big = big[big != 0]
        background |= np.isin(labels, big)
    alpha = np.where(background, 0.0, 1.0).astype(np.float32)
    if feather > 0:
        # 边缘羽化：紧邻背景的前景像素按与背景色的距离给出部分透明度，减轻白边
        near_bg = ndimage.binary_dilation(background, iterations=1) & ~background
        soft = np.clip((dist - tolerance) / feather, 0.0, 1.0)
        alpha = np.where(near_bg, soft, alpha)
    return (alpha * 255.0 + 0.5).astype(np.uint8), bg


def rembg_alpha(rgb: np.ndarray, model_name: str = "isnet-anime") -> np.ndarray:
    """可选：用 rembg 抠图（需要 `pip install rembg onnxruntime`，首次使用会下载模型）。"""
    try:
        from rembg import new_session, remove
    except Exception as e:  # pragma: no cover
        raise RuntimeError("未安装 rembg，无法使用 remove_background=rembg（pip install rembg onnxruntime）") from e
    out = remove(Image.fromarray(rgb[..., :3]), session=new_session(model_name))
    return np.asarray(out.convert("RGBA"))[..., 3]


def decontaminate(rgb: np.ndarray, alpha: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """半透明边缘去背景色污染：C = a*F + (1-a)*B  →  F = (C - (1-a)*B) / a。"""
    a = (alpha.astype(np.float32) / 255.0)[..., None]
    f = (rgb[..., :3].astype(np.float32) - (1.0 - a) * bg.reshape(1, 1, 3)) / np.maximum(a, 1e-3)
    out = np.where(a > 0.02, np.clip(f, 0, 255), rgb[..., :3].astype(np.float32))
    return (out + 0.5).astype(np.uint8)


def extract_alpha(image: Image.Image, mode: str = "auto", tolerance: float = 18.0,
                  rembg_model: str = "isnet-anime", enclosed_hole_min_area: int = 0) -> Tuple[np.ndarray, dict]:
    """返回 RGBA uint8 (H,W,4) 与说明信息。

    mode:
      - ``auto``  : 有 Alpha 就用 Alpha；否则按纯色背景移除；
      - ``alpha`` : 只读 Alpha（没有则视为全不透明）；
      - ``solid`` : 强制纯色背景移除；
      - ``rembg`` : 用 rembg；
      - ``none``  : 不处理，整幅图视为前景。
    """
    rgba = np.asarray(image.convert("RGBA")).copy()
    info = {"mode_requested": mode}
    has_alpha = image.mode in ("RGBA", "LA", "PA") and has_meaningful_alpha(rgba)
    if mode == "auto":
        mode = "alpha" if has_alpha else "solid"
    info["mode_used"] = mode
    if mode == "alpha":
        if not has_alpha:
            rgba[..., 3] = 255
    elif mode == "solid":
        alpha, bg = solid_background_alpha(rgba[..., :3], tolerance=tolerance,
                                           enclosed_hole_min_area=enclosed_hole_min_area)
        rgba[..., :3] = decontaminate(rgba[..., :3], alpha, bg)
        rgba[..., 3] = alpha
        info["background_color"] = [float(x) for x in bg]
    elif mode == "rembg":
        rgba[..., 3] = rembg_alpha(rgba[..., :3], rembg_model)
    elif mode == "none":
        rgba[..., 3] = 255
    else:
        raise ValueError(f"未知 remove_background 模式: {mode}")
    return rgba, info
