# -*- coding: utf-8 -*-
"""多视图纹理投影：把表面点投影到输入视角，做遮挡检测与法线朝向加权。

所有方法共用这一套算法（公共后处理组件），结果记为 ``projected_texture``，
与各模型官方纹理 ``native_texture`` 并存，互不覆盖。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..geometry.cameras import Camera
from ..geometry.mesh import MeshData
from ..rendering.renderer import rasterize_mesh

DEFAULT_PROJECTION = {
    "depth_tolerance": 0.012,   # 遮挡检测的深度容差（世界单位；人物高度为 1）
    "cos_min": 0.10,            # 法线与视线夹角余弦低于此值的样本不使用（掠射角）
    "cos_power": 4.0,           # 法线朝向加权指数
    "edge_px": 3.0,             # 距离输入轮廓边缘不足该像素数的样本降权，避免背景色渗入
    "alpha_min": 0.5,
    "blend": "weighted",        # weighted | best
    "sharpness": 1.0,           # weighted 模式下对权重再取幂（越大越接近 best）
}


@dataclass
class ProjectionView:
    """投影用的一个输入视图。"""

    name: str
    image: np.ndarray        # (H,W,4) uint8 RGBA
    camera: Camera


def _bilinear_rgb(img: np.ndarray, uv: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    x = np.clip(uv[:, 0] - 0.5, 0, w - 1)
    y = np.clip(uv[:, 1] - 0.5, 0, h - 1)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (x - x0)[:, None]
    fy = (y - y0)[:, None]
    f = img.astype(np.float32)
    return (f[y0, x0] * (1 - fx) * (1 - fy) + f[y0, x1] * fx * (1 - fy)
            + f[y1, x0] * (1 - fx) * fy + f[y1, x1] * fx * fy)


def _bilinear_premult(img_rgba: np.ndarray, uv: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """按预乘 alpha 采样，返回 (rgb [0,1], alpha [0,1])，避免透明区域的颜色渗入。"""
    f = img_rgba.astype(np.float32) / 255.0
    pm = np.concatenate([f[..., :3] * f[..., 3:4], f[..., 3:4]], axis=2)
    s = _bilinear_rgb(pm * 255.0, uv) / 255.0
    a = s[:, 3]
    rgb = s[:, :3] / np.maximum(a[:, None], 1e-4)
    return np.clip(rgb, 0, 1), a


def _edge_distance(alpha: np.ndarray, threshold: float) -> np.ndarray:
    """前景内各像素到轮廓边缘的距离（像素）。"""
    from scipy import ndimage

    return ndimage.distance_transform_edt(alpha.astype(np.float32) / 255.0 > threshold).astype(np.float32)


class MultiViewProjector:
    """对一个网格预先渲染各输入视角的深度图，然后可对任意表面点查询颜色与权重。"""

    def __init__(self, mesh: MeshData, views: List[ProjectionView], params: Optional[Dict[str, Any]] = None):
        self.params = {**DEFAULT_PROJECTION, **(params or {})}
        self.views = views
        self.depths: List[np.ndarray] = []
        self.edge_dist: List[np.ndarray] = []
        for v in views:
            buf = rasterize_mesh(mesh, v.camera, 1)        # Z-buffer：每像素最近表面的深度
            self.depths.append(buf["depth"])
            self.edge_dist.append(_edge_distance(v.image[..., 3], self.params["alpha_min"]))

    def query(self, points: np.ndarray, normals: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """返回 (colors (N,V,3) float [0,1], weights (N,V) float)。weight=0 表示该视图不可见。"""
        p = self.params
        N, V = len(points), len(self.views)
        colors = np.zeros((N, V, 3), dtype=np.float32)
        weights = np.zeros((N, V), dtype=np.float32)
        for vi, view in enumerate(self.views):
            cam = view.camera
            uv, depth = cam.project(points)
            h, w = view.image.shape[:2]
            inb = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h) & (depth > 0)
            if not inb.any():
                continue
            xi = np.clip(np.floor(uv[:, 0]).astype(np.int64), 0, w - 1)
            yi = np.clip(np.floor(uv[:, 1]).astype(np.int64), 0, h - 1)
            # 遮挡检测：与 Z-buffer 中 3×3 邻域的最远深度比较（邻域用于容忍亚像素偏移）
            zb = self.depths[vi]
            zmax = np.full(N, -np.inf, dtype=np.float32)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    zz = zb[np.clip(yi + dy, 0, h - 1), np.clip(xi + dx, 0, w - 1)]
                    zmax = np.maximum(zmax, np.where(np.isfinite(zz), zz, -np.inf))
            visible = inb & (depth <= zmax + p["depth_tolerance"])
            cos = (normals * cam.view_dirs_to(points)).sum(1)
            facing = cos > p["cos_min"]
            rgb, a = _bilinear_premult(view.image, uv)
            ed = self.edge_dist[vi][yi, xi]
            edge_w = np.clip(ed / max(p["edge_px"], 1e-6), 0.0, 1.0) if p["edge_px"] > 0 else 1.0
            wgt = np.where(visible & facing & (a > p["alpha_min"]),
                           np.clip(cos, 0, 1) ** p["cos_power"] * edge_w, 0.0)
            colors[:, vi] = rgb
            weights[:, vi] = wgt
        return colors, weights


def surface_coverage(mesh: MeshData, views: List[ProjectionView], params: Optional[Dict[str, Any]] = None,
                     n_samples: int = 100_000, seed: int = 0, projector: Optional[MultiViewProjector] = None) -> Dict[str, Any]:
    """按面积均匀采样统计：表面有多大比例能被至少一个输入视图直接看到（纹理可见覆盖率）。"""
    from ..geometry.mesh import sample_surface

    proj = projector or MultiViewProjector(mesh, views, params)
    pts, nrm, _ = sample_surface(mesh, n_samples, seed)
    # 网格绕向不可靠时法线可能朝内：对两种朝向取较大权重
    _, w1 = proj.query(pts, nrm)
    _, w2 = proj.query(pts, -nrm)
    w = np.maximum(w1, w2)
    seen = w.sum(1) > 1e-6
    per_view = {v.name: float((w[:, i] > 1e-6).mean()) for i, v in enumerate(proj.views)}
    return {"visible_coverage": float(seen.mean()), "per_view_coverage": per_view, "n_samples": int(n_samples)}
