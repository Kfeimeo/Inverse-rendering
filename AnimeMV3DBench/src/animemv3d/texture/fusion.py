# -*- coding: utf-8 -*-
"""多视角颜色融合、不可见区域补全、顶点色 / UV 贴图烘焙。"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..geometry.mesh import MeshData
from .projection import DEFAULT_PROJECTION, MultiViewProjector, ProjectionView, surface_coverage


def fuse_colors(colors: np.ndarray, weights: np.ndarray, blend: str = "weighted",
                sharpness: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """多视角颜色融合。返回 (color (N,3), visible (N,) bool)。"""
    total = weights.sum(1)
    visible = total > 1e-6
    if blend == "best":
        best = weights.argmax(1)
        out = colors[np.arange(len(colors)), best]
    elif blend == "weighted":
        w = weights ** sharpness if sharpness != 1.0 else weights
        out = (colors * w[:, :, None]).sum(1) / np.maximum(w.sum(1, keepdims=True), 1e-8)
    else:
        raise ValueError(f"未知融合方式: {blend}")
    return out.astype(np.float32), visible


def fill_invisible(points: np.ndarray, colors: np.ndarray, visible: np.ndarray,
                   k: int = 4) -> np.ndarray:
    """不可见区域补全：取三维空间中最近的 k 个可见样本按距离反比加权。

    这是**补全（生成）**而非直接采样，调用方必须保留 visible 标记以便评估时区分。
    """
    if visible.all() or not visible.any():
        return colors
    from scipy.spatial import cKDTree

    tree = cKDTree(points[visible])
    dist, idx = tree.query(points[~visible], k=min(k, int(visible.sum())))
    if dist.ndim == 1:
        dist, idx = dist[:, None], idx[:, None]
    w = 1.0 / np.maximum(dist, 1e-6)
    src = colors[visible][idx]
    out = colors.copy()
    out[~visible] = (src * w[:, :, None]).sum(1) / w.sum(1, keepdims=True)
    return out


def _oriented_normals(mesh: MeshData) -> np.ndarray:
    return mesh.vertex_normals()


def project_vertex_colors(mesh: MeshData, views: List[ProjectionView],
                          params: Optional[Dict[str, Any]] = None) -> Tuple[MeshData, Dict[str, Any]]:
    """把输入视图投影成顶点色（不需要 UV，适合高面数网格）。"""
    p = {**DEFAULT_PROJECTION, **(params or {})}
    proj = MultiViewProjector(mesh, views, p)
    nrm = _oriented_normals(mesh)
    c1, w1 = proj.query(mesh.vertices, nrm)
    c2, w2 = proj.query(mesh.vertices, -nrm)       # 兼容绕向翻转的网格
    use2 = w2.sum(1) > w1.sum(1)
    colors = np.where(use2[:, None, None], c2, c1)
    weights = np.where(use2[:, None], w2, w1)
    fused, visible = fuse_colors(colors, weights, p["blend"], p["sharpness"])
    filled = fill_invisible(mesh.vertices, fused, visible)
    out = mesh.geometry_only()
    out.vertex_colors = np.clip(filled, 0, 1).astype(np.float64)
    info = {"mode": "vertex_color", "vertex_visible_ratio": float(visible.mean())}
    info.update(surface_coverage(mesh, views, p, projector=proj))
    out.metadata["vertex_visible"] = visible
    return out, info


def bake_projected_texture(mesh: MeshData, views: List[ProjectionView], texture_size: int = 1024,
                           params: Optional[Dict[str, Any]] = None, padding_px: int = 8,
                           ) -> Tuple[MeshData, Dict[str, Any], Dict[str, np.ndarray]]:
    """UV 展开（xatlas）→ 表面采样 → 多视图投影 → 融合 → 接缝处理 → 不可见区域补全。

    返回 (带 UV 贴图的网格, 信息, 额外图像)。额外图像包含：
    - ``visible_mask``：贴图上**直接采样**得到的区域（255）与**补全**区域（128）与空白（0）；
    - ``texture_raw``：未补全的贴图（不可见区域为洋红色标记）。
    """
    from scipy import ndimage

    from ..rendering.rasterizer import rasterize
    from .uv import unwrap

    p = {**DEFAULT_PROJECTION, **(params or {})}
    uv_mesh, vmap = unwrap(mesh)
    S = int(texture_size)
    # 在 UV 空间光栅化，得到每个 texel 对应的 (面, 重心坐标)
    sv = np.concatenate([uv_mesh.uvs[:, :1] * S, (1.0 - uv_mesh.uvs[:, 1:2]) * S,
                         np.ones((uv_mesh.n_vertices, 2))], axis=1)
    face_id, bary, _ = rasterize(sv, uv_mesh.faces, S, S, near=-1.0)
    covered = face_id >= 0
    fid = face_id[covered].astype(np.int64)
    b = bary[covered].astype(np.float64)
    tri = uv_mesh.faces[fid]
    pts = (uv_mesh.vertices[tri] * b[:, :, None]).sum(1)
    vn = uv_mesh.vertex_normals()
    nrm = (vn[tri] * b[:, :, None]).sum(1)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)

    proj = MultiViewProjector(uv_mesh, views, p)
    c1, w1 = proj.query(pts, nrm)
    c2, w2 = proj.query(pts, -nrm)
    use2 = w2.sum(1) > w1.sum(1)
    colors = np.where(use2[:, None, None], c2, c1)
    weights = np.where(use2[:, None], w2, w1)
    fused, visible = fuse_colors(colors, weights, p["blend"], p["sharpness"])
    filled = fill_invisible(pts, fused, visible)

    tex = np.zeros((S, S, 3), dtype=np.float32)
    tex[covered] = filled
    raw = np.zeros((S, S, 3), dtype=np.float32)
    raw[covered] = np.where(visible[:, None], fused, np.array([1.0, 0.0, 1.0], dtype=np.float32))
    vis_img = np.zeros((S, S), dtype=np.uint8)
    vis_img[covered] = np.where(visible, 255, 128)
    # 接缝处理：把图表（chart）边界向外扩张 padding_px 像素，避免双线性采样取到空白 texel
    if (~covered).any() and covered.any():
        dist, (iy, ix) = ndimage.distance_transform_edt(~covered, return_indices=True)
        pad = (~covered) & (dist <= padding_px)
        tex[pad] = tex[iy[pad], ix[pad]]
        raw[pad] = raw[iy[pad], ix[pad]]
    out = MeshData(uv_mesh.vertices, uv_mesh.faces, uvs=uv_mesh.uvs,
                   textures=[(np.clip(tex, 0, 1) * 255 + 0.5).astype(np.uint8)],
                   face_material=np.zeros(uv_mesh.n_faces, dtype=np.int64), base_colors=[np.ones(4)])
    info = {
        "mode": "uv_texture", "texture_size": S, "texel_visible_ratio": float(visible.mean()),
        "uv_charts_vertex_count": int(uv_mesh.n_vertices), "padding_px": int(padding_px),
        "params": {k: v for k, v in p.items()},
    }
    info.update(surface_coverage(mesh, views, p))
    extras = {"visible_mask": vis_img, "texture_raw": (np.clip(raw, 0, 1) * 255 + 0.5).astype(np.uint8)}
    return out, info, extras


def project_texture(mesh: MeshData, views: List[ProjectionView], texture_size: int = 1024,
                    params: Optional[Dict[str, Any]] = None, max_faces_for_uv: int = 400_000,
                    mode: str = "auto") -> Tuple[MeshData, Dict[str, Any], Dict[str, np.ndarray]]:
    """统一多视图纹理投影入口。

    mode: ``uv``（UV 贴图）| ``vertex``（顶点色）| ``auto``（面数不超过 max_faces_for_uv 时用 UV，
    否则退化为顶点色并在信息中注明原因；不会为了贴图去简化网格）。
    """
    use_uv = mode == "uv" or (mode == "auto" and mesh.n_faces <= max_faces_for_uv)
    if use_uv:
        try:
            return bake_projected_texture(mesh, views, texture_size, params)
        except Exception as e:  # xatlas 对退化网格可能失败，退化为顶点色并记录原因
            out, info = project_vertex_colors(mesh, views, params)
            info["fallback_reason"] = f"UV 贴图失败，改用顶点色: {type(e).__name__}: {e}"
            return out, info, {}
    out, info = project_vertex_colors(mesh, views, params)
    if mode == "auto":
        info["fallback_reason"] = f"面数 {mesh.n_faces} 超过 max_faces_for_uv={max_faces_for_uv}，使用顶点色"
    return out, info, {}
