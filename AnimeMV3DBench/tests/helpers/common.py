# -*- coding: utf-8 -*-
"""测试公用的小工具：四视图渲染、基本几何体、颜色标记查找等。"""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np

# 合成测试角色各“非对称标记”的顶点色（见 animemv3d/utils/synthetic.py）
MARKER_COLORS = {
    "bow": (0.9, 0.1, 0.15),          # 红色蝴蝶结：角色自身左侧（+X）
    "red_shoe": (0.85, 0.15, 0.15),   # 红鞋：角色左脚（+X）
    "blue_shoe": (0.15, 0.25, 0.8),   # 蓝鞋：角色右脚（−X）
    "nose": (1.0, 0.85, 0.1),         # 黄色鼻子：正面（+Z）
    "backpack": (0.2, 0.7, 0.25),     # 绿色背包：背面（−Z）
    "left_eye": (0.9, 0.1, 0.5),      # 角色左眼（+X）洋红
    "right_eye": (0.1, 0.75, 0.85),   # 角色右眼（−X）青色
    "star": (1.0, 0.55, 0.05),        # 悬浮星形饰品（独立部件）
}


def marker_vertices(mesh, marker: str) -> np.ndarray:
    """返回测试角色上某个颜色标记的顶点坐标 (N,3)。"""
    sel = np.all(np.isclose(mesh.vertex_colors, MARKER_COLORS[marker], atol=1e-6), axis=1)
    assert sel.any(), f"测试角色上找不到标记 {marker}"
    return mesh.vertices[sel]


def color_mask(rgba: np.ndarray, color: Sequence[float], tol: float = 0.12) -> np.ndarray:
    """图像中颜色接近 ``color``（0~1）且不透明的像素。"""
    rgb = rgba[..., :3].astype(np.float32) / 255.0
    close = np.abs(rgb - np.asarray(color, dtype=np.float32)).max(axis=2) < tol
    return close & (rgba[..., 3] > 200)


def render_four_views(mesh, camera_type: str = "orthographic", size: int = 256,
                      ortho_scale: float = 1.0 / 0.8, convention: str = "camera",
                      names: Sequence[str] = ("front", "back", "left", "right"),
                      supersample: int = 3) -> Dict[str, Tuple[np.ndarray, object]]:
    """把网格渲染成四视图（unlit、透明背景）。返回 ``{name: (rgba uint8, Camera)}``。"""
    from animemv3d.geometry.cameras import standard_cameras
    from animemv3d.rendering.renderer import render_mesh

    cams = standard_cameras(names, camera_type, size, ortho_scale, convention=convention)
    return {n: (render_mesh(mesh, c, "unlit", supersample=supersample, background=None), c)
            for n, c in cams.items()}


def masks_and_cameras(views: Dict[str, Tuple[np.ndarray, object]]):
    """``render_four_views`` 的结果 → (masks, cameras) 两个字典。"""
    return {n: v[0][..., 3] for n, v in views.items()}, {n: v[1] for n, v in views.items()}


def silhouette_masks(mesh, cameras) -> Dict[str, np.ndarray]:
    """在给定相机下渲染二值轮廓 mask（uint8 0/255）。"""
    from animemv3d.rendering.renderer import render_silhouette

    return {n: (render_silhouette(mesh, c, 1) > 0.5).astype(np.uint8) * 255 for n, c in cameras.items()}


def box_mesh(extents=(0.4, 0.8, 0.3)):
    """轴对齐盒子（封闭网格，法线朝外）。"""
    import trimesh

    from animemv3d.geometry.mesh import MeshData

    b = trimesh.creation.box(extents=extents)
    return MeshData(np.asarray(b.vertices), np.asarray(b.faces))


def sphere_mesh(radius: float = 0.4, subdivisions: int = 4):
    """球（封闭网格）。"""
    import trimesh

    from animemv3d.geometry.mesh import MeshData

    s = trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)
    return MeshData(np.asarray(s.vertices), np.asarray(s.faces))


def mesh_volume(mesh) -> float:
    """带符号体积（封闭且法线朝外时为正）。"""
    v, f = mesh.vertices, mesh.faces
    return float(np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum() / 6.0)


def translation(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> np.ndarray:
    T = np.eye(4)
    T[:3, 3] = [x, y, z]
    return T


def list_images(directory) -> list:
    """递归列出目录下所有图片文件。"""
    from pathlib import Path

    exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    d = Path(directory)
    return sorted(p for p in d.rglob("*") if p.suffix.lower() in exts) if d.exists() else []
