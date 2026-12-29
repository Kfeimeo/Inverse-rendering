# -*- coding: utf-8 -*-
"""Visual Hull（空间雕刻）：不依赖任何预训练模型的传统几何重建。

流程：统一三维包围盒 → 体素网格 → 体素中心投影到所有视图 → 用前景轮廓雕刻 → Marching Cubes。

实现要点
--------
- 每个视图先把二值 mask 转成**带符号距离场**（像素单位，前景内为正），体素处的取值是
  各视图距离（换算到世界单位）的“交集”。这样等值面位于亚体素精度的轮廓位置，
  Marching Cubes 得到的表面比直接用 0/1 占据平滑得多。
- ``strict``  ：严格轮廓交集 —— 取所有视图的最小值（任何一个视图判为背景即被雕掉）；
- ``tolerant``：容错模式 —— 允许最多 ``max_violations`` 个视图不一致（取第 k+1 小值），
  并可给每个视图的轮廓加 ``tolerance_px`` 像素的容差。手绘设定图各视图往往不完全一致，
  严格交集会把头发尖、饰品等细部雕没，这时用容错模式。
- 沿 Z 方向**分块**计算，内存占用与块大小成正比，512³ 也不会爆内存。
- 同时支持正交与透视相机（投影全部走 ``Camera.project``）。
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from .cameras import Camera
from .mesh import MeshData


def mask_signed_distance(mask: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """mask → 带符号距离（像素，前景内为正、背景为负），亚像素偏移 0.5 使零等值面落在边界上。"""
    from scipy import ndimage

    m = np.asarray(mask, dtype=np.float32)
    if m.max() > 1.0:
        m = m / 255.0
    fg = m > threshold
    if not fg.any():
        return np.full(fg.shape, -1e3, dtype=np.float32)
    if fg.all():
        return np.full(fg.shape, 1e3, dtype=np.float32)
    inside = ndimage.distance_transform_edt(fg)
    outside = ndimage.distance_transform_edt(~fg)
    return (inside - outside - np.where(fg, 0.5, -0.5)).astype(np.float32)


def _bilinear(img: np.ndarray, uv: np.ndarray, fill: float) -> np.ndarray:
    """在像素中心约定下双线性采样，越界返回 fill。"""
    h, w = img.shape
    x = uv[:, 0] - 0.5
    y = uv[:, 1] - 0.5
    inb = (x >= -0.5) & (x <= w - 0.5) & (y >= -0.5) & (y <= h - 0.5)
    x = np.clip(x, 0, w - 1)
    y = np.clip(y, 0, h - 1)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (x - x0).astype(np.float32)
    fy = (y - y0).astype(np.float32)
    val = (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x1] * fx * (1 - fy)
           + img[y1, x0] * (1 - fx) * fy + img[y1, x1] * fx * fy)
    return np.where(inb, val, fill).astype(np.float32)


def _field_on_points(pts: np.ndarray, sdfs: Dict[str, np.ndarray], cameras: Dict[str, Camera],
                     mode: str, max_violations: int, tolerance_px: float, trunc: float) -> np.ndarray:
    vals = []
    for name, cam in cameras.items():
        uv, depth = cam.project(pts)
        d_px = _bilinear(sdfs[name], uv, fill=-1e3) + tolerance_px
        if cam.is_orthographic:
            d_world = d_px / cam.fx
        else:
            d_world = d_px * np.maximum(depth, 1e-6).astype(np.float32) / cam.fx
            d_world = np.where(depth > cam.near, d_world, -trunc)   # 相机后方的点判为外部
        vals.append(np.clip(d_world, -trunc, trunc))
    stack = np.stack(vals, axis=0)
    if mode == "strict" or max_violations <= 0:
        return stack.min(axis=0)
    k = min(max_violations, stack.shape[0] - 1)
    return np.partition(stack, k, axis=0)[k]


def default_bounds(cameras: Dict[str, Camera], margin: float = 1.02) -> np.ndarray:
    """统一三维包围盒：以原点为中心、边长等于画面可视范围的立方体。"""
    ext = []
    for cam in cameras.values():
        if cam.is_orthographic:
            ext.append(max(cam.width / cam.fx, cam.height / cam.fy) / 2.0)
        else:
            ext.append(max(cam.width / cam.fx, cam.height / cam.fy) / 2.0 * cam.distance)
    h = max(ext) * margin
    return np.array([[-h, -h, -h], [h, h, h]])


def carve(
    masks: Dict[str, np.ndarray],
    cameras: Dict[str, Camera],
    resolution: int = 256,
    bounds: Optional[np.ndarray] = None,
    mode: str = "strict",
    max_violations: int = 1,
    tolerance_px: float = 0.0,
    chunk_voxels: int = 4_000_000,
    tight_bounds: bool = True,
    mask_threshold: float = 0.5,
) -> Dict[str, Any]:
    """空间雕刻，返回带符号距离体素场及网格参数。

    返回字典：``field`` (nx,ny,nz) float32（内部为正）、``origin``（体素 (0,0,0) 中心的世界坐标）、
    ``voxel_size``、``bounds``。
    """
    if mode not in ("strict", "tolerant"):
        raise ValueError("mode 只能是 strict 或 tolerant")
    if set(masks) != set(cameras):
        raise ValueError("masks 与 cameras 的视图名必须一致")
    sdfs = {k: mask_signed_distance(v, mask_threshold) for k, v in masks.items()}
    viol = max_violations if mode == "tolerant" else 0
    tol = tolerance_px if mode == "tolerant" else 0.0
    full = default_bounds(cameras) if bounds is None else np.asarray(bounds, dtype=np.float64)

    if tight_bounds and bounds is None:
        # 先用 64³ 粗网格找到占据范围，再在收紧后的包围盒内做精细雕刻
        coarse = _carve_grid(sdfs, cameras, full, 64, "strict" if viol == 0 else "tolerant", viol, tol, chunk_voxels)
        occ = coarse["field"] > -1.5 * coarse["voxel_size"]
        if occ.any():
            idx = np.argwhere(occ)
            lo = coarse["origin"] + (idx.min(0) - 1.5) * coarse["voxel_size"]
            hi = coarse["origin"] + (idx.max(0) + 1.5) * coarse["voxel_size"]
            full = np.stack([np.maximum(lo, full[0]), np.minimum(hi, full[1])])
    return _carve_grid(sdfs, cameras, full, resolution, mode, viol, tol, chunk_voxels)


def _carve_grid(sdfs, cameras, bounds, resolution, mode, viol, tol, chunk_voxels) -> Dict[str, Any]:
    extent = bounds[1] - bounds[0]
    voxel = float(extent.max() / resolution)
    dims = np.maximum(np.ceil(extent / voxel).astype(int), 2) + 2      # 四周各留 1 个体素的外部边界
    origin = bounds[0] - 0.5 * voxel                                    # 第 0 层在包围盒外半个体素
    xs = origin[0] + np.arange(dims[0]) * voxel
    ys = origin[1] + np.arange(dims[1]) * voxel
    zs = origin[2] + np.arange(dims[2]) * voxel
    field = np.empty(tuple(dims), dtype=np.float32)
    trunc = 4.0 * voxel
    slab = max(1, int(chunk_voxels // (dims[0] * dims[1])))            # 每块包含的 z 层数
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    base = np.stack([gx.ravel(), gy.ravel()], axis=1)
    for z0 in range(0, dims[2], slab):
        zz = zs[z0:z0 + slab]
        pts = np.empty((len(base) * len(zz), 3), dtype=np.float64)
        pts[:, :2] = np.repeat(base, len(zz), axis=0)
        pts[:, 2] = np.tile(zz, len(base))
        vals = _field_on_points(pts, sdfs, cameras, mode, viol, tol, trunc)
        field[:, :, z0:z0 + slab] = vals.reshape(dims[0], dims[1], len(zz))
    # 网格最外层强制为外部，保证提取出的表面封闭
    for ax in range(3):
        sl = [slice(None)] * 3
        sl[ax] = 0
        field[tuple(sl)] = np.minimum(field[tuple(sl)], -voxel)
        sl[ax] = -1
        field[tuple(sl)] = np.minimum(field[tuple(sl)], -voxel)
    return {"field": field, "origin": origin, "voxel_size": voxel, "bounds": bounds, "dims": dims}


def extract_mesh(grid: Dict[str, Any], level: float = 0.0) -> MeshData:
    """Marching Cubes 提取等值面（法线朝外）。"""
    from skimage import measure

    field = grid["field"]
    if not (field.max() > level > field.min()):
        raise ValueError("Visual Hull 为空：各视图轮廓的交集不存在（检查相机约定、mask 或改用 tolerant 模式）")
    verts, faces, _, _ = measure.marching_cubes(field, level=level, spacing=(grid["voxel_size"],) * 3,
                                                gradient_direction="descent")
    verts = verts + grid["origin"]
    mesh = MeshData(verts, faces)
    # 保证绕向使法线朝外（带符号体积为正）
    v = mesh.vertices
    f = mesh.faces
    vol = np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum() / 6.0
    if vol < 0:
        mesh.faces = mesh.faces[:, ::-1].copy()
    return mesh


def taubin_smooth(mesh: MeshData, iterations: int = 10, lam: float = 0.5, mu: float = -0.53) -> MeshData:
    """Taubin 平滑（不收缩体积的拉普拉斯平滑）。不改变拓扑。"""
    if iterations <= 0:
        return mesh
    from scipy import sparse

    n = mesh.n_vertices
    f = mesh.faces
    i = np.concatenate([f[:, 0], f[:, 1], f[:, 1], f[:, 2], f[:, 2], f[:, 0]])
    j = np.concatenate([f[:, 1], f[:, 0], f[:, 2], f[:, 1], f[:, 0], f[:, 2]])
    A = sparse.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(axis=1)).ravel()
    Dinv = sparse.diags(1.0 / np.maximum(deg, 1.0))
    L = Dinv @ A - sparse.identity(n)
    v = mesh.vertices.copy()
    for _ in range(iterations):
        v = v + lam * (L @ v)
        v = v + mu * (L @ v)
    out = mesh.copy()
    out.vertices = v
    return out


def visual_hull(
    masks: Dict[str, np.ndarray],
    cameras: Dict[str, Camera],
    resolution: int = 256,
    mode: str = "strict",
    max_violations: int = 1,
    tolerance_px: float = 0.0,
    smooth_iterations: int = 0,
    bounds: Optional[np.ndarray] = None,
    chunk_voxels: int = 4_000_000,
    mask_threshold: float = 0.5,
) -> Tuple[MeshData, Dict[str, Any]]:
    """一步完成雕刻 + 提取 + 可选平滑。返回 (网格, 信息)。"""
    grid = carve(masks, cameras, resolution, bounds, mode, max_violations, tolerance_px, chunk_voxels,
                 mask_threshold=mask_threshold)
    mesh = extract_mesh(grid)
    mesh = taubin_smooth(mesh, smooth_iterations)
    info = {
        "resolution": int(resolution), "grid_dims": [int(x) for x in grid["dims"]],
        "voxel_size": float(grid["voxel_size"]), "bounds": np.asarray(grid["bounds"]).tolist(),
        "mode": mode, "max_violations": int(max_violations) if mode == "tolerant" else 0,
        "tolerance_px": float(tolerance_px) if mode == "tolerant" else 0.0,
        "smooth_iterations": int(smooth_iterations), "mask_threshold": float(mask_threshold),
        "occupied_volume": float((grid["field"] > 0).sum() * grid["voxel_size"] ** 3),
    }
    return mesh, info
