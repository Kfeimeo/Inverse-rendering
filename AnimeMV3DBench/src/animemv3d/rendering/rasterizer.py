# -*- coding: utf-8 -*-
"""CPU 软件光栅化器（numba 加速，确定性，不依赖 GPU / OpenGL）。

**本模块是叶子模块**：只依赖 numpy 与 numba，不 import 包内其它文件，
因此 ``workers/normal_optimize.py`` 可以在独立环境里按文件路径直接导入它，
作为没有 nvdiffrast / CUDA 时的后备光栅化后端。

输入为屏幕空间顶点（像素坐标 + 深度 + 透视除数 w），输出每个像素的：
- ``face_id``  (H,W) int32，背景为 −1；
- ``bary``     (H,W,3) float32，**透视校正后**的重心坐标；
- ``depth``    (H,W) float32，沿观察方向的深度（背景为 +inf）。

规则：像素中心采样；深度测试取最近；不做背面剔除（生成模型的网格常有翻转面）。
按行带（band）并行，每个线程只写自己的行带，结果与线程数无关。
"""
from __future__ import annotations

import numpy as np

try:
    from numba import njit, prange

    HAVE_NUMBA = True
except Exception:  # pragma: no cover —— 没有 numba 时退化为纯 Python（很慢，仅保证可用）
    HAVE_NUMBA = False

    def njit(*args, **kwargs):
        def deco(fn):
            return fn
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return deco

    prange = range


@njit(cache=True)
def _bin_triangles(sv, faces, height, n_bands, band_h, near):
    """把三角形按覆盖的行带分桶（CSR）。返回 (起始偏移, 三角形索引)。"""
    F = faces.shape[0]
    counts = np.zeros(n_bands + 1, dtype=np.int64)
    lo = np.empty(F, dtype=np.int64)
    hi = np.empty(F, dtype=np.int64)
    for f in range(F):
        a, b, c = faces[f, 0], faces[f, 1], faces[f, 2]
        # 近裁剪：任一顶点在近平面之后则丢弃该三角形
        if sv[a, 2] <= near or sv[b, 2] <= near or sv[c, 2] <= near:
            lo[f] = 1
            hi[f] = 0
            continue
        ymin = min(sv[a, 1], sv[b, 1], sv[c, 1])
        ymax = max(sv[a, 1], sv[b, 1], sv[c, 1])
        if ymax < 0 or ymin > height or not (ymin == ymin and ymax == ymax):
            lo[f] = 1
            hi[f] = 0
            continue
        b0 = int(max(0.0, np.floor(ymin)) // band_h)
        b1 = int(min(height - 1.0, np.floor(ymax)) // band_h)
        lo[f] = b0
        hi[f] = b1
        for k in range(b0, b1 + 1):
            counts[k + 1] += 1
    starts = np.cumsum(counts)
    fill = starts[:-1].copy()
    idx = np.empty(starts[-1], dtype=np.int64)
    for f in range(F):
        for k in range(lo[f], hi[f] + 1):
            idx[fill[k]] = f
            fill[k] += 1
    return starts, idx


@njit(cache=True, parallel=True)
def _rasterize(sv, faces, height, width, near, n_bands):
    face_id = np.full((height, width), -1, dtype=np.int32)
    bary = np.zeros((height, width, 3), dtype=np.float32)
    zbuf = np.full((height, width), np.inf, dtype=np.float32)
    band_h = max(1, (height + n_bands - 1) // n_bands)
    n_bands = (height + band_h - 1) // band_h
    starts, idx = _bin_triangles(sv, faces, height, n_bands, band_h, near)
    for band in prange(n_bands):
        y_lo = band * band_h
        y_hi = min(height, y_lo + band_h)
        for ii in range(starts[band], starts[band + 1]):
            f = idx[ii]
            ia, ib, ic = faces[f, 0], faces[f, 1], faces[f, 2]
            x0, y0, z0, w0 = sv[ia, 0], sv[ia, 1], sv[ia, 2], sv[ia, 3]
            x1, y1, z1, w1 = sv[ib, 0], sv[ib, 1], sv[ib, 2], sv[ib, 3]
            x2, y2, z2, w2 = sv[ic, 0], sv[ic, 1], sv[ic, 2], sv[ic, 3]
            area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
            if area == 0.0 or not (area == area):
                continue
            inv_area = 1.0 / area
            xmin = int(max(0.0, np.floor(min(x0, x1, x2) - 0.5)))
            xmax = int(min(width - 1.0, np.ceil(max(x0, x1, x2) - 0.5)))
            ymin = int(max(float(y_lo), np.floor(min(y0, y1, y2) - 0.5)))
            ymax = int(min(y_hi - 1.0, np.ceil(max(y0, y1, y2) - 0.5)))
            for py in range(ymin, ymax + 1):
                yc = py + 0.5
                for px in range(xmin, xmax + 1):
                    xc = px + 0.5
                    e0 = ((x1 - xc) * (y2 - yc) - (x2 - xc) * (y1 - yc)) * inv_area
                    e1 = ((x2 - xc) * (y0 - yc) - (x0 - xc) * (y2 - yc)) * inv_area
                    e2 = 1.0 - e0 - e1
                    if e0 < 0.0 or e1 < 0.0 or e2 < 0.0:
                        continue
                    # 透视校正
                    q0 = e0 / w0
                    q1 = e1 / w1
                    q2 = e2 / w2
                    qs = q0 + q1 + q2
                    if qs <= 0.0:
                        continue
                    q0 /= qs
                    q1 /= qs
                    q2 /= qs
                    z = q0 * z0 + q1 * z1 + q2 * z2
                    # 深度相等时取面索引小者，保证与遍历顺序/线程数无关
                    if z < zbuf[py, px] or (z == zbuf[py, px] and f < face_id[py, px]):
                        zbuf[py, px] = z
                        face_id[py, px] = f
                        bary[py, px, 0] = q0
                        bary[py, px, 1] = q1
                        bary[py, px, 2] = q2
    return face_id, bary, zbuf


def rasterize(screen_verts: np.ndarray, faces: np.ndarray, height: int, width: int,
              near: float = 1e-6, n_bands: int = 32):
    """光栅化。

    参数
    ----
    screen_verts : (V,4) float64，每行 ``(u, v, depth, w)``；
        u/v 为像素坐标（u 向右、v 向下），depth 沿观察方向为正，
        w 为透视除数（透视相机取 depth，正交相机取 1）。
    faces : (F,3) 整数。
    """
    sv = np.ascontiguousarray(screen_verts, dtype=np.float64)
    fc = np.ascontiguousarray(faces, dtype=np.int64)
    if sv.ndim != 2 or sv.shape[1] != 4:
        raise ValueError("screen_verts 形状必须是 (V,4)")
    if len(fc) == 0:
        return (np.full((height, width), -1, np.int32), np.zeros((height, width, 3), np.float32),
                np.full((height, width), np.inf, np.float32))
    return _rasterize(sv, fc, int(height), int(width), float(near), int(n_bands))


@njit(cache=True)
def _parity_voxelize(verts, faces, n, lo, cell):
    """沿 +Z 射线的**带符号穿越计数**体素化（要求网格封闭）。verts 已在世界坐标。

    朝 −Z 的三角形（射线进入物体）计 +1，朝 +Z 的（射线离开）计 −1；计数非零即在内部。
    相比简单的奇偶填充，它能正确处理多个封闭部件互相重叠的网格（结果是各部件的并集）。
    """
    occ = np.zeros((n, n, n), dtype=np.int16)
    for f in range(faces.shape[0]):
        ax, ay, az = verts[faces[f, 0], 0], verts[faces[f, 0], 1], verts[faces[f, 0], 2]
        bx, by, bz = verts[faces[f, 1], 0], verts[faces[f, 1], 1], verts[faces[f, 1], 2]
        cx, cy, cz = verts[faces[f, 2], 0], verts[faces[f, 2], 1], verts[faces[f, 2], 2]
        area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)     # 符号 = 法线 z 分量的符号
        if area == 0.0:
            continue
        inv = 1.0 / area
        sgn = -1 if area > 0.0 else 1
        i0 = int(max(0.0, np.floor((min(ax, bx, cx) - lo[0]) / cell - 0.5)))
        i1 = int(min(n - 1.0, np.ceil((max(ax, bx, cx) - lo[0]) / cell - 0.5)))
        j0 = int(max(0.0, np.floor((min(ay, by, cy) - lo[1]) / cell - 0.5)))
        j1 = int(min(n - 1.0, np.ceil((max(ay, by, cy) - lo[1]) / cell - 0.5)))
        for i in range(i0, i1 + 1):
            px = lo[0] + (i + 0.5) * cell
            for j in range(j0, j1 + 1):
                py = lo[1] + (j + 0.5) * cell
                e0 = ((bx - px) * (cy - py) - (cx - px) * (by - py)) * inv
                e1 = ((cx - px) * (ay - py) - (ax - px) * (cy - py)) * inv
                e2 = 1.0 - e0 - e1
                if e0 < 0.0 or e1 < 0.0 or e2 < 0.0:
                    continue
                z = e0 * az + e1 * bz + e2 * cz
                k0 = int(np.ceil((z - lo[2]) / cell - 0.5))
                if k0 < 0:
                    k0 = 0
                for k in range(k0, n):
                    occ[i, j, k] += sgn
    return occ


def parity_voxelize(verts: np.ndarray, faces: np.ndarray, n: int, lo, cell: float) -> np.ndarray:
    """封闭网格 → n³ 占据体素（bool）。体素 (i,j,k) 中心 = lo + (idx+0.5)*cell。"""
    # 采样列加一个极小的固定偏移，避免体素中心恰好落在三角形边上导致奇偶计数出错
    lo_j = np.asarray(lo, dtype=np.float64) + np.array([1.2345e-7, 2.3456e-7, 0.0]) * float(cell)
    return _parity_voxelize(
        np.ascontiguousarray(verts, dtype=np.float64), np.ascontiguousarray(faces, dtype=np.int64),
        int(n), lo_j, float(cell),
    ) != 0
