# -*- coding: utf-8 -*-
"""三维几何指标（需要真实三维 GT）。

约定
----
- 预测与 GT 都已处于统一标准坐标（+Y 上、面朝 +Z、高度 1、包围盒居中），
  默认**直接比较**（raw alignment）；可选额外报告刚体 ICP 对齐后的结果（列名带 ``icp_`` 前缀）。
  不做任何非刚性变形。
- 两个表面各自按面积均匀采样 ``n_points``（默认 100000）个点，固定随机种子。
- ``chamfer_l1``   = mean(d(P→G)) + mean(d(G→P))，d 为**欧氏距离（非平方）**；
- ``chamfer_l2sq`` = mean(d²(P→G)) + mean(d²(G→P))，**平方距离**；
- F-score 的阈值 τ 以统一尺度（人物高度 = 1）为单位，默认 τ ∈ {0.01, 0.02, 0.05}；
  precision = P 中到 G 距离 < τ 的比例，recall = G 中到 P 距离 < τ 的比例。
- 法线一致性：最近邻点对法线夹角余弦的绝对值的均值（两个方向取平均）。
- 体积 IoU：仅当两个网格都封闭（watertight）时计算，否则为 None（报告中显示 N/A）。
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np

from ..geometry.mesh import MeshData, sample_surface


def _nn(src: np.ndarray, dst: np.ndarray):
    from scipy.spatial import cKDTree

    return cKDTree(dst).query(src, k=1, workers=-1)


def point_metrics(p: np.ndarray, pn: np.ndarray, g: np.ndarray, gn: np.ndarray,
                  thresholds: Sequence[float] = (0.01, 0.02, 0.05), prefix: str = "") -> Dict[str, float]:
    d_pg, i_pg = _nn(p, g)
    d_gp, i_gp = _nn(g, p)
    out = {
        f"{prefix}chamfer_l1": float(d_pg.mean() + d_gp.mean()),
        f"{prefix}chamfer_l2sq": float((d_pg ** 2).mean() + (d_gp ** 2).mean()),
        f"{prefix}accuracy_mean_dist": float(d_pg.mean()),      # 预测 → GT
        f"{prefix}completeness_mean_dist": float(d_gp.mean()),  # GT → 预测
        f"{prefix}hausdorff_95": float(max(np.percentile(d_pg, 95), np.percentile(d_gp, 95))),
    }
    for t in thresholds:
        prec = float((d_pg < t).mean())
        rec = float((d_gp < t).mean())
        f = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
        out[f"{prefix}precision@{t:g}"] = prec
        out[f"{prefix}recall@{t:g}"] = rec
        out[f"{prefix}fscore@{t:g}"] = float(f)
    nc_pg = np.abs((pn * gn[i_pg]).sum(1)).mean()
    nc_gp = np.abs((gn * pn[i_gp]).sum(1)).mean()
    out[f"{prefix}normal_consistency"] = float(0.5 * (nc_pg + nc_gp))
    return out


def volumetric_iou(pred: MeshData, gt: MeshData, resolution: int = 128) -> Optional[float]:
    """体积 IoU（射线奇偶体素化）。任一网格不封闭时返回 None。"""
    if not (pred.is_watertight() and gt.is_watertight()):
        return None
    from ..rendering.rasterizer import parity_voxelize

    lo = np.minimum(pred.bounds[0], gt.bounds[0]) - 1e-3
    hi = np.maximum(pred.bounds[1], gt.bounds[1]) + 1e-3
    cell = float((hi - lo).max() / resolution)
    a = parity_voxelize(pred.vertices, pred.faces, resolution, lo, cell)
    b = parity_voxelize(gt.vertices, gt.faces, resolution, lo, cell)
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union > 0 else None


def rigid_icp(src: np.ndarray, dst: np.ndarray, iterations: int = 30, tol: float = 1e-7) -> np.ndarray:
    """点到点刚体 ICP（只有旋转 + 平移，不含缩放、不含非刚性）。返回 4×4 变换。"""
    from scipy.spatial import cKDTree

    tree = cKDTree(dst)
    T = np.eye(4)
    cur = src.copy()
    prev = np.inf
    for _ in range(iterations):
        d, idx = tree.query(cur, k=1, workers=-1)
        q = dst[idx]
        mu_p, mu_q = cur.mean(0), q.mean(0)
        H = (cur - mu_p).T @ (q - mu_q)
        U, _, Vt = np.linalg.svd(H)
        D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
        R = Vt.T @ D @ U.T
        t = mu_q - R @ mu_p
        step = np.eye(4)
        step[:3, :3], step[:3, 3] = R, t
        T = step @ T
        cur = cur @ R.T + t
        err = float(d.mean())
        if abs(prev - err) < tol:
            break
        prev = err
    return T


def silhouette_iou(pred: MeshData, gt: MeshData, cameras: Dict[str, Any], supersample: int = 1) -> Dict[str, float]:
    """预测与 GT 在一组相机下的轮廓 IoU。"""
    from ..rendering.renderer import render_silhouette

    out = {}
    for name, cam in cameras.items():
        a = render_silhouette(pred, cam, supersample) > 0.5
        b = render_silhouette(gt, cam, supersample) > 0.5
        union = np.logical_or(a, b).sum()
        out[name] = float(np.logical_and(a, b).sum() / union) if union > 0 else float("nan")
    return out


def evaluate_geometry(
    pred: MeshData,
    gt: MeshData,
    n_points: int = 100_000,
    seed: int = 0,
    thresholds: Sequence[float] = (0.01, 0.02, 0.05),
    with_icp: bool = True,
    voxel_resolution: int = 128,
    silhouette_cameras: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """计算全部几何指标。返回扁平字典。"""
    p, pn, _ = sample_surface(pred, n_points, seed)
    g, gn, _ = sample_surface(gt, n_points, seed + 1)
    out: Dict[str, Any] = {"n_points": int(n_points), "chamfer_note": "l1=欧氏距离之和(非平方); l2sq=平方距离之和"}
    out.update(point_metrics(p, pn, g, gn, thresholds))
    out["volumetric_iou"] = volumetric_iou(pred, gt, voxel_resolution)
    if silhouette_cameras:
        sil = silhouette_iou(pred, gt, silhouette_cameras)
        out["gt_silhouette_iou_mean"] = float(np.nanmean(list(sil.values())))
        out["gt_silhouette_iou_per_view"] = sil
    if with_icp:
        T = rigid_icp(p[:: max(1, n_points // 20000)], g)
        p2 = p @ T[:3, :3].T + T[:3, 3]
        pn2 = pn @ T[:3, :3].T
        out.update(point_metrics(p2, pn2, g, gn, thresholds, prefix="icp_"))
        out["icp_transform"] = T.tolist()
    return out
