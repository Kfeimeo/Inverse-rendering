# -*- coding: utf-8 -*-
"""评测指标的恒等性测试。

同一网格 / 同一图像自己和自己比较时指标应取到理想值；平移后指标应变差；
没有 Ground Truth 时相应指标为 None（表格里显示 N/A），而不是报错。
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from animemv3d.evaluation import image_metrics as IM
from animemv3d.evaluation.evaluate import FLAT_COLUMNS, evaluate_result, flatten_metrics
from animemv3d.evaluation.geometry_metrics import (evaluate_geometry, point_metrics, rigid_icp, silhouette_iou,
                                                   volumetric_iou)
from animemv3d.geometry.cameras import COMPARISON_VIEWS, standard_cameras
from animemv3d.geometry.coordinates import rotation_y
from animemv3d.geometry.mesh import MeshData, sample_surface
from animemv3d.rendering.renderer import render_mesh
from helpers.common import box_mesh, sphere_mesh, translation

NO_DEEP = {"deep_metrics": []}
GEO_KEYS = [k for k in FLAT_COLUMNS if k.startswith("geo_")]


# ----------------------------------------------------------------------------
# 几何指标：同一网格
# ----------------------------------------------------------------------------
def test_point_metrics_exact_identity(test_mesh):
    """同一组采样点自己和自己比：所有点度量取到严格的理想值。"""
    p, n, _ = sample_surface(test_mesh, 20_000, seed=0)
    m = point_metrics(p, n, p, n)
    assert m["chamfer_l1"] == 0.0, "同一点集的 Chamfer-L1 应严格为 0"
    assert m["chamfer_l2sq"] == 0.0
    assert m["accuracy_mean_dist"] == 0.0 and m["completeness_mean_dist"] == 0.0 and m["hausdorff_95"] == 0.0
    for t in (0.01, 0.02, 0.05):
        assert m[f"fscore@{t:g}"] == 1.0, f"同一点集的 F-score@{t:g} 应严格为 1"
        assert m[f"precision@{t:g}"] == 1.0 and m[f"recall@{t:g}"] == 1.0
    assert m["normal_consistency"] == pytest.approx(1.0, abs=1e-6), "同一点集的法线一致性应为 1"
    # 前缀参数
    assert set(point_metrics(p, n, p, n, prefix="icp_")) == {f"icp_{k}" for k in m}


def test_evaluate_geometry_self_comparison(test_mesh):
    """同一网格自比较。

    注意 evaluate_geometry 对预测与 GT 用不同种子独立采样（seed 与 seed+1），所以 Chamfer 不会严格为 0，
    而是约等于采样密度决定的最近邻间距，随采样点数增加趋于 0。
    """
    cams = standard_cameras(COMPARISON_VIEWS, "orthographic", 128, 1.25)
    g = evaluate_geometry(test_mesh, test_mesh, n_points=100_000, voxel_resolution=64, silhouette_cameras=cams)
    assert g["n_points"] == 100_000
    assert g["chamfer_l1"] < 0.006, f"自比较 Chamfer-L1 应≈0（10 万点时约 0.004），实际 {g['chamfer_l1']}"
    assert g["chamfer_l2sq"] < 1e-4
    assert g["fscore@0.01"] > 0.999 and g["fscore@0.02"] == 1.0 and g["fscore@0.05"] == 1.0, "自比较 F-score 应为 1"
    assert g["precision@0.02"] == 1.0 and g["recall@0.02"] == 1.0
    assert g["normal_consistency"] > 0.97, f"自比较法线一致性应≈1，实际 {g['normal_consistency']}"
    assert g["volumetric_iou"] == 1.0, "自比较体素 IoU 应为 1"
    assert g["gt_silhouette_iou_mean"] == 1.0, "自比较轮廓 IoU 应为 1"
    assert set(g["gt_silhouette_iou_per_view"]) == set(COMPARISON_VIEWS)
    assert all(v == 1.0 for v in g["gt_silhouette_iou_per_view"].values())
    # ICP 对已经对齐的网格应给出近似单位变换，且不让指标变差
    np.testing.assert_allclose(np.array(g["icp_transform"]), np.eye(4), atol=2e-3, err_msg="已对齐时 ICP 应≈单位变换")
    assert g["icp_chamfer_l1"] == pytest.approx(g["chamfer_l1"], abs=5e-4)
    assert g["icp_fscore@0.02"] == 1.0


def test_self_chamfer_decreases_with_sample_count(test_mesh):
    vals = [evaluate_geometry(test_mesh, test_mesh, n_points=n, with_icp=False, voxel_resolution=32)["chamfer_l1"]
            for n in (2_000, 20_000)]
    assert vals[1] < 0.5 * vals[0], f"自比较 Chamfer 应随采样点数增加而减小（纯采样噪声）: {vals}"
    a = evaluate_geometry(test_mesh, test_mesh, n_points=5000, seed=3, with_icp=False, voxel_resolution=32)
    b = evaluate_geometry(test_mesh, test_mesh, n_points=5000, seed=3, with_icp=False, voxel_resolution=32)
    assert a["chamfer_l1"] == b["chamfer_l1"], "固定种子时几何指标应可复现"


def test_smooth_shape_normal_consistency_is_one():
    s = sphere_mesh(0.5, 4)
    g = evaluate_geometry(s, s, n_points=20_000, with_icp=False, voxel_resolution=48)
    assert g["normal_consistency"] > 0.999, "光滑形状自比较的法线一致性应≈1"
    # 球面积 π，2 万个点的平均间距约 0.0125，个别点的最近邻会略超过 0.02
    assert g["fscore@0.02"] > 0.999 and g["fscore@0.05"] == 1.0 and g["volumetric_iou"] == 1.0


def test_volumetric_iou_identity_and_known_overlap():
    box = box_mesh((0.4, 0.8, 0.4))
    assert volumetric_iou(box, box, 64) == 1.0
    # 沿 x 平移半个宽度：交 = 1/2，并 = 3/2，IoU = 1/3
    shifted = box.transformed(translation(0.2, 0, 0))
    assert volumetric_iou(box, shifted, 96) == pytest.approx(1 / 3, abs=0.03)
    # 完全不相交
    assert volumetric_iou(box, box.transformed(translation(1.0, 0, 0)), 64) == 0.0
    # 内含：小盒子在大盒子里，IoU = 体积比
    small = box_mesh((0.2, 0.4, 0.2))
    assert volumetric_iou(small, box, 96) == pytest.approx(1 / 8, abs=0.03)
    # 对称
    assert volumetric_iou(box, shifted, 64) == pytest.approx(volumetric_iou(shifted, box, 64), abs=1e-9)


def test_volumetric_iou_is_none_for_open_mesh():
    box = box_mesh()
    open_box = MeshData(box.vertices, box.faces[:-2])           # 去掉一个面 → 不封闭
    assert not open_box.is_watertight()
    assert volumetric_iou(open_box, box) is None, "网格不封闭时体积 IoU 应为 None（N/A），而不是给出错误数值"
    g = evaluate_geometry(open_box, box, n_points=2000, with_icp=False)
    assert g["volumetric_iou"] is None and g["chamfer_l1"] > 0


def test_silhouette_iou_identity(test_mesh):
    cams = standard_cameras(COMPARISON_VIEWS, "perspective", 128, 1.25)
    sil = silhouette_iou(test_mesh, test_mesh, cams)
    assert set(sil) == set(COMPARISON_VIEWS)
    assert all(v == 1.0 for v in sil.values()), f"同一网格的轮廓 IoU 应全为 1: {sil}"
    moved = silhouette_iou(test_mesh.transformed(translation(0.1, 0, 0)), test_mesh, cams)
    assert moved["front"] < 0.8, "沿 x 平移后 front 视图轮廓 IoU 应明显下降"
    assert moved["left"] > moved["front"], "沿 x 平移几乎不改变侧视图的轮廓（只有透视缩放）"


# ----------------------------------------------------------------------------
# 几何指标：平移后变差
# ----------------------------------------------------------------------------
def test_translation_degrades_geometry_metrics_monotonically(test_mesh):
    cams = standard_cameras(["front", "left"], "orthographic", 128, 1.25)
    rows = []
    for dx in (0.0, 0.02, 0.05, 0.1):
        moved = test_mesh.transformed(translation(dx, 0, 0))
        rows.append(evaluate_geometry(moved, test_mesh, n_points=20_000, voxel_resolution=64, silhouette_cameras=cams))
    for a, b in zip(rows, rows[1:]):
        assert b["chamfer_l1"] > a["chamfer_l1"], "平移越大 Chamfer 越大"
        assert b["fscore@0.02"] < a["fscore@0.02"] or a["fscore@0.02"] == b["fscore@0.02"] == 0.0, "平移越大 F-score 越小"
        assert b["volumetric_iou"] < a["volumetric_iou"], "平移越大体积 IoU 越小"
        assert b["normal_consistency"] < a["normal_consistency"]
        assert b["gt_silhouette_iou_per_view"]["front"] < a["gt_silhouette_iou_per_view"]["front"]
    base, worst = rows[0], rows[-1]
    assert worst["chamfer_l1"] > 5 * base["chamfer_l1"]
    assert worst["fscore@0.02"] < 0.5 and worst["volumetric_iou"] < 0.5
    assert worst["gt_silhouette_iou_per_view"]["left"] == 1.0, "正交侧视图看不出沿视线方向的平移"
    # ICP 对齐后的指标应恢复到自比较水平（用来区分“形状不对”和“只是没对齐”）
    for r in rows[1:]:
        assert r["icp_chamfer_l1"] == pytest.approx(base["chamfer_l1"], abs=1.5e-3), "ICP 应消除纯平移带来的误差"
        assert r["icp_fscore@0.02"] > 0.99
        T = np.array(r["icp_transform"])
        np.testing.assert_allclose(T[:3, :3], np.eye(3), atol=0.02)
    np.testing.assert_allclose(np.array(rows[2]["icp_transform"])[:3, 3], [-0.05, 0, 0], atol=3e-3,
                               err_msg="ICP 估计的平移应抵消施加的平移")


def test_rigid_icp_recovers_small_rotation(test_mesh):
    p, _, _ = sample_surface(test_mesh, 8000, seed=0)
    g, _, _ = sample_surface(test_mesh, 30_000, seed=1)
    M = translation(0.02, -0.01, 0.015) @ rotation_y(4.0)
    src = p @ M[:3, :3].T + M[:3, 3]
    T = rigid_icp(src, g)
    np.testing.assert_allclose(T @ M, np.eye(4), atol=5e-3, err_msg="ICP 应恢复小角度旋转 + 平移")
    assert abs(np.linalg.det(T[:3, :3]) - 1.0) < 1e-6, "ICP 结果应是刚体变换（无缩放/镜像）"


def test_scale_and_shape_change_degrade_metrics(test_mesh):
    base = evaluate_geometry(test_mesh, test_mesh, n_points=10_000, with_icp=False, voxel_resolution=48)
    S = np.diag([1.15, 1.15, 1.15, 1.0])
    scaled = evaluate_geometry(test_mesh.transformed(S), test_mesh, n_points=10_000, voxel_resolution=48)
    assert scaled["chamfer_l1"] > 2 * base["chamfer_l1"] and scaled["volumetric_iou"] < 0.8
    assert scaled["icp_chamfer_l1"] > 1.5 * base["chamfer_l1"], "ICP 是刚体对齐，不能消除尺度误差"
    box = box_mesh((0.5, 1.0, 0.38))
    other = evaluate_geometry(box, test_mesh, n_points=10_000, voxel_resolution=48)
    assert other["fscore@0.02"] < 0.6 and other["volumetric_iou"] < 0.5, "完全不同的形状指标应很差"
    assert other["icp_fscore@0.02"] < 0.7


# ----------------------------------------------------------------------------
# 图像指标
# ----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def front_image(test_mesh):
    cam = standard_cameras(["front"], "orthographic", 256, 1.25)["front"]
    return render_mesh(test_mesh, cam, "unlit", supersample=2, background=None)


def test_image_metrics_identity(front_image):
    rgb = IM.composite_white(front_image)
    alpha = IM.alpha_of(front_image)
    assert rgb.dtype == np.float32 and rgb.min() >= 0 and rgb.max() <= 1
    p = IM.psnr(rgb, rgb)
    assert p >= 100.0 or math.isinf(p), f"同一图像的 PSNR 应非常大或为 inf，实际 {p}"
    assert IM.psnr(rgb, rgb, alpha > 0.5) >= 100.0
    assert IM.ssim(rgb, rgb) == pytest.approx(1.0, abs=1e-9), "同一图像的 SSIM 应为 1"
    assert IM.mask_iou(alpha, alpha) == 1.0, "同一 mask 的 IoU 应为 1"
    m = IM.compare_images(front_image, front_image, NO_DEEP)
    assert m["psnr_full"] >= 100.0 and m["psnr_fg"] >= 100.0
    assert m["ssim_full"] == pytest.approx(1.0, abs=1e-9) and m["ssim_fg"] == pytest.approx(1.0, abs=1e-9)
    assert m["mask_iou"] == 1.0
    for k in ("lpips_full", "lpips_fg", "clip_sim_full", "clip_sim_fg", "dino_sim_full", "dino_sim_fg"):
        assert m[k] is None, f"deep_metrics=[] 时 {k} 应为 None（未计算），而不是 0"
    # 不同尺寸的预测图会被缩放到参考图尺寸
    big = IM.resize_rgba(front_image, (512, 512))
    m2 = IM.compare_images(big, front_image, NO_DEEP)
    assert m2["psnr_fg"] > 24 and m2["mask_iou"] > 0.97


def test_image_metrics_degrade_with_shift_and_noise(front_image):
    prev = IM.compare_images(front_image, front_image, NO_DEEP)
    for shift in (2, 6, 16):
        moved = np.roll(front_image, shift, axis=1)
        m = IM.compare_images(moved, front_image, NO_DEEP)
        assert m["psnr_fg"] < prev["psnr_fg"], f"平移 {shift}px 后 PSNR 应下降"
        assert m["ssim_fg"] < prev["ssim_fg"] and m["mask_iou"] < prev["mask_iou"]
        prev = m
    assert prev["psnr_fg"] < 15 and prev["mask_iou"] < 0.85
    rng = np.random.default_rng(0)
    noisy = front_image.copy()
    noise = rng.normal(0, 20, noisy[..., :3].shape)
    noisy[..., :3] = np.clip(noisy[..., :3].astype(float) + noise, 0, 255).astype(np.uint8)
    m = IM.compare_images(noisy, front_image, NO_DEEP)
    assert m["mask_iou"] == 1.0, "只改颜色不改 alpha 时 Mask IoU 不变"
    assert 18 < m["psnr_fg"] < 30 and m["ssim_fg"] < 0.9


def test_psnr_known_value_and_edge_cases():
    a = np.zeros((16, 16, 3), dtype=np.float32)
    b = np.full((16, 16, 3), 0.1, dtype=np.float32)
    assert IM.psnr(a, b) == pytest.approx(20.0, abs=1e-4), "MSE=0.01 → PSNR=20 dB"
    mask = np.zeros((16, 16), dtype=bool)
    assert math.isnan(IM.psnr(a, b, mask)), "空 mask 的 PSNR 应为 NaN（聚合时被忽略）"
    mask[:4] = True
    b2 = a.copy()
    b2[:4] = 1.0
    assert IM.psnr(a, b2, mask) == pytest.approx(0.0, abs=1e-6)
    assert IM.psnr(a, b2) == pytest.approx(10 * np.log10(4.0), abs=1e-4)
    assert math.isnan(IM.ssim(np.zeros((4, 4, 3), np.float32), np.zeros((4, 4, 3), np.float32))), "小于 7 像素的图无法算 SSIM"
    assert math.isnan(IM.mask_iou(np.zeros((4, 4)), np.zeros((4, 4)))), "两个空 mask 的 IoU 无定义（NaN）"
    x = np.zeros((8, 8))
    x[:4] = 1
    y = np.zeros((8, 8))
    y[2:6] = 1
    assert IM.mask_iou(x, y) == pytest.approx(1 / 3)


def test_compare_images_region(front_image):
    other = front_image.copy()
    other[:128, :, :3] = 255 - other[:128, :, :3]             # 只破坏上半张
    bottom = IM.compare_images(other, front_image, NO_DEEP, region=(0, 128, 256, 256))
    top = IM.compare_images(other, front_image, NO_DEEP, region=(0, 0, 256, 128))
    assert bottom["psnr_fg"] >= 100.0, "只在指定区域内评估：下半张完全相同"
    assert top["psnr_fg"] < 15.0


def test_aggregate_ignores_missing_values():
    agg = IM.aggregate({"a": {"psnr": 10.0, "lpips": None, "x": float("nan")},
                        "b": {"psnr": 20.0, "lpips": None, "x": 4.0}})
    assert agg["psnr"] == 15.0
    assert agg["lpips"] is None, "所有视图都不可用的指标聚合后应为 None"
    assert agg["x"] == 4.0, "NaN 不参与平均"
    assert IM.aggregate({}) == {}


# ----------------------------------------------------------------------------
# 端到端：GT 作为“外部网格”导入（框架自检）、没有 GT 时的 N/A
# ----------------------------------------------------------------------------
def test_gt_mesh_imported_as_method_scores_near_perfect(full_sample, small_config, dataset_gt):
    """把 GT 网格本身当作一个外部结果导入并评测：几何指标应接近理想值，平移后的副本明显变差。

    这是对评测链路（标准化 → 渲染 → 指标 → 展平）的自检，不代表任何重建方法的效果。
    """
    from animemv3d.geometry.mesh import load_mesh
    from animemv3d.runner import BenchmarkRunner

    runner = BenchmarkRunner(methods=[], config=small_config)
    gt_path = dataset_gt / "ground_truth.glb"
    res = runner.import_mesh("pytest_gt_identity", gt_path, full_sample)
    assert res.status == "success", res.error_message
    m = res.metrics
    assert m["geo_volumetric_iou"] == 1.0 and m["geo_silhouette_iou"] == 1.0
    assert m["geo_fscore@0.05"] == 1.0 and m["geo_fscore@0.02"] > 0.98
    assert m["geo_chamfer_l1"] < 0.02, "5000 个采样点时自比较 Chamfer ≈ 0.016（采样噪声）"
    assert m["geo_normal_consistency"] > 0.9
    assert m["in_mask_iou"] > 0.98 and m["nv_mask_iou"] > 0.98
    assert m["in_psnr_fg"] > 20 and m["nv_psnr_fg"] > 20
    assert m["texture_source"] == "native"
    assert m["in_lpips_fg"] is None and m["nv_clip_sim"] is None, "small_config 关闭了深度指标，应为 None"
    shifted = load_mesh(gt_path).transformed(translation(0.06, 0, 0))
    res2 = runner.import_mesh("pytest_gt_shifted", shifted, full_sample, in_world_frame=True)
    assert res2.status == "success", res2.error_message
    m2 = res2.metrics
    assert m2["geo_chamfer_l1"] > 2 * m["geo_chamfer_l1"]
    assert m2["geo_fscore@0.02"] < 0.7 and m2["geo_volumetric_iou"] < 0.6
    assert m2["in_mask_iou"] < 0.85 and m2["nv_psnr_fg"] < m["nv_psnr_fg"] - 5
    assert m2["geo_icp_fscore@0.02"] > 0.98, "ICP 对齐后的指标说明形状本身是对的"
    # metrics.json 结构
    mj = json.loads((Path(res.output_dir) / "metrics.json").read_text(encoding="utf-8"))
    assert set(mj) >= {"method", "status", "notes", "input_views", "input_silhouette_iou", "unseen_views", "geometry"}
    assert set(mj["input_views"]) == {"native", "projected"}
    assert set(mj["input_views"]["native"]["per_view"]) == {"front", "back", "left", "right"}
    assert len(mj["unseen_views"]["native"]["per_view"]) >= 4
    assert mj["geometry"]["gt_mesh"].endswith("ground_truth.glb")
    assert "输入视角" in mj["notes"]["input_views"]
    # 汇总表
    df = runner.evaluate(deep=False)
    assert list(df["method"]) == ["pytest_gt_identity", "pytest_gt_shifted"]
    assert df.loc[0, "geo_chamfer_l1"] < df.loc[1, "geo_chamfer_l1"]
    assert df["in_lpips_fg"].isna().all()


def test_no_ground_truth_gives_none_not_error(sample_factory, vh_config):
    """没有 GT 的真实设定图：未见视角与三维几何指标为 None / N/A，流程不报错。"""
    from animemv3d.runner import BenchmarkRunner

    sample = sample_factory(with_gt=False)
    assert sample.ground_truth_dir is None, "临时样本目录旁边没有 ground_truth/，不应自动发现 GT"
    runner = BenchmarkRunner(methods=["visual_hull"], config=vh_config)
    results = runner.run(sample, show_progress=False)
    res = results["visual_hull"]
    assert res.status == "success", res.error_message
    for k in GEO_KEYS + ["geo_fscore@0.05", "geo_icp_chamfer_l1", "nv_psnr_fg", "nv_ssim_fg", "nv_mask_iou",
                         "proj_nv_psnr_fg"]:
        assert k in res.metrics and res.metrics[k] is None, f"没有 GT 时 {k} 应为 None，实际 {res.metrics.get(k)!r}"
    assert res.metrics["in_psnr_fg"] is not None and res.metrics["in_mask_iou"] > 0.9, "输入视角指标不依赖 GT"
    mj = json.loads((Path(res.output_dir) / "metrics.json").read_text(encoding="utf-8"))
    assert mj["geometry"] is None and mj["unseen_views"] is None
    assert mj["notes"]["geometry"].startswith("N/A") and mj["notes"]["unseen_views"].startswith("N/A")
    assert mj["face_region"] is None and mj["notes"]["face_region"].startswith("N/A")
    # 汇总表：数值列为 NaN/None，样式化后显示 N/A
    df = runner.evaluate(deep=False)
    assert len(df) == 1 and df.loc[0, "status"] == "success"
    assert all(k in df.columns for k in GEO_KEYS)
    assert df[GEO_KEYS].isna().all().all(), "没有 GT 时几何列应全部为空"
    html = runner.evaluate(deep=False, styled=True).to_html()
    assert "N/A" in html, "表格里缺失的指标应显示为 N/A"
    # 直接调用 evaluate_result 也一样
    out = evaluate_result(res, runner.prepare(sample), vh_config, deep=False, gt_dir=None)
    assert out["geometry"] is None and out["unseen_views"] is None
    flat = flatten_metrics(out)
    assert flat["geo_chamfer_l1"] is None and flat["nv_psnr_fg"] is None and flat["in_psnr_fg"] is not None


def test_evaluate_result_for_failed_result_is_skipped(full_sample, small_config):
    from animemv3d.runner import BenchmarkRunner
    from animemv3d.types import ReconstructionResult

    runner = BenchmarkRunner(methods=[], config=small_config)
    res = ReconstructionResult(method_name="pytest_failed", display_name="失败的方法", status="failed",
                               error_message="测试用的失败结果")
    out = evaluate_result(res, runner.prepare(full_sample), small_config, deep=False)
    assert out["status"] == "failed" and "skipped" in out["notes"]
    assert "input_views" not in out and "geometry" not in out
    flat = flatten_metrics(out)
    assert all(v is None for v in flat.values()), "失败的方法展平后所有指标应为 None"


def test_flatten_metrics_handles_empty_and_partial():
    flat = flatten_metrics({})
    assert flat["texture_source"] is None
    assert all(flat[k] is None for k in flat)
    for k in FLAT_COLUMNS:
        if k != "texture_coverage":
            assert k in flat, f"展平结果缺少列 {k}"
    # 只有几何（没有任何纹理）的方法：输入视角 Mask IoU 退回到几何轮廓 IoU
    flat = flatten_metrics({"input_views": {}, "input_silhouette_iou": {"mean": 0.9}, "geometry": {"chamfer_l1": 0.1}})
    assert flat["in_mask_iou"] == 0.9 and flat["in_psnr_fg"] is None and flat["geo_chamfer_l1"] == 0.1
    # 只有投影纹理时，主口径用 projected
    blk = {"mean": {"psnr_fg": 20.0, "ssim_fg": 0.9, "mask_iou": 0.95}}
    flat = flatten_metrics({"input_views": {"projected": blk}})
    assert flat["texture_source"] == "projected" and flat["in_psnr_fg"] == 20.0 and flat["proj_in_psnr_fg"] == 20.0
