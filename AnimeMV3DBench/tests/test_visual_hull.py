# -*- coding: utf-8 -*-
"""Visual Hull（空间雕刻）测试：已知形状的包围盒/体积、封闭性、分辨率、strict/tolerant、
正交/透视相机、分块参数不影响结果。"""
from __future__ import annotations

import numpy as np
import pytest

from animemv3d.geometry.cameras import VIEW_ORDER, standard_cameras
from animemv3d.geometry.visual_hull import (carve, default_bounds, extract_mesh, mask_signed_distance,
                                            taubin_smooth, visual_hull)
from animemv3d.rendering.renderer import render_silhouette
from helpers.common import box_mesh, masks_and_cameras, mesh_volume, silhouette_masks, sphere_mesh

S = 256
ORTHO_SCALE = 1.25


def _cams(camera_type="orthographic", names=VIEW_ORDER, size=S):
    return standard_cameras(names, camera_type, size, ORTHO_SCALE)


def _reprojection_iou(mesh, masks, cams):
    out = {}
    for n, cam in cams.items():
        a = render_silhouette(mesh, cam, 1) > 0.5
        b = masks[n] > 127
        out[n] = (a & b).sum() / (a | b).sum()
    return out


# ----------------------------------------------------------------------------
# 已知形状
# ----------------------------------------------------------------------------
def test_box_hull_recovers_box_orthographic():
    """轴对齐盒子在四个正交视图下的 Visual Hull 就是盒子本身。"""
    ext = np.array([0.4, 0.8, 0.3])
    cams = _cams()
    masks = silhouette_masks(box_mesh(ext), cams)
    mesh, info = visual_hull(masks, cams, resolution=128)
    voxel = info["voxel_size"]
    px = ORTHO_SCALE / S                                   # 一个像素对应的世界长度
    tol = voxel + px
    lo, hi = mesh.bounds
    np.testing.assert_allclose(hi, ext / 2, atol=tol, err_msg="盒子 Visual Hull 的包围盒上界不对")
    np.testing.assert_allclose(lo, -ext / 2, atol=tol, err_msg="盒子 Visual Hull 的包围盒下界不对")
    vol = mesh_volume(mesh)
    assert vol == pytest.approx(ext.prod(), rel=0.03), f"盒子体积应约为 {ext.prod():.4f}，实际 {vol:.4f}"
    assert info["occupied_volume"] == pytest.approx(ext.prod(), rel=0.03)
    assert mesh.is_watertight(), "Visual Hull 网格应封闭"
    assert info["mode"] == "strict" and info["resolution"] == 128
    assert max(info["grid_dims"]) <= 128 + 2, "最长边的体素数应等于 resolution（四周各留 1 个体素）"


def test_sphere_hull_is_bicylinder_orthographic():
    """球在 front/back/left/right 四个正交视图下的 Visual Hull 是两个正交圆柱的交（Steinmetz 体）。

    体积 = 16 r³ / 3（大于球的 4πr³/3），包围盒仍是 ±r。
    """
    r = 0.4
    cams = _cams()
    masks = silhouette_masks(sphere_mesh(r), cams)
    mesh, info = visual_hull(masks, cams, resolution=64)
    tol = info["voxel_size"] + ORTHO_SCALE / S
    lo, hi = mesh.bounds
    np.testing.assert_allclose(hi, [r, r, r], atol=tol)
    np.testing.assert_allclose(lo, [-r, -r, -r], atol=tol)
    vol = mesh_volume(mesh)
    assert vol == pytest.approx(16 * r ** 3 / 3, rel=0.03), f"双圆柱交的体积应约为 {16 * r ** 3 / 3:.4f}，实际 {vol:.4f}"
    assert vol > 4 / 3 * np.pi * r ** 3, "Visual Hull 一定不小于真实物体"
    assert mesh.is_watertight()
    assert vol > 0, "带符号体积为正 ⇒ 面的绕向使法线朝外"


@pytest.mark.parametrize("camera_type", ["orthographic", "perspective"])
def test_hull_contains_object_and_reprojects_to_masks(test_mesh, ortho_views, persp_views, camera_type):
    """测试角色四视图 mask 的 Visual Hull：重投影回输入视角应与输入 mask 重合（正交 / 透视都成立）。"""
    views = ortho_views if camera_type == "orthographic" else persp_views
    masks, cams = masks_and_cameras(views)
    mesh, info = visual_hull(masks, cams, resolution=128)
    assert mesh.n_faces > 1000 and mesh.is_watertight()
    ious = _reprojection_iou(mesh, masks, cams)
    for n, iou in ious.items():
        assert iou > 0.985, f"{camera_type} {n}: Visual Hull 重投影与输入 mask 的 IoU={iou:.4f}"
    # 包围盒与 GT 一致（高度 1、居中）
    lo, hi = mesh.bounds
    glo, ghi = test_mesh.bounds
    tol = 2 * info["voxel_size"] + (0.02 if camera_type == "perspective" else 0.0)
    np.testing.assert_allclose(lo, glo, atol=tol, err_msg="Visual Hull 包围盒下界应与真实角色一致")
    np.testing.assert_allclose(hi, ghi, atol=tol, err_msg="Visual Hull 包围盒上界应与真实角色一致")
    assert (hi - lo)[1] == pytest.approx(1.0, abs=tol)
    # 真实角色的所有顶点都应在 Hull 内部（或表面附近）
    from animemv3d.geometry.visual_hull import _field_on_points

    sdfs = {k: mask_signed_distance(v) for k, v in masks.items()}
    field = _field_on_points(test_mesh.vertices, sdfs, cams, "strict", 0, 0.0, 4 * info["voxel_size"])
    assert field.min() > -1.5 * ORTHO_SCALE / S, "真实表面上的点不应被雕刻掉（Hull ⊇ 物体）"
    # 体积合理：不小于各部件并集的下界，不大于包围盒
    vol = mesh_volume(mesh)
    assert 0.04 < vol < float(np.prod(ghi - glo)), f"Visual Hull 体积不合理: {vol}"


def test_perspective_box_hull_is_superset_of_box():
    ext = np.array([0.4, 0.8, 0.3])
    cams = _cams("perspective")
    masks = silhouette_masks(box_mesh(ext), cams)
    mesh, info = visual_hull(masks, cams, resolution=64)
    assert mesh.is_watertight()
    lo, hi = mesh.bounds
    tol = info["voxel_size"]
    assert np.all(hi >= ext / 2 - tol) and np.all(lo <= -ext / 2 + tol), "透视 Hull 应包含整个盒子"
    assert np.all(hi <= ext / 2 * 1.25) and np.all(lo >= -ext / 2 * 1.25), "透视 Hull 不应比盒子大太多"
    vol = mesh_volume(mesh)
    assert ext.prod() * 0.97 <= vol <= ext.prod() * 1.3, f"透视 Hull 体积 {vol:.4f} 不合理（盒子 {ext.prod():.4f}）"
    for n, iou in _reprojection_iou(mesh, masks, cams).items():
        assert iou > 0.97, f"{n}: 重投影 IoU={iou:.4f}"


# ----------------------------------------------------------------------------
# 分辨率
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("resolution", [128, 256])
def test_resolutions_128_and_256(ortho_views, resolution):
    masks, cams = masks_and_cameras(ortho_views)
    mesh, info = visual_hull(masks, cams, resolution=resolution)
    assert info["resolution"] == resolution
    assert max(info["grid_dims"]) in (resolution + 1, resolution + 2), f"网格尺寸 {info['grid_dims']} 与分辨率不符"
    # 收紧后的包围盒 = 占据范围（高度≈1）四周各留约 1.5 个 64³ 粗体素，最长边被分成 resolution 份
    assert 1.0 / resolution <= info["voxel_size"] <= 1.15 / resolution, f"体素尺寸 {info['voxel_size']} 与分辨率不符"
    assert mesh.is_watertight(), f"{resolution}³ 的结果应封闭"
    assert mesh_volume(mesh) > 0
    ious = _reprojection_iou(mesh, masks, cams)
    assert min(ious.values()) > (0.99 if resolution >= 256 else 0.985), f"重投影 IoU: {ious}"


def test_higher_resolution_gives_more_faces_and_similar_volume(ortho_views):
    masks, cams = masks_and_cameras(ortho_views)
    m64, i64 = visual_hull(masks, cams, resolution=64)
    m128, i128 = visual_hull(masks, cams, resolution=128)
    assert m128.n_faces > 3 * m64.n_faces, "分辨率翻倍，面数应约为 4 倍"
    assert mesh_volume(m128) == pytest.approx(mesh_volume(m64), rel=0.05), "不同分辨率下体积应接近"
    assert i128["voxel_size"] == pytest.approx(i64["voxel_size"] / 2, rel=0.1)


@pytest.mark.slow
def test_resolution_512(ortho_views):
    """512³：分块计算，不应爆内存；结果封闭。耗时约半分钟，默认跳过（--run-slow）。"""
    masks, cams = masks_and_cameras(ortho_views)
    mesh, info = visual_hull(masks, cams, resolution=512)
    assert info["resolution"] == 512 and max(info["grid_dims"]) in (513, 514)
    assert mesh.n_faces > 500_000
    assert mesh.is_watertight()
    assert min(_reprojection_iou(mesh, masks, cams).values()) > 0.995


# ----------------------------------------------------------------------------
# strict / tolerant
# ----------------------------------------------------------------------------
def test_strict_vs_tolerant_with_one_corrupted_view(ortho_views):
    """给 front 视图的 mask 挖掉一块（模拟手绘设定图不一致）：strict 会被雕掉，tolerant 能恢复。"""
    masks, cams = masks_and_cameras(ortho_views)
    noisy = dict(masks)
    bad = masks["front"].copy()
    bad[60:110, 100:160] = 0                      # 躯干位置挖掉一大块
    rng = np.random.default_rng(0)
    speckle = rng.random(bad.shape) < 0.03        # 再加一些椒盐噪声
    bad[speckle] = 0
    noisy["front"] = bad
    assert (bad > 127).sum() < (masks["front"] > 127).sum()

    clean_strict, ci = visual_hull(masks, cams, resolution=96, mode="strict")
    strict, si = visual_hull(noisy, cams, resolution=96, mode="strict")
    tol, ti = visual_hull(noisy, cams, resolution=96, mode="tolerant", max_violations=1, tolerance_px=0.0)
    v_clean, v_strict, v_tol = mesh_volume(clean_strict), mesh_volume(strict), mesh_volume(tol)
    assert v_strict < 0.85 * v_clean, "strict 模式下被破坏的视图应把对应区域雕掉"
    assert v_tol >= v_strict, f"tolerant 的体积（{v_tol:.4f}）应不小于 strict（{v_strict:.4f}）"
    assert ti["occupied_volume"] >= si["occupied_volume"]
    assert v_tol == pytest.approx(v_clean, rel=0.02), "允许 1 个视图不一致时应恢复出与干净输入基本相同的形状"
    assert strict.is_watertight() and tol.is_watertight()
    assert si["mode"] == "strict" and si["max_violations"] == 0 and si["tolerance_px"] == 0.0
    assert ti["mode"] == "tolerant" and ti["max_violations"] == 1


def test_tolerant_pixel_tolerance_grows_hull(ortho_views):
    masks, cams = masks_and_cameras(ortho_views)
    strict, si = visual_hull(masks, cams, resolution=64, mode="strict")
    tol0, t0 = visual_hull(masks, cams, resolution=64, mode="tolerant", max_violations=0, tolerance_px=0.0)
    tol2, t2 = visual_hull(masks, cams, resolution=64, mode="tolerant", max_violations=0, tolerance_px=2.0)
    assert t0["occupied_volume"] == pytest.approx(si["occupied_volume"]), "不允许违例且容差为 0 时 tolerant 等价于 strict"
    assert mesh_volume(tol2) > mesh_volume(strict), "像素容差应让 Hull 向外扩张"
    px = ORTHO_SCALE / S
    np.testing.assert_allclose(tol2.bounds[1] - strict.bounds[1], 2 * px, atol=1.5 * px + t2["voxel_size"],
                               err_msg="2 像素容差约等于每侧外扩 2 像素对应的世界长度")
    # strict 模式下忽略 tolerance 参数
    s2, s2i = visual_hull(masks, cams, resolution=64, mode="strict", max_violations=3, tolerance_px=5.0)
    assert s2i["occupied_volume"] == pytest.approx(si["occupied_volume"])
    assert s2i["tolerance_px"] == 0.0 and s2i["max_violations"] == 0


def test_tolerant_volume_monotonic_in_violations(persp_views):
    """透视相机下四个视图互不冗余：允许的违例数越多，Hull 越大。"""
    masks, cams = masks_and_cameras(persp_views)
    vols = []
    for k in (0, 1, 2):
        mode = "strict" if k == 0 else "tolerant"
        _, info = visual_hull(masks, cams, resolution=64, mode=mode, max_violations=k)
        vols.append(info["occupied_volume"])
    assert vols[0] <= vols[1] <= vols[2], f"体积应随 max_violations 单调不减: {vols}"
    assert vols[2] > vols[0]


# ----------------------------------------------------------------------------
# 分块
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("camera_type", ["orthographic", "perspective"])
def test_chunk_voxels_does_not_change_result(ortho_views, persp_views, camera_type):
    masks, cams = masks_and_cameras(ortho_views if camera_type == "orthographic" else persp_views)
    ref = carve(masks, cams, 64, chunk_voxels=4_000_000)
    for chunk in (50_000, 3_000, 1):
        g = carve(masks, cams, 64, chunk_voxels=chunk)
        assert np.array_equal(g["dims"], ref["dims"])
        assert np.array_equal(g["field"], ref["field"]), f"chunk_voxels={chunk} 改变了体素场（分块实现有 bug）"
    m_ref, i_ref = visual_hull(masks, cams, resolution=64, chunk_voxels=4_000_000)
    m_small, i_small = visual_hull(masks, cams, resolution=64, chunk_voxels=2_000)
    assert np.array_equal(m_ref.faces, m_small.faces) and np.array_equal(m_ref.vertices, m_small.vertices), \
        "chunk_voxels 不应影响最终网格"
    assert i_ref["occupied_volume"] == i_small["occupied_volume"]


# ----------------------------------------------------------------------------
# 视图数量、错误处理、其它
# ----------------------------------------------------------------------------
def test_two_and_three_views(ortho_views):
    masks, cams = masks_and_cameras(ortho_views)
    vols = {}
    for names in (("front", "left"), ("front", "back", "left"), VIEW_ORDER):
        sub_m = {n: masks[n] for n in names}
        sub_c = {n: cams[n] for n in names}
        mesh, info = visual_hull(sub_m, sub_c, resolution=64)
        assert mesh.is_watertight(), f"{len(names)} 视图的 Hull 应封闭"
        vols[len(names)] = info["occupied_volume"]
        for n, iou in _reprojection_iou(mesh, sub_m, sub_c).items():
            assert iou > 0.96, f"{len(names)} 视图 {n}: IoU={iou:.4f}"
    assert vols[2] >= vols[3] >= vols[4], f"视图越多 Hull 越小（或相等）: {vols}"


def test_single_view_hull_is_extrusion_bounded_by_grid():
    """只有 1 个视图时几何上只是沿视线的挤出体：函数能跑，但深度方向没有约束（Pipeline 层会拒绝 1 视图）。"""
    cams = _cams(names=["front"])
    masks = silhouette_masks(sphere_mesh(0.3), cams)
    mesh, info = visual_hull(masks, cams, resolution=48)
    lo, hi = mesh.bounds
    full = default_bounds(cams)
    assert (hi - lo)[0] == pytest.approx(0.6, abs=0.03), "横向仍由轮廓约束（球直径 0.6）"
    assert (hi - lo)[2] == pytest.approx((full[1] - full[0])[2], abs=3 * info["voxel_size"]), \
        "单视图的 Hull 在深度方向没有约束，会一直延伸到默认包围盒边界"
    assert mesh.is_watertight()


def test_invalid_inputs():
    cams = _cams()
    masks = silhouette_masks(box_mesh(), cams)
    with pytest.raises(ValueError):
        visual_hull(masks, cams, resolution=32, mode="loose")
    with pytest.raises(ValueError):
        visual_hull({k: v for k, v in masks.items() if k != "left"}, cams, resolution=32)
    # 互不相交的轮廓：交集为空，应给出明确错误而不是返回空网格
    disjoint = dict(masks)
    empty = np.zeros_like(masks["left"])
    empty[5:15, 5:15] = 255
    disjoint["left"] = empty
    with pytest.raises(ValueError, match="为空"):
        visual_hull(disjoint, cams, resolution=32)


def test_mask_formats_and_signed_distance():
    m = np.zeros((32, 32), dtype=np.uint8)
    m[8:24, 8:24] = 255
    sdf = mask_signed_distance(m)
    assert sdf[16, 16] > 0 and sdf[0, 0] < 0, "带符号距离：前景内为正、背景为负"
    assert sdf[8, 16] == pytest.approx(0.5) and sdf[7, 16] == pytest.approx(-0.5), "零等值面应落在前景/背景像素之间"
    np.testing.assert_allclose(mask_signed_distance(m.astype(np.float32) / 255.0), sdf, atol=0,
                               err_msg="0~1 浮点 mask 与 0~255 uint8 mask 应等价")
    np.testing.assert_allclose(mask_signed_distance(m > 0), sdf, atol=0, err_msg="bool mask 应等价")
    assert mask_signed_distance(np.zeros((8, 8), np.uint8)).max() < 0
    assert mask_signed_distance(np.full((8, 8), 255, np.uint8)).min() > 0
    # 浮点 mask 与 uint8 mask 得到同样的 Hull
    cams = _cams()
    masks = silhouette_masks(box_mesh(), cams)
    a, ia = visual_hull(masks, cams, resolution=48)
    b, ib = visual_hull({k: v.astype(np.float32) / 255.0 for k, v in masks.items()}, cams, resolution=48)
    assert ia["occupied_volume"] == ib["occupied_volume"]


def test_explicit_bounds_and_default_bounds():
    cams = _cams()
    full = default_bounds(cams)
    np.testing.assert_allclose(full[1], -full[0])
    assert full[1, 0] == pytest.approx(ORTHO_SCALE / 2 * 1.02), "默认包围盒 = 画面可视范围（略放大）"
    masks = silhouette_masks(box_mesh((0.4, 0.8, 0.3)), cams)
    bounds = np.array([[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]])
    grid = carve(masks, cams, 50, bounds=bounds)
    assert grid["voxel_size"] == pytest.approx(0.02)
    np.testing.assert_allclose(grid["bounds"], bounds)
    mesh = extract_mesh(grid)
    np.testing.assert_allclose(mesh.bounds[1], [0.2, 0.4, 0.15], atol=0.03)
    # 网格最外层强制为外部，保证封闭
    f = grid["field"]
    for ax in range(3):
        assert np.take(f, 0, axis=ax).max() < 0 and np.take(f, -1, axis=ax).max() < 0
    # 即便形状顶到包围盒边界，提取出的表面仍然封闭
    tight = carve(masks, cams, 32, bounds=np.array([[-0.1, -0.1, -0.1], [0.1, 0.1, 0.1]]))
    assert extract_mesh(tight).is_watertight(), "物体超出包围盒时表面仍应封闭"


def test_taubin_smoothing_keeps_topology(ortho_views):
    masks, cams = masks_and_cameras(ortho_views)
    raw, _ = visual_hull(masks, cams, resolution=64, smooth_iterations=0)
    smooth, info = visual_hull(masks, cams, resolution=64, smooth_iterations=10)
    assert info["smooth_iterations"] == 10
    assert np.array_equal(raw.faces, smooth.faces), "平滑不应改变拓扑"
    assert raw.n_vertices == smooth.n_vertices
    assert not np.allclose(raw.vertices, smooth.vertices), "平滑应移动顶点"
    assert np.abs(raw.vertices - smooth.vertices).max() < 0.05, "平滑位移应很小"
    assert mesh_volume(smooth) == pytest.approx(mesh_volume(raw), rel=0.03), "Taubin 平滑不应明显收缩体积"
    assert taubin_smooth(raw, 0) is raw


def test_visual_hull_is_deterministic(ortho_views):
    masks, cams = masks_and_cameras(ortho_views)
    a, _ = visual_hull(masks, cams, resolution=48)
    b, _ = visual_hull(masks, cams, resolution=48)
    assert np.array_equal(a.vertices, b.vertices) and np.array_equal(a.faces, b.faces)


# ----------------------------------------------------------------------------
# Pipeline 层
# ----------------------------------------------------------------------------
def test_visual_hull_pipeline_perspective_dataset(perspective_dataset_inputs, small_config, tmp_path):
    """透视相机的数据集走完整 Pipeline：成功、网格位于世界坐标（不重新归一化）、输入视角轮廓 IoU 高。"""
    import json
    from pathlib import Path

    from animemv3d.config import deep_merge
    from animemv3d.registry import PipelineRegistry
    from animemv3d.types import ReconstructionInput
    from conftest import visual_hull_overrides

    sample = ReconstructionInput.from_directory(perspective_dataset_inputs)
    assert sample.camera_type == "perspective", "cameras.json 里的 camera_type 应被读取"
    pipe = PipelineRegistry.create("visual_hull", config=deep_merge(small_config, visual_hull_overrides(96)))
    res = pipe.run(sample)
    assert res.status == "success", res.error_message
    assert res.metadata["camera_model_used"] == "perspective"
    assert res.metadata["visual_hull"]["resolution"] == 96
    assert res.metadata["mesh_stats"]["watertight"] is True
    assert res.metrics["in_mask_iou"] > 0.95, f"输入视角轮廓 IoU={res.metrics['in_mask_iou']}"
    std = json.loads((Path(res.output_dir) / "standardization.json").read_text(encoding="utf-8"))
    assert std["output_in_world_frame"] is True
    np.testing.assert_allclose(std["raw_to_standard"], np.eye(4), atol=1e-12,
                               err_msg="Visual Hull 已在输入相机定义的世界坐标中，标准化不应再缩放/平移")
    lo, hi = np.array(res.metadata["mesh_stats"]["bounds_min"]), np.array(res.metadata["mesh_stats"]["bounds_max"])
    assert (hi - lo)[1] == pytest.approx(1.0, abs=0.04), "预处理后人物高度为 1 个世界单位"
    assert str(tmp_path) in res.output_dir, "输出必须写在临时目录"


def _occupied_volume(grid) -> float:
    return float((grid["field"] > 0).sum() * grid["voxel_size"] ** 3)


def test_carve_mask_threshold_changes_hull(full_sample, small_config):
    """底层 carve() 的 mask_threshold：阈值越高，抗锯齿边缘上的半透明像素越不算前景，Hull 越小。"""
    prepared = full_sample.prepare(small_config)
    masks = {n: v.mask for n, v in prepared.views.items()}
    assert any(((m > 0) & (m < 255)).any() for m in masks.values()), "预处理后的 mask 边缘应有半透明像素"
    bounds = default_bounds(prepared.cameras)
    lo = _occupied_volume(carve(masks, prepared.cameras, 48, bounds=bounds, mask_threshold=0.02))
    mid = _occupied_volume(carve(masks, prepared.cameras, 48, bounds=bounds, mask_threshold=0.5))
    hi = _occupied_volume(carve(masks, prepared.cameras, 48, bounds=bounds, mask_threshold=0.98))
    assert lo > mid > hi > 0, f"体积应随阈值升高而减小: {lo}, {mid}, {hi}"


def test_pipeline_mask_threshold_param_takes_effect(full_sample, small_config, tmp_path):
    from animemv3d.config import deep_merge
    from animemv3d.pipelines.base import RunContext
    from animemv3d.registry import PipelineRegistry
    from conftest import visual_hull_overrides

    vols = []
    for thr in (0.02, 0.98):
        pipe = PipelineRegistry.create("visual_hull",
                                       config=deep_merge(small_config, visual_hull_overrides(48, mask_threshold=thr)))
        assert pipe.params["mask_threshold"] == thr
        prepared = full_sample.prepare(pipe.cfg)
        ctx = RunContext(tmp_path / f"thr_{thr}", pipe.cfg, 0, False, None, "visual_hull")
        raw = pipe.reconstruct(prepared, ctx)
        vols.append(raw.metadata["visual_hull"]["occupied_volume"])
    assert vols[1] < vols[0], f"配置里的 mask_threshold 应影响雕刻结果，实际体积 {vols}"
