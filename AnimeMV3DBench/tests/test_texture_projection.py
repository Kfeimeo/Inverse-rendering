# -*- coding: utf-8 -*-
"""统一多视图纹理投影测试。

做法：把合成测试角色渲染成四视图（unlit、透明背景），再把这四张图投影回它自己的几何，
然后重新渲染输入视角并与输入图比较。合成角色只用来验证投影代码，不代表任何模型的输出。
"""
from __future__ import annotations

import numpy as np
import pytest

from animemv3d.evaluation import image_metrics as IM
from animemv3d.geometry.cameras import make_camera, view_azimuth
from animemv3d.geometry.mesh import MeshData
from animemv3d.rendering.renderer import render_mesh
from animemv3d.texture.fusion import (bake_projected_texture, fill_invisible, fuse_colors, project_texture,
                                      project_vertex_colors)
from animemv3d.texture.projection import DEFAULT_PROJECTION, MultiViewProjector, ProjectionView, surface_coverage
from animemv3d.texture.uv import unwrap
from helpers.common import MARKER_COLORS, color_mask, marker_vertices, masks_and_cameras

NO_DEEP = {"deep_metrics": []}


def _projection_views(views):
    return [ProjectionView(n, img, cam) for n, (img, cam) in views.items()]


def _rerender_metrics(mesh, views):
    out = {}
    for n, (img, cam) in views.items():
        pred = render_mesh(mesh, cam, "unlit", supersample=3, background=None)
        out[n] = IM.compare_images(pred, img, NO_DEEP)
    return out


@pytest.fixture(scope="module")
def uv_result(test_mesh, ortho_views):
    """UV 模式投影结果（512 贴图），本模块内共享。"""
    return project_texture(test_mesh.geometry_only(), _projection_views(ortho_views), 512, None, 400_000, "uv")


@pytest.fixture(scope="module")
def vertex_result(test_mesh, ortho_views):
    return project_texture(test_mesh.geometry_only(), _projection_views(ortho_views), 512, None, 400_000, "vertex")


# ----------------------------------------------------------------------------
# UV 模式
# ----------------------------------------------------------------------------
def test_uv_projection_reproduces_input_views(uv_result, ortho_views):
    mesh, info, extras = uv_result
    assert info["mode"] == "uv_texture" and info["texture_size"] == 512
    assert mesh.has_texture and mesh.textures[0].shape == (512, 512, 3) and mesh.textures[0].dtype == np.uint8
    metrics = _rerender_metrics(mesh, ortho_views)
    for n, m in metrics.items():
        assert m["psnr_fg"] > 26.0, f"{n}: 重新渲染输入视角的前景 PSNR={m['psnr_fg']:.2f} dB，偏低"
        assert m["psnr_full"] > 34.0, f"{n}: 整图 PSNR={m['psnr_full']:.2f} dB，偏低"
        assert m["ssim_fg"] > 0.95, f"{n}: 前景 SSIM={m['ssim_fg']:.3f}"
        assert m["mask_iou"] > 0.999, f"{n}: 投影纹理不应改变几何轮廓（Mask IoU={m['mask_iou']:.4f}）"


def test_uv_projection_keeps_geometry(uv_result, test_mesh):
    mesh, info, _ = uv_result
    assert mesh.n_faces == test_mesh.n_faces, "UV 展开不应改变面数（不会为了贴图去简化网格）"
    assert mesh.n_vertices >= test_mesh.n_vertices, "UV 接缝处顶点只会被拆分，不会减少"
    assert info["uv_charts_vertex_count"] == mesh.n_vertices
    np.testing.assert_allclose(mesh.bounds, test_mesh.bounds, atol=1e-9)
    # 顶点位置集合不变
    a = np.unique(np.round(mesh.vertices, 6), axis=0)
    b = np.unique(np.round(test_mesh.vertices, 6), axis=0)
    assert a.shape == b.shape and np.allclose(a, b), "UV 展开后顶点位置集合应不变"
    assert mesh.uvs.shape == (mesh.n_vertices, 2)
    assert mesh.uvs.min() >= 0.0 and mesh.uvs.max() <= 1.0, "UV 应在 [0,1] 内"
    assert np.array_equal(mesh.face_material, np.zeros(mesh.n_faces, dtype=np.int64))
    assert not mesh.has_vertex_colors


def test_coverage_is_in_unit_interval(uv_result, vertex_result):
    for mesh, info, _ in (uv_result, vertex_result):
        cov = info["visible_coverage"]
        assert 0.0 < cov <= 1.0, f"可见覆盖率应在 (0,1]，实际 {cov}"
        assert cov < 0.95, "四个水平视图看不到头顶/脚底/被遮挡的内侧，覆盖率不应接近 1"
        assert set(info["per_view_coverage"]) == {"front", "back", "left", "right"}
        for n, c in info["per_view_coverage"].items():
            assert 0.0 < c < cov + 1e-9, f"{n} 单视图覆盖率 {c} 应在 (0, 总覆盖率]"
        assert sum(info["per_view_coverage"].values()) >= cov - 1e-9, "总覆盖率不超过各视图覆盖率之和"
        assert info["n_samples"] == 100_000
    assert 0.0 < uv_result[1]["texel_visible_ratio"] < 1.0
    assert 0.0 < vertex_result[1]["vertex_visible_ratio"] < 1.0
    assert uv_result[1]["visible_coverage"] == pytest.approx(vertex_result[1]["visible_coverage"]), \
        "覆盖率只取决于几何与视图，和烘焙方式无关"


def test_uv_projection_marks_invisible_texels(uv_result):
    """不可见区域是“补全”而不是直接采样，必须留有标记以便评估时区分。"""
    mesh, info, extras = uv_result
    assert set(extras) >= {"visible_mask", "texture_raw"}
    vis = extras["visible_mask"]
    assert vis.shape == (512, 512) and vis.dtype == np.uint8
    assert set(np.unique(vis).tolist()) == {0, 128, 255}, "visible_mask 应包含 空白(0) / 补全(128) / 直接采样(255)"
    n_direct, n_filled = int((vis == 255).sum()), int((vis == 128).sum())
    assert n_filled > 0, "应存在“不可见（补全）”标记"
    assert n_direct / (n_direct + n_filled) == pytest.approx(info["texel_visible_ratio"], abs=1e-6)
    raw = extras["texture_raw"]
    assert raw.shape == (512, 512, 3)
    assert np.all(raw[vis == 128] == [255, 0, 255]), "未补全贴图里的不可见 texel 应是洋红色标记"
    tex = mesh.textures[0]
    filled = tex[vis == 128].astype(int)
    assert (np.abs(filled - [255, 0, 255]).sum(axis=1) < 30).mean() < 0.01, "最终贴图里不可见区域应被邻近颜色补全，而不是留着洋红"
    assert np.array_equal(tex[vis == 255], raw[vis == 255]), "直接采样到的 texel 在补全前后应相同"


def test_uv_projection_small_texture_and_perspective(test_mesh, persp_views):
    mesh, info, extras = project_texture(test_mesh.geometry_only(), _projection_views(persp_views), 256, None,
                                         400_000, "uv")
    assert info["mode"] == "uv_texture" and mesh.textures[0].shape[:2] == (256, 256)
    for n, m in _rerender_metrics(mesh, persp_views).items():
        assert m["psnr_fg"] > 24.0, f"透视相机 {n}: 前景 PSNR={m['psnr_fg']:.2f} dB"
        assert m["mask_iou"] > 0.999
    assert 0.0 < info["visible_coverage"] <= 1.0


# ----------------------------------------------------------------------------
# 顶点色模式
# ----------------------------------------------------------------------------
def test_vertex_color_projection_runs(vertex_result, uv_result, test_mesh, ortho_views):
    mesh, info, extras = vertex_result
    assert info["mode"] == "vertex_color" and extras == {}
    assert mesh.has_vertex_colors and not mesh.has_texture
    assert mesh.vertex_colors.shape == (test_mesh.n_vertices, 3)
    assert mesh.vertex_colors.min() >= 0.0 and mesh.vertex_colors.max() <= 1.0
    assert np.array_equal(mesh.faces, test_mesh.faces) and np.array_equal(mesh.vertices, test_mesh.vertices), \
        "顶点色模式不应改变几何"
    visible = mesh.metadata["vertex_visible"]
    assert visible.dtype == bool and visible.shape == (test_mesh.n_vertices,)
    assert visible.any() and (~visible).any(), "应同时存在可见与不可见（补全）的顶点标记"
    assert visible.mean() == pytest.approx(info["vertex_visible_ratio"])
    metrics = _rerender_metrics(mesh, ortho_views)
    uv_metrics = _rerender_metrics(uv_result[0], ortho_views)
    for n, m in metrics.items():
        # 合成角色由互相穿插的低面数基本体拼成（19 个连通域），很多顶点正好落在颜色边界/被别的部件埋住，
        # 顶点色在这种资产上天然比 UV 贴图差很多，这里只要求“能跑且大体正确”。
        assert m["psnr_fg"] > 15.0, f"{n}: 顶点色重渲染前景 PSNR={m['psnr_fg']:.2f} dB"
        assert m["mask_iou"] > 0.999
        assert uv_metrics[n]["psnr_fg"] > m["psnr_fg"], f"{n}: UV 贴图应比顶点色更忠实"


def test_projection_on_single_surface_geometry(ortho_views):
    """投影到 Visual Hull（单一封闭表面、顶点致密）——Pipeline 里的真实用法：两种模式都应较好地复现输入。"""
    from animemv3d.geometry.visual_hull import visual_hull

    masks, cams = masks_and_cameras(ortho_views)
    hull, _ = visual_hull(masks, cams, resolution=96)
    views = _projection_views(ortho_views)
    for mode, floor in (("uv", 21.0), ("vertex", 20.0)):
        mesh, info, _ = project_texture(hull, views, 512, None, 400_000, mode)
        for n, m in _rerender_metrics(mesh, ortho_views).items():
            assert m["psnr_fg"] > floor, f"Visual Hull + {mode} {n}: 前景 PSNR={m['psnr_fg']:.2f} dB"
        assert info["visible_coverage"] > 0.5


def test_auto_mode_switches_by_face_count(test_mesh, ortho_views):
    views = _projection_views(ortho_views)
    geo = test_mesh.geometry_only()
    mesh, info, extras = project_texture(geo, views, 128, None, max_faces_for_uv=400_000, mode="auto")
    assert info["mode"] == "uv_texture" and "fallback_reason" not in info
    mesh, info, extras = project_texture(geo, views, 128, None, max_faces_for_uv=100, mode="auto")
    assert info["mode"] == "vertex_color", "面数超过 max_faces_for_uv 时应退化为顶点色"
    assert "max_faces_for_uv" in info["fallback_reason"], "退化原因应写明"
    assert mesh.n_faces == geo.n_faces, "不会为了贴图去简化网格"
    assert extras == {}


# ----------------------------------------------------------------------------
# 左右 / 前后没有弄反
# ----------------------------------------------------------------------------
def test_projected_marker_colors_are_on_the_correct_side(vertex_result, test_mesh):
    mesh, _, _ = vertex_result
    visible = mesh.metadata["vertex_visible"]
    src = test_mesh.vertex_colors

    def projected_mean(marker):
        sel = np.all(np.isclose(src, MARKER_COLORS[marker]), axis=1) & visible
        assert sel.sum() >= 3, f"{marker} 应有可见顶点"
        return mesh.vertex_colors[sel].mean(axis=0)

    # 蝴蝶结（+X，红）与星形饰品（橙）：投影颜色应与原色一致
    np.testing.assert_allclose(projected_mean("bow"), MARKER_COLORS["bow"], atol=0.08,
                               err_msg="角色左侧（+X）的红色蝴蝶结投影后颜色不对（左右弄反？）")
    np.testing.assert_allclose(projected_mean("star"), MARKER_COLORS["star"], atol=0.12)
    # 两只眼睛颜色不同：左眼（+X）偏洋红（R 高），右眼（−X）偏青（R 低）
    assert projected_mean("left_eye")[0] > projected_mean("right_eye")[0] + 0.2, "左右眼颜色被交换了"
    assert projected_mean("left_eye")[1] < projected_mean("right_eye")[1] - 0.2


def test_rerendered_markers_match_input_positions(uv_result, ortho_views):
    """重新渲染后，各颜色标记在图像中的位置应与输入图一致（没有镜像、没有前后贴反）。"""
    mesh, _, _ = uv_result
    checks = [("front", "bow"), ("back", "bow"), ("front", "nose"), ("back", "backpack"), ("left", "nose"),
              ("right", "backpack"), ("front", "left_eye"), ("front", "right_eye"), ("front", "star")]
    for view, marker in checks:
        img, cam = ortho_views[view]
        pred = render_mesh(mesh, cam, "unlit", supersample=3, background=None)
        a = color_mask(img, MARKER_COLORS[marker], tol=0.15)
        b = color_mask(pred, MARKER_COLORS[marker], tol=0.15)
        assert a.sum() >= 4 and b.sum() >= 4, f"{view} 视图里 {marker} 在输入图或重渲染图中找不到"
        ca = np.array(np.nonzero(a)).mean(axis=1)
        cb = np.array(np.nonzero(b)).mean(axis=1)
        assert np.abs(ca - cb).max() < 3.0, f"{view} 视图：{marker} 的位置偏了 {np.abs(ca - cb).max():.1f} 像素"
    # 背面不应出现正面的鼻子，正面不应出现背包
    back = render_mesh(mesh, ortho_views["back"][1], "unlit", supersample=3, background=None)
    front = render_mesh(mesh, ortho_views["front"][1], "unlit", supersample=3, background=None)
    assert color_mask(back, MARKER_COLORS["nose"], tol=0.1).sum() == 0, "正面的鼻子颜色被投到了背面"
    assert color_mask(front, MARKER_COLORS["backpack"], tol=0.1).sum() == 0, "背面的背包颜色被投到了正面"


def test_input_views_are_reproduced_better_than_novel_views(uv_result, test_mesh, ortho_views):
    mesh, _, _ = uv_result
    in_psnr = np.mean([m["psnr_fg"] for m in _rerender_metrics(mesh, ortho_views).values()])
    novel = {}
    for name in ("front_left", "back_right"):
        cam = make_camera(view_azimuth(name), 0.0, "orthographic", 256, 256, ortho_scale=1.25, name=name)
        gt = render_mesh(test_mesh, cam, "unlit", supersample=3, background=None)
        novel[name] = (gt, cam)
    nv = _rerender_metrics(mesh, novel)
    nv_psnr = np.mean([m["psnr_fg"] for m in nv.values()])
    assert in_psnr > nv_psnr, "输入视角应比未见视角复现得更好"
    assert nv_psnr > 15.0, f"未见视角 PSNR={nv_psnr:.2f} dB 过低（几何是 GT，只有补全区域会有误差）"
    for m in nv.values():
        assert m["mask_iou"] > 0.999


# ----------------------------------------------------------------------------
# 投影器：遮挡、朝向、边缘
# ----------------------------------------------------------------------------
def _two_quads():
    """两块都朝 +Z 的正方形：前面一块在 z=+0.2，后面一块在 z=−0.2（被前面完全挡住）。"""
    def quad(z, half):
        return np.array([[-half, -half, z], [half, -half, z], [half, half, z], [-half, half, z]])

    v = np.vstack([quad(0.2, 0.3), quad(-0.2, 0.2)])
    f = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])
    colors = np.vstack([np.tile([1.0, 0.0, 0.0], (4, 1)), np.tile([0.0, 0.0, 1.0], (4, 1))])
    return MeshData(v, f, vertex_colors=colors)


def test_projector_occlusion_and_facing():
    mesh = _two_quads()
    cam = make_camera(0.0, 0.0, "orthographic", 128, 128, ortho_scale=1.0, name="front")
    img = render_mesh(mesh, cam, "unlit", supersample=2, background=None)
    proj = MultiViewProjector(mesh, [ProjectionView("front", img, cam)])
    n_front = np.array([[0.0, 0.0, 1.0]])
    # 前面一块中心：可见，颜色为红
    c, w = proj.query(np.array([[0.0, 0.0, 0.2]]), n_front)
    assert w[0, 0] > 0.9, "正对相机、位于前景内部的表面点权重应接近 1"
    np.testing.assert_allclose(c[0, 0], [1, 0, 0], atol=0.02)
    # 后面一块中心：被遮挡，权重为 0
    c, w = proj.query(np.array([[0.0, 0.0, -0.2]]), n_front)
    assert w[0, 0] == 0.0, "被遮挡的表面点不应从该视图取色（遮挡检测失效）"
    # 法线背对相机：权重为 0
    c, w = proj.query(np.array([[0.0, 0.0, 0.2]]), -n_front)
    assert w[0, 0] == 0.0, "背对相机的表面点不应取色"
    # 掠射角：cos < cos_min 时不使用
    grazing = np.array([[1.0, 0.0, 0.05]])
    grazing /= np.linalg.norm(grazing)
    c, w = proj.query(np.array([[0.0, 0.0, 0.2]]), grazing)
    assert w[0, 0] == 0.0 and grazing[0, 2] < DEFAULT_PROJECTION["cos_min"]
    # 斜着的法线：权重按 cos^power 下降
    tilted = np.array([[np.sin(np.radians(40)), 0.0, np.cos(np.radians(40))]])
    c, w = proj.query(np.array([[0.0, 0.0, 0.2]]), tilted)
    assert w[0, 0] == pytest.approx(np.cos(np.radians(40)) ** DEFAULT_PROJECTION["cos_power"], rel=1e-3)
    # 画面之外 / 背景上的点：权重为 0
    c, w = proj.query(np.array([[0.45, 0.45, 0.2], [2.0, 0.0, 0.2]]), np.repeat(n_front, 2, axis=0))
    assert np.all(w == 0.0), "落在背景或画面之外的点不应取色"
    # 靠近轮廓边缘的点被降权（避免背景色渗入）
    c, w_edge = proj.query(np.array([[0.295, 0.0, 0.2]]), n_front)
    assert 0.0 < w_edge[0, 0] < 0.8, "距离轮廓边缘不足 edge_px（默认 3 像素）的样本应被降权"
    proj_no_edge = MultiViewProjector(mesh, [ProjectionView("front", img, cam)], {"edge_px": 0.0})
    c, w_no_edge = proj_no_edge.query(np.array([[0.295, 0.0, 0.2]]), n_front)
    assert w_no_edge[0, 0] == pytest.approx(1.0, abs=1e-6), "edge_px=0 时不做边缘降权"


def test_surface_coverage_of_two_quads():
    mesh = _two_quads()
    cam = make_camera(0.0, 0.0, "orthographic", 128, 128, ortho_scale=1.0, name="front")
    img = render_mesh(mesh, cam, "unlit", supersample=2, background=None)
    cov = surface_coverage(mesh, [ProjectionView("front", img, cam)], n_samples=20_000)
    area_front, area_back = 0.36, 0.16
    expect = area_front / (area_front + area_back)
    assert cov["visible_coverage"] == pytest.approx(expect, abs=0.03), "只有前面那块可见：覆盖率 ≈ 前块面积占比"
    assert cov["per_view_coverage"]["front"] == pytest.approx(cov["visible_coverage"])
    # 从背面看（相机在 −Z）：两块都背对相机，但 surface_coverage 对法线两种朝向取较大者（兼容绕向翻转的网格）
    cam_b = make_camera(180.0, 0.0, "orthographic", 128, 128, ortho_scale=1.0, name="back")
    img_b = render_mesh(mesh, cam_b, "unlit", supersample=2, background=None)
    cov_b = surface_coverage(mesh, [ProjectionView("back", img_b, cam_b)], n_samples=20_000)
    # 背面相机先看到后面那块（面积 0.16），前面那块只有超出后块的外圈可见
    assert cov_b["visible_coverage"] > 0.5


# ----------------------------------------------------------------------------
# 融合与补全
# ----------------------------------------------------------------------------
def test_fuse_colors_weighted_best_and_invisible():
    colors = np.array([[[1, 0, 0], [0, 0, 1]], [[1, 0, 0], [0, 0, 1]], [[1, 0, 0], [0, 0, 1]]], dtype=np.float32)
    weights = np.array([[0.75, 0.25], [0.0, 0.5], [0.0, 0.0]], dtype=np.float32)
    out, vis = fuse_colors(colors, weights, "weighted")
    np.testing.assert_allclose(out[0], [0.75, 0, 0.25], atol=1e-6)
    np.testing.assert_allclose(out[1], [0, 0, 1], atol=1e-6)
    assert vis.tolist() == [True, True, False], "所有视图权重都为 0 的样本应标记为不可见"
    out_b, vis_b = fuse_colors(colors, weights, "best")
    np.testing.assert_allclose(out_b[0], [1, 0, 0], atol=0)
    np.testing.assert_allclose(out_b[1], [0, 0, 1], atol=0)
    assert vis_b.tolist() == [True, True, False]
    sharp, _ = fuse_colors(colors, weights, "weighted", sharpness=8.0)
    assert sharp[0, 0] > 0.99, "sharpness 越大越接近 best"
    with pytest.raises(ValueError):
        fuse_colors(colors, weights, "median")


def test_fill_invisible_uses_nearest_visible_samples():
    pts = np.array([[0.0, 0, 0], [1.0, 0, 0], [0.1, 0, 0], [0.9, 0, 0]])
    colors = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, 0, 0], [0, 0, 0]], dtype=np.float32)
    visible = np.array([True, True, False, False])
    out = fill_invisible(pts, colors, visible, k=2)
    np.testing.assert_allclose(out[:2], colors[:2], atol=0, err_msg="可见样本不应被改动")
    assert out[2, 0] > 0.85 and out[3, 2] > 0.85, "不可见样本应取最近可见样本的颜色（距离反比加权）"
    np.testing.assert_allclose(out[2].sum(), 1.0, atol=1e-6)
    # 全可见 / 全不可见：原样返回
    assert fill_invisible(pts, colors, np.ones(4, bool)) is colors
    assert fill_invisible(pts, colors, np.zeros(4, bool)) is colors


def test_unwrap_preserves_geometry():
    from helpers.common import sphere_mesh

    sphere = sphere_mesh(0.5, 2)
    sphere.vertex_colors = np.abs(sphere.vertices) * 2
    uv_mesh, vmap = unwrap(sphere)
    assert uv_mesh.n_faces == sphere.n_faces
    assert vmap.shape == (uv_mesh.n_vertices,) and vmap.max() < sphere.n_vertices
    np.testing.assert_allclose(uv_mesh.vertices, sphere.vertices[vmap], atol=0)
    np.testing.assert_allclose(uv_mesh.vertex_colors, sphere.vertex_colors[vmap], atol=0)
    # 每个面对应的三个顶点位置不变（只是索引换了）
    np.testing.assert_allclose(np.sort(uv_mesh.face_areas()), np.sort(sphere.face_areas()), atol=1e-9)
    assert uv_mesh.uvs.min() >= 0 and uv_mesh.uvs.max() <= 1


def test_bake_and_vertex_functions_direct(test_mesh, ortho_views):
    views = _projection_views(ortho_views)
    geo = test_mesh.geometry_only()
    mesh, info, extras = bake_projected_texture(geo, views, texture_size=128, padding_px=4)
    assert info["padding_px"] == 4 and mesh.textures[0].shape == (128, 128, 3)
    assert info["params"]["blend"] == DEFAULT_PROJECTION["blend"]
    mesh_b, info_b, _ = bake_projected_texture(geo, views, texture_size=128, params={"blend": "best"})
    assert info_b["params"]["blend"] == "best"
    assert not np.array_equal(mesh.textures[0], mesh_b.textures[0]), "blend 参数应影响结果"
    vc, vinfo = project_vertex_colors(geo, views, {"cos_min": 0.5})
    vc0, vinfo0 = project_vertex_colors(geo, views)
    assert vinfo["vertex_visible_ratio"] < vinfo0["vertex_visible_ratio"], "cos_min 越大，可见顶点越少"
    # 输入网格不被修改
    assert geo.vertex_colors is None and geo.uvs is None
