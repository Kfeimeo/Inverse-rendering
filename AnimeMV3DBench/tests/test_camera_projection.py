# -*- coding: utf-8 -*-
"""相机投影 / 反投影测试，以及用**非对称**合成测试角色验证左右、前后没有弄反。

像素约定：u 向右、v 向下，像素中心在 (i+0.5, j+0.5)；深度沿视线方向为正。
"""
from __future__ import annotations

import json

import numpy as np
import pytest
from scipy import ndimage

from animemv3d.geometry.cameras import Camera, make_camera, standard_cameras, view_azimuth
from animemv3d.geometry.coordinates import rotation_y
from animemv3d.rendering.renderer import render_mesh, render_silhouette
from helpers.common import MARKER_COLORS, color_mask, marker_vertices, translation

CAMERA_TYPES = ["orthographic", "perspective"]


def _random_points(n=200, seed=0, half=0.5):
    return np.random.default_rng(seed).uniform(-half, half, (n, 3))


# ----------------------------------------------------------------------------
# project / unproject 往返
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("camera_type", CAMERA_TYPES)
def test_project_unproject_roundtrip(camera_type):
    pts = _random_points()
    for az, el in [(0, 0), (90, 0), (180, 0), (270, 0), (33, 20), (251, -35)]:
        cam = make_camera(az, el, camera_type, 320, 240)
        uv, depth = cam.project(pts)
        assert uv.shape == (len(pts), 2) and depth.shape == (len(pts),)
        assert np.all(depth > 0), "相机前方的点深度应为正"
        back = cam.unproject(uv, depth)
        np.testing.assert_allclose(back, pts, atol=1e-9,
                                   err_msg=f"{camera_type} az={az} el={el}: unproject(project(x)) != x")
        # 反方向：像素 + 深度 → 世界 → 像素
        uv2, d2 = cam.project(cam.unproject(uv, depth))
        np.testing.assert_allclose(uv2, uv, atol=1e-8)
        np.testing.assert_allclose(d2, depth, atol=1e-9)


@pytest.mark.parametrize("camera_type", CAMERA_TYPES)
def test_pixel_axes_u_right_v_down(camera_type):
    cam = make_camera(0.0, 0.0, camera_type, 200, 200)       # front 相机：右 = +X，上 = +Y
    uv, depth = cam.project(np.array([[0, 0, 0], [0.2, 0, 0], [-0.2, 0, 0], [0, 0.2, 0], [0, -0.2, 0.0]]))
    np.testing.assert_allclose(uv[0], [100, 100], atol=1e-9, err_msg="原点应投影到图像中心")
    assert uv[1, 0] > 100 > uv[2, 0], "世界 +X（front 相机的右方）应投影到图像右侧（u 增大）"
    assert uv[3, 1] < 100 < uv[4, 1], "世界 +Y（上方）应投影到图像上方（v 减小）"
    assert depth[0] == pytest.approx(cam.distance), "原点的深度应等于相机到原点的距离"
    _, d = cam.project(np.array([[0, 0, 0.3], [0, 0, -0.3]]))
    assert d[0] < d[1], "更靠近相机（+Z）的点深度应更小"


def test_orthographic_projection_is_depth_independent_and_perspective_is_not():
    p_near, p_far = np.array([[0.2, 0.3, 0.4]]), np.array([[0.2, 0.3, -0.4]])
    ortho = make_camera(0, 0, "orthographic", 256, 256)
    persp = make_camera(0, 0, "perspective", 256, 256)
    np.testing.assert_allclose(ortho.project(p_near)[0], ortho.project(p_far)[0], atol=1e-9,
                               err_msg="正交投影的像素坐标不应随深度变化")
    u_near, u_far = persp.project(p_near)[0][0, 0], persp.project(p_far)[0][0, 0]
    assert u_near - 128 > u_far - 128 > 0, "透视投影下近处的点应离图像中心更远（近大远小）"


def test_perspective_default_distance_matches_orthographic_scale_at_origin():
    """透视相机默认距离 = (ortho_scale/2)/tan(fov/2)：过原点、垂直于视线的平面上投影大小与正交一致。"""
    for az in (0, 90, 215):
        ortho = make_camera(az, 0, "orthographic", 256, 256, ortho_scale=1.25)
        persp = make_camera(az, 0, "perspective", 256, 256, ortho_scale=1.25, fov_y_deg=30.0)
        pts = np.array([[0, 0.5, 0], [0, -0.5, 0], [0, 0.31, 0]])
        np.testing.assert_allclose(persp.project(pts)[0], ortho.project(pts)[0], atol=1e-8)
        assert persp.fov_y_deg == pytest.approx(30.0)
        assert ortho.ortho_scale == pytest.approx(1.25)
        assert persp.ortho_scale is None and ortho.fov_y_deg is None


def test_ortho_scale_is_world_height_of_image():
    cam = make_camera(0, 0, "orthographic", 300, 200, ortho_scale=2.0)
    uv, _ = cam.project(np.array([[0, 1.0, 0], [0, -1.0, 0], [1.5, 0, 0], [-1.5, 0, 0]]))
    np.testing.assert_allclose(uv[0], [150, 0], atol=1e-9, err_msg="y=+ortho_scale/2 应落在图像上边缘")
    np.testing.assert_allclose(uv[1], [150, 200], atol=1e-9, err_msg="y=−ortho_scale/2 应落在图像下边缘")
    np.testing.assert_allclose(uv[2], [300, 100], atol=1e-9, err_msg="宽度 = ortho_scale × width/height")
    np.testing.assert_allclose(uv[3], [0, 100], atol=1e-9)


@pytest.mark.parametrize("camera_type", CAMERA_TYPES)
def test_pixel_rays_consistent_with_projection(camera_type):
    cam = make_camera(70, 15, camera_type, 48, 32)
    origins, dirs = cam.pixel_rays()
    assert origins.shape == (32, 48, 3) and dirs.shape == (32, 48, 3)
    np.testing.assert_allclose(np.linalg.norm(dirs, axis=-1), 1.0, atol=1e-9)
    t = 2.0
    pts = (origins + t * dirs).reshape(-1, 3)
    uv, depth = cam.project(pts)
    us, vs = np.meshgrid(np.arange(48) + 0.5, np.arange(32) + 0.5)
    np.testing.assert_allclose(uv[:, 0], us.ravel(), atol=1e-7, err_msg="光线上的点应投影回它所属像素的中心")
    np.testing.assert_allclose(uv[:, 1], vs.ravel(), atol=1e-7)
    assert np.all(depth > 0)
    # view_dirs_to：从表面点指向相机，与光线方向相反
    vd = cam.view_dirs_to(pts)
    np.testing.assert_allclose(vd, -dirs.reshape(-1, 3), atol=1e-7)


# ----------------------------------------------------------------------------
# 相机变换
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("camera_type", CAMERA_TYPES)
def test_with_image_affine_and_resized(camera_type):
    cam = make_camera(120, 10, camera_type, 400, 300)
    pts = _random_points(50, 1)
    uv, depth = cam.project(pts)
    s, tx, ty = 0.37, 21.5, -8.25
    cam2 = cam.with_image_affine(s, tx, ty, 256, 256)
    uv2, depth2 = cam2.project(pts)
    np.testing.assert_allclose(uv2, uv * s + [tx, ty], atol=1e-9,
                               err_msg="图像做 u'=s·u+tx, v'=s·v+ty 后，新相机的投影应同步变化")
    np.testing.assert_allclose(depth2, depth, atol=1e-12)
    assert (cam2.width, cam2.height) == (256, 256)
    np.testing.assert_allclose(cam2.c2w, cam.c2w, atol=0, err_msg="图像仿射不应改变外参")
    cam3 = cam.resized(200, 150)
    np.testing.assert_allclose(cam3.project(pts)[0], uv * 0.5, atol=1e-9)
    assert (cam3.width, cam3.height) == (200, 150)
    # 原相机不被修改
    assert (cam.width, cam.height) == (400, 300)


@pytest.mark.parametrize("camera_type", CAMERA_TYPES)
def test_transformed_camera_equivalent_to_transforming_world(camera_type):
    cam = make_camera(30, 0, camera_type, 128, 128)
    T = rotation_y(50.0) @ translation(0.1, -0.2, 0.05)
    pts = _random_points(30, 2)
    pts_t = pts @ T[:3, :3].T + T[:3, 3]
    uv, d = cam.project(pts)
    uv_t, d_t = cam.transformed(T).project(pts_t)
    np.testing.assert_allclose(uv_t, uv, atol=1e-9, err_msg="世界与相机一起做刚体变换，投影应不变")
    np.testing.assert_allclose(d_t, d, atol=1e-9)


# ----------------------------------------------------------------------------
# 序列化
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("camera_type", CAMERA_TYPES)
def test_camera_dict_roundtrip(camera_type):
    cam = make_camera(view_azimuth("left"), 12.5, camera_type, 640, 480, ortho_scale=1.3, fov_y_deg=35.0, name="left")
    d = cam.to_dict()
    d2 = json.loads(json.dumps(d))                     # 必须能直接写进 request.json
    back = Camera.from_dict(d2)
    assert back.type == cam.type and back.name == "left"
    assert (back.width, back.height) == (640, 480)
    for attr in ("fx", "fy", "cx", "cy", "near", "far", "azimuth_deg", "elevation_deg"):
        assert getattr(back, attr) == pytest.approx(getattr(cam, attr), abs=1e-12), f"{attr} 往返后不一致"
    np.testing.assert_allclose(back.c2w, cam.c2w, atol=1e-12)
    pts = _random_points(40, 3)
    np.testing.assert_allclose(back.project(pts)[0], cam.project(pts)[0], atol=1e-9)
    # 协议字段齐全
    for key in ("type", "width", "height", "c2w", "K", "ortho_scale", "fov_y_deg", "distance"):
        assert key in d, f"Camera.to_dict 缺少协议字段 {key}"
    np.testing.assert_allclose(d["K"], [[cam.fx, 0, cam.cx], [0, cam.fy, cam.cy], [0, 0, 1]], atol=1e-12)
    assert d["distance"] == pytest.approx(cam.distance)
    if camera_type == "orthographic":
        assert d["ortho_scale"] == pytest.approx(1.3) and d["fov_y_deg"] is None
    else:
        assert d["fov_y_deg"] == pytest.approx(35.0) and d["ortho_scale"] is None
    # 再序列化一次，数值字段保持一致
    d3 = back.to_dict()
    assert set(d3) == set(d)
    for key in ("ortho_scale", "fov_y_deg", "distance", "near", "far"):
        assert d3[key] == pytest.approx(d[key], abs=1e-9), f"二次序列化后 {key} 不一致"
    np.testing.assert_allclose(d3["K"], d["K"], atol=1e-9)
    np.testing.assert_allclose(d3["c2w"], d["c2w"], atol=1e-12)


# ----------------------------------------------------------------------------
# 非对称测试角色：左右 / 前后
# ----------------------------------------------------------------------------
def test_character_markers_are_where_the_docstring_says(test_mesh):
    """先确认合成角色本身：左侧标记在 +X、右侧标记在 −X、正面标记在 +Z、背面标记在 −Z。"""
    assert marker_vertices(test_mesh, "bow")[:, 0].min() > 0, "红色蝴蝶结应在角色自身左侧（+X）"
    assert marker_vertices(test_mesh, "red_shoe")[:, 0].mean() > marker_vertices(test_mesh, "blue_shoe")[:, 0].mean()
    assert marker_vertices(test_mesh, "left_eye")[:, 0].mean() > marker_vertices(test_mesh, "right_eye")[:, 0].mean()
    assert marker_vertices(test_mesh, "nose")[:, 2].max() > 0.15, "鼻子应在正面（+Z）"
    assert marker_vertices(test_mesh, "backpack")[:, 2].min() < -0.1, "背包应在背面（−Z）"
    lo, hi = test_mesh.bounds
    np.testing.assert_allclose(hi - lo, [hi[0] - lo[0], 1.0, hi[2] - lo[2]], atol=1e-9, err_msg="测试角色高度应为 1")
    np.testing.assert_allclose((lo + hi) / 2, 0.0, atol=1e-9, err_msg="测试角色包围盒应居中")


@pytest.mark.parametrize("camera_type", CAMERA_TYPES)
def test_character_left_marker_projects_to_right_half_in_front_view(test_mesh, camera_type):
    """角色左侧（+X）的标记：front 视图在图像右半边，back 视图在图像左半边。"""
    S = 256
    cams = standard_cameras(["front", "back"], camera_type, S, 1.0 / 0.8)
    for marker in ("bow", "left_eye", "red_shoe"):
        pts = marker_vertices(test_mesh, marker)
        uv_f, _ = cams["front"].project(pts)
        uv_b, _ = cams["back"].project(pts)
        ref_f = cams["front"].project(marker_vertices(test_mesh, {"bow": "star", "left_eye": "right_eye",
                                                                  "red_shoe": "blue_shoe"}[marker]))[0]
        ref_b = cams["back"].project(marker_vertices(test_mesh, {"bow": "star", "left_eye": "right_eye",
                                                                 "red_shoe": "blue_shoe"}[marker]))[0]
        assert uv_f[:, 0].mean() > ref_f[:, 0].mean(), f"front 视图：{marker}（角色左侧）应在其右侧对应物的右边"
        assert uv_b[:, 0].mean() < ref_b[:, 0].mean(), f"back 视图：{marker}（角色左侧）应在其右侧对应物的左边"
    bow = marker_vertices(test_mesh, "bow")
    assert np.all(cams["front"].project(bow)[0][:, 0] > S / 2), "front 视图：蝴蝶结（+X）应全部在图像右半边"
    assert np.all(cams["back"].project(bow)[0][:, 0] < S / 2), "back 视图：蝴蝶结（+X）应全部在图像左半边"


@pytest.mark.parametrize("which", ["ortho", "persp"])
def test_rendered_markers_left_right_front_back(test_mesh, ortho_views, persp_views, which):
    """在真正渲染出来的图像里按颜色找标记，验证左右/前后与约定一致。"""
    views = ortho_views if which == "ortho" else persp_views
    S = views["front"][0].shape[1]

    def centroid_u(name, marker):
        m = color_mask(views[name][0], MARKER_COLORS[marker], tol=0.1)
        assert m.sum() >= 4, f"{name} 视图里应能看到 {marker}"
        return float(np.nonzero(m)[1].mean())

    # 左右：蝴蝶结在角色自身左侧（+X）
    assert centroid_u("front", "bow") > S / 2, "front 视图：角色左侧的蝴蝶结应在图像右半边"
    assert centroid_u("back", "bow") < S / 2, "back 视图：角色左侧的蝴蝶结应在图像左半边"
    assert centroid_u("front", "left_eye") > centroid_u("front", "right_eye"), "front 视图：角色左眼应在右眼的右边"
    # 前后：鼻子只在 front 可见，背包只在 back 可见
    nose_back = color_mask(views["back"][0], MARKER_COLORS["nose"], tol=0.1).sum()
    pack_front = color_mask(views["front"][0], MARKER_COLORS["backpack"], tol=0.1).sum()
    assert color_mask(views["front"][0], MARKER_COLORS["nose"], tol=0.1).sum() > 0, "front 视图应能看到鼻子"
    assert color_mask(views["back"][0], MARKER_COLORS["backpack"], tol=0.1).sum() > 0, "back 视图应能看到背包"
    assert nose_back == 0, "back 视图不应看到鼻子（正面标记）"
    assert pack_front == 0, "front 视图不应看到背包（背面标记）"
    # 侧视图：left 相机在 −X，角色面朝画面右侧 → 鼻子在右半边、背包在左半边；right 视图相反
    assert centroid_u("left", "nose") > S / 2 > centroid_u("left", "backpack"), "left 视图中角色应面朝右"
    assert centroid_u("right", "nose") < S / 2 < centroid_u("right", "backpack"), "right 视图中角色应面朝左"
    # 上下：悬浮的星形饰品在头顶上方 → 位于图像上部
    star = color_mask(views["front"][0], MARKER_COLORS["star"], tol=0.1)
    assert np.nonzero(star)[0].mean() < S * 0.3, "星形饰品应在图像上部（v 小）"


def test_left_and_right_views_are_not_copies(test_mesh, ortho_views):
    """left / right 视图既不是彼此的拷贝，也不是彼此的镜像（颜色上）。"""
    left, right = ortho_views["left"][0], ortho_views["right"][0]
    assert left.shape == right.shape
    assert not np.array_equal(left, right), "left 与 right 视图不应完全相同"
    a_l, a_r = left[..., 3] > 127, right[..., 3] > 127
    iou_direct = (a_l & a_r).sum() / (a_l | a_r).sum()
    assert iou_direct < 0.95, f"left 与 right 的轮廓不应几乎相同（IoU={iou_direct:.3f}）"
    # 正交投影下，相对两个方向的轮廓互为水平镜像（几何一致性检查）
    a_rm = a_r[:, ::-1]
    iou_mirror = (a_l & a_rm).sum() / (a_l | a_rm).sum()
    assert iou_mirror > 0.98, f"正交相机下 left 轮廓应等于 right 轮廓的水平镜像（IoU={iou_mirror:.3f}）"
    # 但颜色内容不同：镜像后的 right 也不等于 left（两侧手臂、马尾、蝴蝶结不同）
    both = a_l & a_rm
    diff = np.abs(left[..., :3].astype(np.float32) - right[:, ::-1, :3].astype(np.float32)).max(axis=2)
    assert (diff[both] > 60).mean() > 0.03, "left 与镜像后的 right 颜色内容应有明显差别（角色不对称）"
    # front 与 back 同理
    front, back = ortho_views["front"][0], ortho_views["back"][0]
    assert not np.array_equal(front, back)
    diff = np.abs(front[..., :3].astype(np.float32) - back[:, ::-1, :3].astype(np.float32)).max(axis=2)
    both = (front[..., 3] > 127) & (back[:, ::-1, 3] > 127)
    assert (diff[both] > 60).mean() > 0.05, "front 与镜像后的 back 颜色内容应有明显差别"


def test_dataset_input_views_are_distinct(dataset_inputs):
    """合成数据集里的四张输入图互不相同（没有用复制的图冒充别的视角）。"""
    from PIL import Image

    imgs = {n: np.asarray(Image.open(dataset_inputs / f"{n}.png")) for n in ("front", "back", "left", "right")}
    names = list(imgs)
    for i in range(4):
        for j in range(i + 1, 4):
            assert not np.array_equal(imgs[names[i]], imgs[names[j]]), f"{names[i]} 与 {names[j]} 不应相同"
        assert imgs[names[i]].shape[2] == 4 and imgs[names[i]][..., 3].min() == 0, "输入图应是带透明背景的 RGBA"


# ----------------------------------------------------------------------------
# 渲染轮廓与投影点一致
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("camera_type", CAMERA_TYPES)
@pytest.mark.parametrize("view", ["front", "back", "left", "right", "front_left"])
def test_rendered_silhouette_matches_projected_points(test_mesh, camera_type, view):
    S = 256
    cam = make_camera(view_azimuth(view), 0.0, camera_type, S, S, ortho_scale=1.0 / 0.8, name=view)
    sil = render_silhouette(test_mesh, cam, 1) > 0.5
    assert sil.any()
    # 1) 所有顶点的投影都落在轮廓内。光栅化按像素中心采样，位于凸角 / 细尖上的顶点
    #    所在像素可能没被覆盖，因此允许少量顶点有 1~3 像素的离散化误差。
    uv, depth = cam.project(test_mesh.vertices)
    assert np.all(depth > 0)
    xi = np.clip(np.floor(uv[:, 0]).astype(int), 0, S - 1)
    yi = np.clip(np.floor(uv[:, 1]).astype(int), 0, S - 1)
    dist = ndimage.distance_transform_edt(~sil)[yi, xi]       # 顶点所在像素到最近前景像素的距离
    assert dist.max() <= 3.0, f"有顶点投影到离渲染轮廓 {dist.max():.2f} 像素之外（相机投影与光栅化不一致）"
    assert (dist <= 1.0).mean() > 0.99, f"只有 {(dist <= 1.0).mean():.4f} 的顶点投影落在轮廓 1 像素以内"
    assert (dist == 0).mean() > 0.9, "绝大多数顶点应直接投影在前景像素上"
    # 2) 轮廓的包围盒 = 投影点的包围盒（±1 像素）
    ys, xs = np.nonzero(sil)
    assert abs(xs.min() - uv[:, 0].min()) <= 1.0 and abs(xs.max() + 1 - uv[:, 0].max()) <= 1.0, "轮廓左右边界与投影不一致"
    assert abs(ys.min() - uv[:, 1].min()) <= 1.0 and abs(ys.max() + 1 - uv[:, 1].max()) <= 1.0, "轮廓上下边界与投影不一致"
    # 3) 轮廓内的像素反投影回去，应落在网格包围盒内
    from animemv3d.rendering.renderer import render_depth_raw

    dmap, fg = render_depth_raw(test_mesh, cam)
    assert np.array_equal(fg, sil), "render_depth_raw 的前景应与 silhouette 模式一致"
    ys, xs = np.nonzero(fg)
    world = cam.unproject(np.stack([xs + 0.5, ys + 0.5], 1), dmap[fg])
    lo, hi = test_mesh.bounds
    assert np.all(world >= lo - 1e-3) and np.all(world <= hi + 1e-3), "前景像素反投影到了网格包围盒之外"


def test_silhouette_height_matches_character_height(test_mesh):
    """高度为 1 的角色在 ortho_scale=1.25 的 256 画布中应占约 204.8 像素高。"""
    cam = make_camera(0, 0, "orthographic", 256, 256, ortho_scale=1.25)
    sil = render_silhouette(test_mesh, cam, 1) > 0.5
    ys = np.nonzero(sil.any(axis=1))[0]
    assert abs((ys[-1] + 1 - ys[0]) - 256 / 1.25) <= 1.5
    assert abs((ys[0] + ys[-1] + 1) / 2 - 128) <= 1.0, "包围盒居中的角色轮廓应上下居中"
