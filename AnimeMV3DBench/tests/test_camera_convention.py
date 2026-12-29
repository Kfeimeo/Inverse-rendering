# -*- coding: utf-8 -*-
"""相机与坐标约定测试。

约定（见 docs/WORKER_PROTOCOL.md 第 1 节）：右手系、+Y 向上、角色正面朝 +Z（角色自身左手在 +X）；
方位角绕 +Y：0° 相机在 +Z（front），90° 在 +X，180° 在 −Z，270° 在 −X；c2w 为 OpenGL 约定
（相机 +X 右、+Y 上、看向 −Z）；默认 ``left_right_convention=camera``：left 相机在 −X（az=270°）。
"""
from __future__ import annotations

import importlib.util
import math

import numpy as np
import pytest

from animemv3d.geometry.cameras import (COMPARISON_VIEWS, VIEW_ORDER, Camera, camera_from_spec, look_at,
                                        make_camera, orbit_position, standard_cameras, turntable_cameras,
                                        view_azimuth)
from animemv3d.geometry.coordinates import (OPENCV_TO_OPENGL_CAM, OPENGL_TO_OPENCV_CAM,
                                            ZUP_FRONT_NEG_Y_TO_CANONICAL, axis_permutation,
                                            c2w_opencv_to_opengl, c2w_opengl_to_opencv, is_rotation,
                                            rotation_x, rotation_y, rotation_z, transform_normals,
                                            transform_points)

X, Y, Z = np.eye(3)


# ----------------------------------------------------------------------------
# front 相机
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("camera_type", ["orthographic", "perspective"])
def test_front_camera_on_plus_z_looking_at_origin(camera_type):
    cam = make_camera(view_azimuth("front"), 0.0, camera_type)
    pos = cam.position
    assert pos[2] > 0 and abs(pos[0]) < 1e-9 and abs(pos[1]) < 1e-9, f"front 相机应在 +Z 轴上，实际位置 {pos}"
    np.testing.assert_allclose(cam.forward, -Z, atol=1e-9, err_msg="front 相机应看向 −Z（朝原点）")
    # 沿视线前进 distance 正好到原点
    np.testing.assert_allclose(pos + cam.forward * cam.distance, 0.0, atol=1e-9, err_msg="相机光轴应穿过原点")
    # OpenGL 约定：相机 +X 右 = 世界 +X，相机 +Y 上 = 世界 +Y，相机 +Z（背向视线）= 世界 +Z
    np.testing.assert_allclose(cam.right, X, atol=1e-9, err_msg="front 相机的右方向应是世界 +X")
    np.testing.assert_allclose(cam.up, Y, atol=1e-9, err_msg="front 相机的上方向应是世界 +Y")
    np.testing.assert_allclose(cam.c2w[:3, 2], Z, atol=1e-9, err_msg="OpenGL 相机 +Z 轴应背向视线")


def test_orbit_position_formula_matches_protocol():
    """相机位置 = d * (sin(az)cos(el), sin(el), cos(az)cos(el))。"""
    for az, el, d in [(0, 0, 2.0), (90, 0, 3.0), (180, 0, 1.5), (270, 0, 2.5), (37, 25, 2.0), (200, -40, 4.0)]:
        a, e = math.radians(az), math.radians(el)
        expect = d * np.array([math.sin(a) * math.cos(e), math.sin(e), math.cos(a) * math.cos(e)])
        np.testing.assert_allclose(orbit_position(az, el, d), expect, atol=1e-12)
    assert orbit_position(0, 30, 1.0)[1] > 0, "俯仰角为正时相机应在上方（+Y）"


# ----------------------------------------------------------------------------
# 四个视图的方位角与相机位置
# ----------------------------------------------------------------------------
def test_four_view_azimuths_camera_convention():
    expect = {"front": 0.0, "right": 90.0, "back": 180.0, "left": 270.0}
    for name, az in expect.items():
        assert view_azimuth(name) == pytest.approx(az), f"默认约定下 {name} 的方位角应为 {az}"
        assert view_azimuth(name, "camera") == pytest.approx(az)


def test_four_view_camera_positions_camera_convention():
    cams = standard_cameras(VIEW_ORDER, convention="camera")
    d = cams["front"].distance
    expect = {"front": d * Z, "back": -d * Z, "left": -d * X, "right": d * X}
    for name, pos in expect.items():
        np.testing.assert_allclose(cams[name].position, pos, atol=1e-9,
                                   err_msg=f"camera 约定下 {name} 相机位置不对")
        np.testing.assert_allclose(cams[name].forward, -pos / d, atol=1e-9,
                                   err_msg=f"{name} 相机应朝向原点")
        assert cams[name].azimuth_deg == pytest.approx(view_azimuth(name))
        assert cams[name].name == name


def test_left_right_camera_vs_character_convention():
    # camera 约定：left 相机在 −X（az=270），right 相机在 +X（az=90）
    assert view_azimuth("left", "camera") == pytest.approx(270.0)
    assert view_azimuth("right", "camera") == pytest.approx(90.0)
    # character 约定：相反
    assert view_azimuth("left", "character") == pytest.approx(90.0)
    assert view_azimuth("right", "character") == pytest.approx(270.0)
    # front / back 不受约定影响
    for conv in ("camera", "character"):
        assert view_azimuth("front", conv) == pytest.approx(0.0)
        assert view_azimuth("back", conv) == pytest.approx(180.0)
    cam_c = standard_cameras(["left", "right"], convention="camera")
    chr_c = standard_cameras(["left", "right"], convention="character")
    assert cam_c["left"].position[0] < 0 < cam_c["right"].position[0], "camera 约定：left 相机在 −X"
    assert chr_c["left"].position[0] > 0 > chr_c["right"].position[0], "character 约定：left 相机在 +X"
    np.testing.assert_allclose(cam_c["left"].c2w, chr_c["right"].c2w, atol=1e-12)
    np.testing.assert_allclose(cam_c["right"].c2w, chr_c["left"].c2w, atol=1e-12)


def test_left_camera_sees_character_facing_right():
    """camera 约定下 left 相机在 −X：角色正面（+Z）应出现在画面右侧，right 相机中在画面左侧。"""
    cams = standard_cameras(["left", "right"], size=200)
    uv_l, _ = cams["left"].project(np.array([[0.0, 0.0, 0.3]]))
    uv_r, _ = cams["right"].project(np.array([[0.0, 0.0, 0.3]]))
    assert uv_l[0, 0] > 100, "left 视图中角色正面（+Z）应在图像右半边（角色面朝右）"
    assert uv_r[0, 0] < 100, "right 视图中角色正面（+Z）应在图像左半边（角色面朝左）"


def test_view_azimuth_invalid_inputs():
    with pytest.raises(KeyError):
        view_azimuth("top")
    with pytest.raises(ValueError):
        view_azimuth("left", "observer")


# ----------------------------------------------------------------------------
# 8 个对比视角
# ----------------------------------------------------------------------------
def test_view_azimuth_for_eight_comparison_views():
    assert COMPARISON_VIEWS == ["front", "front_left", "left", "back_left", "back", "back_right", "right",
                                "front_right"], "8 个对比视角的顺序应从 front 出发朝 left 方向依次转 45°"
    expect_camera = {"front": 0, "front_left": 315, "left": 270, "back_left": 225, "back": 180,
                     "back_right": 135, "right": 90, "front_right": 45}
    expect_character = {"front": 0, "front_left": 45, "left": 90, "back_left": 135, "back": 180,
                        "back_right": 225, "right": 270, "front_right": 315}
    for name in COMPARISON_VIEWS:
        assert view_azimuth(name, "camera") == pytest.approx(expect_camera[name]), f"camera 约定 {name}"
        assert view_azimuth(name, "character") == pytest.approx(expect_character[name]), f"character 约定 {name}"
        assert 0.0 <= view_azimuth(name) < 360.0
    # 两种约定互为镜像
    for name in COMPARISON_VIEWS:
        assert (view_azimuth(name, "camera") + view_azimuth(name, "character")) % 360.0 == pytest.approx(0.0)


def test_front_left_camera_is_between_front_and_left():
    cam = make_camera(view_azimuth("front_left"))
    assert cam.position[0] < 0 and cam.position[2] > 0, "front_left 相机应位于 −X、+Z 象限（camera 约定）"
    cam = make_camera(view_azimuth("back_right"))
    assert cam.position[0] > 0 and cam.position[2] < 0, "back_right 相机应位于 +X、−Z 象限（camera 约定）"


def test_turntable_starts_at_front_and_turns_toward_left():
    cams = turntable_cameras(8, size=64, convention="camera")
    assert len(cams) == 8
    az = [c.azimuth_deg for c in cams]
    np.testing.assert_allclose(az, [0, 315, 270, 225, 180, 135, 90, 45], atol=1e-9,
                               err_msg="转台应从正面出发朝 left 相机方向转，与对比矩阵列顺序一致")
    np.testing.assert_allclose(az, [view_azimuth(n) for n in COMPARISON_VIEWS], atol=1e-9)
    az_chr = [c.azimuth_deg for c in turntable_cameras(4, size=64, convention="character")]
    np.testing.assert_allclose(az_chr, [0, 90, 180, 270], atol=1e-9)


# ----------------------------------------------------------------------------
# c2w 合法性
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("camera_type", ["orthographic", "perspective"])
def test_c2w_is_valid_rotation(camera_type):
    for az in range(0, 360, 15):
        for el in (-90.0, -60.0, -20.0, 0.0, 25.0, 75.0, 90.0):
            cam = make_camera(az, el, camera_type)
            R = cam.c2w[:3, :3]
            assert is_rotation(cam.c2w), f"az={az} el={el}: c2w 的旋转部分不是合法旋转"
            np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-9)
            assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-9), "c2w 必须是右手系（det=+1）"
            np.testing.assert_allclose(cam.c2w[3], [0, 0, 0, 1], atol=0)
            # 朝向原点
            np.testing.assert_allclose(cam.forward, -cam.position / cam.distance, atol=1e-9)
            # w2c 是 c2w 的逆
            np.testing.assert_allclose(cam.w2c @ cam.c2w, np.eye(4), atol=1e-9)
            if abs(el) < 89:
                assert cam.up[1] > 0, "非正俯/仰视时相机上方向应有 +Y 分量"
                assert abs(cam.right[1]) < 1e-9, "相机右方向应保持水平（无 roll）"


def test_look_at_right_handed_axes():
    c2w = look_at(np.array([1.0, 2.0, 3.0]), np.array([0.0, 0.5, 0.0]), Y)
    r, u, b = c2w[:3, 0], c2w[:3, 1], c2w[:3, 2]
    np.testing.assert_allclose(np.cross(r, u), b, atol=1e-9, err_msg="right × up 应等于相机 +Z（右手系）")
    back = np.array([1.0, 1.5, 3.0])
    np.testing.assert_allclose(b, back / np.linalg.norm(back), atol=1e-9)


def test_is_rotation_rejects_non_rotations():
    assert is_rotation(rotation_y(33.0))
    assert not is_rotation(np.diag([2.0, 2.0, 2.0, 1.0])), "带缩放的矩阵不是旋转"
    mirror = np.diag([-1.0, 1.0, 1.0, 1.0])
    assert not is_rotation(mirror), "镜像默认不算旋转"
    assert is_rotation(mirror, allow_reflection=True)


def test_rotation_helpers_follow_right_hand_rule():
    np.testing.assert_allclose(transform_points(rotation_y(90), Z[None]), X[None], atol=1e-12,
                               err_msg="绕 +Y 转 90° 应把 +Z 转到 +X（与方位角定义一致）")
    np.testing.assert_allclose(transform_points(rotation_x(90), Y[None]), Z[None], atol=1e-12)
    np.testing.assert_allclose(transform_points(rotation_z(90), X[None]), Y[None], atol=1e-12)
    # 方位角 az 的相机位置 = Ry(az) 作用在 front 相机位置上
    for az in (0, 45, 90, 200, 270):
        np.testing.assert_allclose(transform_points(rotation_y(az), np.array([[0, 0, 2.0]]))[0],
                                   orbit_position(az, 0, 2.0), atol=1e-12)


# ----------------------------------------------------------------------------
# OpenGL ↔ OpenCV
# ----------------------------------------------------------------------------
def test_opengl_opencv_roundtrip():
    for az, el in [(0, 0), (90, 0), (123, 30), (270, -15)]:
        c2w = make_camera(az, el).c2w
        cv = c2w_opengl_to_opencv(c2w)
        np.testing.assert_allclose(c2w_opencv_to_opengl(cv), c2w, atol=1e-12, err_msg="OpenGL→OpenCV→OpenGL 应还原")
        np.testing.assert_allclose(c2w_opengl_to_opencv(c2w_opencv_to_opengl(cv)), cv, atol=1e-12)
        assert is_rotation(cv), "OpenCV 约定的 c2w 仍应是合法旋转"
        # 相机位置不变；OpenCV 相机 +Z 是视线方向、+Y 向下、+X 向右
        np.testing.assert_allclose(cv[:3, 3], c2w[:3, 3], atol=1e-12)
        np.testing.assert_allclose(cv[:3, 0], c2w[:3, 0], atol=1e-12, err_msg="两种约定的相机 +X 相同")
        np.testing.assert_allclose(cv[:3, 1], -c2w[:3, 1], atol=1e-12, err_msg="OpenCV 相机 +Y 向下")
        np.testing.assert_allclose(cv[:3, 2], -c2w[:3, 2], atol=1e-12, err_msg="OpenCV 相机 +Z 为视线方向")
    np.testing.assert_allclose(OPENCV_TO_OPENGL_CAM @ OPENGL_TO_OPENCV_CAM, np.eye(4), atol=0)


@pytest.mark.parametrize("camera_type", ["orthographic", "perspective"])
def test_camera_from_spec_opencv_convention_matches_opengl(camera_type):
    """cameras.json 用 OpenCV 约定给出 c2w 时，得到的相机应与 OpenGL 写法完全等价。"""
    ref = make_camera(40.0, 15.0, camera_type, 320, 240)
    base = {"type": camera_type, "width": 320, "height": 240, "K": ref.K.tolist()}
    gl = camera_from_spec({**base, "c2w": ref.c2w.tolist()}, {}, "v")
    cv = camera_from_spec({**base, "c2w": c2w_opengl_to_opencv(ref.c2w).tolist(), "c2w_convention": "opencv"}, {}, "v")
    w2c = camera_from_spec({**base, "w2c": np.linalg.inv(ref.c2w).tolist()}, {}, "v")
    pts = np.random.default_rng(0).uniform(-0.5, 0.5, (50, 3))
    uv_ref, d_ref = ref.project(pts)
    for cam, label in ((gl, "opengl"), (cv, "opencv"), (w2c, "w2c")):
        uv, d = cam.project(pts)
        np.testing.assert_allclose(uv, uv_ref, atol=1e-8, err_msg=f"{label} 写法的投影与参考相机不一致")
        np.testing.assert_allclose(d, d_ref, atol=1e-8)
        assert cam.azimuth_deg == pytest.approx(40.0, abs=1e-6), "应能从 c2w 反推出方位角"
        assert cam.elevation_deg == pytest.approx(15.0, abs=1e-6), "应能从 c2w 反推出俯仰角"


def test_camera_from_spec_default_azimuth_follows_convention():
    left_cam = camera_from_spec({}, {"left_right_convention": "camera"}, "left")
    left_chr = camera_from_spec({}, {"left_right_convention": "character"}, "left")
    assert left_cam.azimuth_deg == pytest.approx(270.0) and left_cam.position[0] < 0
    assert left_chr.azimuth_deg == pytest.approx(90.0) and left_chr.position[0] > 0
    # 显式给出方位角时不看视图名
    custom = camera_from_spec({"azimuth_deg": 45.0, "elevation_deg": 10.0}, {}, "left")
    assert custom.azimuth_deg == pytest.approx(45.0) and custom.elevation_deg == pytest.approx(10.0)


# ----------------------------------------------------------------------------
# 坐标轴置换
# ----------------------------------------------------------------------------
def test_axis_permutation():
    np.testing.assert_allclose(axis_permutation("+y", "+z"), np.eye(4), atol=0,
                               err_msg="已经是 canonical（+Y 上、正面 +Z）时应为单位阵")
    T = axis_permutation("+z", "-y")
    np.testing.assert_allclose(T, ZUP_FRONT_NEG_Y_TO_CANONICAL, atol=0, err_msg="Blender 风格（+Z 上、正面 −Y）")
    assert is_rotation(T)
    np.testing.assert_allclose(transform_points(T, np.array([[0, 0, 1.0]])), Y[None], atol=0, err_msg="源 up → +Y")
    np.testing.assert_allclose(transform_points(T, np.array([[0, -1.0, 0]])), Z[None], atol=0, err_msg="源 front → +Z")
    for up, front in [("+x", "+y"), ("-y", "+x"), ("+z", "+x"), ("-z", "-x"), ("+y", "-z")]:
        T = axis_permutation(up, front)
        assert is_rotation(T), f"axis_permutation({up},{front}) 应是右手旋转"
    with pytest.raises(ValueError):
        axis_permutation("+y", "-y")


def test_transform_normals_stay_unit_and_rotate():
    n = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    out = transform_normals(rotation_y(90), n)
    np.testing.assert_allclose(out, [[1, 0, 0], [0, 0, -1]], atol=1e-12)
    # 非均匀缩放下法线用逆转置，并重新单位化
    out = transform_normals(np.diag([2.0, 1.0, 1.0, 1.0]), np.array([[1.0, 1.0, 0.0]]) / math.sqrt(2))
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(out[0], np.array([0.5, 1.0, 0.0]) / np.linalg.norm([0.5, 1.0, 0.0]), atol=1e-12)


# ----------------------------------------------------------------------------
# 预处理生成的相机也遵守约定
# ----------------------------------------------------------------------------
def test_prepared_cameras_follow_default_convention(full_sample, small_config):
    from animemv3d.config import deep_merge, default_config

    prepared = full_sample.prepare(deep_merge(default_config(), small_config))
    cams = prepared.cameras
    assert cams["front"].position[2] > 0 and cams["back"].position[2] < 0
    assert cams["left"].position[0] < 0, "默认 camera 约定：left 相机在 −X"
    assert cams["right"].position[0] > 0, "默认 camera 约定：right 相机在 +X"
    for name, cam in cams.items():
        assert cam.azimuth_deg == pytest.approx(view_azimuth(name))
        assert is_rotation(cam.c2w)
        assert cam.is_orthographic
    # worker 协议里的 views 列表带的方位角与相机一致
    for v in prepared.worker_views("/nonexistent"):
        assert v["azimuth_deg"] == pytest.approx(view_azimuth(v["name"]))
        np.testing.assert_allclose(v["camera"]["c2w"], cams[v["name"]].c2w, atol=1e-12)


def test_prepared_cameras_character_convention(sample_factory, small_config):
    from animemv3d.config import deep_merge, default_config

    # 方式一：全局配置 camera.left_right_convention（输入目录的 cameras.json 没有指定约定时生效）
    s1 = sample_factory(drop_camera_keys=["left_right_convention"])
    cfg = deep_merge(deep_merge(default_config(), small_config), {"camera": {"left_right_convention": "character"}})
    cams = s1.prepare(cfg).cameras
    assert cams["left"].position[0] > 0 and cams["left"].azimuth_deg == pytest.approx(90.0)
    assert cams["right"].position[0] < 0 and cams["right"].azimuth_deg == pytest.approx(270.0)
    # 方式二：输入目录的 cameras.json 覆盖全局配置
    s2 = sample_factory(cameras_json={"left_right_convention": "character"})
    cams = s2.prepare(deep_merge(default_config(), small_config)).cameras
    assert cams["left"].position[0] > 0, "cameras.json 的 left_right_convention=character 应生效"
    assert cams["right"].position[0] < 0
    # 优先级：cameras.json（按输入）高于全局配置
    s3 = sample_factory(cameras_json={"left_right_convention": "camera"})
    cams = s3.prepare(cfg).cameras
    assert cams["left"].position[0] < 0, "输入目录 cameras.json 的约定应覆盖全局配置"


# ----------------------------------------------------------------------------
# worker 侧的 look-at 推导与主环境一致（协议两端约定相同）
# ----------------------------------------------------------------------------
def test_worker_canonical_lookat_matches_main_environment(project_root):
    path = project_root / "workers" / "lgm_worker.py"
    if not path.exists():
        pytest.skip("workers/lgm_worker.py 不存在")
    spec = importlib.util.spec_from_file_location("_pytest_lgm_worker_convention", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)          # 模块顶层只依赖标准库与 _common（不 import torch）
    if not hasattr(mod, "canonical_lookat_c2w"):
        pytest.skip("lgm_worker 没有 canonical_lookat_c2w（实现已变化）")
    for az, el in [(0, 0), (90, 0), (180, 0), (270, 0), (45, 20), (300, -30)]:
        ref = make_camera(az, el, "orthographic", distance=2.0)
        got = np.asarray(mod.canonical_lookat_c2w(az, el, 2.0))
        np.testing.assert_allclose(got, ref.c2w, atol=1e-9,
                                   err_msg=f"worker 与主环境对 (az={az}, el={el}) 的 c2w 定义不一致")


def test_camera_rejects_unknown_type():
    with pytest.raises(ValueError):
        make_camera(0.0, 0.0, "fisheye")
    with pytest.raises(ValueError):
        Camera(type="fisheye", c2w=np.eye(4), width=8, height=8, fx=1, fy=1, cx=4, cy=4)
