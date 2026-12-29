# -*- coding: utf-8 -*-
"""网格标准化与读写测试：高度归一、包围盒居中、Y 轴向上保持、拓扑/UV/顶点色不变、
``raw_to_canonical`` 预旋转、GLB / OBJ / PLY 读写往返。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from animemv3d.geometry.coordinates import (ZUP_FRONT_NEG_Y_TO_CANONICAL, is_rotation, rotation_x, rotation_y,
                                            rotation_z)
from animemv3d.geometry.mesh import (MeshData, load_mesh, mesh_stats, normalization_transform, normalize_mesh,
                                     sample_surface, save_mesh)
from helpers.common import box_mesh, marker_vertices, mesh_volume, translation


def _similarity(scale, x, y, z):
    T = np.eye(4) * scale
    T[3, 3] = 1.0
    T[:3, 3] = [x, y, z]
    return T


def textured_quads(n_materials: int = 1) -> MeshData:
    """两块带 UV 的四边形（每块 2 个三角形）。``n_materials=2`` 时每块一张贴图。"""
    rng = np.random.default_rng(7)
    v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                  [0, 0, 1], [1, 0, 1], [1, 2, 1], [0, 2, 1]], dtype=np.float64)
    f = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.1, 0.2], [0.9, 0.2], [0.9, 0.8], [0.1, 0.8]], dtype=np.float64)
    texs = [rng.integers(0, 256, (16, 16, 3), dtype=np.uint8) for _ in range(n_materials)]
    fm = np.array([0, 0, 0, 0]) if n_materials == 1 else np.array([0, 0, 1, 1])
    return MeshData(v, f, uvs=uv, textures=texs, face_material=fm, base_colors=[np.ones(4)] * n_materials)


# ----------------------------------------------------------------------------
# 标准化
# ----------------------------------------------------------------------------
def test_normalize_height_one_and_centered(test_mesh):
    raw = test_mesh.transformed(_similarity(3.7, 12.0, -5.0, 2.5))       # 任意缩放 + 平移后的“模型原始输出”
    assert raw.bounds[1][1] - raw.bounds[0][1] == pytest.approx(3.7)
    out, T = normalize_mesh(raw, target_height=1.0)
    lo, hi = out.bounds
    assert (hi - lo)[1] == pytest.approx(1.0, abs=1e-9), "标准化后高度（Y 方向）应为 1"
    np.testing.assert_allclose((lo + hi) / 2, 0.0, atol=1e-9, err_msg="标准化后包围盒应居中")
    np.testing.assert_allclose(lo[1], -0.5, atol=1e-9)
    np.testing.assert_allclose(hi[1], 0.5, atol=1e-9)
    # 恢复出原来的测试角色
    np.testing.assert_allclose(out.vertices, test_mesh.vertices, atol=1e-9)
    # 变换是“各向同性缩放 + 平移”，没有旋转
    np.testing.assert_allclose(T[:3, :3], np.eye(3) / 3.7, atol=1e-12)
    np.testing.assert_allclose(T @ np.append(raw.vertices[5], 1.0), np.append(out.vertices[5], 1.0), atol=1e-9)
    # 原网格不被修改
    assert raw.bounds[1][1] - raw.bounds[0][1] == pytest.approx(3.7)


def test_normalize_keeps_y_up_and_orientation(test_mesh):
    raw = test_mesh.transformed(_similarity(0.31, 1.0, 2.0, 3.0))
    out, T = normalize_mesh(raw)
    assert T[1, 1] > 0, "标准化不应翻转 Y 轴"
    assert np.linalg.det(T[:3, :3]) > 0, "标准化不应引入镜像"
    assert int(np.argmax(out.vertices[:, 1])) == int(np.argmax(raw.vertices[:, 1])), "最高点仍是同一个顶点"
    # 非对称标记的方位保持：星形饰品在头顶上方，鼻子在 +Z，蝴蝶结在 +X
    cols = test_mesh.vertex_colors
    out_c = MeshData(out.vertices, out.faces, vertex_colors=cols)
    assert marker_vertices(out_c, "star")[:, 1].mean() > 0.4, "头顶的星形饰品应仍在上方（+Y）"
    assert marker_vertices(out_c, "nose")[:, 2].mean() > 0.1, "鼻子应仍朝 +Z"
    assert marker_vertices(out_c, "bow")[:, 0].mean() > 0.1, "蝴蝶结应仍在 +X"


def test_normalize_preserves_topology_uv_and_colors(test_mesh):
    raw = test_mesh.transformed(_similarity(2.0, 0.3, 0.2, 0.1))
    out, _ = normalize_mesh(raw)
    assert out.n_vertices == raw.n_vertices and out.n_faces == raw.n_faces, "标准化不应改变顶点数/面数"
    assert np.array_equal(out.faces, raw.faces), "标准化不应改变面的索引"
    np.testing.assert_allclose(out.vertex_colors, raw.vertex_colors, atol=0, err_msg="标准化不应改变顶点色")
    tex = textured_quads(2)
    out_t, _ = normalize_mesh(tex)
    assert out_t.n_vertices == tex.n_vertices and np.array_equal(out_t.faces, tex.faces)
    np.testing.assert_allclose(out_t.uvs, tex.uvs, atol=0, err_msg="标准化不应改变 UV")
    assert len(out_t.textures) == 2 and all(np.array_equal(a, b) for a, b in zip(out_t.textures, tex.textures))
    assert np.array_equal(out_t.face_material, tex.face_material)
    assert out_t.has_texture
    # 独立小部件（蝴蝶结、星形饰品等）全部保留
    assert mesh_stats(out)["connected_components"] == mesh_stats(test_mesh)["connected_components"] > 5


def test_normalize_modes_and_target_height():
    box = box_mesh((2.0, 1.0, 4.0)).transformed(translation(5, 5, 5))
    out, _ = normalize_mesh(box, target_height=1.0, mode="height")
    np.testing.assert_allclose(out.bounds[1] - out.bounds[0], [2.0, 1.0, 4.0], atol=1e-9, err_msg="height 模式按 Y 高度归一")
    out, _ = normalize_mesh(box, target_height=1.0, mode="max_extent")
    np.testing.assert_allclose(out.bounds[1] - out.bounds[0], [0.5, 0.25, 1.0], atol=1e-9, err_msg="max_extent 模式按最长边归一")
    out, T = normalize_mesh(box, target_height=2.5)
    assert (out.bounds[1] - out.bounds[0])[1] == pytest.approx(2.5)
    np.testing.assert_allclose((out.bounds[0] + out.bounds[1]) / 2, 0, atol=1e-9)
    np.testing.assert_allclose(T, normalization_transform(box, 2.5), atol=0)


def test_bounds_ignore_unreferenced_vertices():
    """包围盒只统计被面引用的顶点（模型输出里常带孤立顶点），否则标准化会被带偏。"""
    box = box_mesh((1.0, 2.0, 1.0))
    v = np.vstack([box.vertices, [[100.0, 100.0, 100.0]]])
    mesh = MeshData(v, box.faces)
    np.testing.assert_allclose(mesh.bounds, [[-0.5, -1, -0.5], [0.5, 1, 0.5]], atol=1e-12)
    out, _ = normalize_mesh(mesh)
    assert (out.bounds[1] - out.bounds[0])[1] == pytest.approx(1.0)
    assert out.n_vertices == mesh.n_vertices, "孤立顶点不应被删除"


# ----------------------------------------------------------------------------
# raw_to_canonical 预旋转
# ----------------------------------------------------------------------------
def test_pre_rotation_z_up_to_canonical(test_mesh):
    """把角色放进“+Z 向上、正面朝 −Y”的坐标系（Blender 风格），再用 raw_to_canonical 转回来。"""
    R = ZUP_FRONT_NEG_Y_TO_CANONICAL
    raw = test_mesh.transformed(np.linalg.inv(R) @ _similarity(1.9, 0.0, 0.0, 0.0)).transformed(translation(3, -2, 7))
    ext = raw.bounds[1] - raw.bounds[0]
    assert ext[2] == pytest.approx(1.9), "原始坐标里高度沿 Z"
    out, T = normalize_mesh(raw, target_height=1.0, pre_rotation=R)
    np.testing.assert_allclose(out.vertices, test_mesh.vertices, atol=1e-9, err_msg="预旋转 + 标准化应恢复 canonical 朝向")
    np.testing.assert_allclose(T[:3, :3], R[:3, :3] / 1.9, atol=1e-12, err_msg="变换的线性部分应为 缩放 × 预旋转")
    # 不给预旋转时：高度被错误地沿原始 Y 轴（实际是前后方向）归一
    wrong, _ = normalize_mesh(raw, target_height=1.0)
    assert (wrong.bounds[1] - wrong.bounds[0])[2] > 2.0, "没有预旋转时结果明显不同（证明预旋转确实生效）"


@pytest.mark.parametrize("R", [rotation_y(90), rotation_y(180), rotation_x(-90), rotation_z(90) @ rotation_y(30)])
def test_pre_rotation_general(test_mesh, R):
    assert is_rotation(R)
    raw = test_mesh.transformed(np.linalg.inv(R)).transformed(_similarity(0.5, 1, 2, 3))
    out, T = normalize_mesh(raw, pre_rotation=R)
    np.testing.assert_allclose(out.vertices, test_mesh.vertices, atol=1e-9)
    assert (out.bounds[1] - out.bounds[0])[1] == pytest.approx(1.0)


def test_mirror_transform_flips_winding():
    box = box_mesh((1.0, 2.0, 0.5))
    assert mesh_volume(box) > 0
    mirrored = box.transformed(np.diag([-1.0, 1.0, 1.0, 1.0]))
    assert mesh_volume(mirrored) == pytest.approx(mesh_volume(box)), "镜像变换后应翻转绕向，保持法线朝外"
    rotated = box.transformed(rotation_y(37.0))
    assert np.array_equal(rotated.faces, box.faces), "纯旋转不应改变绕向"
    # 法线随旋转一起转
    np.testing.assert_allclose(rotated.face_normals(), box.face_normals() @ rotation_y(37.0)[:3, :3].T, atol=1e-9)


# ----------------------------------------------------------------------------
# 读写往返
# ----------------------------------------------------------------------------
def test_glb_roundtrip_vertex_colors(test_mesh, tmp_path):
    p = save_mesh(test_mesh, tmp_path / "char.glb")
    back = load_mesh(p)
    assert back.n_vertices == test_mesh.n_vertices and back.n_faces == test_mesh.n_faces
    np.testing.assert_allclose(back.vertices, test_mesh.vertices, atol=1e-6, err_msg="GLB 顶点坐标（float32）往返误差过大")
    assert np.array_equal(back.faces, test_mesh.faces), "GLB 往返不应改变面索引 / 顶点顺序（不合并顶点）"
    assert back.has_vertex_colors and not back.has_texture
    np.testing.assert_allclose(back.vertex_colors, test_mesh.vertex_colors, atol=1.0 / 255 + 1e-6,
                               err_msg="GLB 顶点色往返误差应不超过 8-bit 量化")
    np.testing.assert_allclose(back.bounds, test_mesh.bounds, atol=1e-6)
    assert back.metadata["n_parts"] == 1
    assert mesh_stats(back)["connected_components"] == mesh_stats(test_mesh)["connected_components"], \
        "读取时不应删除小连通域"


def test_obj_roundtrip_geometry(test_mesh, tmp_path):
    p = save_mesh(test_mesh, tmp_path / "char.obj")
    back = load_mesh(p)
    assert back.n_vertices == test_mesh.n_vertices and back.n_faces == test_mesh.n_faces
    np.testing.assert_allclose(back.vertices, test_mesh.vertices, atol=1e-6)
    assert np.array_equal(back.faces, test_mesh.faces)
    assert not back.has_texture, "OBJ 只写几何"
    text = Path(p).read_text()
    assert "vn " not in text and "vt " not in text, "OBJ 导出不应包含法线/UV 行"


def test_ply_roundtrip_geometry_and_colors(test_mesh, tmp_path):
    p = save_mesh(test_mesh, tmp_path / "char.ply")
    back = load_mesh(p)
    assert back.n_vertices == test_mesh.n_vertices and np.array_equal(back.faces, test_mesh.faces)
    np.testing.assert_allclose(back.vertices, test_mesh.vertices, atol=1e-6)
    assert back.has_vertex_colors, "PLY 默认带顶点色"
    np.testing.assert_allclose(back.vertex_colors, test_mesh.vertex_colors, atol=1.0 / 255 + 1e-6)
    # with_visual=False：只有几何
    p2 = save_mesh(test_mesh, tmp_path / "geo.ply", with_visual=False)
    geo = load_mesh(p2)
    assert geo.n_faces == test_mesh.n_faces and not geo.has_vertex_colors and not geo.has_appearance
    # 带贴图但没有顶点色的网格写 PLY：只写几何，不报错
    p3 = save_mesh(textured_quads(1), tmp_path / "tex.ply")
    assert load_mesh(p3).n_faces == 4


def test_glb_roundtrip_single_texture(tmp_path):
    mesh = textured_quads(1)
    back = load_mesh(save_mesh(mesh, tmp_path / "tex.glb"))
    assert back.has_texture and back.n_faces == mesh.n_faces and back.n_vertices == mesh.n_vertices
    np.testing.assert_allclose(back.vertices, mesh.vertices, atol=1e-6)
    np.testing.assert_allclose(back.uvs, mesh.uvs, atol=1e-6, err_msg="UV（v 轴向上的约定）往返后应不变")
    assert len(back.textures) == 1
    assert np.array_equal(back.textures[0][..., :3], mesh.textures[0]), "贴图像素往返后应完全一致（PNG 无损）"
    assert np.array_equal(back.face_material, np.zeros(4, dtype=np.int64))
    # 渲染结果一致（UV 没有上下颠倒）
    from animemv3d.geometry.cameras import make_camera
    from animemv3d.rendering.renderer import render_mesh

    cam = make_camera(20, 15, "orthographic", 64, 64, ortho_scale=4.0, target=(0.5, 1.0, 0.5))
    a = render_mesh(mesh, cam, "unlit", supersample=1)
    b = render_mesh(back, cam, "unlit", supersample=1)
    assert np.abs(a.astype(int) - b.astype(int)).max() <= 1, "GLB 往返后贴图渲染结果应一致"


def test_glb_roundtrip_multi_material(tmp_path):
    mesh = textured_quads(2)
    back = load_mesh(save_mesh(mesh, tmp_path / "multi.glb"))
    assert back.metadata["n_parts"] == 2, "多材质网格应保存为两个部件"
    assert back.n_faces == 4 and back.n_vertices == 8
    assert len(back.textures) == 2 and sorted(np.unique(back.face_material).tolist()) == [0, 1]
    # 每个部件的贴图与原来对应的贴图一致
    for mi in (0, 1):
        faces = back.faces[back.face_material == mi]
        z = back.vertices[faces.reshape(-1), 2].mean()
        src = 0 if z < 0.5 else 1
        assert np.array_equal(back.textures[mi][..., :3], mesh.textures[src]), f"部件 {mi} 的贴图没有对应上"
    np.testing.assert_allclose(sorted(back.vertices[:, 1].tolist()), sorted(mesh.vertices[:, 1].tolist()), atol=1e-6)


def test_save_creates_parent_dirs_and_load_errors(tmp_path):
    p = save_mesh(box_mesh(), tmp_path / "a" / "b" / "box.obj")
    assert Path(p).exists()
    with pytest.raises(Exception):
        load_mesh(tmp_path / "missing.glb")


def test_mesh_stats_and_sampling(test_mesh):
    st = mesh_stats(box_mesh((1.0, 2.0, 3.0)))
    assert st["vertex_count"] == 8 and st["face_count"] == 12
    assert st["watertight"] is True and st["connected_components"] == 1
    assert st["surface_area"] == pytest.approx(2 * (2 + 3 + 6))
    np.testing.assert_allclose(st["bounds_max"], [0.5, 1.0, 1.5])
    pts, nrm, fid = sample_surface(test_mesh, 2000, seed=3)
    pts2, _, _ = sample_surface(test_mesh, 2000, seed=3)
    assert np.array_equal(pts, pts2), "固定种子的表面采样应可复现"
    assert not np.array_equal(pts, sample_surface(test_mesh, 2000, seed=4)[0])
    lo, hi = test_mesh.bounds
    assert np.all(pts >= lo - 1e-9) and np.all(pts <= hi + 1e-9)
    np.testing.assert_allclose(np.linalg.norm(nrm, axis=1), 1.0, atol=1e-6)
    assert fid.min() >= 0 and fid.max() < test_mesh.n_faces


def test_vertex_normals_welded_across_duplicate_vertices():
    """UV 接缝处被拆开的重复顶点：weld=True 时法线连续（灰模渲染不出现接缝）。"""
    box = box_mesh((1, 1, 1))
    v = box.vertices[box.faces.reshape(-1)]                     # 每个三角形独立顶点（全部拆开）
    soup = MeshData(v, np.arange(len(v)).reshape(-1, 3))
    welded = soup.vertex_normals(weld=True)
    flat = soup.vertex_normals(weld=False)
    corner = np.sign(v) / np.sqrt(3)
    np.testing.assert_allclose(np.abs(welded), np.abs(corner), atol=0.3, err_msg="焊接后的角点法线应沿对角方向")
    assert np.allclose(np.abs(flat).max(axis=1), 1.0), "不焊接时每个顶点的法线就是所在面的法线"
    assert soup.n_vertices == 36, "计算法线不改变网格本身"


# ----------------------------------------------------------------------------
# Pipeline 层：外部网格导入 + raw_to_canonical
# ----------------------------------------------------------------------------
def test_import_mesh_standardizes_with_raw_to_canonical(full_sample, small_config, test_mesh, tmp_path):
    """把 Z-up、任意尺度的网格通过 runner.import_mesh(raw_to_canonical=...) 导入：
    标准化结果应高度为 1、居中、朝向正确，且保留拓扑与顶点色；原始文件保留在 raw/。"""
    from animemv3d.runner import BenchmarkRunner

    R = ZUP_FRONT_NEG_Y_TO_CANONICAL
    raw = test_mesh.transformed(np.linalg.inv(R) @ _similarity(2.4, 0, 0, 0)).transformed(translation(1, 2, 3))
    raw_path = save_mesh(raw, tmp_path / "external_zup.glb")
    runner = BenchmarkRunner(methods=[], config=small_config)
    res = runner.import_mesh("pytest_external_zup", raw_path, full_sample, display_name="外部网格（测试）",
                             raw_to_canonical=R)
    assert res.status == "success", res.error_message
    assert res.display_name == "外部网格（测试）"
    geo = load_mesh(res.mesh_path)
    lo, hi = geo.bounds
    assert (hi - lo)[1] == pytest.approx(1.0, abs=1e-5), "标准化后高度应为 1"
    np.testing.assert_allclose((lo + hi) / 2, 0.0, atol=1e-5, err_msg="标准化后包围盒应居中")
    assert geo.n_vertices == test_mesh.n_vertices and geo.n_faces == test_mesh.n_faces, "标准化不应改变顶点数/面数"
    np.testing.assert_allclose(geo.vertices, test_mesh.vertices, atol=1e-5, err_msg="应恢复 canonical 朝向")
    native = load_mesh(res.textured_mesh_path)
    assert native.has_vertex_colors
    np.testing.assert_allclose(native.vertex_colors, test_mesh.vertex_colors, atol=2.0 / 255 + 1e-6,
                               err_msg="原始顶点色应保留")
    std = json.loads((Path(res.output_dir) / "standardization.json").read_text(encoding="utf-8"))
    np.testing.assert_allclose(std["raw_to_canonical_rotation"], R, atol=1e-12)
    T = np.array(std["raw_to_standard"])
    np.testing.assert_allclose(T[:3, :3], R[:3, :3] / 2.4, atol=1e-6)
    assert std["orientation_check"]["canonical_is_best"] is True, "朝向检查应认为 canonical 朝向与输入轮廓最吻合"
    assert std["output_in_world_frame"] is False and std["target_height"] == 1.0
    # 原始输出原样保留
    assert Path(res.raw_textured_mesh_path).samefile(raw_path)
    assert res.metadata["imported"] is True
    # GT 自己和自己比：几何指标应接近完美（框架自检，不是任何模型的结果）
    assert res.metrics["geo_fscore@0.05"] == pytest.approx(1.0, abs=1e-3)
    assert res.metrics["in_mask_iou"] > 0.97


def test_wrong_orientation_is_detected(full_sample, small_config, test_mesh, tmp_path):
    """网格朝向错了 180° 且没有给 raw_to_canonical：auto_orient=warn 只记录，apply 会纠正。"""
    from animemv3d.config import deep_merge
    from animemv3d.runner import BenchmarkRunner

    flipped = test_mesh.transformed(rotation_y(180.0))
    runner = BenchmarkRunner(methods=[], config=small_config)
    res = runner.import_mesh("pytest_flipped_warn", flipped, full_sample)
    assert res.status == "success", res.error_message
    std = json.loads((Path(res.output_dir) / "standardization.json").read_text(encoding="utf-8"))
    oc = std["orientation_check"]
    assert set(oc["iou_by_yaw_deg"]) == {"0", "90", "180", "270"}
    # 转 180° 后各视图轮廓变成镜像；测试角色左右不对称，所以能被输入轮廓检测出来
    assert oc["best_yaw_deg"] == 180 and oc["canonical_is_best"] is False, f"朝向检查应发现模型转了 180°: {oc}"
    assert "applied_yaw_deg" not in oc, "auto_orient=warn 只警告，不应修改朝向"
    np.testing.assert_allclose(load_mesh(res.mesh_path).vertices, flipped.vertices, atol=1e-5,
                               err_msg="warn 模式下网格应保持模型给出的朝向")
    assert "朝向可能有误" in Path(res.log_path).read_text(encoding="utf-8"), "日志里应有朝向警告"
    runner2 = BenchmarkRunner(methods=[], config=deep_merge(small_config, {"standardize": {"auto_orient": "apply"}}))
    sideways = test_mesh.transformed(rotation_y(90.0))
    res2 = runner2.import_mesh("pytest_sideways_apply", sideways, full_sample)
    assert res2.status == "success", res2.error_message
    std2 = json.loads((Path(res2.output_dir) / "standardization.json").read_text(encoding="utf-8"))
    oc2 = std2["orientation_check"]
    assert oc2["canonical_is_best"] is False, "侧着放的模型应被检测为朝向有误"
    assert oc2["applied_yaw_deg"] == 270, "apply 模式应绕 Y 轴再转 270°（= −90°）纠正"
    fixed = load_mesh(res2.mesh_path)
    ext = fixed.bounds[1] - fixed.bounds[0]
    gt_ext = test_mesh.bounds[1] - test_mesh.bounds[0]
    np.testing.assert_allclose(ext, gt_ext, atol=1e-4, err_msg="纠正后包围盒尺寸应与 canonical 朝向一致")
    np.testing.assert_allclose(fixed.vertices, test_mesh.vertices, atol=1e-4, err_msg="纠正后应恢复 canonical 朝向")
