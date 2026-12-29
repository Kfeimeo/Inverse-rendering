# -*- coding: utf-8 -*-
"""程序生成的合成测试角色（不依赖任何模型权重或第三方素材）。

用途**仅限**：验证相机坐标、图片预处理、投影、Visual Hull、网格导出、渲染器与评价指标。
它不是任何深度学习模型的输出，也不会被用来冒充其它方法的结果。

几何特点（全部故意设计成**非对称**，便于发现正背/左右/上下弄反）：
- 正面（+Z）：黄色鼻子、两只颜色不同的眼睛、胸前白色徽章；
- 背面（−Z）：绿色背包、深色后发；
- 角色自身左侧（+X）：举起的手臂、红色蝴蝶结、红色鞋子；
- 角色自身右侧（−X）：垂下的手臂、蓝色鞋子；
- 独立小部件：头顶上方悬浮的星形饰品、与头部分离的蝴蝶结（各自是独立连通域）。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..geometry.cameras import COMPARISON_VIEWS, Camera, make_camera, standard_cameras, view_azimuth
from ..geometry.mesh import MeshData, normalize_mesh, save_mesh


def _part(mesh, color, T=None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    v = np.asarray(mesh.vertices, dtype=np.float64)
    if T is not None:
        v = v @ np.asarray(T)[:3, :3].T + np.asarray(T)[:3, 3]
    c = np.tile(np.asarray(color, dtype=np.float64), (len(v), 1))
    return v, np.asarray(mesh.faces, dtype=np.int64), c


def _translate(x, y, z) -> np.ndarray:
    T = np.eye(4)
    T[:3, 3] = [x, y, z]
    return T


def _scale(sx, sy, sz) -> np.ndarray:
    return np.diag([sx, sy, sz, 1.0])


def _rot_z(deg) -> np.ndarray:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])


def _rot_x(deg) -> np.ndarray:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1.0]])


def make_test_character(variant: int = 0) -> MeshData:
    """构造合成测试角色。返回已标准化（高度 1、包围盒居中、+Y 上、面朝 +Z）的顶点色网格。

    variant 改变比例与配色，用于批量数据集测试。
    """
    import trimesh
    from trimesh.creation import box, capsule, cone, cylinder, icosphere

    rng = np.random.default_rng(1000 + variant)
    k = 1.0 + 0.12 * variant                      # 头身比变化
    skin = np.array([1.0, 0.86, 0.74])
    hair = np.array([0.25, 0.18, 0.45]) if variant % 2 == 0 else np.array([0.75, 0.35, 0.15])
    cloth = np.array([0.20, 0.45, 0.85]) if variant % 2 == 0 else np.array([0.15, 0.6, 0.45])
    parts: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    # 注意：trimesh 的 capsule 以原点为中心、沿 Z 轴；cone 底面在 z=0、尖端在 +z。
    # 躯干（压扁的胶囊）与裙摆
    parts.append(_part(capsule(height=0.42, radius=0.17, count=[32, 32]), cloth,
                       _translate(0, 0.66, 0) @ _rot_x(90) @ _scale(1.0, 0.8, 1.0)))
    parts.append(_part(cone(radius=0.30, height=0.34, sections=48), cloth * 0.75,
                       _translate(0, 0.36, 0) @ _rot_x(-90)))
    # 头
    head_y = 1.16 * (1 + 0.03 * variant)
    parts.append(_part(icosphere(subdivisions=4, radius=0.24 * k), skin, _translate(0, head_y, 0)))
    # 后发：只覆盖后脑（−Z 一侧）
    parts.append(_part(icosphere(subdivisions=3, radius=0.255 * k), hair,
                       _translate(0, head_y + 0.02, -0.05) @ _scale(1.02, 1.0, 0.9)))
    # 侧马尾：只在角色自身右侧（−X）
    parts.append(_part(capsule(height=0.30, radius=0.05, count=[16, 16]), hair,
                       _translate(-0.29 * k, head_y - 0.14, -0.04) @ _rot_z(12) @ _rot_x(90)))
    # 鼻子（正面标记，黄色）与眼睛（左右颜色不同）
    parts.append(_part(cone(radius=0.035, height=0.09, sections=16), [1.0, 0.85, 0.1],
                       _translate(0, head_y - 0.03, 0.235 * k)))
    parts.append(_part(icosphere(subdivisions=2, radius=0.04), [0.9, 0.1, 0.5],     # 角色左眼（+X）洋红
                       _translate(0.09, head_y + 0.05, 0.215 * k)))
    parts.append(_part(icosphere(subdivisions=2, radius=0.04), [0.1, 0.75, 0.85],   # 角色右眼（−X）青色
                       _translate(-0.09, head_y + 0.05, 0.215 * k)))
    # 胸前徽章（正面，白色，偏向角色左侧）
    parts.append(_part(cylinder(radius=0.05, height=0.03, sections=24), [1.0, 1.0, 1.0],
                       _translate(0.05, 0.74, 0.135)))
    # 背包（背面，绿色）
    parts.append(_part(box(extents=[0.22, 0.26, 0.12]), [0.2, 0.7, 0.25], _translate(0, 0.68, -0.19)))
    # 手臂：左臂（+X）斜向上举起，右臂（−X）下垂
    arm = capsule(height=0.36, radius=0.045, count=[16, 16])
    up_dir = np.array([np.sin(np.radians(35)), np.cos(np.radians(35)), 0.0])
    sh_l = np.array([0.17, 0.90, 0.0]) + 0.20 * up_dir
    parts.append(_part(arm, skin, _translate(*sh_l) @ _rot_z(-35) @ _rot_x(-90)))
    dn_dir = np.array([-np.sin(np.radians(10)), -np.cos(np.radians(10)), 0.0])
    sh_r = np.array([-0.19, 0.88, 0.0]) + 0.20 * dn_dir
    parts.append(_part(arm, skin, _translate(*sh_r) @ _rot_z(-10) @ _rot_x(90)))
    # 腿与鞋：左脚（+X）红鞋，右脚（−X）蓝鞋；鞋尖朝正面
    leg = capsule(height=0.30, radius=0.055, count=[16, 16])
    for sx, shoe in ((0.09, [0.85, 0.15, 0.15]), (-0.09, [0.15, 0.25, 0.8])):
        parts.append(_part(leg, skin, _translate(sx, 0.225, 0) @ _rot_x(90)))
        parts.append(_part(box(extents=[0.10, 0.07, 0.20]), shoe, _translate(sx, 0.035, 0.04)))
    # 独立小部件 1：蝴蝶结（红色，头部左上方，与头部不相连）
    bow_c = np.array([0.34 * k, head_y + 0.20, 0.0])
    for sgn in (-1, 1):
        parts.append(_part(cone(radius=0.06, height=0.10, sections=12), [0.9, 0.1, 0.15],
                           _translate(*bow_c) @ _rot_z(90 * sgn) @ _rot_x(-90) @ _translate(0, 0, -0.10)))
    # 独立小部件 2：悬浮星形饰品（橙色，头顶前上方，完全分离）
    star = icosphere(subdivisions=1, radius=0.05)
    sv = np.asarray(star.vertices).copy()
    sv *= (1.0 + 0.6 * (np.arange(len(sv)) % 2))[:, None]      # 交替拉长顶点形成尖刺
    star = trimesh.Trimesh(sv, star.faces, process=False)
    parts.append(_part(star, [1.0, 0.55, 0.05], _translate(-0.10, head_y + 0.42 * k, 0.10)))

    V, F, C = [], [], []
    off = 0
    for v, f, c in parts:
        V.append(v)
        F.append(f + off)
        C.append(c)
        off += len(v)
    mesh = MeshData(np.concatenate(V), np.concatenate(F), vertex_colors=np.concatenate(C))
    # 衣服加横条纹，给纹理指标一些高频内容
    y = mesh.vertices[:, 1]
    is_cloth = np.all(np.isclose(mesh.vertex_colors, cloth), axis=1)
    stripe = (np.floor(y * 22) % 2 == 0) & is_cloth
    mesh.vertex_colors[stripe] = np.clip(cloth * 1.35 + 0.08, 0, 1)
    mesh, _ = normalize_mesh(mesh, target_height=1.0)
    mesh.metadata = {"synthetic": True, "variant": int(variant)}
    return mesh


def generate_test_dataset(
    inputs_dir,
    ground_truth_dir,
    variant: int = 0,
    size: int = 768,
    foreground_ratio: float = 0.8,
    camera_type: str = "orthographic",
    convention: str = "camera",
    fov_y_deg: float = 30.0,
    novel_elevations: Tuple[float, ...] = (25.0,),
    overwrite: bool = False,
    shading: str = "unlit",
) -> Dict[str, Any]:
    """生成合成测试数据：四视图输入 + 未见视角参考图 + ground_truth.glb。

    输入图故意不做完美对齐（每个视图有不同的平移与留白），用来检验预处理。
    shading："unlit" = 纯色平涂（默认）；"textured" = 带固定灯光的明暗（给单目法线模型提供明暗线索）。
    """
    from PIL import Image

    from ..rendering.renderer import render_mesh

    if shading not in ("unlit", "textured"):
        raise ValueError("shading 只能是 unlit 或 textured")
    inputs_dir, ground_truth_dir = Path(inputs_dir), Path(ground_truth_dir)
    marker = inputs_dir / "cameras.json"
    if marker.exists() and not overwrite:
        return json.loads(marker.read_text(encoding="utf-8"))
    inputs_dir.mkdir(parents=True, exist_ok=True)
    (ground_truth_dir / "novel_views").mkdir(parents=True, exist_ok=True)
    mesh = make_test_character(variant)
    ortho_scale = 1.0 / foreground_ratio

    # 1) 四个输入视图：透明背景 RGBA，unlit（设定图近似平涂）
    offsets = {"front": (0, 0), "back": (14, -9), "left": (-21, 6), "right": (9, 12)}
    for name in ("front", "back", "left", "right"):
        cam = make_camera(view_azimuth(name, convention), 0.0, camera_type, size, size, ortho_scale, fov_y_deg, name=name)
        img = render_mesh(mesh, cam, shading, supersample=3, background=None)
        dx, dy = offsets[name]
        img = np.roll(np.roll(img, dy, axis=0), dx, axis=1)       # 人为平移，模拟未对齐的设定图
        Image.fromarray(img).save(inputs_dir / f"{name}.png")

    # 2) 未见视角参考图（GT 渲染，unlit，白底）+ 相机
    novel: Dict[str, Camera] = {}
    for name in COMPARISON_VIEWS:
        if name in ("front", "back", "left", "right"):
            continue
        novel[name] = make_camera(view_azimuth(name, convention), 0.0, camera_type, 512, 512, ortho_scale, fov_y_deg, name=name)
    for el in novel_elevations:
        for name in ("front", "back_left"):
            n = f"{name}_el{int(el)}"
            novel[n] = make_camera(view_azimuth(name, convention), el, camera_type, 512, 512, ortho_scale, fov_y_deg, name=n)
    for name, cam in novel.items():
        img = render_mesh(mesh, cam, shading, supersample=3, background=None)
        Image.fromarray(img).save(ground_truth_dir / "novel_views" / f"{name}.png")
    with open(ground_truth_dir / "novel_views" / "cameras.json", "w", encoding="utf-8") as f:
        json.dump({k: c.to_dict() for k, c in novel.items()}, f, ensure_ascii=False, indent=2)

    # 3) GT 网格
    save_mesh(mesh, ground_truth_dir / "ground_truth.glb")
    meta = {
        "description": "程序生成的合成测试角色（仅用于验证框架，不是任何模型的输出）",
        "synthetic": True,
        "variant": int(variant),
        "shading": shading,
        "camera_type": camera_type,
        "left_right_convention": convention,
        "views": {},
    }
    with open(marker, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    with open(ground_truth_dir / "README.md", "w", encoding="utf-8") as f:
        f.write(
            "# 合成测试角色的 Ground Truth\n\n"
            "- `ground_truth.glb`：程序生成的 GT 网格（高度 1、包围盒居中、+Y 上、面朝 +Z）。\n"
            f"- `novel_views/`：GT 在未见视角下的 {shading} 渲染与对应相机。\n\n"
            "由 `animemv3d.utils.synthetic.generate_test_dataset` 生成，仅用于验证框架。\n"
        )
    return meta
