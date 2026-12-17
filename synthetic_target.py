"""synthetic_target -- 程序生成的非对称简化角色标靶（原创几何体，不含任何第三方素材）。

只做两件事：1) 生成参考图 / 遮罩 / 关键点 / 清单；2) 把真值写到 `truth/` 供**独立评估**。
重建代码 (charrecon.py) 只读取清单，从不读取 truth/ 或这里的网格。

标靶（归一化身高 = 1 个世界单位，脚底 y=0，头顶 y=1）：
头、躯干、裙摆、两条分开的腿（脚尖朝 +Z）、右臂(-X)上举、左臂(+X)下垂，
以及只在头部左上方(+X)佩戴的双叶蝴蝶结 —— 左右、前后都不对称。
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
import trimesh

from charrecon import Camera, SceneBundle, save_ply

HEAD_C, HEAD_R = np.array([0.0, 0.86, 0.0]), np.array([0.11, 0.14, 0.115])
BOW_ANCHOR = np.array([0.095, 0.972, 0.035])
BOW_WIDTH = 0.18
BOW_THICKNESS = 0.03


def _ellipsoid(c, r, sub=3):
    m = trimesh.creation.icosphere(subdivisions=sub, radius=1.0)
    m.apply_scale(r)
    m.apply_translation(c)
    return m


def _capsule(a, b, radius):
    a, b = np.asarray(a, float), np.asarray(b, float)
    h = np.linalg.norm(b - a)
    m = trimesh.creation.capsule(height=h, radius=radius, count=[16, 16])
    T = trimesh.geometry.align_vectors([0, 0, 1], (b - a) / h)
    m.apply_transform(T)
    m.apply_translation((a + b) / 2)
    return m


def _rot(axis, deg):
    return trimesh.transformations.rotation_matrix(np.radians(deg), axis)[:3, :3]


def bow_local():
    """蝴蝶结局部网格：原点 = 结心（锚点），+x 右叶方向，+y 上，+z 正面法线。"""
    hw = BOW_WIDTH / 4
    parts = [_ellipsoid([-hw, 0.004, 0], [hw, 0.034, BOW_THICKNESS / 2], 2),
             _ellipsoid([+hw, 0.004, 0], [hw, 0.034, BOW_THICKNESS / 2], 2),
             _ellipsoid([0, 0, 0], [0.02, 0.022, BOW_THICKNESS / 2 + 0.003], 2)]
    return trimesh.util.concatenate(parts)


def bow_true_matrix():
    R = _rot([0, 1, 0], 22.0) @ _rot([0, 0, 1], -24.0)      # 先绕 z 滚转，再绕 y 朝外偏
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, BOW_ANCHOR
    return M


def body_mesh():
    parts = [
        _ellipsoid(HEAD_C, HEAD_R),                                        # 头
        _ellipsoid([0, 0.585, 0], [0.095, 0.165, 0.065]),                  # 躯干
        _capsule([-0.052, 0.035, 0], [-0.052, 0.40, 0], 0.034),            # 右腿
        _capsule([0.052, 0.035, 0], [0.052, 0.40, 0], 0.034),              # 左腿
        _ellipsoid([-0.052, 0.022, 0.035], [0.034, 0.022, 0.07], 2),       # 右脚（朝 +Z）
        _ellipsoid([0.052, 0.022, 0.035], [0.034, 0.022, 0.07], 2),        # 左脚
        _capsule([-0.11, 0.69, 0], [-0.30, 0.82, 0.03], 0.028),            # 右臂上举 (-X)
        _capsule([0.11, 0.69, 0], [0.185, 0.44, 0.03], 0.028),             # 左臂下垂 (+X)
    ]
    # 裙摆：圆台（圆柱按高度线性收窄），腰 y=0.50 半径 0.09，下摆 y=0.34 半径 0.17，前后压扁
    skirt = trimesh.creation.cylinder(radius=1.0, height=1.0, sections=32)     # 轴沿 z, z∈[-0.5,0.5]
    v = skirt.vertices.copy()
    tt = v[:, 2] + 0.5                                                          # 0=下摆, 1=腰
    rad = 0.17 + (0.09 - 0.17) * tt
    skirt.vertices = np.stack([v[:, 0] * rad, 0.34 + 0.16 * tt, -v[:, 1] * rad * 0.8], -1)
    if skirt.volume < 0:
        skirt.invert()
    parts.append(skirt)
    return trimesh.util.concatenate(parts)


KEYPOINTS_3D = {
    "foot_sole": [0.0, 0.0, 0.0],
    "head_top": [0.0, 1.0, 0.0],
    "head_left": [0.11, 0.86, 0.0],      # 角色自己的左 (+X)
    "head_right": [-0.11, 0.86, 0.0],
    "shoulder_l": [0.11, 0.69, 0.0],
    "shoulder_r": [-0.11, 0.69, 0.0],
    "hip": [0.0, 0.42, 0.0],
    "hand_r_raised": [-0.30, 0.82, 0.03],   # 不对称测试标记：上举的右手
    "bow_anchor": BOW_ANCHOR.tolist(),
}


def view_specs(res_h: int, projection: str):
    W = int(round(res_h * 0.75))
    base = dict(target=(0.0, 0.5, 0.0), up=(0.0, 1.0, 0.0))
    specs = [("front", 0.0, "fit"), ("side_left", 90.0, "fit"), ("back", 180.0, "fit"),
             ("oblique45", 45.0, "holdout")]
    out = []
    for vid, az, use in specs:
        if projection == "orthographic":
            cam = Camera("orthographic", W, res_h, az, 0.0, ortho_height=1.2, **base)
        else:
            dist = 60.0
            cam = Camera("perspective", W, res_h, az, 0.0, distance=dist,
                         fov_y_deg=float(np.degrees(2 * np.arctan(1.2 / (2 * dist)))), **base)
        out.append((vid, use, cam))
    return out


def generate(out_dir, res_h=160, projection="orthographic", spp=64, seed=7, keypoint_jitter_px=0.8):
    """生成合成数据集，返回清单路径。"""
    out_dir = Path(out_dir)
    (out_dir / "views").mkdir(parents=True, exist_ok=True)
    (out_dir / "truth").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    body = body_mesh()
    bow = bow_local()
    M = bow_true_matrix()
    bow_w = bow.copy()
    bow_w.apply_transform(M)
    save_ply(out_dir / "truth" / "target_body.ply", body.vertices, body.faces)
    save_ply(out_dir / "truth" / "target_bow_world.ply", bow_w.vertices, bow_w.faces)

    full = SceneBundle([{"name": "body", "V": body.vertices, "F": body.faces, "rgb": (1, 0, 0)},
                        {"name": "bow", "V": bow_w.vertices, "F": bow_w.faces, "rgb": (1, 1, 0)}],
                       out_dir / "truth" / "_tmp")
    alone = SceneBundle([{"name": "bow", "V": bow_w.vertices, "F": bow_w.faces, "rgb": (1, 1, 0)}],
                        out_dir / "truth" / "_tmp_alone")
    views = []
    for vid, use, cam in view_specs(res_h, projection):
        img = np.clip(full.render_np(cam, spp, 1), 0, 1)
        cov, bowvis = img[..., 0], img[..., 1]
        bow_alone = np.clip(alone.render_np(cam, spp, 1)[..., 1], 0, 1)
        # 平涂色预览图（alpha = 覆盖率，保留软边缘）
        rgb = np.zeros(img.shape[:2] + (3,), np.float32)
        rgb[:] = (0.55, 0.62, 0.80)
        rgb[bowvis > 0.5] = (0.90, 0.25, 0.35)
        rgba = np.concatenate([rgb, cov[..., None]], -1)
        Image.fromarray((rgba * 255).round().astype(np.uint8), "RGBA").save(out_dir / "views" / f"{vid}.png")
        Image.fromarray((cov * 255).round().astype(np.uint8), "L").save(out_dir / "views" / f"{vid}_mask.png")
        # 部件三态遮罩：255 = 看得见的蝴蝶结；128 = 被身体遮挡、无法判断；0 = 确定不是
        tri = np.zeros(cov.shape, np.uint8)
        tri[(bow_alone > 0.5) & (bowvis <= 0.5)] = 128
        tri[bowvis > 0.5] = 255
        Image.fromarray(tri, "L").save(out_dir / "views" / f"{vid}_part_bow.png")
        kps = {}
        for name, P in KEYPOINTS_3D.items():
            uv, _ = cam.project(np.asarray(P, float))
            jit = rng.normal(0, keypoint_jitter_px, 2) if name == "bow_anchor" else 0.0   # 模拟手点误差
            kps[name] = [round(float(x), 2) for x in (uv[0] + jit)]
        views.append({"id": vid, "image": f"views/{vid}.png", "mask": f"views/{vid}_mask.png",
                      "projection": cam.projection, "use": use, "confidence": 1.0,
                      "camera": {k: v for k, v in cam.to_dict().items()
                                 if k not in ("projection", "mirrored")},
                      "part_masks": {"bow": f"views/{vid}_part_bow.png"},
                      "keypoints": kps})

    # 独立配饰图：自己的正交相机（局部坐标，正面）
    aw, ah, aoh = 144, 96, 0.14
    acam = Camera("orthographic", aw, ah, 0.0, 0.0, target=(0, 0, 0), ortho_height=aoh)
    sa = SceneBundle([{"name": "bow", "V": bow.vertices, "F": bow.faces, "rgb": (1, 1, 0)}],
                     out_dir / "truth" / "_tmp_standalone")
    a_img = np.clip(sa.render_np(acam, spp, 1)[..., 0], 0, 1)
    rgba = np.concatenate([np.broadcast_to(np.array([0.90, 0.25, 0.35], np.float32), a_img.shape + (3,)),
                           a_img[..., None]], -1)
    Image.fromarray((rgba * 255).round().astype(np.uint8), "RGBA").save(out_dir / "views" / "bow_standalone.png")
    Image.fromarray((a_img * 255).round().astype(np.uint8), "L").save(out_dir / "views" / "bow_standalone_mask.png")

    manifest = {
        "description": "程序生成的合成标靶（原创几何体）。",
        "units": "归一化身高：1 个世界单位 = 角色身高（无物理尺寸）",
        "world": {"bbox_min": [-0.45, -0.05, -0.25], "bbox_max": [0.45, 1.10, 0.25]},
        "views": views,
        "accessories": [{
            "name": "bow",
            "image": "views/bow_standalone.png",
            "mask": "views/bow_standalone_mask.png",
            "camera": {"ortho_height": aoh},
            "width_rel_head": round(BOW_WIDTH / (2 * HEAD_R[0]), 4),
            "thickness": BOW_THICKNESS,
            "anchor_px": [aw / 2, ah / 2],
            "anchor_keypoint": "bow_anchor",
            "placement": {
                # 用户给的粗略朝向（故意与真值差 20 多度，留给拟合去修正）
                "local_axes": {"x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1]},
                "anchor_hint": [0.09, 0.97, 0.03],
            },
        }],
    }
    mp = out_dir / "scene.json"
    mp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    truth = {"keypoints_3d": KEYPOINTS_3D, "bow_matrix_world_from_local": M.tolist(),
             "diagnostic_markers": [[0.30, 0.80, 0.10], [-0.20, 0.30, -0.12], [0.06, 0.10, 0.22],
                                    [-0.12, 0.95, 0.02]],
             "note": "仅供独立评估使用；重建代码不得读取本目录。"}
    (out_dir / "truth" / "truth.json").write_text(json.dumps(truth, indent=2, ensure_ascii=False), encoding="utf-8")
    for d in (out_dir / "truth").glob("_tmp*"):
        shutil.rmtree(d, ignore_errors=True)
    return mp
