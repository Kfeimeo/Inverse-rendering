# -*- coding: utf-8 -*-
"""Pixal3D 官方多视图模型（Pipeline ID: ``pixal3d_mv``）Worker 适配器。

运行方式（由主环境以 Pixal3D 独立环境的解释器启动）::

    envs/pixal3d/bin/python workers/pixal3d_worker.py --input request.json --output response.json

设计原则
--------
1. **只调用官方代码，不重写任何网络或推理逻辑。** 官方多视图入口是
   ``third_party/Pixal3D/inference_mv.py``（commit f7cf3842）。其 ``run_inference``（269-348 行）
   把“加载模型 → 读视图 → 采样 → 导出 GLB”写在同一个函数里，既不返回原始几何，也不暴露
   GLB 导出参数。因此本适配器 **import 官方模块里的函数**（``init_pipeline`` / ``make_rembg`` /
   ``load_views`` / ``check_main_view``），并按 ``run_inference`` 的原顺序逐行复现其余调用
   （``pipeline.run_mv`` → ``o_voxel.postprocess.to_glb`` → ``apply_transform(rot)`` → ``export``），
   每一步都在注释里标了对应的官方行号。
2. **只用多视图权重。** ``pipeline_mv.json`` 指向 ``ckpts/*_mv`` 的四个去噪网络；加载前后都会
   校验（配置名、权重文件名后缀、pipeline 类名、特征提取器类名），不满足直接报错，绝不退回单图模型。
3. **相机如实记录。** 官方投影（``project_points_to_image_batch``）只有针孔透视，没有正交分支。
   基准的正交设定图用可配置的长焦透视近似，``metadata.camera_model_used`` 写
   ``perspective_approx``。
4. 坐标约定、``raw_to_canonical`` 的推导见 ``docs/adapters/pixal3d_mv.md``。

本文件在没有 GPU 的机器上只做过静态验证（py_compile + 相机数学的 numpy 数值核对），
**没有做过真实推理**。
"""
from __future__ import annotations

import importlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

# 官方 inference_mv.py:36-37 在模块顶层设置这两个环境变量（直接赋值，不是 setdefault）。
# _common.run_worker 在调用 main() 之前就会触碰 CUDA（设随机种子、重置显存统计），
# 而 PYTORCH_CUDA_ALLOC_CONF 只在分配器首次初始化时读取一次，所以必须在这里提前设置，
# 才能和官方脚本使用同一套显存分配器配置。
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common  # noqa: E402
from _common import Timer, UnsupportedInput, log, stage  # noqa: E402

ADAPTER_VERSION = "1.0.0"

# 适配器对照阅读的官方 commit；运行时若仓库 HEAD 不一致，会在 metadata.notes 里给出警告。
OFFICIAL_COMMIT = "f7cf38429b0bd264f1995f0f8743a88b1c728b94"

OFFICIAL_ENTRY = (
    "inference_mv.py::init_pipeline + make_rembg + load_views + check_main_view → "
    "Pixal3DMVImageTo3DPipeline.run_mv → o_voxel.postprocess.to_glb → apply_transform(rot) → export"
    "（按 run_inference 292-347 行的原顺序调用）"
)

# ----------------------------------------------------------------------------
# 坐标系常量（推导见 docs/adapters/pixal3d_mv.md 第 4 节）
# ----------------------------------------------------------------------------
# canonical 世界（+Y 上、正面朝 +Z）→ 官方 transforms.json 世界（Blender：+Z 上、正面相机在 −Y）。
#   p_blender = M · p_canonical，即 (x, y, z) → (x, −z, y)。
# 依据：官方示例 assets/mv_images/example/transforms.json 的 frame0 = [[1,0,0,0],[0,0,-1,-d],[0,1,0,0]]，
#       恰好等于 M · I（相机在 canonical 的 (0,0,d)）；它也正是 ProjGrid 里的 rotation_matrix
#       （image_conditioned_proj.py:162-166）。
M_CANONICAL_TO_BLENDER = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, -1.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
]

# o_voxel.postprocess.to_glb 在返回前对顶点做的轴变换 (x, y, z) → (x, z, −y)。
# 依据：microsoft/TRELLIS.2 的 o-voxel/o_voxel/postprocess.py
#       “vertices_np[:, 1], vertices_np[:, 2] = vertices_np[:, 2], -vertices_np[:, 1]”。
# 这是按 TRELLIS.2 main 分支源码核对的，未能核对实际安装的 wheel，运行时有包围盒自检（_frame_check）。
S_TO_GLB = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, -1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
]

# 官方导出前施加的旋转，逐字抄自 inference_mv.py:338-343。
OFFICIAL_ROT = [
    [-1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, -1.0, 0.0],
    [0.0, -1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
]

# 只下载多视图推理需要的文件（约 24 GB），不下载单图去噪网络（另外约 22 GB）。
# 文件名来自 HF 仓库 TencentARC/Pixal3D 的 pipeline_mv.json。
MV_ALLOW_PATTERNS = [
    "pipeline_mv.json",
    "LICENSE",
    "NOTICE",
    "ckpts/ss_flow_img_dit_1_3B_64_bf16_mv.json",
    "ckpts/ss_flow_img_dit_1_3B_64_bf16_mv.safetensors",
    "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16_mv.json",
    "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16_mv.safetensors",
    "ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16_mv.json",
    "ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16_mv.safetensors",
    "ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16_mv.json",
    "ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16_mv.safetensors",
    "ckpts/ss_dec_conv3d_16l8_fp16.json",
    "ckpts/ss_dec_conv3d_16l8_fp16.safetensors",
    "ckpts/shape_dec_next_dc_f16c32_fp16.json",
    "ckpts/shape_dec_next_dc_f16c32_fp16.safetensors",
    "ckpts/tex_dec_next_dc_f16c32_fp16.json",
    "ckpts/tex_dec_next_dc_f16c32_fp16.safetensors",
]

# pipeline_mv.json 里必须指向 *_mv 权重的四个去噪网络。
MV_FLOW_MODEL_KEYS = [
    "sparse_structure_flow_model",
    "shape_slat_flow_model_512",
    "shape_slat_flow_model_1024",
    "tex_slat_flow_model_1024",
]

# 官方支持的注意力后端（pixal3d/modules/sparse/config.py:24）→ 需要能 import 的模块。
ATTN_BACKEND_MODULES = {
    "flash_attn": "flash_attn",
    "flash_attn_3": "flash_attn_interface",
    "flash_attn_4": "flash_attn.cute",
    "xformers": "xformers.ops",
    "sdpa": None,
}

# ----------------------------------------------------------------------------
# 参数默认值（与 configs/pixal3d_mv.yaml 的 params 一一对应）
# ----------------------------------------------------------------------------
DEFAULT_PARAMS: Dict[str, Any] = {
    # ---- 权重 ----
    "hf_repo": "TencentARC/Pixal3D",
    "hf_revision": "b0cb2e1b794cab9aa0ac38a95d794a4d9337437f",
    "config_file": "pipeline_mv.json",          # inference_mv.py:52 CONFIG_FILE
    "model_path": None,                          # 非空时直接用这个本地目录，不走 HF 缓存
    "dinov3_revision": "3c276edd87d6f6e569ff0c4400e086807d0f3881",  # None = 不固定（官方行为）
    # ---- 官方命令行参数 ----
    "resolution": -1,                            # --resolution：-1 = 低显存 1024 / 否则 1536
    "attn_backend": "flash_attn",                # 环境变量 ATTN_BACKEND 的官方默认值
    # ---- run_inference 的采样参数（inference_mv.py:274-286 的默认值）----
    "ss_guidance_strength": 7.5,
    "ss_guidance_rescale": 0.7,
    "ss_sampling_steps": 12,
    "ss_rescale_t": 5.0,
    "shape_slat_guidance_strength": 7.5,
    "shape_slat_guidance_rescale": 0.5,
    "shape_slat_sampling_steps": 12,
    "shape_slat_rescale_t": 3.0,
    "tex_slat_guidance_strength": 1.0,
    "tex_slat_guidance_rescale": 0.0,
    "tex_slat_sampling_steps": 12,
    "tex_slat_rescale_t": 3.0,
    "max_num_tokens": 49152,
    # ---- GLB 导出（inference_mv.py:330-336、347 写死的值）----
    "decimation_target": 1000000,
    "texture_size": 4096,
    "remesh": True,
    "remesh_band": 1,
    "remesh_project": 0,
    "export_webp": True,
    # ---- 适配器自己的参数 ----
    "ortho_approx_fov_deg": 10.0,                # 正交输入的长焦透视近似视场角
    "mesh_scale": "auto",                        # "auto" 或正数；官方示例为 1.0
    "main_view": "auto",                         # "auto" 或视图名；frame 0 = 官方的主视图
    "skip_rembg_load_if_alpha": True,            # 视图都自带 alpha 时不加载 RMBG-2.0
    "also_export_png_glb": True,                 # 额外导出一份 PNG 贴图的 GLB（兼容性）
    "save_raw_mesh": True,
}


# ----------------------------------------------------------------------------
# 参数
# ----------------------------------------------------------------------------
def _merge_params(req: Dict[str, Any], notes: List[str]) -> Dict[str, Any]:
    params = dict(DEFAULT_PARAMS)
    for key, value in (req.get("params") or {}).items():
        if key not in DEFAULT_PARAMS:
            notes.append(f"忽略未知参数 params.{key}={value!r}")
            continue
        params[key] = value
    if params["attn_backend"] not in ATTN_BACKEND_MODULES:
        raise ValueError(
            f"params.attn_backend={params['attn_backend']!r} 不在官方支持的列表里："
            f"{sorted(ATTN_BACKEND_MODULES)}"
        )
    if int(params["resolution"]) not in (-1, 1024, 1536):
        # 官方 run() 只接受 '1024_cascade' / '1536_cascade'（pixal3d_image_to_3d.py:644-656）。
        raise ValueError(f"params.resolution 只能是 -1、1024 或 1536，收到 {params['resolution']!r}")
    fov = float(params["ortho_approx_fov_deg"])
    if not 0.0 < fov < 120.0:
        raise ValueError(f"params.ortho_approx_fov_deg 必须在 (0, 120) 内，收到 {fov}")
    return params


# ----------------------------------------------------------------------------
# 相机：canonical（协议）→ 官方 transforms.json
# ----------------------------------------------------------------------------
def _look_at_c2w(azimuth_deg: float, elevation_deg: float, distance: float):
    """按协议第 1 节由方位角/仰角构造 canonical 世界下的 OpenGL c2w（看向原点，上方向 +Y）。"""
    import numpy as np

    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    pos = distance * np.array(
        [math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)], dtype=np.float64
    )
    z_axis = pos / np.linalg.norm(pos)          # 相机 +Z 指向身后，即从原点指向相机
    x_axis = np.cross(np.array([0.0, 1.0, 0.0]), z_axis)
    norm = np.linalg.norm(x_axis)
    if norm < 1e-6:
        raise UnsupportedInput(
            "仰角为 ±90° 时无法由 azimuth/elevation 唯一确定相机朝向，请在 camera.c2w 中显式给出"
        )
    x_axis = x_axis / norm
    y_axis = np.cross(z_axis, x_axis)
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = x_axis, y_axis, z_axis, pos
    return c2w


def _resolve_camera(view: Dict[str, Any], params: Dict[str, Any], notes: List[str]) -> Dict[str, Any]:
    """把一个视图的相机整理成“官方模型能表达的针孔相机”（仍在 canonical 世界里）。

    返回字段：
        c2w                canonical 世界、OpenGL 约定的 4×4（正交输入时平移已换成长焦近似的位置）
        fov_rad            水平视场角（官方 camera_angle_x；输入是正方形，所以水平 = 垂直）
        camera_model       "perspective_approx"（正交输入）或 "perspective"
        image_world_size   过世界原点、垂直于光轴的平面上，整幅画面对应的世界长度
    """
    import numpy as np

    name = str(view.get("name", "?"))
    cam = view.get("camera") or {}
    az = float(view.get("azimuth_deg", 0.0))
    el = float(view.get("elevation_deg", 0.0))
    cam_type = str(cam.get("type", "orthographic")).lower()

    width, height = cam.get("width"), cam.get("height")
    if width is not None and height is not None and int(width) != int(height):
        # 官方 to_cond_tensor 直接 resize 到 (S, S)，投影也只用一个焦距（inference_mv.py:182、
        # image_conditioned_proj.py:85-97），非正方形画面会被压扁。
        raise UnsupportedInput(
            f"视图 {name}: Pixal3D 只支持正方形画面，收到 {width}x{height}（请先在预处理里补成正方形）"
        )

    # ---- 外参 ----
    if cam.get("c2w") is not None:
        c2w = np.array(cam["c2w"], dtype=np.float64)
        if c2w.shape != (4, 4):
            raise ValueError(f"视图 {name}: camera.c2w 必须是 4×4，收到形状 {c2w.shape}")
        rot = c2w[:3, :3]
        if not np.allclose(rot @ rot.T, np.eye(3), atol=1e-3) or np.linalg.det(rot) < 0:
            raise ValueError(f"视图 {name}: camera.c2w 的 3×3 部分不是纯旋转（官方 transform_matrix 不支持缩放/镜像）")
        u, _, vt = np.linalg.svd(rot)            # 重新正交化，消除数值噪声
        c2w = c2w.copy()
        c2w[:3, :3] = u @ vt
        c2w[3, :] = [0.0, 0.0, 0.0, 1.0]
        extrinsic_source = "camera.c2w"
        # 与 azimuth/elevation 做一致性检查（只警告，以 c2w 为准，这样才能支持任意用户相机）。
        expected = np.array(
            [math.sin(math.radians(az)) * math.cos(math.radians(el)),
             math.sin(math.radians(el)),
             math.cos(math.radians(az)) * math.cos(math.radians(el))]
        )
        cos_angle = float(np.clip(np.dot(c2w[:3, 2], expected), -1.0, 1.0))
        deviation = math.degrees(math.acos(cos_angle))
        if deviation > 1.0:
            notes.append(
                f"视图 {name}: camera.c2w 的朝向与 azimuth/elevation=({az:g}°, {el:g}°) 相差 {deviation:.2f}°，以 c2w 为准"
            )
    else:
        c2w = _look_at_c2w(az, el, float(cam.get("distance") or 2.5))
        extrinsic_source = "azimuth_deg/elevation_deg"

    z_axis = c2w[:3, 2]
    trans = c2w[:3, 3]

    # ---- 内参 ----
    if cam_type == "orthographic":
        ortho_scale = cam.get("ortho_scale")
        if not ortho_scale or float(ortho_scale) <= 0:
            raise ValueError(f"视图 {name}: 正交相机缺少 camera.ortho_scale")
        ortho_scale = float(ortho_scale)
        fov = math.radians(float(params["ortho_approx_fov_deg"]))
        # 让过原点的平面上透视与正交的成像大小一致：distance = (ortho_scale / 2) / tan(fov / 2)。
        distance = (ortho_scale / 2.0) / math.tan(fov / 2.0)
        # 正交相机沿光轴的位置没有意义；只保留光轴本身（pivot = 光轴上离世界原点最近的点，
        # 相机看向原点时 pivot 就是原点），再沿光轴后退 distance。
        pivot = trans - z_axis * float(np.dot(z_axis, trans))
        c2w = c2w.copy()
        c2w[:3, 3] = pivot + z_axis * distance
        camera_model = "perspective_approx"
        image_world_size = ortho_scale
    elif cam_type == "perspective":
        fov_y_deg = cam.get("fov_y_deg")
        intr = cam.get("K")
        if fov_y_deg:
            fov = math.radians(float(fov_y_deg))   # 正方形画面：水平视场角 = 垂直视场角
        elif intr is not None and height:
            fov = 2.0 * math.atan(float(height) / (2.0 * float(intr[1][1])))
        else:
            raise ValueError(f"视图 {name}: 透视相机需要 camera.fov_y_deg 或 camera.K")
        if intr is not None and width and height:
            fx, fy = float(intr[0][0]), float(intr[1][1])
            cx, cy = float(intr[0][2]), float(intr[1][2])
            if abs(fx - fy) > 1e-3 * max(fx, fy):
                raise UnsupportedInput(f"视图 {name}: 官方投影假设方形像素（fx == fy），收到 fx={fx}, fy={fy}")
            off = max(abs(cx - float(width) / 2.0), abs(cy - float(height) / 2.0))
            if off > 0.02 * float(width):
                raise UnsupportedInput(
                    f"视图 {name}: 官方投影假设主点在画面中心，收到主点偏移 {off:.1f}px（超过画面宽度的 2%）"
                )
            if off > 1.0:
                notes.append(f"视图 {name}: 主点偏离画面中心 {off:.1f}px，官方投影会忽略这一偏移")
        depth = float(np.dot(z_axis, trans))       # 相机到“过原点、垂直光轴的平面”的距离
        if depth <= 1e-6:
            raise UnsupportedInput(f"视图 {name}: 世界原点不在相机前方，无法作为 Pixal3D 的输入视图")
        camera_model = "perspective"
        image_world_size = 2.0 * depth * math.tan(fov / 2.0)
    else:
        raise UnsupportedInput(f"视图 {name}: 不支持的相机类型 {cam_type!r}（只支持 orthographic / perspective）")

    return {
        "name": name,
        "azimuth_deg": az,
        "elevation_deg": el,
        "input_camera_type": cam_type,
        "extrinsic_source": extrinsic_source,
        "c2w": c2w,
        "fov_rad": fov,
        "camera_model": camera_model,
        "image_world_size": image_world_size,
    }


def _pick_main_view(cams: List[Dict[str, Any]], params: Dict[str, Any]) -> int:
    """选官方的主视图（frame 0）。auto = 最接近 canonical 正面（az=0°, el=0°）的视图。"""
    choice = params.get("main_view", "auto")
    if choice not in (None, "auto"):
        for idx, cam in enumerate(cams):
            if cam["name"] == choice:
                return idx
        raise UnsupportedInput(
            f"params.main_view={choice!r} 不在本次输入的视图里（{[c['name'] for c in cams]}）；"
            "缺视图实验请用 main_view=auto"
        )
    best, best_cos = 0, -2.0
    for idx, cam in enumerate(cams):
        cos_front = float(cam["c2w"][2, 2])        # 相机后向轴与 canonical +Z 的夹角余弦
        if cos_front > best_cos + 1e-9:
            best, best_cos = idx, cos_front
    return best


# ----------------------------------------------------------------------------
# 图片：整理成官方 load_rgba 能直接读的 RGBA PNG
# ----------------------------------------------------------------------------
def _prepare_image(view: Dict[str, Any], dst_path: str, notes: List[str]) -> Dict[str, Any]:
    """把视图图片写到官方输入目录，返回 alpha 统计。

    官方 load_rgba（inference_mv.py:161-174）的规则：RGBA 且 alpha 不全为 255 → 用 alpha 当 mask；
    否则调用 pipeline 自带的抠图模型。图片本身不会被裁剪或缩放（只会被 LANCZOS 缩放到 512/1024）。
    """
    import numpy as np
    from PIL import Image

    name = str(view.get("name", "?"))
    src = view.get("image")
    if not src or not os.path.isfile(src):
        raise FileNotFoundError(f"视图 {name}: 图片不存在: {src}")
    with Image.open(src) as opened:
        opened.load()
        image = opened.copy()
    if image.size[0] != image.size[1]:
        raise UnsupportedInput(f"视图 {name}: Pixal3D 只支持正方形图片，收到 {image.size[0]}x{image.size[1]}")

    if image.mode in ("LA", "PA") or (image.mode == "P" and "transparency" in image.info):
        image = image.convert("RGBA")

    alpha = None
    alpha_source = None
    if image.mode == "RGBA":
        candidate = np.array(image.getchannel(3))
        if not np.all(candidate == 255):
            alpha, alpha_source = candidate, "image_alpha"
    if alpha is None:
        mask_path = view.get("mask")
        if mask_path and os.path.isfile(mask_path):
            with Image.open(mask_path) as opened_mask:
                mask = opened_mask.convert("L")
            if mask.size != image.size:
                raise ValueError(f"视图 {name}: mask 尺寸 {mask.size} 与图片 {image.size} 不一致")
            candidate = np.array(mask)
            if not np.all(candidate == 255):
                image = image.convert("RGB")
                image.putalpha(mask)
                alpha, alpha_source = candidate, "mask_file"

    info: Dict[str, Any] = {"image_size": int(image.size[0]), "source_image": str(src)}
    if alpha is None:
        # 没有可用的前景 mask：保持原图，交给官方 load_rgba 用 pipeline.rembg_model 抠图。
        image.convert("RGB").save(dst_path, format="PNG")
        notes.append(f"视图 {name}: 图片没有有效 alpha 且未提供 mask，将由官方抠图模型（RMBG-2.0）处理")
        info.update({"alpha_source": "official_rembg", "has_alpha": False,
                     "abs_extent_frac": None, "border_margin_px_at_1024": None})
        return info

    foreground = alpha > 127
    if not foreground.any():
        raise UnsupportedInput(f"视图 {name}: 前景为空（alpha 全部 ≤ 127）")
    image.save(dst_path, format="PNG")

    size = float(image.size[0])
    ys, xs = np.nonzero(foreground)
    x0, x1, y0, y1 = float(xs.min()), float(xs.max()) + 1.0, float(ys.min()), float(ys.max()) + 1.0
    half = size / 2.0
    # 前景相对画面中心（= 光轴）的最大偏移，占画面边长的比例；用于估计 mesh_scale。
    abs_extent_frac = max(abs(x0 - half), abs(x1 - half), abs(y0 - half), abs(y1 - half)) / size
    # 前景到画面边缘的最小距离，折算到训练渲染分辨率 1024（训练时要求 0 < 距离 ≤ 130 px）。
    margin = min(x0, y0, size - x1, size - y1) * 1024.0 / size
    info.update({"alpha_source": alpha_source, "has_alpha": True,
                 "abs_extent_frac": abs_extent_frac, "border_margin_px_at_1024": margin})
    return info


def _resolve_mesh_scale(params: Dict[str, Any], frames: List[Dict[str, Any]], notes: List[str]) -> Tuple[float, str, Optional[float]]:
    """确定 transforms.json 的 mesh_scale。

    官方投影把体素网格放在世界坐标的 [-0.5, 0.5]^3 / mesh_scale 里
    （image_conditioned_proj.py:370：grid_points / mesh_scale / 2）。训练时物体会被缩放到
    “视图对齐坐标下的最大绝对坐标 = 0.49999”（data_toolkit/dual_grid_view.py:119-125，
    box_scale = 0.49999 / abs_max）。auto 模式用各视图前景轮廓相对光轴的最大偏移来复现这一归一化。
    """
    value = params.get("mesh_scale", "auto")
    if isinstance(value, str):
        if value.lower() != "auto":
            raise ValueError(f"params.mesh_scale 只能是 'auto' 或正数，收到 {value!r}")
        extents = [f["abs_extent_world"] for f in frames if f["abs_extent_world"] is not None]
        if not extents:
            notes.append("mesh_scale=auto 但没有任何视图带 alpha，退回官方示例值 1.0")
            return 1.0, "fallback_official_example", None
        abs_max = max(extents)
        return round(0.49999 / abs_max, 6), "auto", abs_max
    scale = float(value)
    if scale <= 0:
        raise ValueError(f"params.mesh_scale 必须为正数，收到 {value!r}")
    return scale, "fixed", None


def _safe_name(name: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in str(name))
    return cleaned or "view"


def _build_official_input(req: Dict[str, Any], params: Dict[str, Any], views_dir: str, notes: List[str]) -> Dict[str, Any]:
    """生成官方格式的输入目录：<views_dir>/transforms.json + 每个视图一张 RGBA PNG。

    官方读取的字段（inference_mv.py:196-231）：
        meta['frames'][i]['file_path']         相对 views_dir 的图片路径
        meta['frames'][i]['transform_matrix']  4×4 c2w，Blender/NeRF 约定（世界 +Z 上；相机看向 −Z、+Y 为上）
        meta['frames'][i]['name']              可选，只用于打印
        camera_angle_x                         水平视场角（弧度），逐帧优先，否则取顶层
        meta['mesh_scale']                     可选，默认 1.0
    frame 0 是主视图。相机距离由官方代码从 transform_matrix 的平移范数算出，不读 radius 字段。
    """
    import numpy as np

    views = list(req.get("views") or [])
    if not views:
        raise UnsupportedInput("Pixal3D-MV 至少需要 1 个输入视图")

    cams = [_resolve_camera(view, params, notes) for view in views]
    main_idx = _pick_main_view(cams, params)
    order = [main_idx] + [i for i in range(len(views)) if i != main_idx]

    os.makedirs(views_dir, exist_ok=True)
    m_c2b = np.array(M_CANONICAL_TO_BLENDER, dtype=np.float64)

    frames: List[Dict[str, Any]] = []
    for slot, idx in enumerate(order):
        cam = cams[idx]
        file_name = f"view{slot:02d}_{_safe_name(cam['name'])}.png"
        img = _prepare_image(views[idx], os.path.join(views_dir, file_name), notes)
        # 相机坐标系（OpenGL = Blender：+X 右、+Y 上、看向 −Z）不变，只把世界坐标从 canonical 换到 Blender。
        c2w_blender = m_c2b @ cam["c2w"]
        abs_extent_world = None
        if img["abs_extent_frac"] is not None:
            abs_extent_world = img["abs_extent_frac"] * cam["image_world_size"]
        margin = img["border_margin_px_at_1024"]
        if margin is not None and not 0.0 < margin <= 130.0:
            notes.append(
                f"视图 {cam['name']}: 前景到画面边缘的最小距离折算到 1024 分辨率为 {margin:.0f}px，"
                "超出训练渲染的取景范围 (0, 130]px（data_toolkit/blender_script/render_cond.py:367-415）"
            )
        frames.append({
            "slot": slot,
            "name": cam["name"],
            "file_path": file_name,
            "camera_angle_x": cam["fov_rad"],
            "transform_matrix": np.where(np.abs(c2w_blender) < 1e-12, 0.0, c2w_blender),  # 抹掉 1e-17 级的数值噪声
            "c2w_canonical": cam["c2w"],
            "camera_model": cam["camera_model"],
            "input_camera_type": cam["input_camera_type"],
            "extrinsic_source": cam["extrinsic_source"],
            "azimuth_deg": cam["azimuth_deg"],
            "elevation_deg": cam["elevation_deg"],
            "abs_extent_world": abs_extent_world,
            **{k: img[k] for k in ("alpha_source", "has_alpha", "image_size", "border_margin_px_at_1024")},
        })

    mesh_scale, mesh_scale_mode, abs_max_world = _resolve_mesh_scale(params, frames, notes)

    transforms = {
        "camera_angle_x": frames[0]["camera_angle_x"],
        "mesh_scale": mesh_scale,
        "frames": [
            {
                "file_path": f["file_path"],
                "name": f["name"],
                "camera_angle_x": f["camera_angle_x"],
                "transform_matrix": f["transform_matrix"].tolist(),
            }
            for f in frames
        ],
        # 以下字段官方不会读取，仅用于追溯。
        "animemv3d": {
            "adapter_version": ADAPTER_VERSION,
            "note": "由 workers/pixal3d_worker.py 根据 request.json 的相机生成；frame 0 为主视图",
            "mesh_scale_mode": mesh_scale_mode,
            "frames": [
                {
                    "name": f["name"],
                    "camera_model": f["camera_model"],
                    "input_camera_type": f["input_camera_type"],
                    "azimuth_deg": f["azimuth_deg"],
                    "elevation_deg": f["elevation_deg"],
                    "alpha_source": f["alpha_source"],
                }
                for f in frames
            ],
        },
    }
    transforms_path = os.path.join(views_dir, "transforms.json")
    with open(transforms_path, "w", encoding="utf-8") as fh:
        json.dump(transforms, fh, ensure_ascii=False, indent=2)

    # ---- 解码器坐标 → canonical 的刚体变换（推导见 docs 第 4.3 节）----
    # 官方把所有视图变到“主视图被对齐到固定正面位姿 F”的坐标系里（calc_mat_i = F·inv(C_0)·C_i，
    # image_conditioned_proj.py:392-433），网格/体素坐标 g 满足 p_F = R_grid·g / mesh_scale。
    # 代回 canonical：p_canonical = C_0^c · T(0,0,−d0) · g / mesh_scale，其中 C_0^c 是主视图的
    # canonical c2w，d0 = 主视图平移的范数（官方的 camera_distance[0]）。
    main_c2w = frames[0]["c2w_canonical"]
    main_rot = main_c2w[:3, :3]
    d0 = float(np.linalg.norm(main_c2w[:3, 3]))
    residual = main_c2w[:3, 3] - d0 * main_rot[:, 2]   # 主视图看向原点时为 0
    if float(np.linalg.norm(residual)) > 1e-4:
        notes.append(
            "主视图的光轴不经过世界原点：模型输出相对 canonical 还有一个平移 "
            f"{np.round(residual, 5).tolist()}（已写入 metadata.exact_alignment.translation）"
        )
    if not all(f["has_alpha"] for f in frames) and mesh_scale_mode == "auto":
        notes.append("部分视图没有 alpha，mesh_scale=auto 只根据带 alpha 的视图估计")

    return {
        "views_dir": views_dir,
        "transforms_path": transforms_path,
        "frames": frames,
        "mesh_scale": mesh_scale,
        "mesh_scale_mode": mesh_scale_mode,
        "abs_max_extent_world": abs_max_world,
        "main_rotation": main_rot,
        "main_translation_residual": residual,
        "all_have_alpha": all(f["has_alpha"] for f in frames),
    }


def _frame_matrices(main_rot) -> Dict[str, Any]:
    """返回 (decoder→官方 GLB) 与 (官方 GLB→canonical) 的 4×4 矩阵。"""
    import numpy as np

    t_glb = np.array(OFFICIAL_ROT, dtype=np.float64) @ np.array(S_TO_GLB, dtype=np.float64)
    r0 = np.eye(4, dtype=np.float64)
    r0[:3, :3] = main_rot
    raw_to_canonical = r0 @ np.linalg.inv(t_glb)
    return {"decoder_to_glb": t_glb, "decoder_to_canonical": r0, "raw_to_canonical": raw_to_canonical}


# ----------------------------------------------------------------------------
# 权重
# ----------------------------------------------------------------------------
def _read_pipeline_config(model_path: str, config_file: str) -> Dict[str, Any]:
    with open(os.path.join(model_path, config_file), "r", encoding="utf-8") as fh:
        return json.load(fh)


def _missing_weight_files(model_path: str, config_file: str) -> List[str]:
    """按官方加载规则检查文件是否齐全。

    pixal3d/pipelines/base.py:28-45：读 f"{path}/{config_file}"，再对 args.models 的每一项调用
    models.from_pretrained(f"{path}/{v}")；pixal3d/models/__init__.py:50-54：本地需要
    f"{path}.json" 和 f"{path}.safetensors" 同时存在。
    """
    if not os.path.isfile(os.path.join(model_path, config_file)):
        return [config_file]
    missing = []
    for rel in _read_pipeline_config(model_path, config_file)["args"]["models"].values():
        for ext in (".json", ".safetensors"):
            if not os.path.isfile(os.path.join(model_path, rel + ext)):
                missing.append(rel + ext)
    return missing


def _assert_multiview_config(model_path: str, config_file: str) -> Dict[str, str]:
    """确认加载的确实是多视图配置与多视图权重，防止单图模型冒充。"""
    cfg = _read_pipeline_config(model_path, config_file)
    models = dict(cfg["args"]["models"])
    not_mv = [k for k in MV_FLOW_MODEL_KEYS if not str(models.get(k, "")).endswith("_mv")]
    if cfg.get("name") != "Pixal3DMVImageTo3DPipeline" or not_mv:
        raise RuntimeError(
            f"{config_file} 不是 Pixal3D 的多视图配置（name={cfg.get('name')!r}，非 *_mv 权重的条目: {not_mv}）。"
            "pixal3d_mv 只允许使用官方多视图 checkpoint。"
        )
    return models


def _snapshot(repo_id: str, revision: Optional[str], allow_patterns: Optional[List[str]],
              is_complete: Callable[[str], bool]) -> Tuple[str, bool]:
    """先只读本地 HF 缓存；不完整时才联网按需下载。返回 (本地快照目录, 本次是否联网下载)。"""
    from huggingface_hub import snapshot_download

    kwargs: Dict[str, Any] = {"repo_id": repo_id, "revision": revision}
    if allow_patterns:
        kwargs["allow_patterns"] = list(allow_patterns)
    try:
        path = snapshot_download(local_files_only=True, **kwargs)
        if is_complete(path):
            return path, False
    except Exception:  # noqa: BLE001 —— 本地缓存缺失时 huggingface_hub 会抛多种异常
        pass
    log(f"本地缓存中没有完整的 {repo_id}@{revision}，开始按需下载……")
    return snapshot_download(**kwargs), True


def _resolve_weights(params: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    config_file = str(params["config_file"])
    if params.get("model_path"):
        model_path = str(params["model_path"])
        missing = _missing_weight_files(model_path, config_file)
        if missing:
            raise FileNotFoundError(f"params.model_path={model_path} 缺少文件: {missing}")
        info = {"source": "params.model_path", "hf_repo": None, "hf_revision": None, "downloaded": False}
    else:
        model_path, downloaded = _snapshot(
            str(params["hf_repo"]), params.get("hf_revision"), MV_ALLOW_PATTERNS,
            lambda p: not _missing_weight_files(p, config_file),
        )
        missing = _missing_weight_files(model_path, config_file)
        if missing:
            raise FileNotFoundError(f"HF 快照 {model_path} 仍缺少文件: {missing}")
        info = {
            "source": "hf_snapshot",
            "hf_repo": params["hf_repo"],
            "hf_revision": os.path.basename(os.path.normpath(model_path)),
            "downloaded": downloaded,
        }
    info["checkpoints"] = _assert_multiview_config(model_path, config_file)
    info["model_path"] = model_path
    info["config_file"] = config_file
    return model_path, info


def _pin_dinov3(inference_mv: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """把官方 IMAGE_COND_CONFIGS 里的 DINOv3 仓库名换成固定 revision 的本地快照路径。

    官方用 DINOv3ViTModel.from_pretrained(model_name)（image_conditioned_proj.py:481）加载，
    不带 revision。这里只替换 model_name 字符串（同一份权重的本地路径），不改任何其它配置。
    params.dinov3_revision 为空时保持官方行为。
    """
    names = sorted({cfg["model_name"] for cfg in inference_mv.IMAGE_COND_CONFIGS.values()})
    revision = params.get("dinov3_revision")
    if not revision:
        return {"pinned": False, "model_names": names, "revision": None}
    resolved: Dict[str, str] = {}
    for cfg in inference_mv.IMAGE_COND_CONFIGS.values():
        repo_id = cfg["model_name"]
        if os.path.isdir(repo_id):
            continue
        if repo_id not in resolved:
            resolved[repo_id], _ = _snapshot(
                repo_id, str(revision), None,
                lambda p: os.path.isfile(os.path.join(p, "config.json"))
                and os.path.isfile(os.path.join(p, "model.safetensors")),
            )
        cfg["model_name"] = resolved[repo_id]
    return {"pinned": True, "model_names": names, "revision": str(revision), "local_paths": resolved}


class _UnusedRembg:
    """抠图模型占位符。

    官方 from_pretrained 会无条件实例化 pipeline_mv.json 里的 rembg_model
    （BiRefNet + briaai/RMBG-2.0，HF 上是需要申请的 gated 模型，pixal3d_image_to_3d.py:123）。
    但 load_rgba 只在视图没有有效 alpha 时才会调用它（inference_mv.py:168-174）。
    本基准的输入都是自带 alpha 的 RGBA，所以用占位符跳过这次下载/加载；
    占位符一旦被调用就报错，不会悄悄产生任何结果。
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.args, self.kwargs = args, kwargs

    def to(self, device: Any) -> None:
        return None

    def cuda(self) -> None:
        return None

    def cpu(self) -> None:
        return None

    def __call__(self, image: Any) -> Any:
        raise RuntimeError(
            "抠图模型被占位符替换（params.skip_rembg_load_if_alpha=true），但有视图需要抠图；"
            "请把该参数设为 false 并确保能访问 briaai/RMBG-2.0"
        )


def _maybe_skip_rembg(model_path: str, config_file: str, enabled: bool) -> Optional[str]:
    if not enabled:
        return None
    rembg_pkg = importlib.import_module("pixal3d.pipelines.rembg")
    cls_name = _read_pipeline_config(model_path, config_file)["args"]["rembg_model"]["name"]
    if not hasattr(rembg_pkg, cls_name):
        raise RuntimeError(f"pixal3d.pipelines.rembg 中找不到 {cls_name}，官方代码与适配器不一致")
    setattr(rembg_pkg, cls_name, _UnusedRembg)
    return cls_name


# ----------------------------------------------------------------------------
# 计时：把官方 run() 内部的纹理阶段单独计出来
# ----------------------------------------------------------------------------
class _TextureClock:
    """给 pipeline 实例上的三个方法套一层计时壳（原方法照常执行，不改任何参数与返回值）。

    官方 run()（pixal3d_image_to_3d.py:609-783）在一次调用里依次完成稀疏结构、形状、纹理和解码，
    无法在外部分段。这里统计 “纹理条件提取 + sample_tex_slat + decode_tex_slat” 的耗时作为 texture，
    run_mv 的其余耗时记为 geometry。
    """

    def __init__(self) -> None:
        self.seconds = 0.0
        self.started = False

    def wrap(self, fn: Callable[..., Any], is_texture: Optional[Callable[..., bool]] = None) -> Callable[..., Any]:
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if is_texture is not None and not is_texture(*args, **kwargs):
                return fn(*args, **kwargs)
            if not self.started:
                self.started = True
                stage("texture")
            _common.cuda_sync()
            t0 = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                _common.cuda_sync()
                self.seconds += time.perf_counter() - t0

        return wrapper

    def install(self, pipeline: Any) -> None:
        tex_cond_model = pipeline.image_cond_model_tex_1024

        def _is_tex_cond(*args: Any, **kwargs: Any) -> bool:
            model = args[0] if args else kwargs.get("image_cond_model")
            return model is tex_cond_model

        pipeline.get_proj_cond_shape = self.wrap(pipeline.get_proj_cond_shape, _is_tex_cond)
        pipeline.sample_tex_slat = self.wrap(pipeline.sample_tex_slat)
        pipeline.decode_tex_slat = self.wrap(pipeline.decode_tex_slat)


# ----------------------------------------------------------------------------
# 导出
# ----------------------------------------------------------------------------
def _export_raw_mesh(vertices_decoder, faces, decoder_to_glb, path: str) -> Dict[str, int]:
    """保存模型原始几何（解码器输出，未重拓扑、未简化、未展 UV、未贴图）。

    顶点先乘 decoder→GLB 的旋转，使它和官方带纹理 GLB 处在同一个坐标系，
    这样一个 raw_to_canonical 就同时适用于 raw_mesh_path 和 textured_mesh_path。
    该旋转行列式为 +1，不改变面的朝向。
    """
    import numpy as np
    import trimesh

    rot = np.asarray(decoder_to_glb, dtype=np.float64)[:3, :3]
    verts = np.asarray(vertices_decoder, dtype=np.float64) @ rot.T
    mesh = trimesh.Trimesh(vertices=verts.astype(np.float32), faces=np.asarray(faces), process=False)
    mesh.export(path)
    return {"vertices": int(verts.shape[0]), "faces": int(np.asarray(faces).shape[0])}


def _frame_check(vertices_decoder, vertices_to_glb, resolution: int) -> Dict[str, Any]:
    """自检 to_glb 的轴变换是否与适配器假设的 S_TO_GLB 一致（比较包围盒）。

    S_TO_GLB 是按 TRELLIS.2 main 分支源码写的；如果实际安装的 o_voxel 版本不同，
    这里的包围盒会对不上，metadata.notes 会给出警告（此时 raw_to_canonical 不可信）。
    对各轴尺寸相近、且关于原点对称的形状，这个检查无法发现问题。
    """
    import numpy as np

    expected = np.asarray(vertices_decoder, dtype=np.float64) @ np.array(S_TO_GLB, dtype=np.float64)[:3, :3].T
    actual = np.asarray(vertices_to_glb, dtype=np.float64)
    err = max(
        float(np.abs(expected.min(axis=0) - actual.min(axis=0)).max()),
        float(np.abs(expected.max(axis=0) - actual.max(axis=0)).max()),
    )
    tol = 4.0 / float(resolution) + 0.01      # 允许重拓扑窄带 + 简化引起的包围盒变化（估计值，未经实测）
    return {"max_bbox_error": err, "tolerance": tol, "passed": bool(err <= tol)}


def _git_head(repo_dir: str) -> Optional[str]:
    try:
        out = subprocess.run(["git", "-C", repo_dir, "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=15, check=False)
        return out.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def _to_list(matrix) -> List[List[float]]:
    import numpy as np

    return (np.round(np.asarray(matrix, dtype=np.float64), 10) + 0.0).tolist()


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
def main(req: Dict[str, Any], resp: Dict[str, Any]) -> None:
    import numpy as np

    notes: List[str] = []
    timer = Timer()

    if req.get("stage", "run") != "run":
        raise UnsupportedInput(f"pixal3d_mv 只支持 stage=run，收到 {req.get('stage')!r}")
    params = _merge_params(req, notes)
    output_dir = str(req["output_dir"])
    seed = int(req["seed"])
    low_vram = bool(req.get("low_vram", True))
    generate_texture = bool(req.get("generate_texture", True))

    # ------------------------------------------------------------------
    # 1) 生成官方格式的输入目录（纯 CPU；放在 CUDA 检查之前，没有 GPU 也能检查 transforms.json）
    # ------------------------------------------------------------------
    with timer("preprocess"):
        bundle = _build_official_input(req, params, os.path.join(output_dir, "pixal3d_input"), notes)
    frames = bundle["frames"]
    mats = _frame_matrices(bundle["main_rotation"])
    resp["raw_to_canonical"] = _to_list(mats["raw_to_canonical"])
    resp["extra_files"]["transforms_json"] = bundle["transforms_path"]
    resp["extra_files"]["official_views_dir"] = bundle["views_dir"]

    camera_models = {f["camera_model"] for f in frames}
    camera_model_used = "perspective_approx" if "perspective_approx" in camera_models else "perspective"
    resolution_arg = int(params["resolution"])
    # inference_mv.py:314 —— 分辨率未指定时：低显存 1024，否则 1536。
    pipeline_type = f"{resolution_arg if resolution_arg > 0 else (1024 if low_vram else 1536)}_cascade"

    metadata: Dict[str, Any] = {
        "camera_model_used": camera_model_used,
        "view_mapping": {f["name"]: (f"frame{f['slot']}" + ("（主视图）" if f["slot"] == 0 else "")) for f in frames},
        "official_entry": OFFICIAL_ENTRY,
        "notes": notes,
        "adapter_version": ADAPTER_VERSION,
        "inference_ran": False,
        "num_views": len(frames),
        "main_view": frames[0]["name"],
        "mesh_scale": bundle["mesh_scale"],
        "mesh_scale_mode": bundle["mesh_scale_mode"],
        "abs_max_extent_world": bundle["abs_max_extent_world"],
        "low_vram": low_vram,
        "pipeline_type": pipeline_type,
        "multiview_fusion": "average",
        "texture_uses_all_views": True,
        "views": [
            {
                "name": f["name"],
                "frame": f["slot"],
                "file_path": f["file_path"],
                "camera_model": f["camera_model"],
                "input_camera_type": f["input_camera_type"],
                "extrinsic_source": f["extrinsic_source"],
                "fov_deg": math.degrees(f["camera_angle_x"]),
                "distance": float((f["transform_matrix"][:3, 3] ** 2).sum() ** 0.5),
                "alpha_source": f["alpha_source"],
                "border_margin_px_at_1024": f["border_margin_px_at_1024"],
            }
            for f in frames
        ],
        "frames": {
            "decoder_to_official_glb": _to_list(mats["decoder_to_glb"]),
            "decoder_to_canonical_rotation": _to_list(mats["decoder_to_canonical"]),
        },
        # 精确对齐（模型是像素对齐的，不必依赖包围盒重新归一化）：
        #   p_canonical = scale · raw_to_canonical[:3,:3] · p_mesh + translation
        "exact_alignment": {
            "scale": 1.0 / bundle["mesh_scale"],
            "translation": _to_list(bundle["main_translation_residual"]),
            "formula": "p_canonical = scale * raw_to_canonical[:3,:3] @ p_mesh + translation",
        },
    }
    resp["metadata"] = metadata
    if camera_model_used == "perspective_approx":
        notes.append(
            f"输入为正交相机，Pixal3D 只有透视投影：用 fov={float(params['ortho_approx_fov_deg']):g}° 的长焦透视近似"
            "（distance = (ortho_scale/2)/tan(fov/2)），离原点平面越远的部位投影误差越大"
        )
    if not np.allclose(bundle["main_rotation"], np.eye(3), atol=1e-4):
        notes.append(
            f"主视图 {frames[0]['name']} 不是 canonical 正面（az={frames[0]['azimuth_deg']:g}°, "
            f"el={frames[0]['elevation_deg']:g}°）：官方 check_main_view 会打印警告，"
            "输出落在主视图坐标系里，已通过 raw_to_canonical 转回"
        )

    # ------------------------------------------------------------------
    # 2) 之后的一切都需要 CUDA（flex_gemm / cumesh / o_voxel / nvdiffrast 都是 CUDA 扩展）
    # ------------------------------------------------------------------
    _common.require_cuda(req, "Pixal3D-MV（官方多视图模型）")

    repo_dir = _common.add_repo_to_path(req)
    repo_head = _git_head(repo_dir)
    metadata["repo_commit"] = repo_head
    if repo_head and repo_head != OFFICIAL_COMMIT:
        notes.append(f"官方仓库 HEAD={repo_head} 与适配器对照的 commit {OFFICIAL_COMMIT} 不一致，接口可能已变化")

    # 官方用 os.environ.setdefault("ATTN_BACKEND", "flash_attn")（inference_mv.py:38），这里先设好即可生效。
    os.environ["ATTN_BACKEND"] = str(params["attn_backend"])
    metadata["attn_backend"] = params["attn_backend"]
    attn_module = ATTN_BACKEND_MODULES[params["attn_backend"]]
    if attn_module is not None:
        try:
            importlib.import_module(attn_module)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"params.attn_backend={params['attn_backend']!r} 需要的模块 {attn_module} 无法导入（{exc}）。"
                "可改用 attn_backend=sdpa（官方 README 给出的无 flash_attn 方案）"
            ) from exc

    # flex_gemm 在 import 时读取 FLEX_GEMM_AUTOTUNE_CACHE_PATH（flex_gemm/__init__.py）。
    # 官方脚本把它指到仓库目录里的 autotune_cache.json（inference_mv.py:39）；为了不往 third_party
    # 里写文件，这里抢先把它指到权重缓存目录并 import flex_gemm。算法选择仍由官方自动调优决定。
    cache_root = req.get("checkpoint_dir") or output_dir
    autotune_cache = os.path.join(str(cache_root), "flex_gemm_autotune_cache.json")
    os.environ["FLEX_GEMM_AUTOTUNE_CACHE_PATH"] = autotune_cache
    os.environ["FLEX_GEMM_AUTOTUNER_VERBOSE"] = "1"           # inference_mv.py:40
    importlib.import_module("flex_gemm")
    metadata["flex_gemm_autotune_cache"] = autotune_cache

    import torch

    inference_mv = importlib.import_module("inference_mv")     # 官方多视图入口模块
    ovp = importlib.import_module("o_voxel.postprocess")       # 官方 GLB 后处理

    with timer("model_load"):
        model_path, weight_info = _resolve_weights(params)
        metadata["weights"] = weight_info
        metadata["dinov3"] = _pin_dinov3(inference_mv, params)
        skip_rembg = bool(params["skip_rembg_load_if_alpha"]) and bundle["all_have_alpha"]
        metadata["rembg_model_skipped"] = _maybe_skip_rembg(model_path, weight_info["config_file"], skip_rembg)

        # inference_mv.py:292 —— pipeline = init_pipeline(model_path, config_file, low_vram=low_vram)
        # low_vram=True 是官方低显存模式：模型留在 CPU，每个阶段按需搬到 GPU（inference_mv.py:116-125）。
        pipeline = inference_mv.init_pipeline(model_path, weight_info["config_file"], device="cuda", low_vram=low_vram)

        cond_classes = {
            type(getattr(pipeline, attr)).__name__
            for attr in ("image_cond_model_ss", "image_cond_model_shape_512",
                         "image_cond_model_shape_1024", "image_cond_model_tex_1024")
        }
        if type(pipeline).__name__ != "Pixal3DMVImageTo3DPipeline" or cond_classes != {"DinoV3ProjMultiViewFeatureExtractor"}:
            raise RuntimeError(
                f"加载到的不是多视图 pipeline（{type(pipeline).__name__}，条件模型 {sorted(cond_classes)}），终止"
            )

    with timer("preprocess"):
        # inference_mv.py:295-296 —— 官方读视图：alpha 预乘、LANCZOS 缩放到 512 / 1024。
        views = inference_mv.load_views(bundle["views_dir"], None, rembg=inference_mv.make_rembg(pipeline))
        inference_mv.check_main_view(views)

    # inference_mv.py:299 —— torch.manual_seed(seed)（run() 内部 671 行还会再设一次）
    torch.manual_seed(seed)

    # inference_mv.py:301-312 —— 三个采样器的覆盖参数
    ss_sampler_override = {
        "steps": int(params["ss_sampling_steps"]),
        "guidance_strength": float(params["ss_guidance_strength"]),
        "guidance_rescale": float(params["ss_guidance_rescale"]),
        "rescale_t": float(params["ss_rescale_t"]),
    }
    shape_sampler_override = {
        "steps": int(params["shape_slat_sampling_steps"]),
        "guidance_strength": float(params["shape_slat_guidance_strength"]),
        "guidance_rescale": float(params["shape_slat_guidance_rescale"]),
        "rescale_t": float(params["shape_slat_rescale_t"]),
    }
    tex_sampler_override = {
        "steps": int(params["tex_slat_sampling_steps"]),
        "guidance_strength": float(params["tex_slat_guidance_strength"]),
        "guidance_rescale": float(params["tex_slat_guidance_rescale"]),
        "rescale_t": float(params["tex_slat_rescale_t"]),
    }

    clock = _TextureClock()
    clock.install(pipeline)

    stage("geometry")
    with timer("generation", announce=False):
        # inference_mv.py:316-325 —— 官方多视图推理接口 run_mv（内部走继承来的级联 run()）
        mesh_list, (shape_slat, tex_slat, res) = pipeline.run_mv(
            views,
            seed=seed,
            sparse_structure_sampler_params=ss_sampler_override,
            shape_slat_sampler_params=shape_sampler_override,
            tex_slat_sampler_params=tex_sampler_override,
            return_latent=True,
            pipeline_type=pipeline_type,
            max_num_tokens=int(params["max_num_tokens"]),
        )
    mesh = mesh_list[0]                                        # inference_mv.py:327
    res = int(res)
    metadata["inference_ran"] = True
    metadata["actual_resolution"] = res
    if pipeline_type == "1536_cascade" and res != 1536:
        notes.append(f"token 数超过 max_num_tokens，官方级联把分辨率从 1536 自动降到了 {res}")

    # ------------------------------------------------------------------
    # 3) 导出
    # ------------------------------------------------------------------
    with timer("postprocess"):
        vertices_decoder = mesh.vertices.detach().float().cpu().numpy()
        faces_decoder = mesh.faces.detach().cpu().numpy()

        if bool(params["save_raw_mesh"]):
            raw_path = os.path.join(output_dir, "mesh_raw.glb")
            metadata["raw_mesh_stats"] = _export_raw_mesh(vertices_decoder, faces_decoder, mats["decoder_to_glb"], raw_path)
            resp["raw_mesh_path"] = raw_path

        if generate_texture:
            glb_params = {
                "decimation_target": int(params["decimation_target"]),
                "texture_size": int(params["texture_size"]),
                "remesh": bool(params["remesh"]),
                "remesh_band": params["remesh_band"],
                "remesh_project": params["remesh_project"],
            }
            # inference_mv.py:330-336 —— 官方后处理：补洞 → 窄带 DC 重拓扑 → 简化 → 展 UV → 从体素烘焙 PBR 贴图
            glb = ovp.to_glb(
                vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs,
                coords=mesh.coords, attr_layout=pipeline.pbr_attr_layout,
                grid_size=res, aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
                use_tqdm=True, **glb_params,
            )
            frame_check = _frame_check(vertices_decoder, glb.vertices, res)
            metadata["frame_check"] = frame_check
            if not frame_check["passed"]:
                notes.append(
                    "坐标系自检未通过：to_glb 输出的包围盒与适配器假设的轴变换不符 "
                    f"（误差 {frame_check['max_bbox_error']:.4f} > {frame_check['tolerance']:.4f}），"
                    "raw_to_canonical 可能不正确，请核对所安装 o_voxel 的 postprocess.to_glb"
                )

            # inference_mv.py:338-344 —— 官方导出前的旋转
            glb.apply_transform(np.array(OFFICIAL_ROT, dtype=np.float64))

            # inference_mv.py:346-347 —— glb.export(output_path, extension_webp=True)
            textured_path = os.path.join(output_dir, "textured.glb")
            glb.export(textured_path, extension_webp=bool(params["export_webp"]))
            resp["textured_mesh_path"] = textured_path
            metadata["glb_export"] = {
                **glb_params,
                "extension_webp": bool(params["export_webp"]),
                "vertices": int(len(glb.vertices)),
                "faces": int(len(glb.faces)),
                "materials": "PBR：baseColor(+alpha)、metallicRoughness",
            }
            if bool(params["export_webp"]) and bool(params["also_export_png_glb"]):
                # 同一个网格、同一套贴图，只是贴图编码换成 PNG，供不支持 EXT_texture_webp 的加载器使用。
                png_path = os.path.join(output_dir, "textured_png.glb")
                glb.export(png_path)
                resp["extra_files"]["textured_glb_png"] = png_path
            del glb
        else:
            notes.append(
                "generate_texture=false：跳过官方 to_glb（重拓扑/展 UV/烘焙贴图），只保存原始几何；"
                "官方 run() 无法跳过纹理潜变量采样，所以纹理阶段的耗时仍然存在"
            )

        effective_path = os.path.join(output_dir, "pixal3d_effective_params.json")
        with open(effective_path, "w", encoding="utf-8") as fh:
            json.dump({"params": params, "seed": seed, "low_vram": low_vram,
                       "generate_texture": generate_texture, "pipeline_type": pipeline_type,
                       "actual_resolution": res, "mesh_scale": bundle["mesh_scale"]},
                      fh, ensure_ascii=False, indent=2)
        resp["extra_files"]["effective_params"] = effective_path

    # ------------------------------------------------------------------
    # 4) 计时与收尾
    # ------------------------------------------------------------------
    timings = timer.as_dict()
    generation = timings.pop("generation", 0.0)
    timings["texture"] = clock.seconds
    timings["geometry"] = max(generation - clock.seconds, 0.0)
    resp["timings"] = timings
    metadata["timing_note"] = (
        "geometry = run_mv 总耗时 − texture；texture = 纹理条件提取 + sample_tex_slat + decode_tex_slat；"
        "postprocess 含原始网格导出与官方 to_glb（重拓扑、展 UV、贴图烘焙）"
    )

    del mesh, mesh_list, shape_slat, tex_slat, views, pipeline
    _common.release_cuda()


if __name__ == "__main__":
    sys.exit(_common.run_worker(main))
