# -*- coding: utf-8 -*-
"""TRELLIS（Pipeline ID: trellis）Worker 适配器。

运行方式（由主环境以子进程调用，协议见 docs/WORKER_PROTOCOL.md）::

    envs/trellis/bin/python workers/trellis_worker.py --input request.json --output response.json

官方入口：``third_party/TRELLIS/example_multi_image.py`` →
``TrellisImageTo3DPipeline.run_multi_image``（trellis/pipelines/trellis_image_to_3d.py:343）。
本文件只做"输入整理 + 调用官方接口 + 保存官方输出"，不重新实现任何网络或采样逻辑。
源码依据、坐标系推导与未确认风险见 docs/adapters/trellis.md。

要点（均已对照 commit 193e0502 的源码）：

* 多图条件只接收图像（DINOv2 patch token），**不接收任何相机参数**；
* 多图策略 ``mode`` 只有 ``'stochastic'`` / ``'multidiffusion'`` 两个取值；
* 官方 ``preprocess_image`` 对每张图**各自**按 alpha 包围盒裁剪并缩放到 518×518；
* TRELLIS 内部坐标系为 Z-up；``to_glb`` 与 ``Gaussian.save_ply`` 各自带一个不同的轴变换。

注意：本文件顶层不得 import torch / trellis（环境变量必须先于 trellis 导入设置）。
"""
from __future__ import annotations

import contextlib
import copy
import importlib
import importlib.util
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C  # noqa: E402  —— 只依赖标准库的公共工具

ADAPTER_VERSION = "1.0.0"

OFFICIAL_ENTRY = (
    "example_multi_image.py::TrellisImageTo3DPipeline.run_multi_image "
    "(trellis/pipelines/trellis_image_to_3d.py:343)"
)

# ----------------------------------------------------------------------------
# 坐标系常量（推导见 docs/adapters/trellis.md 第 5 节）
# ----------------------------------------------------------------------------
# TRELLIS 内部坐标系（原始 mesh / 未变换的 Gaussian）：右手系、+Z 向上，物体位于 [-0.5,0.5]^3。
# 训练数据是 Blender 世界坐标（dataset_toolkits/blender_script/render.py:249,507），
# glTF 资产导入 Blender 后"正面 +Z"变成"正面 -Y"，因此内部坐标系里正面朝 -Y（数据先验，非硬约束）。
#
# (a) 官方 to_glb 在导出前做 `vertices @ [[1,0,0],[0,0,-1],[0,1,0]]`（postprocessing_utils.py:457），
#     即 (x, y, z) -> (x, z, -y)：+Z 上 -> +Y 上，-Y 正面 -> +Z 正面，恰好是 canonical 朝向。
GLB_TO_CANONICAL = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
# (b) 原始 mesh（内部 Z-up）到 canonical：与 to_glb 的轴变换相同，写成列向量左乘形式。
INTERNAL_ZUP_TO_CANONICAL = [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
# (c) 官方 Gaussian.save_ply 的默认 transform=[[1,0,0],[0,0,-1],[0,1,0]] 以 `xyz @ T.T` 方式作用
#     （gaussian_model.py:125,133-138），即 (x, y, z) -> (x, -z, y)：结果是 Y 朝下、正面朝 -Z。
#     再转到 canonical 需要绕 X 轴转 180°。
GAUSSIAN_OFFICIAL_PLY_TO_CANONICAL = [[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]

# 官方 preprocess_image 的常量（trellis_image_to_3d.py:105,109,112）
OFFICIAL_ALPHA_THRESHOLD = 0.8 * 255
OFFICIAL_CROP_SCALE = 1.2
OFFICIAL_COND_SIZE = 518

# decode_slat 中 format -> 模型键（trellis_image_to_3d.py:211-216，顺序与官方一致）
_DECODER_KEYS = (
    ("mesh", "slat_decoder_mesh"),
    ("gaussian", "slat_decoder_gs"),
    ("radiance_field", "slat_decoder_rf"),
)

VALID_MULTI_IMAGE_MODES = ("stochastic", "multidiffusion")  # trellis_image_to_3d.py:291,352
VALID_ATTN_BACKENDS = ("auto", "flash_attn", "xformers")  # 稀疏注意力只支持这两种（modules/sparse/__init__.py:24）
VALID_SPCONV_ALGOS = ("native", "auto", "implicit_gemm")  # modules/sparse/conv/__init__.py:4,11

# 默认参数（与 configs/trellis.yaml 的 params 保持一致；request 里缺省的键回落到这里）
DEFAULT_PARAMS: Dict[str, Any] = {
    "hf_repo": "microsoft/TRELLIS-image-large",
    "hf_revision": "25e0d31ffbebe4b5a97464dd851910efc3002d96",
    "hf_allow_patterns": [
        "pipeline.json",
        "ckpts/ss_dec_*",
        "ckpts/ss_flow_img_*",
        "ckpts/slat_dec_*",
        "ckpts/slat_flow_img_*",
    ],
    "local_model_dir": None,
    "multi_image_mode": "stochastic",
    "view_order": "azimuth",
    # example_multi_image.py:29-36 显式传入 steps / cfg_strength；
    # cfg_interval / rescale_t 来自权重仓库 pipeline.json 的默认值。
    "sparse_structure_sampler_params": {"steps": 12, "cfg_strength": 7.5, "cfg_interval": [0.5, 1.0], "rescale_t": 3.0},
    "slat_sampler_params": {"steps": 12, "cfg_strength": 3.0, "cfg_interval": [0.5, 1.0], "rescale_t": 3.0},
    "preprocess_mode": "official",
    "save_gaussian": True,
    "gaussian_ply_transform": "official",
    "save_radiance_field": False,
    "save_raw_vertex_attrs": False,
    # to_glb 的默认实参（postprocessing_utils.py:399-408）
    "to_glb": {"simplify": 0.95, "fill_holes": True, "fill_holes_max_size": 0.04, "texture_size": 1024, "verbose": True},
    "postprocess_geometry_when_untextured": True,
    "render_video": False,
    # render_utils.render_video 的默认实参（render_utils.py:94）；fps 取 example_multi_image.py:46
    "video": {"num_frames": 300, "fps": 30, "resolution": 512, "r": 2, "fov": 40, "bg_color": [0, 0, 0]},
    "attn_backend": "auto",
    "spconv_algo": "native",
    "low_vram_offload": True,
    "extra_yaw_deg": 0.0,
}


# ----------------------------------------------------------------------------
# 参数
# ----------------------------------------------------------------------------
def resolve_params(user: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """把 request.params 叠加到默认值上（字典类型的键做一层合并），并做取值校验。"""
    p = copy.deepcopy(DEFAULT_PARAMS)
    for k, v in (user or {}).items():
        if isinstance(v, dict) and isinstance(p.get(k), dict):
            p[k].update(v)
        else:
            p[k] = v

    if p["multi_image_mode"] not in VALID_MULTI_IMAGE_MODES:
        raise ValueError(
            f"multi_image_mode={p['multi_image_mode']!r} 不是官方支持的取值 {VALID_MULTI_IMAGE_MODES}"
            "（trellis_image_to_3d.py:291）"
        )
    if p["preprocess_mode"] not in ("official", "aligned"):
        raise ValueError(f"preprocess_mode={p['preprocess_mode']!r} 只能是 'official' 或 'aligned'")
    if p["gaussian_ply_transform"] not in ("official", "none"):
        raise ValueError(f"gaussian_ply_transform={p['gaussian_ply_transform']!r} 只能是 'official' 或 'none'")
    if p["attn_backend"] not in VALID_ATTN_BACKENDS:
        raise ValueError(f"attn_backend={p['attn_backend']!r} 只能是 {VALID_ATTN_BACKENDS}")
    if p["spconv_algo"] not in VALID_SPCONV_ALGOS:
        raise ValueError(f"spconv_algo={p['spconv_algo']!r} 只能是 {VALID_SPCONV_ALGOS}")
    for key in ("sparse_structure_sampler_params", "slat_sampler_params"):
        steps = p[key].get("steps")
        if not isinstance(steps, int) or steps < 1:
            # run_multi_image 用 steps 构造 stochastic 的视图调度表（trellis_image_to_3d.py:369,372），必须是正整数
            raise ValueError(f"{key}.steps 必须是正整数，当前为 {steps!r}")
    simplify = float(p["to_glb"]["simplify"])
    if not (0.0 <= simplify < 1.0):
        raise ValueError(f"to_glb.simplify 是要移除的面比例，必须满足 0 <= simplify < 1，当前为 {simplify}")
    yaw = float(p["extra_yaw_deg"])
    if abs(yaw / 90.0 - round(yaw / 90.0)) > 1e-9:
        raise ValueError(f"extra_yaw_deg 只允许 90° 的整数倍，当前为 {yaw}")
    return p


# ----------------------------------------------------------------------------
# 视图排序
# ----------------------------------------------------------------------------
def _ang_dist(a: float, b: float) -> float:
    return abs((float(a) - float(b) + 180.0) % 360.0 - 180.0)


def order_views(req: Dict[str, Any], view_order: Any, notes: List[str]) -> List[Dict[str, Any]]:
    """决定传给 run_multi_image 的图片顺序。

    TRELLIS 的条件里没有视角信息，顺序只影响 stochastic 模式下"第 k 步用哪张图"
    （cond_indices = arange(steps) % N，trellis_image_to_3d.py:309）：第 0 张图负责噪声最大的第 0 步。
    因此默认把 azimuth=0 的正面图放第一位，其余按方位角递增。
    """
    views = list(req.get("views") or [])
    if not views:
        raise C.UnsupportedInput("TRELLIS 至少需要 1 个输入视图，request.views 为空")

    def by_azimuth(vs: List[Dict[str, Any]], ref_az: float) -> List[Dict[str, Any]]:
        return sorted(vs, key=lambda v: (float(v["azimuth_deg"]) - ref_az) % 360.0)

    front = C.nearest_view(req, 0.0)
    if front is None:
        front = min(views, key=lambda v: _ang_dist(v["azimuth_deg"], 0.0))
        notes.append(
            f"未找到 azimuth=0°(elevation=0°) 的正面图，改用方位角最接近 0° 的视图 "
            f"{front['name']!r}(azimuth={front['azimuth_deg']}) 作为第一张"
        )

    if isinstance(view_order, (list, tuple)):
        by_name = C.views_by_name(req)
        ordered = [by_name[n] for n in view_order if n in by_name]
        skipped = [n for n in view_order if n not in by_name]
        rest = [v for v in views if v["name"] not in set(view_order)]
        if skipped:
            notes.append(f"view_order 中的视图 {skipped} 不在输入里（缺失视图），已跳过")
        if rest:
            notes.append(f"view_order 未列出的视图 {[v['name'] for v in rest]} 按方位角顺序追加在末尾")
        ordered += by_azimuth(rest, float(front["azimuth_deg"]))
        if not ordered:
            raise C.UnsupportedInput("按 view_order 筛选后没有可用视图")
        if ordered[0]["name"] != front["name"]:
            notes.append(
                f"显式 view_order 使第一张图为 {ordered[0]['name']!r} 而不是正面图 {front['name']!r}；"
                "stochastic 模式下第一张图负责第 0 个采样步"
            )
        return ordered
    if view_order != "azimuth":
        raise ValueError(f"view_order={view_order!r} 只能是 'azimuth' 或视图名列表")
    front_az = float(front["azimuth_deg"])
    ordered = by_azimuth(views, front_az)
    # 同方位角时保证被选为正面的那张排在最前
    ordered.sort(key=lambda v: 0 if v is front else 1)
    return ordered


# ----------------------------------------------------------------------------
# 图像读取与预处理
# ----------------------------------------------------------------------------
def load_view_rgba(view: Dict[str, Any], notes: List[str]):
    """读取视图图像，返回 (PIL RGBA 图, 是否带有有效 alpha)。"""
    from PIL import Image

    path = view.get("image")
    if not path or not Path(path).exists():
        raise FileNotFoundError(f"视图 {view.get('name')!r} 的图像不存在: {path}")
    img = Image.open(path)
    img.load()
    if img.mode in ("LA", "PA", "RGBa") or (img.mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")  # 这些模式本身带透明度信息
    if img.mode == "RGBA":
        return img, True
    mask_path = view.get("mask")
    if mask_path and Path(mask_path).exists():
        mask = Image.open(mask_path).convert("L")
        if mask.size != img.size:
            mask = mask.resize(img.size, Image.Resampling.NEAREST)
        rgba = img.convert("RGB")
        rgba.putalpha(mask)
        notes.append(f"视图 {view['name']!r} 不是 RGBA，已用协议提供的 mask 作为 alpha 通道")
        return rgba, True
    notes.append(f"视图 {view['name']!r} 没有 alpha 通道也没有 mask")
    return img.convert("RGBA"), False


def official_crop_info(img_rgba) -> Dict[str, Any]:
    """按官方 preprocess_image 的公式复算裁剪框（仅用于记录，不参与推理）。

    对应 trellis_image_to_3d.py:103-110：阈值 alpha > 0.8*255，取包围盒，
    正方形边长 = int(max(w, h) * 1.2)，以包围盒中心为中心裁剪。
    """
    import numpy as np

    alpha = np.array(img_rgba)[:, :, 3]
    info: Dict[str, Any] = {
        "image_size_wh": list(img_rgba.size),
        "alpha_all_255": bool(np.all(alpha == 255)),
    }
    ys, xs = np.nonzero(alpha > OFFICIAL_ALPHA_THRESHOLD)
    if xs.size == 0:
        info["bbox_xyxy"] = None
        return info
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    size = int(max(x1 - x0, y1 - y0) * OFFICIAL_CROP_SCALE)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    info.update(
        {
            "bbox_xyxy": [x0, y0, x1, y1],
            "bbox_max_side_px": int(max(x1 - x0, y1 - y0)),
            "official_crop_size_px": size,
            "official_crop_box_xyxy": [cx - size // 2, cy - size // 2, cx + size // 2, cy + size // 2],
            # 原图 1 像素在 518 条件图里占多少像素；各视图该值不同即说明相对尺度被破坏
            "official_scale_to_518": (OFFICIAL_COND_SIZE / size) if size > 0 else None,
            # 不裁剪时前景最大边占画布的比例（官方裁剪后恒为 1/1.2≈0.833）
            "fill_ratio_uncropped": max(x1 - x0, y1 - y0) / max(img_rgba.size),
        }
    )
    return info


def aligned_preprocess(img_rgba):
    """"基准已对齐图像直接输入"模式：不做逐视图裁剪，只复现官方的 518 缩放与黑底合成。

    逐行对应 trellis_image_to_3d.py:112-115::

        output = output.resize((518, 518), Image.Resampling.LANCZOS)      # :112
        output = np.array(output).astype(np.float32) / 255               # :113
        output = output[:, :, :3] * output[:, :, 3:4]                    # :114  RGB 乘 alpha = 合成到黑底
        output = Image.fromarray((output * 255).astype(np.uint8))        # :115

    被跳过的是 :103-111 的按包围盒裁剪。非正方形输入先用透明像素居中补成正方形
    （适配器补充：否则 encode_image 的 518×518 缩放会拉伸图像；基准输入本身就是正方形）。
    """
    import numpy as np
    from PIL import Image

    w, h = img_rgba.size
    if w != h:
        s = max(w, h)
        canvas = Image.new("RGBA", (s, s), (0, 0, 0, 0))
        canvas.paste(img_rgba, ((s - w) // 2, (s - h) // 2))
        img_rgba = canvas
    out = img_rgba.resize((OFFICIAL_COND_SIZE, OFFICIAL_COND_SIZE), Image.Resampling.LANCZOS)
    arr = np.array(out).astype(np.float32) / 255
    arr = arr[:, :, :3] * arr[:, :, 3:4]
    return Image.fromarray((arr * 255).astype(np.uint8))


# ----------------------------------------------------------------------------
# 坐标矩阵
# ----------------------------------------------------------------------------
def yaw_matrix(deg: float) -> List[List[float]]:
    """绕 canonical +Y 轴旋转 deg 度的 4×4 矩阵（只接受 90° 整数倍，结果取整避免浮点噪声）。"""
    c = float(round(math.cos(math.radians(deg))))
    s = float(round(math.sin(math.radians(deg))))
    return [[c, 0.0, s, 0.0], [0.0, 1.0, 0.0, 0.0], [-s, 0.0, c, 0.0], [0.0, 0.0, 0.0, 1.0]]


def matmul4(a: List[List[float]], b: List[List[float]]) -> List[List[float]]:
    return [[sum(a[i][k] * b[k][j] for k in range(4)) + 0.0 for j in range(4)] for i in range(4)]


def canonical_matrices(extra_yaw_deg: float, gaussian_ply_transform: str) -> Dict[str, List[List[float]]]:
    """返回三种输出各自的 raw_to_canonical（纯旋转）。extra_yaw_deg 为实测后的人工修正量。"""
    yaw = yaw_matrix(extra_yaw_deg)
    gs_base = GAUSSIAN_OFFICIAL_PLY_TO_CANONICAL if gaussian_ply_transform == "official" else INTERNAL_ZUP_TO_CANONICAL
    return {
        "textured_glb": matmul4(yaw, GLB_TO_CANONICAL),
        "raw_mesh": matmul4(yaw, INTERNAL_ZUP_TO_CANONICAL),
        "gaussian": matmul4(yaw, gs_base),
    }


# ----------------------------------------------------------------------------
# 环境 / 依赖检查
# ----------------------------------------------------------------------------
def select_attn_backend(requested: str, notes: List[str]) -> str:
    """决定 ATTN_BACKEND。官方默认 flash_attn，备选 xformers（README 安装说明、modules/sparse/__init__.py:24）。"""
    if requested != "auto":
        return requested
    try:
        importlib.import_module("flash_attn")
        return "flash_attn"
    except Exception as e:  # noqa: BLE001 —— 未安装或 CUDA 扩展加载失败都回退
        notes.append(f"attn_backend=auto：flash_attn 不可用（{type(e).__name__}: {e}），回退到 xformers")
        return "xformers"


def check_repo_and_deps(repo: str, attn_backend: str, need_gaussian_raster: bool, need_video: bool) -> None:
    """推理前检查官方仓库子模块与关键依赖，给出明确报错。

    必要性：Pipeline.from_pretrained 里有一个裸 except（trellis/pipelines/base.py:41-44），
    缺依赖时真实的 ImportError 会被吞掉并变成误导性的 HuggingFace 报错。
    """
    flexi = Path(repo) / "trellis" / "representations" / "mesh" / "flexicubes" / "flexicubes.py"
    if not flexi.exists():
        raise RuntimeError(
            f"官方仓库的 FlexiCubes 子模块未初始化（缺少 {flexi}）。cube2mesh.py:5 需要它。"
            f"请执行：git -C {repo} submodule update --init --recursive"
            "（只会检出父仓库固定的子模块 commit，不会更新 TRELLIS 本身）"
        )
    required = [
        "torch", "torchvision", "numpy", "PIL", "cv2", "easydict", "tqdm", "safetensors", "huggingface_hub",
        "rembg",          # trellis_image_to_3d.py:9 顶层导入（即使输入自带 alpha 也必须装）
        "transformers",   # trellis_text_to_3d.py:5 顶层导入（pipelines/__init__.py 会一并导入）
        "open3d",         # trellis_text_to_3d.py:6 顶层导入
        "spconv",         # 稀疏卷积后端
        "kaolin",         # FlexiCubes 子模块 flexicubes.py:17
        "utils3d", "nvdiffrast", "trimesh", "xatlas", "pyvista", "pymeshfix", "igraph", "plyfile",
        attn_backend,
    ]
    if need_gaussian_raster:
        # to_glb 烘焙纹理 / render_video 都要渲染 Gaussian（renderers/gaussian_render.py:58 惰性导入）
        required.append("diff_gaussian_rasterization")
    if need_video:
        required.append("imageio")
    missing = []
    for mod in required:
        try:
            if importlib.util.find_spec(mod) is None:
                missing.append(mod)
        except Exception:  # noqa: BLE001
            missing.append(mod)
    if missing:
        raise RuntimeError(
            f"TRELLIS 环境缺少依赖: {missing}。请按 environments/trellis.yaml 安装（来源：官方 setup.sh）。"
        )


def collect_versions() -> Dict[str, Any]:
    """记录关键依赖版本，便于复现。"""
    from importlib import metadata as im

    def ver(*names: str) -> Optional[str]:
        for n in names:
            try:
                return im.version(n)
            except Exception:  # noqa: BLE001
                continue
        return None

    out: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "torch": ver("torch"),
        "torchvision": ver("torchvision"),
        "xformers": ver("xformers"),
        "flash_attn": ver("flash-attn", "flash_attn"),
        "spconv": ver("spconv-cu118", "spconv-cu120", "spconv-cu121", "spconv-cu124", "spconv"),
        "kaolin": ver("kaolin"),
        "nvdiffrast": ver("nvdiffrast"),
        "utils3d": ver("utils3d"),
        "diff_gaussian_rasterization": ver("diff_gaussian_rasterization", "diff-gaussian-rasterization"),
        "diffoctreerast": ver("diffoctreerast"),
        "numpy": ver("numpy"),
        "pillow": ver("pillow", "Pillow"),
        "trimesh": ver("trimesh"),
        "xatlas": ver("xatlas"),
        "pyvista": ver("pyvista"),
        "pymeshfix": ver("pymeshfix"),
        "rembg": ver("rembg"),
        "huggingface_hub": ver("huggingface_hub", "huggingface-hub"),
    }
    try:
        import torch

        out["torch_cuda"] = torch.version.cuda
        out["cudnn"] = torch.backends.cudnn.version()
    except Exception:  # noqa: BLE001
        pass
    return out


# ----------------------------------------------------------------------------
# 权重
# ----------------------------------------------------------------------------
def resolve_model_dir(params: Dict[str, Any], notes: List[str]) -> str:
    """返回含 pipeline.json 的本地目录，交给官方 from_pretrained。

    官方 from_pretrained 既接受 HF 仓库名也接受本地目录（base.py:28、models/__init__.py:52），
    但走 HF 仓库名时 hf_hub_download 不带 revision（始终取 main）。为了固定权重版本，
    这里先用 snapshot_download(revision=...) 取到本地快照目录，再走官方的"本地目录"分支。
    """
    local = params.get("local_model_dir")
    if local:
        if not (Path(local) / "pipeline.json").exists():
            raise FileNotFoundError(f"local_model_dir={local} 下没有 pipeline.json")
        return str(local)

    from huggingface_hub import snapshot_download

    kwargs = dict(
        repo_id=params["hf_repo"],
        revision=params["hf_revision"],
        allow_patterns=params.get("hf_allow_patterns") or None,
    )
    try:
        return snapshot_download(**kwargs)
    except Exception as e:  # noqa: BLE001 —— 无网络时回退到本地缓存
        try:
            path = snapshot_download(local_files_only=True, **kwargs)
        except Exception:  # noqa: BLE001
            raise RuntimeError(
                f"无法获取权重 {params['hf_repo']}@{params['hf_revision']}：联网下载失败（{type(e).__name__}: {e}），"
                f"本地缓存 HF_HUB_CACHE={os.environ.get('HF_HUB_CACHE')} 中也没有完整快照"
            ) from e
        notes.append(f"联网校验权重失败（{type(e).__name__}），已使用本地缓存快照")
        return path


# ----------------------------------------------------------------------------
# 低显存：适配器级的分阶段搬运（官方没有低显存选项）
# ----------------------------------------------------------------------------
def make_staged_offload_class(base_cls):
    """构造 TrellisImageTo3DPipeline 的子类：各子模型只在用到的阶段驻留 GPU。

    * 这是**适配器实现，不是官方功能**。官方仓库没有 low_vram / offload 开关，
      示例代码是 `pipeline.cuda()` 把全部模型常驻显存（example_multi_image.py:15）。
    * 不改官方源码：`run_multi_image` 仍是继承来的官方方法，它内部通过 self 调用的
      get_cond / sample_sparse_structure / sample_slat / decode_slat 被这里包了一层"搬上 GPU → 调官方实现 → 搬回 CPU"。
    * 数值结果不变：计算内容、调用顺序、随机数消耗都与官方相同（噪声本来就在 CPU 上生成再 .to(device)，
      trellis_image_to_3d.py:179,236）。
    * 只减少"权重常驻"占用，不降低单个阶段的激活峰值（如 256^3 网格提取、to_glb 烘焙）。
    """
    import torch

    class StagedOffloadTrellisPipeline(base_cls):
        _amv_exec_device = torch.device("cuda")

        @property
        def device(self):
            # 官方 device 属性返回"第一个带 device 属性的模型"所在设备（base.py:50-58），
            # 分阶段搬运时它可能是 CPU，这里固定为执行设备。
            return self._amv_exec_device

        @contextlib.contextmanager
        def _amv_on_gpu(self, *names):
            for n in names:
                self.models[n].to(self._amv_exec_device)
            try:
                yield
            finally:
                for n in names:
                    self.models[n].to("cpu")
                torch.cuda.empty_cache()

        def get_cond(self, image):
            with self._amv_on_gpu("image_cond_model"):
                return super().get_cond(image)

        def sample_sparse_structure(self, cond, num_samples=1, sampler_params={}):
            with self._amv_on_gpu("sparse_structure_flow_model", "sparse_structure_decoder"):
                return super().sample_sparse_structure(cond, num_samples, sampler_params)

        def sample_slat(self, cond, coords, sampler_params={}):
            with self._amv_on_gpu("slat_flow_model"):
                return super().sample_slat(cond, coords, sampler_params)

        def decode_slat(self, slat, formats=["mesh", "gaussian", "radiance_field"]):
            ret = {}
            for fmt, key in _DECODER_KEYS:
                if fmt in formats:
                    with self._amv_on_gpu(key):
                        ret.update(super().decode_slat(slat, [fmt]))
            return ret

    return StagedOffloadTrellisPipeline


# ----------------------------------------------------------------------------
# 计时插桩（不改变官方函数行为，只测耗时）
# ----------------------------------------------------------------------------
def _timed(fn, sink: Dict[str, float], name: str):
    def inner(*args, **kwargs):
        C.cuda_sync()
        t0 = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            C.cuda_sync()
            sink[name] = sink.get(name, 0.0) + (time.perf_counter() - t0)

    return inner


@contextlib.contextmanager
def timed_module_functions(module, names: List[str], sink: Dict[str, float]):
    """临时把 module 里的若干函数换成带计时的包装（to_glb 在调用时按模块全局名查找它们）。"""
    originals = {n: getattr(module, n) for n in names}
    for n, fn in originals.items():
        setattr(module, n, _timed(fn, sink, n))
    try:
        yield
    finally:
        for n, fn in originals.items():
            setattr(module, n, fn)


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
def _run(req: Dict[str, Any], resp: Dict[str, Any], timer: C.Timer, extra_timings: Dict[str, float]) -> None:
    meta: Dict[str, Any] = resp["metadata"]
    notes: List[str] = meta["notes"]
    out_dir = Path(req["output_dir"])
    seed = int(req["seed"])

    if req.get("stage", "run") != "run":
        raise C.UnsupportedInput(f"trellis worker 只支持 stage='run'，收到 {req.get('stage')!r}")

    params = resolve_params(req.get("params"))
    mode = params["multi_image_mode"]
    ss_params = dict(params["sparse_structure_sampler_params"])
    slat_params = dict(params["slat_sampler_params"])
    glb_cfg = params["to_glb"]
    generate_texture = bool(req.get("generate_texture", True))

    # ---- 视图顺序 ------------------------------------------------------------
    views = order_views(req, params["view_order"], notes)
    names = [v["name"] for v in views]
    n_img = len(views)
    meta["view_order"] = names
    meta["view_mapping"] = {v["name"]: f"images[{i}]" for i, v in enumerate(views)}
    meta["view_azimuth_deg"] = {v["name"]: float(v["azimuth_deg"]) for v in views}
    meta["camera_model_used"] = "none (image-conditioned, no explicit camera)"
    meta["camera_notes"] = (
        "run_multi_image 的签名只有 images，没有任何相机/位姿/视角编号参数（trellis_image_to_3d.py:343-353）；"
        "条件只是每张图的 DINOv2 patch token（:118-160）。request 里的 c2w / ortho_scale / fov 全部未被使用。"
        "训练时条件图是随机视角的透视渲染（fov 10°~70°，dataset_toolkits/render_cond.py:38），"
        "基准的正交设定图不在该分布内。"
    )
    multi_meta: Dict[str, Any] = {
        "mode": mode,
        "num_images": n_img,
        "sparse_structure_steps": ss_params["steps"],
        "slat_steps": slat_params["steps"],
    }
    if mode == "stochastic":
        # 复算官方调度：cond_indices = (np.arange(num_steps) % num_images)（trellis_image_to_3d.py:309）
        multi_meta["stochastic_schedule_sparse_structure"] = [names[i % n_img] for i in range(ss_params["steps"])]
        multi_meta["stochastic_schedule_slat"] = [names[i % n_img] for i in range(slat_params["steps"])]
        for key, steps in (("sparse_structure_sampler", ss_params["steps"]), ("slat_sampler", slat_params["steps"])):
            if n_img > steps:
                notes.append(
                    f"stochastic 模式下 {key} 的 steps={steps} 小于图片数 {n_img}："
                    f"排在第 {steps} 位之后的视图完全不会被用到（官方只打印警告，trellis_image_to_3d.py:305-307）"
                )
            elif steps % n_img != 0:
                notes.append(f"stochastic 模式下 {key} 的 steps={steps} 不能被图片数 {n_img} 整除，各视图获得的步数不相等")
    else:
        multi_meta["multidiffusion_note"] = (
            "每步对全部图片各做一次条件前向并取平均（trellis_image_to_3d.py:315-330），"
            "与图片顺序无关（仅浮点求和顺序），对 steps 无约束，耗时约随图片数线性增长"
        )
    if n_img == 1:
        notes.append("只有 1 个视图：仍调用 run_multi_image，此时其采样过程与官方单图 run 的计算等价")
    meta["multi_image"] = multi_meta

    # ---- 读取图像（先于模型加载，输入有问题时尽早失败） ---------------------------
    with timer("preprocess"):
        images_rgba = []
        crop_infos: Dict[str, Any] = {}
        for v in views:
            img, has_alpha = load_view_rgba(v, notes)
            info = official_crop_info(img)
            info["has_alpha_input"] = has_alpha
            crop_infos[v["name"]] = info
            if has_alpha and info["bbox_xyxy"] is None:
                raise C.UnsupportedInput(
                    f"视图 {v['name']!r} 没有 alpha > 0.8*255 的前景像素，官方 preprocess_image 无法计算包围盒"
                )
            if params["preprocess_mode"] == "aligned" and (not has_alpha or info["alpha_all_255"]):
                raise C.UnsupportedInput(
                    f"preprocess_mode='aligned' 要求输入带有效 alpha 的 RGBA 图，视图 {v['name']!r} 不满足"
                )
            if params["preprocess_mode"] == "official" and info["alpha_all_255"]:
                notes.append(
                    f"视图 {v['name']!r} 的 alpha 全为 255：官方 preprocess_image 会改用 rembg(u2net) 抠图"
                    "（trellis_image_to_3d.py:94-102，首次需要下载 u2net 权重）"
                )
            images_rgba.append(img)
    scales = [i["official_scale_to_518"] for i in crop_infos.values() if i.get("official_scale_to_518")]
    scale_spread = (max(scales) / min(scales) - 1.0) if scales else None
    use_official_preprocess = params["preprocess_mode"] == "official"
    meta["preprocess"] = {
        "mode": params["preprocess_mode"],
        "run_multi_image_preprocess_image": use_official_preprocess,
        "per_view": crop_infos,
        "official_per_view_scale_spread": scale_spread,
        "fact": (
            "官方 preprocess_image 对每张图各自处理：已有 alpha（非全 255）时跳过 rembg，"
            "按 alpha>0.8*255 的包围盒取正方形（边长=最大边×1.2）裁剪，LANCZOS 缩放到 518×518，"
            "RGB 乘 alpha 合成到黑底（trellis_image_to_3d.py:82-116）。"
            "逐视图独立裁剪会破坏视图间的相对尺度与对齐。"
        ),
    }
    if use_official_preprocess and scale_spread is not None and scale_spread > 0.02:
        notes.append(
            f"官方逐视图裁剪使各视图缩放不一致：最大/最小缩放比相差 {scale_spread * 100:.1f}%"
            "（详见 metadata.preprocess.per_view[*].official_scale_to_518）"
        )

    # ---- 运行环境 -------------------------------------------------------------
    C.require_cuda(req, "TRELLIS")
    attn_backend = select_attn_backend(params["attn_backend"], notes)
    # 以下环境变量必须在 import trellis 之前设置（modules/attention/__init__.py:12、
    # modules/sparse/__init__.py:16-18、modules/sparse/conv/__init__.py:10）
    os.environ["ATTN_BACKEND"] = attn_backend
    os.environ["SPCONV_ALGO"] = params["spconv_algo"]
    repo = C.add_repo_to_path(req)
    check_repo_and_deps(
        repo,
        attn_backend,
        need_gaussian_raster=generate_texture or bool(params["render_video"]),
        need_video=bool(params["render_video"]),
    )
    meta["backend"] = {"ATTN_BACKEND": attn_backend, "SPCONV_ALGO": params["spconv_algo"]}
    meta["versions"] = collect_versions()

    import numpy as np
    import torch

    # ---- 加载模型 -------------------------------------------------------------
    with timer("model_load"):
        model_dir = resolve_model_dir(params, notes)
        from trellis.pipelines import TrellisImageTo3DPipeline
        from trellis.utils import postprocessing_utils, render_utils

        # 官方加载入口（example_multi_image.py:14）。内部还会 torch.hub.load DINOv2
        # （trellis_image_to_3d.py:74，首次需联网，缓存到 TORCH_HOME）。
        pipeline = TrellisImageTo3DPipeline.from_pretrained(model_dir)
        staged_offload = bool(req.get("low_vram", True)) and bool(params["low_vram_offload"])
        if staged_offload:
            pipeline.__class__ = make_staged_offload_class(type(pipeline))
        else:
            pipeline.cuda()  # 官方做法：全部模型常驻 GPU（example_multi_image.py:15）
    meta["model"] = {
        "hf_repo": params["hf_repo"],
        "hf_revision": params["hf_revision"],
        "model_dir": model_dir,
        "image_cond_model": "DINOv2 via torch.hub.load('facebookresearch/dinov2', ...)（官方未固定其代码版本）",
        "torch_hub_dir": torch.hub.get_dir(),
        "sparse_structure_sampler": type(pipeline.sparse_structure_sampler).__name__,
        "slat_sampler": type(pipeline.slat_sampler).__name__,
        "checkpoint_default_sparse_structure_sampler_params": dict(pipeline.sparse_structure_sampler_params),
        "checkpoint_default_slat_sampler_params": dict(pipeline.slat_sampler_params),
    }
    meta["sampler_params"] = {
        "sparse_structure_sampler_params": ss_params,
        "slat_sampler_params": slat_params,
        "effective_sparse_structure": {**pipeline.sparse_structure_sampler_params, **ss_params},
        "effective_slat": {**pipeline.slat_sampler_params, **slat_params},
        "num_samples": 1,
        "seed": seed,
    }
    meta["low_vram"] = {
        "requested": bool(req.get("low_vram", True)),
        "official_low_vram_option": "none（官方仓库没有 low_vram / offload 选项；fp16 由权重自带的 config 决定）",
        "adapter_staged_offload": staged_offload,
        "decode_formats_restricted": True,
    }

    # ---- 预处理 ---------------------------------------------------------------
    with timer("preprocess"):
        prep_dir = out_dir / "preprocessed"
        prep_dir.mkdir(parents=True, exist_ok=True)
        if use_official_preprocess:
            # 推理输入：原始 RGBA，交给 run_multi_image(preprocess_image=True) 内部处理。
            images_in = images_rgba
            # 另用同一个官方函数生成一份副本落盘，仅供检查（与推理内部的结果逐像素相同）。
            debug_images = [pipeline.preprocess_image(img) for img in images_rgba]
        else:
            images_in = [aligned_preprocess(img) for img in images_rgba]
            debug_images = images_in
        for i, (v, im) in enumerate(zip(views, debug_images)):
            p = prep_dir / f"{i:02d}_{v['name']}.png"
            im.save(p)
            resp["extra_files"][f"preprocessed_{v['name']}"] = str(p)

    # ---- 采样 + 解码（官方 run_multi_image） -------------------------------------
    formats = ["mesh", "gaussian"]
    if params["save_radiance_field"]:
        formats.append("radiance_field")
    meta["formats"] = formats
    stage_sink: Dict[str, float] = {}
    for name in ("get_cond", "sample_sparse_structure", "sample_slat", "decode_slat"):
        setattr(pipeline, name, _timed(getattr(pipeline, name), stage_sink, name))
    with timer("geometry"):
        outputs = pipeline.run_multi_image(
            images_in,
            num_samples=1,
            seed=seed,
            sparse_structure_sampler_params=ss_params,
            slat_sampler_params=slat_params,
            formats=formats,
            preprocess_image=use_official_preprocess,
            mode=mode,
        )
    meta["geometry_stage_breakdown_sec"] = stage_sink
    meta["timing_notes"] = (
        "geometry = run_multi_image 整体（条件编码 + 稀疏结构采样 + SLat 采样 + 解码 mesh/gaussian）；"
        "TRELLIS 的几何与外观由同一个 SLat 联合生成，无法拆成纯几何时间。"
        "postprocess = to_glb 内的 postprocess_mesh（减面 + 补洞）；"
        "texture = to_glb 其余部分（xatlas 展 UV + 渲染 100 个 Gaussian 视图 + 纹理优化烘焙）。"
    )
    mesh = outputs["mesh"][0]
    gaussian = outputs["gaussian"][0]
    radiance_field = outputs["radiance_field"][0] if "radiance_field" in outputs else None

    # 模型已用完，释放权重占用的显存后再做后处理
    del pipeline
    C.release_cuda()

    if not mesh.success:
        raise RuntimeError("TRELLIS 网格解码结果为空（MeshExtractResult.success=False，cube2mesh.py:20）")

    mats = canonical_matrices(float(params["extra_yaw_deg"]), params["gaussian_ply_transform"])

    # ---- 保存原始输出 ----------------------------------------------------------
    with timer("export"):
        import trimesh

        raw_v = mesh.vertices.detach().float().cpu().numpy()
        raw_f = mesh.faces.detach().cpu().numpy()
        raw_path = out_dir / "mesh_raw.ply"
        # process=False：不合并顶点、不改面序，原样保存 FlexiCubes 输出（内部 Z-up 坐标）
        trimesh.Trimesh(vertices=raw_v, faces=raw_f, process=False).export(str(raw_path))
        resp["raw_mesh_path"] = str(raw_path)
        meta["raw_mesh"] = {
            "num_vertices": int(raw_v.shape[0]),
            "num_faces": int(raw_f.shape[0]),
            "frame": "TRELLIS 内部坐标：+Z 上、正面 -Y（数据先验）、范围约 [-0.5,0.5]^3",
            "flexicubes_resolution": int(getattr(mesh, "res", 0)) or None,
        }
        if params["save_raw_vertex_attrs"] and getattr(mesh, "vertex_attrs", None) is not None:
            # vertex_attrs[:, :3] 为颜色、[:, 3:] 为法线图（renderers/mesh_renderer.py 的 color / normal_map 分支）
            attr_path = out_dir / "mesh_raw_vertex_attrs.npy"
            np.save(attr_path, mesh.vertex_attrs.detach().float().cpu().numpy())
            resp["extra_files"]["raw_mesh_vertex_attrs"] = str(attr_path)

        if params["save_gaussian"]:
            gs_path = out_dir / "gaussian.ply"
            if params["gaussian_ply_transform"] == "official":
                gaussian.save_ply(str(gs_path))  # 官方默认 transform（example.py 的用法）
            else:
                gaussian.save_ply(str(gs_path), transform=None)  # 保持内部 Z-up 坐标
            resp["gaussian_path"] = str(gs_path)
            meta["gaussian"] = {
                "num_gaussians": int(gaussian.get_xyz.shape[0]),
                "ply_transform": params["gaussian_ply_transform"],
                "frame": (
                    "官方 save_ply 默认变换后：Y 朝下、正面 -Z（(x,y,z)->(x,-z,y)）"
                    if params["gaussian_ply_transform"] == "official"
                    else "TRELLIS 内部坐标：+Z 上、正面 -Y"
                ),
                "note": "把 Gaussian 转到 canonical 时，除位置外还要用同一旋转左乘每个高斯的旋转（四元数）",
            }

        if radiance_field is not None:
            rf_path = out_dir / "radiance_field.pt"
            state = {
                k: (val.detach().cpu() if torch.is_tensor(val) else val)
                for k, val in radiance_field.state_dict().items()  # DfsOctree.state_dict（octree_dfs.py:159）
            }
            state["aabb"] = radiance_field.aabb.detach().cpu()
            state["resolution"] = int(radiance_field.resolution)
            torch.save(state, rf_path)
            resp["extra_files"]["radiance_field"] = str(rf_path)
            meta["radiance_field"] = {
                "format": "torch.save(Strivec.state_dict() + aabb + resolution)；官方没有提供辐射场导出函数",
                "frame": "TRELLIS 内部坐标（同原始 mesh，用 metadata.raw_mesh_to_canonical）",
            }

    # ---- 可选：官方 render_utils 视频 -------------------------------------------
    if params["render_video"]:
        with timer("render_video"):
            import imageio

            vcfg = params["video"]
            kw = dict(
                resolution=int(vcfg["resolution"]),
                bg_color=tuple(vcfg["bg_color"]),
                num_frames=int(vcfg["num_frames"]),
                r=vcfg["r"],
                fov=vcfg["fov"],
            )
            # 与 example_multi_image.py:43-46 相同：左 Gaussian 颜色、右 mesh 法线
            video_gs = render_utils.render_video(gaussian, **kw)["color"]
            video_mesh = render_utils.render_video(mesh, **kw)["normal"]
            frames = [np.concatenate([a, b], axis=1) for a, b in zip(video_gs, video_mesh)]
            video_path = out_dir / "official_video_gs_mesh.mp4"
            imageio.mimsave(str(video_path), frames, fps=int(vcfg["fps"]))
            resp["extra_files"]["official_video"] = str(video_path)
            del video_gs, video_mesh, frames
            if radiance_field is not None:
                try:
                    video_rf = render_utils.render_video(radiance_field, **kw)["color"]
                    rf_video_path = out_dir / "official_video_rf.mp4"
                    imageio.mimsave(str(rf_video_path), video_rf, fps=int(vcfg["fps"]))
                    resp["extra_files"]["official_video_radiance_field"] = str(rf_video_path)
                    del video_rf
                except Exception as e:  # noqa: BLE001 —— 需要可选依赖 diffoctreerast
                    notes.append(f"辐射场视频渲染失败（{type(e).__name__}: {e}），已跳过")
            meta["video"] = dict(vcfg)
        C.release_cuda()

    # ---- 官方后处理 to_glb ------------------------------------------------------
    simplify = float(glb_cfg["simplify"])
    to_glb_kwargs = dict(
        simplify=simplify,
        fill_holes=bool(glb_cfg["fill_holes"]),
        fill_holes_max_size=float(glb_cfg["fill_holes_max_size"]),
        texture_size=int(glb_cfg["texture_size"]),
        debug=False,
        verbose=bool(glb_cfg["verbose"]),
    )
    derived_nbe = int(250 * np.sqrt(1 - simplify))  # postprocessing_utils.py:432
    meta["to_glb"] = {
        "called": False,
        "args": dict(to_glb_kwargs),
        "appearance_source": "gaussian（to_glb 的 app_rep，与官方示例一致）",
        "semantics": {
            "simplify": "要**移除**的三角面比例（pyvista decimate 的 target_reduction）；0.95 即保留约 5%；>0 才会减面",
            "texture_size": "烘焙纹理的边长（像素），输出单张 baseColor 贴图",
            "fill_holes_max_size": "允许填补/切除的孔洞环面积上限",
        },
        "hardcoded_internals": {
            "fill_holes_max_hole_nbe": derived_nbe,
            "fill_holes_resolution": 1024,
            "fill_holes_num_views": 1000,
            "uv_unwrap": "xatlas.parametrize 默认参数",
            "bake_observations": "render_multiview(resolution=1024, nviews=100), r=2, fov=40°",
            "bake_mode": "opt（Adam 2500 步，lambda_tv=0.01）",
            "material": "PBRMaterial(roughnessFactor=1.0, baseColorTexture=texture)",
            "axis_transform": "vertices @ [[1,0,0],[0,0,-1],[0,1,0]]  即 (x,y,z)->(x,z,-y)，Z-up -> Y-up",
        },
        "source": "trellis/utils/postprocessing_utils.py:399-464",
    }

    if generate_texture:
        if simplify <= 0:
            notes.append("to_glb.simplify=0：不减面，xatlas 展 UV 与纹理烘焙会在数百万面的原始网格上进行，非常慢")
        C.stage("texture")
        # bake_texture 用 np.random.randint 选优化视角（postprocessing_utils.py:376）。
        # 这里重新播种，使纹理烘焙不受前面步骤消耗随机数多少的影响（适配器补充）。
        np.random.seed(seed)
        glb_sink: Dict[str, float] = {}
        C.cuda_sync()
        t0 = time.perf_counter()
        with timed_module_functions(
            postprocessing_utils, ["postprocess_mesh", "parametrize_mesh", "render_multiview", "bake_texture"], glb_sink
        ):
            # 注意：to_glb 的纹理优化需要梯度，不能放在 torch.no_grad() 里
            glb = postprocessing_utils.to_glb(gaussian, mesh, **to_glb_kwargs)
        C.cuda_sync()
        to_glb_total = time.perf_counter() - t0
        glb_path = out_dir / "textured.glb"
        glb.export(str(glb_path))
        resp["textured_mesh_path"] = str(glb_path)
        extra_timings["postprocess"] = glb_sink.get("postprocess_mesh", 0.0)
        extra_timings["texture"] = max(to_glb_total - glb_sink.get("postprocess_mesh", 0.0), 0.0)
        meta["to_glb"].update(
            {
                "called": True,
                "elapsed_sec": to_glb_total,
                "breakdown_sec": glb_sink,
                "output_num_vertices": int(len(glb.vertices)),
                "output_num_faces": int(len(glb.faces)),
                "frame": "glTF 约定：+Y 上、正面 +Z（即 canonical 朝向）",
            }
        )
        meta["texture_note"] = (
            "纹理由官方 to_glb 从生成的 3D Gaussian 的 100 个渲染视图烘焙得到，"
            "**不是**把输入设定图投影到网格上；输入图只作为生成条件。"
        )
    else:
        notes.append("generate_texture=false：未调用 to_glb，没有带纹理的 GLB")
        if params["postprocess_geometry_when_untextured"]:
            C.stage("postprocess")
            C.cuda_sync()
            t0 = time.perf_counter()
            # 与 to_glb 内部完全相同的实参调用官方 postprocess_mesh（postprocessing_utils.py:426-437），只做几何
            pp_v, pp_f = postprocessing_utils.postprocess_mesh(
                mesh.vertices.detach().cpu().numpy(),
                mesh.faces.detach().cpu().numpy(),
                simplify=simplify > 0,
                simplify_ratio=simplify,
                fill_holes=to_glb_kwargs["fill_holes"],
                fill_holes_max_hole_size=to_glb_kwargs["fill_holes_max_size"],
                fill_holes_max_hole_nbe=derived_nbe,
                fill_holes_resolution=1024,
                fill_holes_num_views=1000,
                debug=False,
                verbose=to_glb_kwargs["verbose"],
            )
            C.cuda_sync()
            extra_timings["postprocess"] = time.perf_counter() - t0
            pp_path = out_dir / "mesh_postprocessed_untextured.ply"
            trimesh.Trimesh(vertices=np.asarray(pp_v), faces=np.asarray(pp_f), process=False).export(str(pp_path))
            resp["extra_files"]["postprocessed_mesh_untextured"] = str(pp_path)
            meta["postprocessed_mesh_untextured"] = {
                "num_vertices": int(len(pp_v)),
                "num_faces": int(len(pp_f)),
                "frame": "TRELLIS 内部坐标（同原始 mesh，用 metadata.raw_mesh_to_canonical）",
                "source": "postprocessing_utils.postprocess_mesh（减面 + 补洞），未做 UV / 纹理 / 轴变换",
            }

    # ---- 坐标系 ---------------------------------------------------------------
    meta["textured_glb_to_canonical"] = mats["textured_glb"]
    meta["raw_mesh_to_canonical"] = mats["raw_mesh"]
    meta["gaussian_to_canonical"] = mats["gaussian"]
    if resp["textured_mesh_path"]:
        resp["raw_to_canonical"] = mats["textured_glb"]
        meta["raw_to_canonical_applies_to"] = "textured_mesh_path"
    else:
        # 没有 GLB 时顶层矩阵改为对应原始网格，避免主环境把单位阵用到 Z-up 的原始网格上
        resp["raw_to_canonical"] = mats["raw_mesh"]
        meta["raw_to_canonical_applies_to"] = "raw_mesh_path"
    meta["orientation"] = {
        "extra_yaw_deg": float(params["extra_yaw_deg"]),
        "assumption": (
            "TRELLIS 不接收相机，输出朝向不由任何一张输入图决定，而是模型从训练数据学到的规范朝向"
            "（Blender 世界系：+Z 上、正面 -Y）。上/下方向由源码的轴变换保证；"
            "绕竖直轴的朝向（正面是否确为 -Y）是数据先验，个别样本可能相差 90°/180°，尚未在 GPU 上实测。"
        ),
        "recommendation": "主环境应在标准化后做一次绕 +Y 的 4 向（0/90/180/270°）朝向校验；系统性偏差可用 params.extra_yaw_deg 修正",
    }


def main(req: Dict[str, Any], resp: Dict[str, Any]) -> None:
    resp["metadata"] = {
        "adapter": "workers/trellis_worker.py",
        "adapter_version": ADAPTER_VERSION,
        "official_entry": OFFICIAL_ENTRY,
        "notes": [],
    }
    timer = C.Timer()
    extra_timings: Dict[str, float] = {}
    try:
        _run(req, resp, timer, extra_timings)
    finally:
        # 无论成功失败都写出已完成阶段的计时
        timings = timer.as_dict()
        timings.update(extra_timings)
        resp["timings"] = timings
        C.release_cuda()


if __name__ == "__main__":
    sys.exit(C.run_worker(main))
