# -*- coding: utf-8 -*-
"""LGM-Adapted worker（Pipeline ID: lgm）。

做什么
------
官方 LGM 的流程是「单图 → ImageDream/MVDream 生成 4 视图 → U-Net 预测多视图 Gaussian → (可选) convert.py 转网格」。
本适配器**跳过 ImageDream/MVDream**，把用户提供的 4 张真实设定图直接喂给官方预训练网络：

    官方 infer.py:94-107::

        input_image = F.interpolate(...); TF.normalize(..., IMAGENET mean/std)
        input_image = torch.cat([input_image, rays_embeddings], dim=1).unsqueeze(0)   # [1, 4, 9, H, W]
        gaussians   = model.forward_gaussians(input_image)
        model.gs.save_ply(gaussians, path)

网格提取默认调用官方 convert.py（脚本式入口，只能整脚本执行，不能当模块 import）。

关键事实（证据见 docs/adapters/lgm.md）
----------------------------------------
* 输入张量 [1, 4, 9, 256, 256]：前 3 通道是白底 RGB 经 ImageNet mean/std 归一化，后 6 通道是 Plücker ray
  （cross(rays_o, rays_d), rays_d）。
* 视图数**硬编码为 4**（core/models.py:98 `x.reshape(B, 4, 14, ...)`；core/unet.py:24 `num_frames: int = 4`）。
* 官方默认 ray（core/models.py:61-85）：kiui.cam.orbit_camera(0, 0/90/180/270, radius=1.5)，fovy=49.1°。
  kiui 的方位角：x = r·cos(el)·sin(az)，z = r·cos(el)·cos(az) —— 0° 在 +Z，90° 在 +X，世界 +Y 向上，
  OpenGL 相机；与本项目 canonical 约定完全相同。因此 **LGM 槽位 i ↔ canonical azimuth = 90°·i**
  （槽位 1 = 相机在 +X = 协议里的 right），Gaussian / 网格坐标到 canonical 的旋转是单位阵。
* kiui 的俯仰角符号与 canonical 相反（y = -r·sin(el)）。

本文件只在模块顶层依赖标准库 + numpy；torch 等在 main() 内惰性导入。
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C  # noqa: E402

ADAPTER_VERSION = "1.0.0"
EXPECTED_REPO_COMMIT = "fe8d12cff8c827df7bb77a3c8e8b37408cb6fe4c"

# infer.py:23-24
IMAGENET_DEFAULT_MEAN = (0.485, 0.456, 0.406)
IMAGENET_DEFAULT_STD = (0.229, 0.224, 0.225)
# core/models.py:66-71 —— prepare_default_rays 的 4 个固定方位角（俯仰 0）
OFFICIAL_SLOT_AZIMUTHS_DEG = (0.0, 90.0, 180.0, 270.0)
NUM_INPUT_VIEWS = 4  # core/models.py:98、core/unet.py:24 硬编码
# convert.py 中写死的超参（不是命令行选项）；commit fe8d12c
CONVERT_HARDCODED = {
    "fit_nerf": {"iters": 512, "resolution": 128},
    "fit_mesh": {
        "iters": 2048,
        "resolution": 512,
        "decimate_target": 50000,
        "marching_cubes_grid": 256,
        "density_thresh": 10,
        "remesh_size": 0.01,
    },
    "fit_mesh_uv": {"iters": 512, "resolution": 512, "texture_resolution": 1024, "padding": 2},
}

DEFAULT_PARAMS: Dict[str, Any] = {
    # --- 模型 / 权重 ---
    "config_name": "big",  # core/options.py config_defaults 的键；官方发布的权重对应 big
    "hf_repo": "ashawkey/LGM",
    "hf_revision": "bc0097d24ffc5efc2e6a216edd579128f85f53ab",
    "checkpoint_filename": "model_fp16_fixrot.safetensors",  # readme「Pretrained Weights」推荐的推理权重
    "checkpoint_path": None,  # 可选：本地权重绝对路径，优先于 HF
    "use_fp16": True,  # infer.py:44,102：model.half() + autocast(float16)；仅 CUDA 生效
    # --- 相机 / ray ---
    "ray_mode": "official_default",  # "official_default"：model.prepare_default_rays；"request_cameras"：按请求方位角自建
    "azimuth_tolerance_deg": 1.0,
    "strict_camera_check": True,
    # --- 图像 ---
    # 把前景最长边缩放到画面的这个比例（四个视图用同一个比例，绕图像中心缩放）。
    # 0.8 = 官方 kiui.op.recenter(border_ratio=0.2)（infer.py:82、app.py:95,104）。None 表示不缩放。
    "object_frame_ratio": 0.8,
    # --- Gaussian 渲染（infer.py:109-148）---
    "gaussian_render": True,
    "render_azimuth_step": 2,
    "render_elevation": 0,
    "render_fps": 30,
    # --- 网格提取 ---
    # "official_convert"      ：只用官方 convert.py，失败即整体失败（默认，保证对比口径）
    # "official_then_compat"  ：官方失败/不可用时改用下面的兼容提取，并在 metadata 明确标注
    # "compat_density_mc"     ：直接用兼容提取（非官方：Gaussian 密度场 + marching cubes + 顶点色）
    # "none"                  ：只输出 Gaussian
    "mesh_extraction": "official_convert",
    "convert_mode": "inprocess",  # "inprocess"（runpy，同进程，显存统计完整）| "subprocess"
    "convert_force_cuda_rast": True,  # convert.py 默认用 dr.RasterizeGLContext()，无显示器的服务器需要 --force_cuda_rast
    "convert_timeout_sec": 3600,
    "compat_resolution": 192,
    "compat_density_threshold": 1.0,
    "compat_opacity_min": 0.005,  # 与官方 save_ply 的剪枝阈值一致（core/gs.py:116）
    # --- CPU 冒烟 ---
    "cpu_stub_cuda_extensions": True,
}

_MESH_MODES = ("official_convert", "official_then_compat", "compat_density_mc", "none")


# ----------------------------------------------------------------------------
# 纯 numpy 的相机推导（无 torch 也能单测）
# ----------------------------------------------------------------------------
def canonical_lookat_c2w(azimuth_deg: float, elevation_deg: float, distance: float = 1.0):
    """按 docs/WORKER_PROTOCOL.md 第 1 节构造 canonical 世界下的 OpenGL c2w（4×4）。"""
    import numpy as np

    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    pos = distance * np.array([math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)])
    z = pos / np.linalg.norm(pos)
    x = np.cross(np.array([0.0, 1.0, 0.0]), z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    c2w = np.eye(4)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = x, y, z, pos
    return c2w


def kiui_orbit_camera_np(elevation_deg: float, azimuth_deg: float, radius: float = 1.0):
    """kiui.cam.orbit_camera(opengl=True) + look_at 的 numpy 复刻（kiui 0.2.7 cam.py:59-114），仅用于自检。

    注意参数顺序是 (elevation, azimuth)，且 y = -r·sin(elevation)：kiui 的俯仰角为正时相机在下方。
    """
    import numpy as np

    el, az = math.radians(elevation_deg), math.radians(azimuth_deg)
    campos = np.array([radius * math.cos(el) * math.sin(az), -radius * math.sin(el), radius * math.cos(el) * math.cos(az)])
    forward = campos / np.linalg.norm(campos)  # opengl：forward = campos - target
    right = np.cross(np.array([0.0, 1.0, 0.0]), forward)
    right = right / np.linalg.norm(right)
    up = np.cross(forward, right)
    up = up / np.linalg.norm(up)
    T = np.eye(4)
    T[:3, :3] = np.stack([right, up, forward], axis=1)
    T[:3, 3] = campos
    return T


def rotation_angle_deg(Ra, Rb) -> float:
    import numpy as np

    R = np.asarray(Ra, dtype=np.float64)[:3, :3].T @ np.asarray(Rb, dtype=np.float64)[:3, :3]
    c = max(-1.0, min(1.0, (float(np.trace(R)) - 1.0) / 2.0))
    return math.degrees(math.acos(c))


def angular_diff_deg(a: float, b: float) -> float:
    return abs((float(a) - float(b) + 180.0) % 360.0 - 180.0)


# ----------------------------------------------------------------------------
# 视图选择（绝不复制 / 伪造视图）
# ----------------------------------------------------------------------------
def select_views_official(req: Dict[str, Any], tol_deg: float) -> Tuple[List[Dict[str, Any]], List[str]]:
    """official_default 模式：必须恰好能找到方位角 0/90/180/270、俯仰 0 的四张图。"""
    views = list(req.get("views", []))
    have = [(v.get("name"), float(v["azimuth_deg"]) % 360.0, float(v.get("elevation_deg", 0.0))) for v in views]
    if len(views) < NUM_INPUT_VIEWS:
        raise C.UnsupportedInput(
            f"LGM 的网络结构把输入视图数硬编码为 4（core/models.py:98、core/unet.py:24），收到 {len(views)} 个视图 "
            f"{have}。按基准规则不允许复制图片充当缺失视角，因此本样本对 LGM 标记为不支持。"
        )
    slots: List[Dict[str, Any]] = []
    missing: List[float] = []
    for az in OFFICIAL_SLOT_AZIMUTHS_DEG:
        v = C.nearest_view(req, az, tol_deg)
        if v is None:
            missing.append(az)
        else:
            slots.append(v)
    if missing:
        raise C.UnsupportedInput(
            f"LGM 官方默认 ray（prepare_default_rays，core/models.py:61-85）要求方位角 0/90/180/270°、俯仰 0° 的四张图，"
            f"缺少方位角 {missing}（容差 ±{tol_deg}°）。现有视图：{have}。"
            f"不允许复制图片充当缺失视角；若四张图的方位角不是正交的，可改用 params.ray_mode=request_cameras。"
        )
    if len({id(v) for v in slots}) != NUM_INPUT_VIEWS:
        raise C.UnsupportedInput(f"同一张图被匹配到了多个 LGM 槽位（方位角容差过大？）：{have}")
    ignored = [str(v.get("name")) for v in views if all(v is not s for s in slots)]
    return slots, ignored


def select_views_request_cameras(req: Dict[str, Any], max_abs_elevation_deg: float = 80.0) -> List[Dict[str, Any]]:
    """request_cameras 模式：恰好 4 张图；最接近 (az=0, el=0) 的作为参考视图排第一，其余按相对方位角升序。"""
    views = list(req.get("views", []))
    if len(views) != NUM_INPUT_VIEWS:
        raise C.UnsupportedInput(
            f"LGM 的输入视图数硬编码为 4（core/models.py:98），ray_mode=request_cameras 需要恰好 4 张图，"
            f"收到 {len(views)} 张：{[v.get('name') for v in views]}。不允许复制或丢弃视图来凑数。"
        )
    for v in views:
        if abs(float(v.get("elevation_deg", 0.0))) > max_abs_elevation_deg:
            raise C.UnsupportedInput(f"视图 {v.get('name')} 的俯仰角 {v.get('elevation_deg')}° 过大，look-at 退化。")
    keys = [(round(float(v["azimuth_deg"]) % 360.0, 1), round(float(v.get("elevation_deg", 0.0)), 1)) for v in views]
    if len(set(keys)) != NUM_INPUT_VIEWS:
        raise C.UnsupportedInput(f"存在相机方位完全相同的视图（疑似重复）：{keys}")
    ref = min(views, key=lambda v: (angular_diff_deg(float(v["azimuth_deg"]), 0.0) + abs(float(v.get("elevation_deg", 0.0)))))
    ref_az = float(ref["azimuth_deg"])
    rest = sorted((v for v in views if v is not ref), key=lambda v: (float(v["azimuth_deg"]) - ref_az) % 360.0)
    return [ref] + rest


# ----------------------------------------------------------------------------
# 图像
# ----------------------------------------------------------------------------
def alpha_bbox_extent_ratio(img) -> float:
    """前景（alpha>0，与 infer.py:79 `mask = carved_image[..., -1] > 0` 相同）包围盒最长边 / 画布边长。"""
    import numpy as np

    a = np.asarray(img)[..., 3] > 0
    if not a.any():
        raise C.UnsupportedInput("输入图的 alpha 通道全为 0，找不到前景。")
    ys, xs = np.nonzero(a)
    h = int(ys.max() - ys.min() + 1)
    w = int(xs.max() - xs.min() + 1)
    return max(h, w) / float(max(a.shape[0], a.shape[1]))


def fit_rgba_to_canvas(img, out_size: int, scale: float):
    """把正方形 RGBA 图缩放到 out_size 画布：内容绕图像中心再缩放 scale 倍（预乘 alpha + LANCZOS，一次重采样）。"""
    from PIL import Image

    n = max(1, int(round(out_size * scale)))
    resized = img.convert("RGBa").resize((n, n), Image.LANCZOS).convert("RGBA")
    if n == out_size:
        return resized
    canvas = Image.new("RGBA", (out_size, out_size), (0, 0, 0, 0))
    canvas.paste(resized, ((out_size - n) // 2, (out_size - n) // 2))  # 偏移为负时 PIL 自动裁剪
    return canvas


def prepare_input_images(views: List[Dict[str, Any]], input_size: int, object_frame_ratio: Optional[float]):
    """读取 4 张 RGBA 图 → 统一比例缩放 → 白底合成。返回 (float32 [4,H,W,3] in [0,1], 缩放倍数, 原始前景占比)。

    白底合成与 infer.py:88-89 相同：rgb * a + (1 - a)。
    """
    import numpy as np
    from PIL import Image

    pil = []
    for v in views:
        im = Image.open(v["image"]).convert("RGBA")
        if im.size[0] != im.size[1]:
            raise C.UnsupportedInput(f"输入图必须是正方形画布（协议第 2 节），{v['image']} 的尺寸是 {im.size}")
        pil.append(im)
    if len({im.size for im in pil}) != 1:
        raise C.UnsupportedInput(f"各视图分辨率不一致：{[im.size for im in pil]}")
    measured = max(alpha_bbox_extent_ratio(im) for im in pil)
    scale = 1.0 if not object_frame_ratio else float(object_frame_ratio) / measured
    out = []
    for im in pil:
        arr = np.asarray(fit_rgba_to_canvas(im, input_size, scale), dtype=np.float32) / 255.0
        out.append(arr[..., :3] * arr[..., 3:4] + (1.0 - arr[..., 3:4]))
    return np.stack(out, axis=0).astype(np.float32), scale, measured


# ----------------------------------------------------------------------------
# CPU 冒烟用：占位模块 / 只含前向的模型
# ----------------------------------------------------------------------------
def _stub_module(name: str, reason: str) -> types.ModuleType:
    mod = types.ModuleType(name)

    def __getattr__(attr: str):  # PEP 562
        if attr.startswith("__"):
            raise AttributeError(attr)

        def _unavailable(*_a, **_k):
            raise RuntimeError(f"{name}.{attr} 不可用（占位模块）：{reason}")

        return _unavailable

    mod.__getattr__ = __getattr__  # type: ignore[attr-defined]
    return mod


def ensure_gaussian_rasterizer_importable(use_cuda: bool, allow_stub: bool, notes: List[str]) -> bool:
    """core/gs.py:7 在模块顶层 import diff_gaussian_rasterization（CUDA 扩展）。CPU 模式下缺失时放占位模块。"""
    try:
        import diff_gaussian_rasterization  # noqa: F401

        return False
    except Exception as e:  # noqa: BLE001
        if use_cuda or not allow_stub:
            raise
        reason = f"diff_gaussian_rasterization 导入失败（{type(e).__name__}: {e}）；device=cpu 的路径不会做 Gaussian 光栅化"
        sys.modules["diff_gaussian_rasterization"] = _stub_module("diff_gaussian_rasterization", reason)
        notes.append("CPU 冒烟：diff_gaussian_rasterization 无法导入，已用占位模块顶替（仅为让 core.gs 能 import）。原因：" + reason)
        return True


def build_forward_only_lgm(opt):
    """仅用于 device=cpu：构造一个不含 GaussianRenderer 的 LGM。

    官方 LGM.__init__（core/models.py:15-49）会创建 GaussianRenderer，而 core/gs.py:20 把背景色张量硬编码到
    device="cuda"，没有 CUDA 时直接抛错。这里继承官方 LGM，仅重写 __init__：U-Net、1×1 卷积、各激活函数与
    core/models.py:23-44 逐行相同，forward_gaussians / prepare_default_rays 仍是官方实现。
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from core.models import LGM
    from core.unet import UNet

    class LGMForwardOnly(LGM):  # type: ignore[misc, valid-type]
        def __init__(self, opt):
            nn.Module.__init__(self)
            self.opt = opt
            self.unet = UNet(
                9, 14,
                down_channels=self.opt.down_channels,
                down_attention=self.opt.down_attention,
                mid_attention=self.opt.mid_attention,
                up_channels=self.opt.up_channels,
                up_attention=self.opt.up_attention,
            )
            self.conv = nn.Conv2d(14, 14, kernel_size=1)
            self.gs = None  # 没有渲染器
            self.pos_act = lambda x: x.clamp(-1, 1)
            self.scale_act = lambda x: 0.1 * F.softplus(x)
            self.opacity_act = lambda x: torch.sigmoid(x)
            self.rot_act = lambda x: F.normalize(x, dim=-1)
            self.rgb_act = lambda x: 0.5 * torch.tanh(x) + 0.5

    return LGMForwardOnly(opt)


# ----------------------------------------------------------------------------
# 官方 convert.py（脚本式入口）
# ----------------------------------------------------------------------------
_CONVERT_LAUNCHER = r'''
import os, random, runpy, sys
repo, seed = sys.argv[1], int(sys.argv[2])
sys.argv = ["convert.py"] + sys.argv[3:]
sys.path.insert(0, repo)
os.chdir(repo)
import numpy as np, torch
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
try:
    runpy.run_path(os.path.join(repo, "convert.py"), run_name="__main__")
finally:
    if torch.cuda.is_available():
        print("[[CONVERT_VRAM]] %.3f %.3f" % (torch.cuda.max_memory_allocated() / 1024 ** 2,
                                               torch.cuda.max_memory_reserved() / 1024 ** 2), flush=True)
'''


def run_official_convert(
    repo: str, config_name: str, ply_path: str, seed: int, force_cuda_rast: bool, mode: str,
    timeout_sec: int, log_path: str,
) -> Dict[str, Any]:
    """原样执行官方 convert.py（不修改脚本）。返回 {"glb": 路径, "vram_alloc_mb": ..., "vram_reserved_mb": ...}。

    convert.py 在模块顶层执行 `opt = tyro.cli(AllConfigs)` 和整个转换流程（convert.py:453-462），
    因此只能整脚本运行：
      * inprocess ：runpy.run_path(..., run_name="__main__")，与 worker 同进程，峰值显存统计完整；
      * subprocess：用同一个解释器另起进程，脚本结束时打印它自己的峰值显存。
    两种方式都在运行前固定随机种子 —— convert.py 自己不设种子，而它用 np.random 采样相机（convert.py:201-203 等）。
    """
    import runpy

    # 与 readme「mesh conversion」一致：python convert.py big --test_path xxx.ply（下划线写法 tyro 同样接受）
    argv = [config_name, "--test_path", ply_path]
    if force_cuda_rast:
        argv.append("--force_cuda_rast")
    expected_glb = ply_path.replace(".ply", ".glb")  # convert.py:462
    # 不删除任何已有文件：记录旧产物的修改时间，运行后确认它确实被重新写出，避免把上一次的结果当成新结果
    old_mtime_ns = os.stat(expected_glb).st_mtime_ns if os.path.exists(expected_glb) else None
    result: Dict[str, Any] = {"glb": expected_glb, "vram_alloc_mb": None, "vram_reserved_mb": None, "argv": argv}

    if mode == "inprocess":
        old_argv, old_cwd = list(sys.argv), os.getcwd()
        C.seed_everything(seed)
        try:
            sys.argv = ["convert.py"] + argv
            os.chdir(repo)
            g = runpy.run_path(os.path.join(repo, "convert.py"), run_name="__main__")
            g.clear()
        except SystemExit as e:  # tyro 解析失败会 sys.exit(2)
            if e.code not in (0, None):
                raise RuntimeError(f"官方 convert.py 以退出码 {e.code} 结束（argv={argv}）") from e
        finally:
            sys.argv = old_argv
            os.chdir(old_cwd)
    elif mode == "subprocess":
        cmd = [sys.executable, "-c", _CONVERT_LAUNCHER, repo, str(int(seed))] + argv
        with open(log_path, "w", encoding="utf-8") as lf:
            proc = subprocess.run(cmd, cwd=repo, stdout=lf, stderr=subprocess.STDOUT, timeout=timeout_sec, check=False)
        with open(log_path, "r", encoding="utf-8", errors="replace") as lf:
            log_text = lf.read()
        for line in log_text.splitlines():
            if line.startswith("[[CONVERT_VRAM]]"):
                parts = line.split()
                result["vram_alloc_mb"], result["vram_reserved_mb"] = float(parts[1]), float(parts[2])
        if proc.returncode != 0:
            tail = "\n".join(log_text.splitlines()[-30:])
            raise RuntimeError(f"官方 convert.py 子进程退出码 {proc.returncode}，日志 {log_path} 末尾：\n{tail}")
    else:
        raise ValueError(f"params.convert_mode 取值非法：{mode!r}")

    if not os.path.exists(expected_glb):
        raise RuntimeError(f"官方 convert.py 运行结束但没有生成 {expected_glb}")
    if old_mtime_ns is not None and os.stat(expected_glb).st_mtime_ns == old_mtime_ns:
        raise RuntimeError(f"官方 convert.py 运行结束但 {expected_glb} 没有被更新（仍是上一次运行的旧文件）")
    return result


# ----------------------------------------------------------------------------
# 兼容网格提取（非官方！）：Gaussian 密度场 + marching cubes + 顶点色
# ----------------------------------------------------------------------------
def compat_density_marching_cubes(
    gaussians, resolution: int, threshold: float, opacity_min: float, device, block: int = 32, gauss_batch: int = 256,
):
    """**非官方**的兼容提取，仅在官方 convert.py 不可用且用户显式允许时使用。

    密度场 d(p) = Σ_i α_i · exp(-½ (p-μ_i)ᵀ Σ_i⁻¹ (p-μ_i))，在 [-1,1]³ 的规则网格上求值后做 marching cubes，
    顶点颜色取最近 8 个高斯按同一权重的加权平均。输入 gaussians 是激活后的 [N, 14]
    （xyz, opacity, scale(3), rotation wxyz(4), rgb(3)），与官方 core/gs.py:45-49 的切片一致。
    返回 (vertices [M,3] float32, faces [F,3] int64, colors [M,3] uint8, marching cubes 后端名)，坐标系与 Gaussian 相同。
    """
    import numpy as np
    import torch

    g = gaussians.detach().float().to(device)
    g = g[g[:, 3] >= opacity_min]
    if g.shape[0] == 0:
        raise RuntimeError("兼容提取失败：按不透明度剪枝后没有剩余高斯。")
    xyz, opa, scale, rot, rgb = g[:, 0:3], g[:, 3], g[:, 4:7].clamp_min(1e-6), g[:, 7:11], g[:, 11:14]
    q = torch.nn.functional.normalize(rot, dim=-1)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]  # 3DGS 约定：四元数为 (w, x, y, z)
    R = torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], dim=-1).reshape(-1, 3, 3)
    prec = R @ torch.diag_embed(1.0 / (scale * scale)) @ R.transpose(1, 2)  # Σ⁻¹ = R S⁻² Rᵀ
    reach = 3.0 * scale.max(dim=-1).values  # 3σ 影响半径

    lin = torch.linspace(-1.0, 1.0, resolution, device=device)
    occ = torch.zeros((resolution, resolution, resolution), dtype=torch.float32, device=device)
    chunks = list(lin.split(block))
    xi0 = 0
    for xs in chunks:
        yi0 = 0
        for ys in chunks:
            zi0 = 0
            for zs in chunks:
                gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing="ij")
                pts = torch.stack([gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)], dim=-1)
                bmin, bmax = pts.amin(0), pts.amax(0)
                sel = ((xyz + reach[:, None]) > bmin).all(-1) & ((xyz - reach[:, None]) < bmax).all(-1)
                idx = torch.nonzero(sel).squeeze(1)
                if idx.numel() > 0:
                    val = torch.zeros(pts.shape[0], dtype=torch.float32, device=device)
                    for s in range(0, idx.numel(), gauss_batch):
                        ii = idx[s:s + gauss_batch]
                        d = pts[:, None, :] - xyz[ii][None, :, :]
                        md = torch.einsum("mli,lij,mlj->ml", d, prec[ii], d)
                        val += (opa[ii][None, :] * torch.exp(-0.5 * md)).sum(-1)
                    occ[xi0:xi0 + len(xs), yi0:yi0 + len(ys), zi0:zi0 + len(zs)] = val.reshape(len(xs), len(ys), len(zs))
                zi0 += len(zs)
            yi0 += len(ys)
        xi0 += len(xs)

    occ_np = occ.cpu().numpy()
    if not (occ_np.min() < threshold < occ_np.max()):
        raise RuntimeError(
            f"兼容提取失败：密度范围 [{occ_np.min():.4f}, {occ_np.max():.4f}] 不包含阈值 {threshold}，"
            f"请调整 params.compat_density_threshold。"
        )
    try:
        import mcubes  # PyMCubes，官方 convert.py 也用它（convert.py:13,288）

        verts, faces = mcubes.marching_cubes(occ_np, threshold)
        backend = "PyMCubes"
    except ImportError:
        from skimage import measure

        verts, faces, _n, _v = measure.marching_cubes(occ_np, level=threshold)
        backend = "skimage"
    verts = (verts / (resolution - 1.0) * 2.0 - 1.0).astype(np.float32)
    faces = faces.astype(np.int64)

    # 顶点色：最近 8 个高斯的加权平均
    v_t = torch.from_numpy(verts).to(device)
    colors = torch.zeros((v_t.shape[0], 3), dtype=torch.float32, device=device)
    k = min(8, xyz.shape[0])
    for s in range(0, v_t.shape[0], 2048):
        p = v_t[s:s + 2048]
        nn_idx = torch.cdist(p, xyz).topk(k, dim=-1, largest=False).indices  # [m, k]
        d = p[:, None, :] - xyz[nn_idx]
        md = torch.einsum("mki,mkij,mkj->mk", d, prec[nn_idx], d)
        wgt = opa[nn_idx] * torch.exp(-0.5 * md)
        wsum = wgt.sum(-1, keepdim=True)
        col = (wgt[..., None] * rgb[nn_idx]).sum(1) / wsum.clamp_min(1e-8)
        col = torch.where(wsum > 1e-8, col, rgb[nn_idx[:, 0]])  # 权重全为 0 时退化为最近高斯的颜色
        colors[s:s + 2048] = col
    colors_u8 = (colors.clamp(0, 1) * 255.0).round().byte().cpu().numpy()
    return verts, faces, colors_u8, backend


# ----------------------------------------------------------------------------
# 杂项
# ----------------------------------------------------------------------------
def git_commit_of(repo: str) -> Optional[str]:
    try:
        out = subprocess.run(
            ["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=20, check=False
        )
        return out.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
def main(req: Dict[str, Any], resp: Dict[str, Any]) -> None:
    import numpy as np

    params: Dict[str, Any] = {**DEFAULT_PARAMS, **(req.get("params") or {})}
    timer = C.Timer()
    notes: List[str] = []
    out_dir = Path(req["output_dir"])
    stage = req.get("stage", "run")
    if stage != "run":
        raise C.UnsupportedInput(f"lgm worker 只支持 stage=run，收到 {stage!r}")

    mesh_mode = str(params["mesh_extraction"])
    if mesh_mode not in _MESH_MODES:
        raise ValueError(f"params.mesh_extraction 取值非法：{mesh_mode!r}，可选 {_MESH_MODES}")
    ray_mode = str(params["ray_mode"])
    if ray_mode not in ("official_default", "request_cameras"):
        raise ValueError(f"params.ray_mode 取值非法：{ray_mode!r}")

    # ---------- 视图选择（不需要 torch，尽早失败） ----------
    ignored_views: List[str] = []
    if ray_mode == "official_default":
        views, ignored_views = select_views_official(req, float(params["azimuth_tolerance_deg"]))
        if ignored_views:
            notes.append(f"LGM 只使用方位角 0/90/180/270° 的四张图，以下视图未被使用：{ignored_views}")
    else:
        views = select_views_request_cameras(req)
    azimuths = [float(v["azimuth_deg"]) % 360.0 for v in views]
    elevations = [float(v.get("elevation_deg", 0.0)) for v in views]

    for v, az, el in zip(views, azimuths, elevations):
        c2w = (v.get("camera") or {}).get("c2w")
        if c2w is None:
            notes.append(f"视图 {v.get('name')} 没有提供 camera.c2w，无法核对方位角约定。")
            continue
        err = rotation_angle_deg(np.asarray(c2w, dtype=np.float64), canonical_lookat_c2w(az, el))
        if err > 1.0:
            msg = (
                f"视图 {v.get('name')} 的 camera.c2w 与 (az={az}°, el={el}°) 的 canonical look-at 相差 {err:.2f}°，"
                f"相机约定不一致（可能带 roll，或方位角正方向与协议不符）。"
            )
            if params["strict_camera_check"]:
                raise RuntimeError(msg + " 如确认无误可设 params.strict_camera_check=false。")
            notes.append("警告：" + msg)

    # ---------- 设备 ----------
    use_cuda = req.get("device", "cuda") == "cuda"
    want_gs_render = bool(params["gaussian_render"])
    if use_cuda:
        C.require_cuda(req, "LGM 官方流程（core/gs.py:20 GaussianRenderer 硬编码 device='cuda'，并依赖 diff-gaussian-rasterization）")
    else:
        if mesh_mode == "official_convert":
            C.require_cuda(
                req,
                "LGM 官方 convert.py（Converter 硬编码 torch.device('cuda')，依赖 diff-gaussian-rasterization / "
                "nvdiffrast / nerfacc / kiui.gridencoder；CPU 冒烟请设 params.mesh_extraction 为 "
                "compat_density_mc、official_then_compat 或 none）",
            )
        os.environ.setdefault("XFORMERS_DISABLED", "1")  # core/attention.py:16：CPU 上不走 xformers
        notes.append(
            "device=cpu：仅运行网络前向（U-Net forward_gaussians）与 Gaussian PLY 导出。官方 LGM.__init__ 因 "
            "GaussianRenderer 硬编码 CUDA 无法在 CPU 构造，这里用继承官方 LGM、仅跳过渲染器的子类；"
            "Gaussian 渲染与官方 convert.py 均被跳过。该路径仅用于冒烟测试。"
        )
        if want_gs_render:
            notes.append("Gaussian 渲染（diff-gaussian-rasterization）需要 CUDA，device=cpu 时已跳过。")
            want_gs_render = False

    # ---------- 导入官方代码 ----------
    repo = C.add_repo_to_path(req)
    used_stub = ensure_gaussian_rasterizer_importable(use_cuda, bool(params["cpu_stub_cuda_extensions"]), notes)

    import copy

    import torch
    import torch.nn.functional as F
    import torchvision.transforms.functional as TF
    from kiui.cam import orbit_camera

    import core as _official_core

    _core_file = getattr(_official_core, "__file__", None)
    if _core_file is None or Path(_core_file).resolve().parent != (Path(repo).resolve() / "core"):
        raise ImportError(f"`import core` 没有解析到官方仓库 {repo}/core（实际: {_core_file}）")

    from core.options import config_defaults
    from core.utils import get_rays

    device = torch.device("cuda" if use_cuda else "cpu")
    C.seed_everything(int(req["seed"]))
    repo_commit = git_commit_of(repo)
    if repo_commit and repo_commit != EXPECTED_REPO_COMMIT:
        notes.append(
            f"警告：官方仓库 commit 为 {repo_commit}，与适配器核对过的 {EXPECTED_REPO_COMMIT} 不同，"
            f"metadata.convert_hardcoded 中记录的 convert.py 超参可能已过期。"
        )

    config_name = str(params["config_name"])
    if config_name not in config_defaults:
        raise ValueError(f"params.config_name={config_name!r} 不在官方 config_defaults 中：{sorted(config_defaults)}")
    opt = copy.deepcopy(config_defaults[config_name])
    if int(opt.num_input_views) != NUM_INPUT_VIEWS:
        raise RuntimeError(f"官方配置 num_input_views={opt.num_input_views}，与适配器假设的 4 不符")
    opt.workspace = str(out_dir)
    # lambda_lpips>0 时 LGM.__init__ 会构造 kiui.lpips.LPIPS（下载 VGG16 权重），它只用于训练损失，
    # 而且官方 state_dict() 本来就会剔除它（core/models.py:52-58）。推理时关掉，不影响任何输出。
    opt.lambda_lpips = 0.0

    # 自检：kiui.orbit_camera 的结果必须等于 canonical look-at（俯仰角取反），否则视图槽位映射不成立
    for az, el in zip(azimuths, elevations):
        got = np.asarray(orbit_camera(-el, az, radius=opt.cam_radius), dtype=np.float64)
        ref = canonical_lookat_c2w(az, el, opt.cam_radius)
        if not np.allclose(got, ref, atol=1e-4):
            raise RuntimeError(
                "适配器自检失败：kiui.cam.orbit_camera 的结果与 canonical 相机约定不一致"
                f"（az={az}, el={el}）。\nkiui:\n{got}\ncanonical:\n{ref}"
            )

    # ---------- 模型加载（infer.py:28-45） ----------
    with timer("model_load"):
        if params["checkpoint_path"]:
            ckpt_path = str(params["checkpoint_path"])
            if not os.path.exists(ckpt_path):
                raise FileNotFoundError(f"params.checkpoint_path 不存在: {ckpt_path}")
        else:
            from huggingface_hub import hf_hub_download

            ckpt_path = hf_hub_download(
                repo_id=str(params["hf_repo"]), filename=str(params["checkpoint_filename"]),
                repo_type="model", revision=params["hf_revision"],
            )
        opt.resume = ckpt_path

        if use_cuda:
            from core.models import LGM

            model = LGM(opt)  # infer.py:29
        else:
            model = build_forward_only_lgm(opt)

        if ckpt_path.endswith("safetensors"):  # infer.py:33-36
            from safetensors.torch import load_file

            ckpt = load_file(ckpt_path, device="cpu")
        else:
            ckpt = torch.load(ckpt_path, map_location="cpu")
        # infer.py:37 用 strict=False；这里同样调用，但额外检查除 lpips 以外不允许有缺失/多余的键，
        # 避免「权重没加载上却照样出结果」这种静默错误。
        incompatible = model.load_state_dict(ckpt, strict=False)
        missing = [k for k in incompatible.missing_keys if "lpips_loss" not in k]
        unexpected = [k for k in incompatible.unexpected_keys if "lpips_loss" not in k]
        if missing or unexpected:
            raise RuntimeError(
                f"LGM 权重与配置 {config_name!r} 不匹配：缺失 {len(missing)} 个键（如 {missing[:3]}），"
                f"多余 {len(unexpected)} 个键（如 {unexpected[:3]}）。"
            )
        del ckpt

        use_fp16 = bool(params["use_fp16"]) and use_cuda
        model = (model.half() if use_fp16 else model.float()).to(device)  # infer.py:44
        model.eval()
        if use_cuda and not use_fp16:
            notes.append("非官方设置：use_fp16=false，模型以 float32 运行（官方 infer.py 固定 half + autocast）。")

    # ---------- 预处理：图像 + ray ----------
    with timer("preprocess"):
        mv_image, scale_applied, measured_ratio = prepare_input_images(
            views, int(opt.input_size), params["object_frame_ratio"]
        )
        (out_dir / "model_inputs").mkdir(parents=True, exist_ok=True)
        from PIL import Image

        for i, v in enumerate(views):
            Image.fromarray((mv_image[i] * 255.0).round().astype(np.uint8)).save(
                out_dir / "model_inputs" / f"slot{i}_{v['name']}.png"
            )

        raw_to_canonical = np.eye(4)
        if ray_mode == "official_default":
            rays_embeddings = model.prepare_default_rays(device)  # infer.py:47；elevation=0
        else:
            # 与训练数据管线相同的构造（core/provider_objaverse.py:126-156）：
            # 先把第一个输入相机变换到固定位姿 [I | (0,0,cam_radius)]，再逐视图 get_rays + Plücker 拼接。
            poses = np.stack([orbit_camera(-el, az, radius=opt.cam_radius) for az, el in zip(azimuths, elevations)], axis=0)
            cam_poses = torch.from_numpy(poses).float()
            transform = torch.tensor(
                [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, opt.cam_radius], [0, 0, 0, 1]], dtype=torch.float32
            ) @ torch.inverse(cam_poses[0])
            cam_poses = transform.unsqueeze(0) @ cam_poses
            rays_list = []
            for i in range(cam_poses.shape[0]):
                rays_o, rays_d = get_rays(cam_poses[i], opt.input_size, opt.input_size, opt.fovy)  # [h, w, 3]
                rays_list.append(torch.cat([torch.cross(rays_o, rays_d, dim=-1), rays_d], dim=-1))  # [h, w, 6]
            rays_embeddings = torch.stack(rays_list, dim=0).permute(0, 3, 1, 2).contiguous().to(device)  # [V,6,h,w]
            # 网络输出位于「第一个相机被归一化」后的世界；它到 canonical 的旋转 = 第一个相机在 canonical 下的朝向
            raw_to_canonical[:3, :3] = poses[0][:3, :3].astype(np.float64)

        input_image = torch.from_numpy(mv_image).permute(0, 3, 1, 2).float().to(device)  # infer.py:95  [4,3,H,W]
        input_image = F.interpolate(
            input_image, size=(opt.input_size, opt.input_size), mode="bilinear", align_corners=False
        )  # infer.py:96（此处尺寸已一致，等价于恒等）
        input_image = TF.normalize(input_image, IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)  # infer.py:97
        input_image = torch.cat([input_image, rays_embeddings.to(input_image.dtype)], dim=1).unsqueeze(0)  # infer.py:99

    # ---------- 网络前向 + 原始 Gaussian ----------
    ply_path = str(out_dir / "gaussians.ply")
    with torch.no_grad():
        with timer("geometry"):
            if use_fp16:
                with torch.autocast(device_type="cuda", dtype=torch.float16):  # infer.py:102
                    gaussians = model.forward_gaussians(input_image)  # infer.py:104  [1, N, 14]
            else:
                gaussians = model.forward_gaussians(input_image)
            gaussians = gaussians.float()

        with timer("postprocess"):
            if use_cuda:
                model.gs.save_ply(gaussians, ply_path)  # infer.py:107
            else:
                from core.gs import GaussianRenderer

                # save_ply 不使用 self（core/gs.py:101-152），CPU 上没有渲染器实例，按未绑定函数调用
                GaussianRenderer.save_ply(None, gaussians, ply_path)
        resp["gaussian_path"] = ply_path
        n_total = int(gaussians.shape[1])
        n_kept = int((gaussians[0, :, 3] >= 0.005).sum().item())  # core/gs.py:116 的剪枝阈值

        # ---------- 官方 Gaussian 渲染（infer.py:49-55, 109-148 的非 fancy 分支） ----------
        if want_gs_render:
            with timer("gaussian_render"):
                import imageio

                gs_dir = out_dir / "gaussian_renders"
                gs_dir.mkdir(parents=True, exist_ok=True)
                tan_half_fov = np.tan(0.5 * np.deg2rad(opt.fovy))
                proj_matrix = torch.zeros(4, 4, dtype=torch.float32, device=device)
                proj_matrix[0, 0] = 1 / tan_half_fov
                proj_matrix[1, 1] = 1 / tan_half_fov
                proj_matrix[2, 2] = (opt.zfar + opt.znear) / (opt.zfar - opt.znear)
                proj_matrix[3, 2] = -(opt.zfar * opt.znear) / (opt.zfar - opt.znear)
                proj_matrix[2, 3] = 1

                def _render(elev: float, azi: float):
                    cam_poses = torch.from_numpy(
                        orbit_camera(elev, azi, radius=opt.cam_radius, opengl=True)
                    ).unsqueeze(0).to(device)
                    cam_poses[:, :3, 1:3] *= -1  # invert up & forward direction
                    cam_view = torch.inverse(cam_poses).transpose(1, 2)  # [V, 4, 4]
                    cam_view_proj = cam_view @ proj_matrix  # [V, 4, 4]
                    cam_pos = -cam_poses[:, :3, 3]  # [V, 3]
                    image = model.gs.render(
                        gaussians, cam_view.unsqueeze(0), cam_view_proj.unsqueeze(0), cam_pos.unsqueeze(0),
                        scale_modifier=1,
                    )["image"]
                    return (image.squeeze(1).permute(0, 2, 3, 1).contiguous().float().cpu().numpy() * 255).astype(np.uint8)

                elev = float(params["render_elevation"])  # kiui 约定：正值表示相机在下方
                frames = [_render(elev, int(azi)) for azi in np.arange(0, 360, int(params["render_azimuth_step"]), dtype=np.int32)]
                frames = np.concatenate(frames, axis=0)
                video_path = gs_dir / "orbit.mp4"
                imageio.mimwrite(str(video_path), frames, fps=int(params["render_fps"]))  # infer.py:148
                # 额外保存四个输入方位的静帧，便于人工核对「槽位 ↔ 方位角」映射是否正确
                for slot, azi in enumerate(OFFICIAL_SLOT_AZIMUTHS_DEG):
                    Image.fromarray(_render(0.0, azi)[0]).save(gs_dir / f"slot{slot}_az{int(azi):03d}.png")
                resp["extra_files"]["gaussian_render_video"] = str(video_path)
                resp["extra_files"]["gaussian_renders_dir"] = str(gs_dir)
                del frames

    # ---------- 释放网络，再做网格提取 ----------
    del model, input_image, rays_embeddings
    C.release_cuda()

    mesh_used = "none"
    mesh_detail: Dict[str, Any] = {}
    official_error: Optional[str] = None
    want_tex = bool(req.get("generate_texture", True))

    if mesh_mode in ("official_convert", "official_then_compat"):
        if not use_cuda:
            official_error = "device=cpu：官方 convert.py 硬依赖 CUDA，未执行。"
        else:
            try:
                with timer("mesh_extraction"):
                    conv = run_official_convert(
                        repo, config_name, ply_path, int(req["seed"]), bool(params["convert_force_cuda_rast"]),
                        str(params["convert_mode"]), int(params["convert_timeout_sec"]), str(out_dir / "convert.log"),
                    )
                glb_path = conv["glb"]
                mesh_used = "official_convert.py"
                mesh_detail = {
                    "entry": "convert.py（fit_nerf → fit_mesh → fit_mesh_uv → export_mesh）",
                    "argv": conv["argv"],
                    "mode": params["convert_mode"],
                    "hardcoded": CONVERT_HARDCODED,
                    "seeded": True,
                }
                resp["extra_files"]["official_convert_glb"] = glb_path
                if str(params["convert_mode"]) == "subprocess":
                    resp["extra_files"]["convert_log"] = str(out_dir / "convert.log")
                    # 子进程的显存不在本进程的 torch 统计里，取两者较大值写回
                    own = C.vram_stats()
                    for key, sub in (("peak_vram_allocated_mb", conv["vram_alloc_mb"]), ("peak_vram_reserved_mb", conv["vram_reserved_mb"])):
                        vals = [x for x in (own.get(key), sub) if x is not None]
                        if vals:
                            resp[key] = max(vals)
                if want_tex:
                    resp["textured_mesh_path"] = glb_path
                # 「未贴图几何」：官方流程里几何与纹理是一起优化出来的，没有独立的贴图前结果，
                # 这里把同一个网格去掉 UV/贴图另存一份。
                try:
                    import trimesh

                    m = trimesh.load(glb_path, force="mesh", process=False)
                    geo_path = out_dir / "mesh_geometry.ply"
                    trimesh.Trimesh(vertices=np.asarray(m.vertices), faces=np.asarray(m.faces), process=False).export(str(geo_path))
                    resp["raw_mesh_path"] = str(geo_path)
                    mesh_detail["n_vertices"] = int(len(m.vertices))
                    mesh_detail["n_faces"] = int(len(m.faces))
                except Exception as e:  # noqa: BLE001
                    resp["raw_mesh_path"] = glb_path
                    notes.append(f"无法用 trimesh 另存纯几何网格（{type(e).__name__}: {e}），raw_mesh_path 直接指向官方 GLB。")
            except Exception as e:  # noqa: BLE001
                official_error = f"{type(e).__name__}: {e}"
                if mesh_mode == "official_convert":
                    # Gaussian 已经成功导出，把路径留在 response 里，再让本次运行以 failed 结束
                    resp["metadata"] = {
                        "mesh_extraction": "failed(official_convert.py)",
                        "notes": notes + ["官方 convert.py 失败；如需继续可设 params.mesh_extraction=official_then_compat（非官方兼容提取）。"],
                    }
                    resp["timings"] = timer.as_dict()
                    raise
                C.release_cuda()

    if mesh_used == "none" and mesh_mode in ("official_then_compat", "compat_density_mc"):
        with timer("mesh_extraction"):
            verts, faces, colors, backend = compat_density_marching_cubes(
                gaussians[0], int(params["compat_resolution"]), float(params["compat_density_threshold"]),
                float(params["compat_opacity_min"]), device,
            )
            import trimesh

            compat_path = out_dir / "mesh_compat_density_mc.ply"
            trimesh.Trimesh(vertices=verts, faces=faces, vertex_colors=colors, process=False).export(str(compat_path))
        mesh_used = "compat_density_marching_cubes(非官方)"
        mesh_detail = {
            "entry": "lgm_worker.compat_density_marching_cubes",
            "resolution": int(params["compat_resolution"]),
            "density_threshold": float(params["compat_density_threshold"]),
            "opacity_min": float(params["compat_opacity_min"]),
            "marching_cubes_backend": backend,
            "n_vertices": int(verts.shape[0]),
            "n_faces": int(faces.shape[0]),
            "official_convert_error": official_error,
        }
        resp["raw_mesh_path"] = str(compat_path)
        if want_tex:
            resp["textured_mesh_path"] = str(compat_path)  # 顶点色，不是 UV 贴图
        notes.append(
            "注意：网格来自**非官方**的兼容提取（Gaussian 密度场 + marching cubes + 顶点色），不是官方 convert.py 的结果；"
            "在结果表中必须与官方提取区分。" + (f" 官方流程未用的原因：{official_error}" if official_error else "")
        )
    elif mesh_used == "none":
        notes.append("未提取网格（params.mesh_extraction=none），只输出 Gaussian。")

    # ---------- 元数据 ----------
    resp["raw_to_canonical"] = raw_to_canonical
    resp["extra_files"]["model_input_images_dir"] = str(out_dir / "model_inputs")
    resp["timings"] = timer.as_dict()

    cam_types = sorted({str((v.get("camera") or {}).get("type", "unknown")) for v in views})
    all_ortho = cam_types == ["orthographic"]
    ortho_scales = [float((v.get("camera") or {}).get("ortho_scale") or 0.0) for v in views]
    ortho_scale = ortho_scales[0] if all_ortho and len({round(s, 6) for s in ortho_scales}) == 1 and ortho_scales[0] > 0 else None
    coverage = 2.0 * float(opt.cam_radius) * math.tan(math.radians(float(opt.fovy)) / 2.0)  # 原点平面上整幅图覆盖的世界长度

    notes.extend([
        "LGM-Adapted：跳过 ImageDream/MVDream 多视图生成，把真实设定图直接送入官方预训练网络（forward_gaussians）。",
        f"训练相机：透视 fovy={opt.fovy:g}°、cam_radius={opt.cam_radius:g}；每个样本从固定的一段视图（编号 36~72）里随机取 4 张作输入，"
        "并把第一张的相机归一化到 [I | (0,0,cam_radius)]，另有 50% 概率的相机抖动与网格畸变增强"
        "（core/options.py:26,36；core/provider_objaverse.py:73,127,134-140）。",
        "官方推理相机：俯仰 0°、方位角 0/90/180/270° 的四个固定透视相机（core/models.py:61-85），图像来自 ImageDream。",
        f"本次输入：请求相机类型 {cam_types}，方位角 {azimuths}，俯仰角 {elevations}。"
        + (
            "设定图是正交投影，而 LGM 的 ray embedding 固定描述 fovy=49.1°、距离 1.5 的强透视相机："
            "物体前后 ±0.5 单位的深度差对应约 +50% / -25% 的透视缩放，正交图里不存在这种缩放，"
            "网络会把这一差异解释为几何误差（预期明显大于 InstantMesh 的长焦设置）。"
            if all_ortho else "请求相机不是正交相机；LGM 仍然使用自己固定的 fovy / cam_radius，不读取请求里的内参。"
        ),
        f"前景缩放：四个视图统一缩放 {scale_applied:.4f} 倍（原始前景最长边占画面 {measured_ratio:.3f}，目标 "
        f"{params['object_frame_ratio']}），绕图像中心缩放以保持多视图一致；依据是官方 kiui.op.recenter(border_ratio=0.2)"
        "（infer.py:82、app.py:95,104）。",
        "官方 LGM 没有低显存开关；req.low_vram 对本 worker 无影响（默认已是官方的 fp16 推理）。",
    ])
    if ray_mode == "request_cameras":
        notes.append(
            "ray_mode=request_cameras：ray embedding 按请求的方位角/俯仰角用官方 get_rays 自行构造（训练数据管线同款），"
            "不是官方推理默认的 prepare_default_rays；视图顺序为「参考视图在前，其余按相对方位角升序」。"
        )

    resp["metadata"] = {
        "adapter": "LGM-Adapted",
        "adapter_version": ADAPTER_VERSION,
        "official_entry": "infer.py :: model.forward_gaussians + model.gs.save_ply ; convert.py（网格）",
        "repo_commit": repo_commit,
        "config_name": config_name,
        "checkpoint": os.path.basename(ckpt_path),
        "hf_repo": params["hf_repo"],
        "hf_revision": params["hf_revision"],
        "camera_model_used": "perspective_fixed_training_cameras" if ray_mode == "official_default" else "perspective_request_poses_fixed_intrinsics",
        "ray_mode": ray_mode,
        "view_mapping": {str(v["name"]): f"slot{i}(az={az:g},el={el:g})" for i, (v, az, el) in enumerate(zip(views, azimuths, elevations))},
        "ignored_views": ignored_views,
        "model_camera": {"fovy_deg": float(opt.fovy), "cam_radius": float(opt.cam_radius), "input_size": int(opt.input_size),
                         "splat_size": int(opt.splat_size), "output_size": int(opt.output_size)},
        "background": "white",
        "normalization": {"mean": list(IMAGENET_DEFAULT_MEAN), "std": list(IMAGENET_DEFAULT_STD)},
        "object_frame_ratio_target": params["object_frame_ratio"],
        "object_frame_ratio_measured": measured_ratio,
        "content_scale_applied": scale_applied,
        "canonical_to_model_scale_approx": (coverage * scale_applied / ortho_scale) if ortho_scale else None,
        "raw_frame": "右手，Y-up，正面 +Z（槽位 0 的相机在 +Z），与 canonical 朝向一致" if ray_mode == "official_default"
                     else "第一个输入相机被归一化到 [I | (0,0,r)] 的世界；raw_to_canonical 为该相机在 canonical 下的朝向",
        "fp16": use_fp16,
        "n_gaussians_total": n_total,
        "n_gaussians_saved": n_kept,
        "mesh_extraction": mesh_used,
        "mesh_extraction_requested": mesh_mode,
        "mesh_extraction_detail": mesh_detail,
        "official_convert_error": official_error,
        "convert_hardcoded": CONVERT_HARDCODED if mesh_used == "official_convert.py" else None,
        "texture_type": {"official_convert.py": "uv_texture_map", "none": None}.get(mesh_used, "vertex_color"),
        "device": str(device),
        "cpu_stubbed_modules": ["diff_gaussian_rasterization"] if used_stub else [],
        "notes": notes,
    }

    del gaussians
    C.release_cuda()


if __name__ == "__main__":
    sys.exit(C.run_worker(main))
