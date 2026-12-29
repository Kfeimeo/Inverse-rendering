# -*- coding: utf-8 -*-
"""InstantMesh-Adapted worker（Pipeline ID: instantmesh）。

做什么
------
官方 InstantMesh 的流程是「单图 → Zero123++ 生成 6 视图 → 稀疏视图 LRM 重建 → FlexiCubes 网格」。
本适配器**跳过 Zero123++**，把用户提供的真实设定图直接喂给官方预训练 LRM 重建网络：

    官方 run.py 第 2 阶段（run.py:194-233）::

        planes   = model.forward_planes(images, input_cameras)       # run.py:211
        mesh_out = model.extract_mesh(planes, use_texture_map=...)   # run.py:216

网络结构、权重、FlexiCubes 几何提取、纹理查询全部调用官方代码（third_party/InstantMesh，
commit 08822c52），本文件只负责：读图、构造与官方同格式的相机、调用、落盘。

关键事实（证据见 docs/adapters/instantmesh.md）
------------------------------------------------
* images : [B, V, 3, 320, 320]，float32，取值 [0,1]，**白底**（run.py:181-183,202；objaverse.py:134,146）。
* cameras: [B, V, 16] = c2w 前 3 行按行展平 (12) + [fx, fy, cx, cy]（按图像边长归一化，
  fx = 0.5 / tan(fov/2)，cx = cy = 0.5）（camera_util.py:84-111）。
* InstantMesh 世界系：右手、**Z 轴向上**，相机位置 = r·(cos el·cos az, cos el·sin az, sin el)，
  OpenGL 相机（camera_util.py:16-59）。官方推理把 Zero123++ 的「输入视角」当作 az=0，即相机在 +X。
  因此 canonical(x, y, z) = InstantMesh(y, z, x)，canonical 方位角 == InstantMesh 方位角。
* 视图数量没有结构性限制（每视图独立过 DINO + 相机 AdaLN，再拼成一条 cross-attention 条件序列），
  但训练固定 6 视图，官方推理只用过 6 / 4 视图。

本文件只在模块顶层依赖标准库 + numpy；torch 等在 main() 内惰性导入，
因此在没有 GPU / 没有 torch 的机器上也能 `py_compile` 并单测相机推导函数。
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

# ----------------------------------------------------------------------------
# 官方常量（全部来自源码，不是凭名字猜的）
# ----------------------------------------------------------------------------
# src/utils/camera_util.py:95-100 —— Zero123++ v1.2 的 6 个固定输出视角
OFFICIAL_AZIMUTHS_DEG = (30.0, 90.0, 150.0, 210.0, 270.0, 330.0)
OFFICIAL_ELEVATIONS_DEG = (20.0, -10.0, 20.0, -10.0, 20.0, -10.0)
OFFICIAL_RADIUS = 4.0  # run.py:194  radius=4.0*args.scale（scale 默认 1.0）
OFFICIAL_FOV_DEG = 30.0  # camera_util.py:95  fov=30.0；run.py:132 init_flexicubes_geometry(fovy=30.0)
OFFICIAL_INPUT_SIZE = 320  # run.py:202
OFFICIAL_4VIEW_INDICES = (0, 2, 4, 5)  # run.py:205  --view 4
# 训练配置（configs/instant-mesh-large-train.yaml + src/data/objaverse.py）
TRAIN_INPUT_VIEW_NUM = 6
TRAIN_FOV_DEG = 50.0

# InstantMesh 内部世界 → canonical 的旋转（行向量写法：canon = R @ im）。
#   canonical x = im y，canonical y = im z（上），canonical z = im x（正面）
# 与官方 app.py:171 `vertices = vertices[:, [1, 2, 0]]` 完全一致；det = +1（纯旋转）。
RAW_TO_CANONICAL = [
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
]
# canonical → InstantMesh 的旋转（上式的逆 / 转置）：im = P @ canon
_P_CANON_TO_IM = ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))

DEFAULT_PARAMS: Dict[str, Any] = {
    # --- 模型 / 权重 ---
    "config_name": "instant-mesh-large",  # configs/<config_name>.yaml；只支持 instant-mesh-*（FlexiCubes）
    "hf_repo": "TencentARC/InstantMesh",
    "hf_revision": "b785b4ecfb6636ef34a08c748f96f6a5686244d0",
    "checkpoint_filename": None,  # None → 官方规则 f"{config_name.replace('-', '_')}.ckpt"（run.py:125）
    "checkpoint_path": None,  # 可选：本地 ckpt 绝对路径，优先于 HF
    "dino_repo": "facebook/dino-vitb16",  # 必须与 model_config.params.encoder_model_name 一致
    "dino_revision": "f205d5d8e640a89a2b8ef0369670dfc37cc07fc2",
    # --- 相机（默认取官方推理值）---
    "fov_deg": OFFICIAL_FOV_DEG,
    "radius": OFFICIAL_RADIUS,
    "strict_camera_check": True,  # request 的 c2w 与 (azimuth, elevation) 不一致时直接报错
    "max_abs_elevation_deg": 80.0,  # 官方 look-at 以 +Z 为 up，俯仰接近 ±90° 退化
    # --- 图像 ---
    "input_size": OFFICIAL_INPUT_SIZE,
    "content_scale": 1.0,  # <1 把前景绕图像中心缩小（所有视图同一比例），用于调整物体在体素内的大小
    # --- 视图数量 ---
    "allowed_view_counts": [2, 3, 4, 5, 6],
    # --- 几何 / 纹理 ---
    "grid_res": None,  # None → 配置文件中的官方值（large: 128）。改小属于非官方设置，会写进 metadata
    "texture_mode": "both",  # "vertex_color" | "texture_map" | "both"
    "texture_resolution": 1024,  # configs/instant-mesh-large.yaml infer_config.texture_resolution
    "save_official_obj": True,  # 额外按 run.py:233 原样调用官方 save_obj（注意它会镜像 z，见文档）
    # --- 官方环绕视频（run.py:236-262）---
    "save_video": False,
    "video_frames": 120,
    "video_distance": 4.5,  # run.py --distance 默认值
    "video_elevation": 20.0,
    "video_render_size": None,  # None → infer_config.render_resolution
    "video_fps": 30,
    # --- CPU 冒烟 ---
    "cpu_stub_cuda_extensions": True,  # device=cpu 且 nvdiffrast 无法导入时，用占位模块顶替（CPU 路径不会调用它）
}


# ----------------------------------------------------------------------------
# 纯 numpy 的相机推导（无 torch 也能单测）
# ----------------------------------------------------------------------------
def canonical_lookat_c2w(azimuth_deg: float, elevation_deg: float, distance: float = 1.0):
    """按 docs/WORKER_PROTOCOL.md 第 1 节构造 canonical 世界下的 OpenGL c2w（4×4）。"""
    import numpy as np

    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    pos = distance * np.array([math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)])
    z = pos / np.linalg.norm(pos)  # OpenGL：相机 +Z 指向后方（由目标指向相机）
    x = np.cross(np.array([0.0, 1.0, 0.0]), z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    c2w = np.eye(4)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = x, y, z, pos
    return c2w


def instantmesh_lookat_c2w(azimuth_deg: float, elevation_deg: float, radius: float):
    """官方 spherical_camera_pose + center_looking_at_camera_pose 的 numpy 复刻（仅用于自检）。

    对应 src/utils/camera_util.py:16-59：Z-up，相机位置 r·(cos el·cos az, cos el·sin az, sin el)，
    z_axis = 位置 - 原点，x_axis = up × z，y_axis = z × x。
    """
    import numpy as np

    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    pos = radius * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    z = pos / np.linalg.norm(pos)
    x = np.cross(np.array([0.0, 0.0, 1.0]), z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    c2w = np.eye(4)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = x, y, z, pos
    return c2w


def canonical_c2w_to_instantmesh(c2w_canonical):
    """把 canonical 世界的 c2w 换到 InstantMesh 世界（只换世界系，不动相机系）。"""
    import numpy as np

    P = np.array(_P_CANON_TO_IM)
    out = np.eye(4)
    out[:3, :3] = P @ np.asarray(c2w_canonical, dtype=np.float64)[:3, :3]
    out[:3, 3] = P @ np.asarray(c2w_canonical, dtype=np.float64)[:3, 3]
    return out


def rotation_angle_deg(Ra, Rb) -> float:
    """两个旋转矩阵之间的夹角（度）。"""
    import numpy as np

    R = np.asarray(Ra, dtype=np.float64)[:3, :3].T @ np.asarray(Rb, dtype=np.float64)[:3, :3]
    c = max(-1.0, min(1.0, (float(np.trace(R)) - 1.0) / 2.0))
    return math.degrees(math.acos(c))


def model_units_per_canonical_unit(fov_deg: float, radius: float, ortho_scale: Optional[float], content_scale: float):
    """过原点、垂直视线的平面上，InstantMesh 世界长度 / canonical 世界长度（近似，仅作记录）。

    透视近似下整幅图在原点平面覆盖 2·r·tan(fov/2) 个模型单位；正交输入整幅图覆盖
    ortho_scale 个 canonical 单位；前景再被缩放了 content_scale 倍。
    """
    if not ortho_scale:
        return None
    return 2.0 * radius * math.tan(math.radians(fov_deg) / 2.0) * content_scale / float(ortho_scale)


# ----------------------------------------------------------------------------
# 视图选择
# ----------------------------------------------------------------------------
def select_views(req: Dict[str, Any], params: Dict[str, Any]) -> List[Dict[str, Any]]:
    """检查视图数量 / 俯仰角并按方位角排序。不满足时抛 UnsupportedInput（绝不复制或伪造视图）。"""
    views = list(req.get("views", []))
    allowed = sorted(int(n) for n in params["allowed_view_counts"])
    if len(views) not in allowed:
        raise C.UnsupportedInput(
            f"InstantMesh-Adapted 当前只接受 {allowed} 个视图，收到 {len(views)} 个 "
            f"({[v.get('name') for v in views]})。说明：LRM 对视图数没有结构性限制"
            f"（各视图 token 拼接后做 cross-attention），但训练固定用 {TRAIN_INPUT_VIEW_NUM} 个输入视图，"
            f"官方推理只用过 6 / 4 个视图；其余数量属于分布外输入。"
            f"如确需尝试，请显式修改 params.allowed_view_counts。"
        )
    max_el = float(params["max_abs_elevation_deg"])
    for v in views:
        if abs(float(v.get("elevation_deg", 0.0))) > max_el:
            raise C.UnsupportedInput(
                f"视图 {v.get('name')} 的俯仰角 {v.get('elevation_deg')}° 超过 ±{max_el}°："
                f"官方 look-at（camera_util.py:16-44）以 +Z 为 up，接近正上/正下方时退化。"
            )
    # 同一方位角 + 俯仰角出现两次说明输入有问题
    seen: Dict[Tuple[int, int], str] = {}
    for v in views:
        key = (round(float(v["azimuth_deg"]) % 360.0 * 10), round(float(v.get("elevation_deg", 0.0)) * 10))
        if key in seen:
            raise C.UnsupportedInput(
                f"视图 {seen[key]} 与 {v.get('name')} 的相机方位完全相同（az={v['azimuth_deg']}°），"
                f"疑似重复视图，拒绝运行。"
            )
        seen[key] = str(v.get("name"))
    return sorted(views, key=lambda v: float(v["azimuth_deg"]) % 360.0)


# ----------------------------------------------------------------------------
# 图像
# ----------------------------------------------------------------------------
def rescale_about_center(img, scale: float):
    """把 RGBA 图像内容绕图像中心整体缩放（预乘 alpha 下做 LANCZOS，避免边缘色晕）。"""
    from PIL import Image

    if abs(scale - 1.0) < 1e-6:
        return img
    w, h = img.size
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = img.convert("RGBa").resize((nw, nh), Image.LANCZOS).convert("RGBA")
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    canvas.paste(resized, ((w - nw) // 2, (h - nh) // 2))  # 偏移为负时 PIL 会自动裁剪
    return canvas


def load_view_rgb_white(path: str, content_scale: float):
    """读取预处理后的 RGBA 图，合成到白底，返回 float32 [H, W, 3]，取值 [0, 1]。

    白底依据：训练 objaverse.py:134,146（bg_white）、验证 objaverse.py:303、
    以及官方专门微调的「white-background」Zero123++ UNet（run.py:108-115）。
    """
    import numpy as np
    from PIL import Image

    img = Image.open(path).convert("RGBA")
    if img.size[0] != img.size[1]:
        raise C.UnsupportedInput(f"输入图必须是正方形画布（协议第 2 节），{path} 的尺寸是 {img.size}")
    img = rescale_about_center(img, content_scale)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    alpha = arr[..., 3:4]
    return arr[..., :3] * alpha + (1.0 - alpha)


# ----------------------------------------------------------------------------
# CPU 冒烟用：给无法导入的 CUDA 扩展放一个占位模块
# ----------------------------------------------------------------------------
def _stub_module(name: str, reason: str) -> types.ModuleType:
    mod = types.ModuleType(name)

    def __getattr__(attr: str):  # PEP 562：模块级 __getattr__
        if attr.startswith("__"):
            raise AttributeError(attr)

        def _unavailable(*_a, **_k):
            raise RuntimeError(f"{name}.{attr} 不可用（占位模块）：{reason}")

        return _unavailable

    mod.__getattr__ = __getattr__  # type: ignore[attr-defined]
    return mod


def ensure_nvdiffrast_importable(use_cuda: bool, allow_stub: bool, notes: List[str]) -> bool:
    """尝试导入 nvdiffrast.torch；CPU 模式下导入失败时按需放占位模块。返回是否使用了占位。"""
    try:
        import nvdiffrast.torch  # noqa: F401

        return False
    except Exception as e:  # noqa: BLE001 —— 0.4.x 缺少编译产物时抛 ImportError，其他版本可能抛别的
        if use_cuda or not allow_stub:
            raise
        reason = f"nvdiffrast 导入失败（{type(e).__name__}: {e}）；device=cpu 的路径不会调用光栅化"
        pkg = _stub_module("nvdiffrast", reason)
        sub = _stub_module("nvdiffrast.torch", reason)
        pkg.torch = sub  # type: ignore[attr-defined]
        sys.modules["nvdiffrast"] = pkg
        sys.modules["nvdiffrast.torch"] = sub
        notes.append(
            "CPU 冒烟：nvdiffrast 无法导入，已用占位模块顶替（仅为让官方模块能 import；"
            "任何实际的光栅化调用都会抛错）。原因：" + reason
        )
        return True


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


def torch_load_trusted(path: str):
    """加载官方 Lightning checkpoint（来源固定为官方 HF 仓库的固定 revision）。

    torch>=2.6 默认 weights_only=True，而 Lightning ckpt 里除张量外还有超参对象，需要显式关掉。
    """
    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # 旧版 torch 没有 weights_only 参数
        return torch.load(path, map_location="cpu")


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
    if stage not in ("run", "geometry"):
        raise C.UnsupportedInput(f"instantmesh worker 只支持 stage=run / geometry，收到 {stage!r}")

    config_name = str(params["config_name"])
    if not config_name.startswith("instant-mesh"):
        raise C.UnsupportedInput(
            f"config_name={config_name!r} 不受支持：本适配器要求官方 FlexiCubes 几何提取，"
            f"只接受 instant-mesh-large / instant-mesh-base（instant-nerf-* 走的是 marching cubes）。"
        )

    # ---------- 输入检查（不需要 torch，尽早失败） ----------
    views = select_views(req, params)
    n_views = len(views)
    azimuths = [float(v["azimuth_deg"]) % 360.0 for v in views]
    elevations = [float(v.get("elevation_deg", 0.0)) for v in views]
    fov_deg = float(params["fov_deg"] if params["fov_deg"] is not None else OFFICIAL_FOV_DEG)
    radius = float(params["radius"] if params["radius"] is not None else OFFICIAL_RADIUS)
    content_scale = float(params["content_scale"])
    input_size = int(params["input_size"])

    # request 里的 c2w 必须与 (azimuth, elevation) 的 canonical look-at 一致，否则 raw_to_canonical 不成立
    for v, az, el in zip(views, azimuths, elevations):
        c2w = (v.get("camera") or {}).get("c2w")
        if c2w is None:
            notes.append(f"视图 {v.get('name')} 没有提供 camera.c2w，无法核对方位角约定，仅按 azimuth/elevation 构造相机。")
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

    use_cuda = req.get("device", "cuda") == "cuda"
    texture_mode = str(params["texture_mode"])
    if texture_mode not in ("vertex_color", "texture_map", "both"):
        raise ValueError(f"params.texture_mode 取值非法：{texture_mode!r}")
    want_texmap = bool(req.get("generate_texture", True)) and stage == "run" and texture_mode in ("texture_map", "both")
    want_video = bool(params["save_video"])

    if use_cuda:
        # 官方几何初始化 init_flexicubes_geometry → NeuralRender.__init__ → dr.RasterizeCudaContext（neural_render.py:73）
        C.require_cuda(req, "InstantMesh 官方流程（init_flexicubes_geometry 会创建 nvdiffrast RasterizeCudaContext）")
    else:
        # CPU 只能跑：forward_planes + FlexiCubes 提取 + 顶点色查询
        if want_texmap:
            C.require_cuda(
                req,
                "InstantMesh UV 纹理贴图提取（extract_mesh(use_texture_map=True) 调用 dr.RasterizeCudaContext / "
                "xatlas_uvmap 光栅化；CPU 冒烟请设 params.texture_mode=vertex_color 或 generate_texture=false）",
            )
        if want_video:
            C.require_cuda(req, "InstantMesh 官方环绕视频渲染（forward_geometry 走 nvdiffrast）")
        notes.append(
            "device=cpu：跳过官方 init_flexicubes_geometry（它会创建 CUDA 光栅化上下文），改为直接用官方 "
            "FlexiCubesGeometry 类在 CPU 上构建体素网格（renderer=None）；网络与提取逻辑仍是官方代码。"
            "该路径仅用于冒烟测试。"
        )

    # ---------- 导入官方代码 ----------
    repo = C.add_repo_to_path(req)
    used_stub = ensure_nvdiffrast_importable(use_cuda, bool(params["cpu_stub_cuda_extensions"]), notes)

    import torch
    from huggingface_hub import hf_hub_download, snapshot_download
    from omegaconf import OmegaConf
    from torchvision.transforms import v2

    # 官方仓库的顶层包名就叫 `src`，与本项目根目录下的 src/ 同名：确认导入的确实是官方仓库里的那个
    import src as _official_src

    _src_file = getattr(_official_src, "__file__", None)
    if _src_file is None or Path(_src_file).resolve().parent != (Path(repo).resolve() / "src"):
        raise ImportError(
            f"`import src` 没有解析到官方仓库 {repo}/src（实际: {_src_file or getattr(_official_src, '__path__', None)}），"
            f"请不要把项目根目录放进 PYTHONPATH 后再启动本 worker。"
        )

    from src.utils.camera_util import FOV_to_intrinsics, get_circular_camera_poses, spherical_camera_pose
    from src.utils.mesh_util import save_obj, save_obj_with_mtl
    from src.utils.train_util import instantiate_from_config

    device = torch.device("cuda" if use_cuda else "cpu")
    C.seed_everything(int(req["seed"]))

    # ---------- 模型加载（对应 run.py:119-133） ----------
    with timer("model_load"):
        cfg_path = os.path.join(repo, "configs", f"{config_name}.yaml")
        if not os.path.exists(cfg_path):
            raise FileNotFoundError(f"找不到官方配置文件: {cfg_path}")
        config = OmegaConf.load(cfg_path)
        model_config = config.model_config
        infer_config = config.infer_config

        official_grid_res = int(model_config.params.grid_res)
        if params["grid_res"] is not None and int(params["grid_res"]) != official_grid_res:
            model_config.params.grid_res = int(params["grid_res"])
            notes.append(
                f"非官方设置：FlexiCubes grid_res 由官方 {official_grid_res} 改为 {int(params['grid_res'])}"
                f"（体素网格不含可学习参数，权重仍可严格加载；但几何分辨率与形变幅度随之改变）。"
            )

        # DINO 编码器骨架：官方 DinoWrapper._build_dino 用 from_pretrained(encoder_model_name)（dino_wrapper.py:70-71）。
        # 这里先把固定 revision 的快照下载到本地缓存，再把 encoder_model_name 指向该目录，
        # 从而固定版本并避免下载无用的 tf_model.h5；骨架权重随后会被 InstantMesh ckpt 严格覆盖。
        official_encoder = str(model_config.params.encoder_model_name)
        if str(params["dino_repo"]) != official_encoder:
            raise ValueError(
                f"params.dino_repo={params['dino_repo']!r} 与官方配置 encoder_model_name={official_encoder!r} 不一致"
            )
        dino_dir = snapshot_download(
            repo_id=official_encoder,
            revision=params["dino_revision"],
            allow_patterns=["config.json", "preprocessor_config.json", "pytorch_model.bin"],
        )
        model_config.params.encoder_model_name = dino_dir

        model = instantiate_from_config(model_config)  # run.py:121

        if params["checkpoint_path"]:
            ckpt_path = str(params["checkpoint_path"])
            if not os.path.exists(ckpt_path):
                raise FileNotFoundError(f"params.checkpoint_path 不存在: {ckpt_path}")
        else:
            ckpt_name = params["checkpoint_filename"] or f"{config_name.replace('-', '_')}.ckpt"  # run.py:125
            ckpt_path = hf_hub_download(
                repo_id=str(params["hf_repo"]), filename=ckpt_name, repo_type="model", revision=params["hf_revision"]
            )
        state_dict = torch_load_trusted(ckpt_path)["state_dict"]  # run.py:126
        # run.py:127 —— Lightning 模块 MVRecon 把网络挂在 self.lrm_generator 下，去掉 14 个字符的前缀
        state_dict = {k[14:]: v for k, v in state_dict.items() if k.startswith("lrm_generator.")}
        model.load_state_dict(state_dict, strict=True)  # run.py:128（strict=True：缺键/多键直接报错）
        del state_dict

        model = model.to(device)
        if use_cuda:
            model.init_flexicubes_geometry(device, fovy=30.0)  # run.py:132
        else:
            from src.models.geometry.rep_3d.flexicubes_geometry import FlexiCubesGeometry

            # 与 lrm_mesh.py:80-86 相同的参数，只是不创建 NeuralRender（它硬依赖 CUDA）
            model.geometry = FlexiCubesGeometry(
                grid_res=model.grid_res,
                scale=model.grid_scale,
                renderer=None,
                render_type="neural_render",
                device=device,
            )
        model = model.eval()  # run.py:133

    # ---------- 预处理：图像 + 相机 ----------
    with timer("preprocess"):
        imgs = [load_view_rgb_white(v["image"], content_scale) for v in views]
        sizes = {im.shape[:2] for im in imgs}
        if len(sizes) != 1:
            raise C.UnsupportedInput(f"各视图分辨率不一致：{sorted(sizes)}")
        images = torch.from_numpy(np.stack(imgs, axis=0)).permute(0, 3, 1, 2).contiguous().float()  # [V,3,H,W]
        images = images.unsqueeze(0).to(device)  # [1,V,3,H,W]
        # run.py:202 —— 双三次 + 抗锯齿缩放到 320，再 clamp 到 [0,1]
        images = v2.functional.resize(images, input_size, interpolation=3, antialias=True).clamp(0, 1)

        # 与 get_zero123plus_input_cameras（camera_util.py:95-111）逐行相同，只是方位角/俯仰角换成真实输入视图的
        c2ws = spherical_camera_pose(np.array(azimuths, dtype=float), np.array(elevations, dtype=float), radius)
        # 自检：官方函数的输出必须等于「canonical look-at 换到 InstantMesh 世界」，否则本适配器的坐标推导有误
        for i, (az, el) in enumerate(zip(azimuths, elevations)):
            ref = canonical_c2w_to_instantmesh(canonical_lookat_c2w(az, el, radius))
            got = c2ws[i].double().cpu().numpy()
            if not np.allclose(got, ref, atol=1e-4):
                raise RuntimeError(
                    "适配器自检失败：官方 spherical_camera_pose 的结果与 canonical→InstantMesh 的坐标推导不一致，"
                    f"az={az}, el={el}\n官方:\n{got}\n推导:\n{ref}"
                )
        c2ws_flat = c2ws.float().flatten(-2)
        Ks = FOV_to_intrinsics(fov_deg).unsqueeze(0).repeat(n_views, 1, 1).float().flatten(-2)
        extrinsics = c2ws_flat[:, :12]
        intrinsics = torch.stack([Ks[:, 0], Ks[:, 4], Ks[:, 2], Ks[:, 5]], dim=-1)  # fx, fy, cx, cy（归一化）
        input_cameras = torch.cat([extrinsics, intrinsics], dim=-1).unsqueeze(0).to(device)  # [1,V,16]

        (out_dir / "model_inputs").mkdir(parents=True, exist_ok=True)
        from PIL import Image

        for v, im in zip(views, images[0]):
            arr = (im.permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
            Image.fromarray(arr).save(out_dir / "model_inputs" / f"{v['name']}.png")
        input_cameras_path = out_dir / "model_inputs" / "cameras_16d.json"
        C.write_response(str(input_cameras_path), {
            "format": "c2w[:3,:4] 按行展平 (12) + [fx, fy, cx, cy]（归一化）",
            "world": "InstantMesh：右手，Z-up，相机位置 r·(cos el·cos az, cos el·sin az, sin el)",
            "views": [v["name"] for v in views],
            "azimuth_deg": azimuths,
            "elevation_deg": elevations,
            "radius": radius,
            "fov_deg": fov_deg,
            "cameras": input_cameras[0].cpu().numpy(),
        })

    # ---------- 几何：triplane + FlexiCubes + 顶点色（run.py:209-233，use_texture_map=False 分支） ----------
    with torch.no_grad():
        with timer("geometry"):
            planes = model.forward_planes(images, input_cameras)  # run.py:211
            vertices, faces, vertex_colors = model.extract_mesh(planes, use_texture_map=False)  # numpy
        if faces.shape[0] == 0 or vertices.shape[0] == 0:
            raise RuntimeError("FlexiCubes 没有提取到任何三角面（SDF 全正或全负），本次重建失败。")

        with timer("postprocess"):
            import trimesh

            # 原始网格：顶点坐标原样保留在 InstantMesh 内部世界系（Z-up，正面 +X），不做任何轴变换。
            raw_path = out_dir / "mesh_raw.ply"
            trimesh.Trimesh(vertices=vertices, faces=faces, vertex_colors=vertex_colors, process=False).export(
                str(raw_path)
            )
            resp["raw_mesh_path"] = str(raw_path)

            if params["save_official_obj"]:
                # 与 run.py:233 完全相同的调用。注意官方 save_obj（mesh_util.py:18-28）会把 z 取反并翻转面片绕序，
                # 即该 OBJ 是内部坐标的**镜像**（det=-1），仅作「官方原样产物」存档，不参与评测。
                off_dir = out_dir / "official_run_py"
                off_dir.mkdir(parents=True, exist_ok=True)
                off_obj = off_dir / "mesh_vertex_color.obj"
                save_obj(vertices, faces, vertex_colors, str(off_obj))
                resp["extra_files"]["official_obj_vertex_color_mirrored"] = str(off_obj)

        # ---------- 官方 UV 纹理贴图（run.py:216-231，use_texture_map=True 分支） ----------
        texture_type = "vertex_color"
        if want_texmap:
            with timer("texture"):
                # 官方 extract_mesh 在该分支内会重新预测一遍几何（确定性，结果与上面相同），再做 xatlas + 纹理场查询
                t_vertices, t_faces, uvs, mesh_tex_idx, tex_map = model.extract_mesh(
                    planes, use_texture_map=True, texture_resolution=int(params["texture_resolution"])
                )
                tex_dir = out_dir / "textured"
                tex_dir.mkdir(parents=True, exist_ok=True)
                tex_obj = tex_dir / "mesh.obj"
                save_obj_with_mtl(  # run.py:223-230（该函数不做轴变换，仍在内部世界系）
                    t_vertices.data.cpu().numpy(),
                    uvs.data.cpu().numpy(),
                    t_faces.data.cpu().numpy(),
                    mesh_tex_idx.data.cpu().numpy(),
                    tex_map.permute(1, 2, 0).data.cpu().numpy(),
                    str(tex_obj),
                )
            if int(t_vertices.shape[0]) != int(vertices.shape[0]) or int(t_faces.shape[0]) != int(faces.shape[0]):
                notes.append(
                    f"注意：纹理分支重新提取的几何与顶点色分支不完全相同（顶点 {int(t_vertices.shape[0])} vs "
                    f"{int(vertices.shape[0])}，面 {int(t_faces.shape[0])} vs {int(faces.shape[0])}）。"
                )
            resp["textured_mesh_path"] = str(tex_obj)
            resp["extra_files"]["texture_png"] = str(tex_dir / "mesh.png")
            resp["extra_files"]["texture_mtl"] = str(tex_dir / "mesh.mtl")
            texture_type = "uv_texture_map"
            del t_vertices, t_faces, uvs, mesh_tex_idx, tex_map
        elif bool(req.get("generate_texture", True)) and stage == "run":
            # texture_mode=vertex_color：官方默认输出就是顶点色网格（run.py:232-233）
            resp["textured_mesh_path"] = str(raw_path)

        # ---------- 可选：官方环绕视频（run.py:25-63, 236-262 的 FlexiCubes 分支） ----------
        if want_video:
            try:
                with timer("video"):
                    import imageio

                    render_size = int(params["video_render_size"] or infer_config.render_resolution)
                    n_frames = int(params["video_frames"])
                    cams = get_circular_camera_poses(
                        M=n_frames, radius=float(params["video_distance"]), elevation=float(params["video_elevation"])
                    )
                    cams = torch.linalg.inv(cams).unsqueeze(0).to(device)  # run.py:31-32：FlexiCubes 用 w2c
                    frames = []
                    chunk = 20  # run.py:195
                    for i in range(0, cams.shape[1], chunk):
                        frames.append(
                            model.forward_geometry(planes, cams[:, i:i + chunk], render_size=render_size)["img"]
                        )
                    frames = torch.cat(frames, dim=1)[0]
                    video_path = out_dir / "official_render.mp4"
                    writer = imageio.get_writer(str(video_path), fps=int(params["video_fps"]))
                    for fr in frames:  # 与 infer_util.save_video（infer_util.py:87-97）相同的写法
                        writer.append_data((fr.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))
                    writer.close()
                    resp["extra_files"]["official_render_video"] = str(video_path)
                    del frames, cams
            except Exception as e:  # noqa: BLE001 —— 视频只是附加产物，失败不影响网格结果，但要如实记录
                notes.append(f"官方环绕视频渲染失败（不影响网格）：{type(e).__name__}: {e}")

    # ---------- 元数据 ----------
    resp["raw_to_canonical"] = RAW_TO_CANONICAL
    resp["extra_files"]["model_input_cameras"] = str(input_cameras_path)
    resp["extra_files"]["model_input_images_dir"] = str(out_dir / "model_inputs")
    resp["timings"] = timer.as_dict()

    cam_types = sorted({str((v.get("camera") or {}).get("type", "unknown")) for v in views})
    all_ortho = cam_types == ["orthographic"]
    ortho_scales = [float((v.get("camera") or {}).get("ortho_scale") or 0.0) for v in views]
    ortho_scale = ortho_scales[0] if all_ortho and ortho_scales and len({round(s, 6) for s in ortho_scales}) == 1 else None

    official_sets = {
        6: sorted(zip(OFFICIAL_AZIMUTHS_DEG, OFFICIAL_ELEVATIONS_DEG)),
        4: sorted((OFFICIAL_AZIMUTHS_DEG[i], OFFICIAL_ELEVATIONS_DEG[i]) for i in OFFICIAL_4VIEW_INDICES),
    }
    matches_official_poses = n_views in official_sets and sorted(zip(azimuths, elevations)) == official_sets[n_views]
    if n_views in (4, 6):
        view_count_status = "官方推理用过的视图数（run.py --view 4/6）"
    else:
        view_count_status = "结构上可运行，但官方训练/推理都没有用过这个视图数（分布外）"

    notes.extend([
        "InstantMesh-Adapted：跳过 Zero123++ 多视图生成，把真实设定图直接送入官方预训练 LRM（forward_planes → extract_mesh）。",
        f"训练相机分布：Objaverse 随机 32 视图中任取 {TRAIN_INPUT_VIEW_NUM} 张作输入、透视 fov={TRAIN_FOV_DEG:g}°、"
        "绕 Z 轴随机旋转、相机距离随机缩放 0.7~1.1、16 维相机向量加 ±0.02 均匀噪声"
        "（configs/instant-mesh-large-train.yaml；src/data/objaverse.py:129,193-220；src/model_mesh.py:109）。",
        "官方推理相机分布：Zero123++ v1.2 的 6 个固定视角，方位角 30/90/150/210/270/330°、俯仰角 20/-10 交替、"
        f"半径 {OFFICIAL_RADIUS:g}、fov {OFFICIAL_FOV_DEG:g}°（camera_util.py:95-111）。",
        f"本次输入：{n_views} 个视图，方位角 {azimuths}，俯仰角 {elevations}，请求相机类型 {cam_types}；"
        f"喂给网络的是半径 {radius:g}、fov {fov_deg:g}° 的透视相机。"
        + ("与官方视角集合一致。" if matches_official_poses else "与官方视角集合不同（俯仰 0°、方位间隔 90° 属于分布外姿态组合）。"),
    ])
    if all_ortho:
        notes.append(
            "输入是正交投影，网络只接受透视相机：这里把正交图当作长焦透视图直接使用（perspective_approx），"
            f"在半径 {radius:g}、fov {fov_deg:g}° 下，物体前后 ±0.5 模型单位的深度差会带来约 "
            f"±{50.0 / radius:.1f}% 的透视缩放误差，网络会把它解释成几何变形。"
        )
    else:
        notes.append(
            "请求相机不是正交相机；本适配器不读取请求里的 fov/距离，统一使用 params.fov_deg / params.radius，"
            "如需严格对应请把这两个参数设成与输入图一致。"
        )
    notes.append(
        "官方没有针对重建阶段的低显存开关（app.py 的做法是把扩散模型和重建模型放到两块 GPU）；"
        "req.low_vram 对本 worker 无影响。非官方的降显存手段是 params.grid_res。"
    )
    notes.append(
        "raw_mesh / textured_mesh 的顶点保留在 InstantMesh 内部世界系（右手、Z-up、正面朝 +X），"
        "面片绕序为 FlexiCubes 原始输出；raw_to_canonical 与官方 app.py:171 的 vertices[:, [1, 2, 0]] 等价。"
    )

    resp["metadata"] = {
        "adapter": "InstantMesh-Adapted",
        "adapter_version": ADAPTER_VERSION,
        "official_entry": "run.py (Stage 2: Reconstruction) :: model.forward_planes + model.extract_mesh",
        "repo_commit": git_commit_of(repo),
        "config_name": config_name,
        "checkpoint": os.path.basename(ckpt_path),
        "hf_repo": params["hf_repo"],
        "hf_revision": params["hf_revision"],
        "dino_repo": official_encoder,
        "dino_revision": params["dino_revision"],
        "camera_model_used": "perspective_approx" if all_ortho else "perspective_params_fixed",
        "view_mapping": {
            str(v["name"]): f"slot{i}(az={az:g},el={el:g})" for i, (v, az, el) in enumerate(zip(views, azimuths, elevations))
        },
        "input_cameras": {
            "azimuth_deg": azimuths,
            "elevation_deg": elevations,
            "radius": radius,
            "fov_deg": fov_deg,
            "normalized_fx": 0.5 / math.tan(math.radians(fov_deg) / 2.0),
        },
        "official_input_cameras": {
            "azimuth_deg": list(OFFICIAL_AZIMUTHS_DEG),
            "elevation_deg": list(OFFICIAL_ELEVATIONS_DEG),
            "radius": OFFICIAL_RADIUS,
            "fov_deg": OFFICIAL_FOV_DEG,
        },
        "training_camera_distribution": {
            "input_view_num": TRAIN_INPUT_VIEW_NUM,
            "fov_deg": TRAIN_FOV_DEG,
            "poses": "Objaverse 随机 32 视图中随机抽取，带俯仰，绕 Z 随机旋转",
        },
        "matches_official_input_poses": matches_official_poses,
        "n_input_views": n_views,
        "view_count_status": view_count_status,
        "input_size": input_size,
        "background": "white",
        "content_scale": content_scale,
        "canonical_to_model_scale_approx": model_units_per_canonical_unit(fov_deg, radius, ortho_scale, content_scale),
        "raw_frame": "右手，Z-up，正面 +X（az=0 的相机在 +X）",
        "grid_res": int(model.grid_res),
        "grid_res_official": official_grid_res,
        "grid_scale": float(model.grid_scale),
        "texture_type": texture_type,
        "texture_resolution": int(params["texture_resolution"]) if want_texmap else None,
        "mesh_stats": {
            "n_vertices": int(vertices.shape[0]),
            "n_faces": int(faces.shape[0]),
            "bbox_min": np.asarray(vertices).min(axis=0),
            "bbox_max": np.asarray(vertices).max(axis=0),
        },
        "official_obj_transform": "save_obj: v @ diag(1,1,-1) 且 faces[:, [2,1,0]]（镜像，det=-1）" if params["save_official_obj"] else None,
        "device": str(device),
        "cpu_stubbed_modules": ["nvdiffrast.torch"] if used_stub else [],
        "notes": notes,
    }

    del planes, images, input_cameras, model
    C.release_cuda()


if __name__ == "__main__":
    sys.exit(C.run_worker(main))
