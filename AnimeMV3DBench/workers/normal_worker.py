# -*- coding: utf-8 -*-
"""StableNormal 法线预测 / 法线引导网格优化 worker。

运行环境：environments/normal.yaml（envs/normal/）。协议见 docs/WORKER_PROTOCOL.md，
官方 API 的源码依据见 docs/adapters/stablenormal.md。

支持的 stage：

- ``normals``  ：对 request.views 的每个视图调用官方 ``hubconf.py`` 的 ``Predictor`` 预测法线。
- ``optimize`` ：分发给同目录的 ``normal_optimize.run_optimize``（continuous-remeshing + nvdiffrast）。

官方入口（third_party/StableNormal @ 594b934）：

- ``hubconf.py:298  StableNormal_turbo(local_cache_dir=None, device="cuda:0", yoso_version='yoso-normal-v0-3')``
- ``hubconf.py:249  StableNormal(local_cache_dir=None, device="cuda:0", yoso_version='yoso-normal-v0-3',
  diffusion_version='stable-normal-v0-1')``
- ``hubconf.py:152  Predictor.__call__(img, resolution=1024, match_input_resolution=True,
  data_type=DataType.INDOOR, num_inference_steps=None) -> PIL.Image``

法线坐标约定（证据见 docs/adapters/stablenormal.md 第 3 节）：

- 官方原始输出 PNG：``RGB = (n + 1) / 2``，相机/屏幕空间 **+X 向左、+Y 向上、+Z 朝向观察者**（左手系，
  与 DSINE 相同）；背景被官方置为 (1,1,1)（白色）。
- 本 worker 另存的 ``*_normal_cam.npy``：**OpenGL 相机空间**（+X 向右、+Y 向上、+Z 朝向相机），
  即 ``n_saved = n_raw * (-1, 1, 1)``，与协议里 ``c2w`` 的相机轴一致：``n_world = c2w[:3,:3] @ n_saved``。

params（configs/stablenormal.yaml 的 params）：

- ``variant``               : "turbo"（默认，YOSO 单步）| "full"（StableNormal 完整版，需要 CUDA）
- ``yoso_version``          : 默认 "yoso-normal-v0-3"（hubconf 默认值）；可选 "yoso-normal-v1-5" / "yoso-normal-v1-8-1"
- ``diffusion_version``     : 仅 full，默认 "stable-normal-v0-1"
- ``resolution``            : Predictor 的 ``resolution``，默认 1024（官方默认）
- ``processing_resolution`` : 网络实际处理分辨率；默认 null = 官方 pipeline 默认 768
- ``num_inference_steps``   : 默认 null = 官方默认（full 为 10；turbo 为单步，此参数不改变采样）
- ``data_type``             : "object"（默认）| "indoor" | "outdoor"；输入为 RGBA 时官方一律用 alpha 做 mask
- ``local_cache_dir``       : 可选，离线权重目录（其下应有 ``<yoso_version>/`` 等子目录）
- ``erode_px``              : 可选，保存 npy 时把有效区域向内腐蚀的像素数；默认 null = 自动
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

# worker 以脚本方式启动：把自身所在目录加入 sys.path，保证能 import _common / normal_optimize
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import _common as C  # noqa: E402

ADAPTER_VERSION = "1.0.0"

# 官方原始约定 → OpenGL 相机空间约定，只需翻转 X（证据见 docs/adapters/stablenormal.md）
RAW_TO_OPENGL_FLIP = (-1.0, 1.0, 1.0)
CONVENTION_RAW = (
    "StableNormal 官方：RGB=(n+1)/2；相机(屏幕)空间 +X 向左、+Y 向上、+Z 朝向观察者（左手系，同 DSINE）；"
    "背景被官方置为 n=(1,1,1) 即白色"
)
CONVENTION_SAVED = (
    "OpenGL 相机空间：+X 向右、+Y 向上、+Z 朝向相机；float32 单位向量 H×W×3，背景/无效像素为 0；"
    "n_saved = n_raw * (-1, 1, 1)；n_world = c2w[:3,:3] @ n_saved"
)

_KNOWN_PARAMS = {
    "variant",
    "yoso_version",
    "diffusion_version",
    "resolution",
    "processing_resolution",
    "num_inference_steps",
    "data_type",
    "local_cache_dir",
    "erode_px",
}


# ----------------------------------------------------------------------------
# 小工具
# ----------------------------------------------------------------------------
def _opt_int(value: Any, name: str) -> Optional[int]:
    """把可选整型参数规范化：None / "" / "null" → None。"""
    if value is None or value == "" or (isinstance(value, str) and value.lower() in ("null", "none")):
        return None
    try:
        return int(value)
    except (TypeError, ValueError) as e:
        raise ValueError(f"params.{name} 必须是整数或 null，收到 {value!r}") from e


def _safe_name(name: str) -> str:
    """视图名用于文件名，去掉路径分隔符等字符。"""
    return re.sub(r"[^0-9A-Za-z_.-]", "_", str(name))


def _official_resized_size(width: int, height: int, resolution: int) -> Tuple[int, int]:
    """复现 hubconf.py:325 resize_image 的尺寸计算（最长边缩放到 resolution，再取 64 的倍数）。

    仅用于判断官方最后一步 LANCZOS 回缩放是否发生（发生时前景边界会混入背景白色）。
    """
    k = float(resolution) / max(float(height), float(width))
    new_h = int(round(height * k / 64.0)) * 64
    new_w = int(round(width * k / 64.0)) * 64
    return new_w, new_h


def _load_rgba(view: Dict[str, Any]):
    """读入视图图片并保证是 RGBA。

    协议规定 ``image`` 是带 alpha 的 RGBA PNG。官方 Predictor 对 RGBA 输入直接用 alpha 当前景 mask
    （hubconf.py:191-196），不会加载 BiRefNet 分割模型。若图片没有 alpha，则用协议里的 ``mask`` 文件补上，
    避免触发官方的分割模型下载。
    """
    from PIL import Image

    img = Image.open(view["image"])
    img.load()
    if img.mode == "RGBA":
        return img
    mask_path = view.get("mask")
    if not mask_path or not Path(mask_path).exists():
        raise ValueError(
            f"视图 {view.get('name')} 的图片不是 RGBA（mode={img.mode}）且没有可用的 mask 文件；"
            "本 worker 不调用官方 BiRefNet 分割，请提供带 alpha 的预处理图片"
        )
    mask = Image.open(mask_path).convert("L")
    if mask.size != img.size:
        mask = mask.resize(img.size, Image.Resampling.NEAREST)
    rgba = img.convert("RGB").convert("RGBA")
    rgba.putalpha(mask)
    return rgba


def _resolve_local_cache_dir(req: Dict[str, Any], params: Dict[str, Any], needed: Tuple[str, ...]) -> Optional[str]:
    """决定传给官方入口的 ``local_cache_dir``。

    hubconf.py:266/309 的规则：给了 local_cache_dir 就从 ``<local_cache_dir>/<version>`` 读本地目录，
    否则用 HF repo id ``Stable-X/<version>``（经 HF 缓存按需下载，缓存位置由 _common.setup_hf_cache 指到
    checkpoint_dir/hf_home）。这里额外支持自动发现 ``<checkpoint_dir>/Stable-X/<version>/model_index.json``。
    """
    explicit = params.get("local_cache_dir")
    if explicit:
        p = Path(str(explicit)).expanduser()
        missing = [n for n in needed if not (p / n / "model_index.json").exists()]
        if missing:
            raise FileNotFoundError(f"params.local_cache_dir={p} 下缺少权重目录: {missing}")
        return str(p)
    ckpt = req.get("checkpoint_dir")
    if ckpt:
        p = Path(ckpt) / "Stable-X"
        if all((p / n / "model_index.json").exists() for n in needed):
            return str(p)
    return None


# ----------------------------------------------------------------------------
# stage = normals
# ----------------------------------------------------------------------------
def run_normals(req: Dict[str, Any], resp: Dict[str, Any]) -> None:
    import numpy as np
    from PIL import Image, ImageFilter

    params = dict(req.get("params") or {})
    notes = []
    unknown = sorted(k for k in params if k not in _KNOWN_PARAMS)
    if unknown:
        notes.append(f"未被 stage=normals 使用的 params 键: {unknown}")

    views = list(req.get("views") or [])
    if not views:
        raise C.UnsupportedInput("stage=normals 至少需要一个输入视图")

    # ---- 参数 ---------------------------------------------------------------
    variant = str(params.get("variant", "turbo")).lower()
    if variant not in ("turbo", "full"):
        raise ValueError(f"params.variant 只能是 'turbo' 或 'full'，收到 {variant!r}")
    yoso_version = str(params.get("yoso_version") or "yoso-normal-v0-3")
    diffusion_version = str(params.get("diffusion_version") or "stable-normal-v0-1")
    resolution = _opt_int(params.get("resolution"), "resolution") or 1024
    processing_resolution = _opt_int(params.get("processing_resolution"), "processing_resolution")
    num_inference_steps = _opt_int(params.get("num_inference_steps"), "num_inference_steps")
    data_type = str(params.get("data_type") or "object").lower()
    if data_type not in ("indoor", "object", "outdoor"):
        raise ValueError(f"params.data_type 只能是 indoor/object/outdoor，收到 {data_type!r}")
    erode_px = _opt_int(params.get("erode_px"), "erode_px")
    if processing_resolution is not None and (processing_resolution < 0 or processing_resolution % 8 != 0):
        # 官方 check_inputs（pipeline_yoso_normal.py:220-226）的同一约束，提前给出中文报错
        raise ValueError("params.processing_resolution 必须是非负且为 8 的倍数（0 表示按 resize 后的原生分辨率处理）")

    # ---- 设备 ---------------------------------------------------------------
    want = str(req.get("device", "cuda")).lower()
    if want == "cuda":
        C.require_cuda(req, f"StableNormal(variant={variant}, device=cuda)")
        device_str = "cuda:0"  # hubconf 入口的默认值
    elif want == "cpu":
        if variant == "full":
            # stablenormal/pipeline_stablenormal.py:114,120,142：DINOv2_Encoder 构造时硬编码 device="cuda"
            # 且 self.device 之后不随 .to() 更新，因此完整版无法在不修改官方代码的前提下跑在 CPU 上。
            raise RuntimeError(
                "StableNormal 完整版(variant=full) 的 DINOv2_Encoder 在官方代码中硬编码 device='cuda'"
                "（stablenormal/pipeline_stablenormal.py:114/120/142），无法在 CPU 上运行；"
                "CPU 请使用 variant=turbo"
            )
        device_str = "cpu"
    else:
        raise ValueError(f"request.device 只能是 'cuda' 或 'cpu'，收到 {want!r}")

    seed = int(req.get("seed", 42))
    out_dir = Path(req["output_dir"]) / "normals"
    out_dir.mkdir(parents=True, exist_ok=True)
    timer = C.Timer()

    # ---- 加载模型（官方 torch.hub 入口，本地源码，不联网更新仓库）-------------
    with timer("model_load"):
        import torch

        repo = C.add_repo_to_path(req)
        needed = (yoso_version,) if variant == "turbo" else (yoso_version, diffusion_version)
        local_cache_dir = _resolve_local_cache_dir(req, params, needed)
        entry = "StableNormal_turbo" if variant == "turbo" else "StableNormal"
        hub_kwargs: Dict[str, Any] = {
            "local_cache_dir": local_cache_dir,
            "device": device_str,
            "yoso_version": yoso_version,
        }
        if variant == "full":
            hub_kwargs["diffusion_version"] = diffusion_version
        C.log(f"torch.hub.load({repo!r}, {entry!r}, source='local', **{hub_kwargs})")
        predictor = torch.hub.load(repo, entry, source="local", trust_repo=True, **hub_kwargs)

        if device_str == "cpu":
            # 官方入口固定以 variant="fp16" + torch.float16 加载（hubconf.py:311-316）；CPU 上半精度卷积不可靠，
            # 用官方 Predictor.to(device, dtype)（hubconf.py:111）转成 float32 再推理。
            predictor.to("cpu", torch.float32)
            dtype_used = "float32"
        else:
            dtype_used = "float16"

        if processing_resolution is not None:
            # 官方 Predictor.__call__ 不向 pipeline 传 processing_resolution，pipeline 取自身的
            # default_processing_resolution（pipeline_yoso_normal.py:179,426-427；pipeline_stablenormal.py:271,516-517）。
            predictor.model.default_processing_resolution = int(processing_resolution)
        effective_processing_resolution = int(predictor.model.default_processing_resolution)

    # ---- 逐视图推理 ---------------------------------------------------------
    C.stage("normals")
    flip = np.asarray(RAW_TO_OPENGL_FLIP, dtype=np.float32)
    index: Dict[str, Any] = {}
    for view in views:
        name = _safe_name(view["name"])
        with timer("preprocess", announce=False):
            rgba = _load_rgba(view)
            width, height = rgba.size
            # 与官方一致的前景定义：alpha > 128（hubconf.py:147）
            fg = np.asarray(rgba.split()[-1]) > 128

        # 每个视图前重置随机种子：结果与视图顺序、视图数量无关（yoso v0.x 用全局 RNG 采样初始噪声）
        C.seed_everything(seed)
        C.log(f"预测法线: view={name} size={width}x{height}")
        with timer("normals", announce=False):
            normal_img = predictor(
                rgba,
                resolution=resolution,
                match_input_resolution=True,
                data_type=data_type,
                num_inference_steps=num_inference_steps,
            )

        with timer("postprocess", announce=False):
            # 1) 官方原始输出，原样保存
            raw_png = out_dir / f"{name}_normal.png"
            normal_img.save(raw_png)

            # 2) 解码 → 翻转 X → 归一化 → 掩掉背景
            raw = np.asarray(normal_img.convert("RGB"), dtype=np.float32) / 255.0 * 2.0 - 1.0
            if raw.shape[:2] != fg.shape:
                raise RuntimeError(f"官方输出尺寸 {raw.shape[:2]} 与输入 {fg.shape} 不一致")
            norm = np.linalg.norm(raw, axis=-1)
            # 有效性：前景 且 向量模长合理（官方 metrics/compute_metric.py:131-132 用同样的 0.5~1.5 判据）
            valid = fg & (norm > 0.5) & (norm < 1.5)

            resized_back = _official_resized_size(width, height, resolution) != (width, height)
            erode = erode_px if erode_px is not None else (1 if resized_back else 0)
            if erode > 0:
                # 官方最后一步 LANCZOS 回缩放会让边界像素混入背景白色，向内腐蚀有效区域
                m = Image.fromarray(valid.astype(np.uint8) * 255).filter(ImageFilter.MinFilter(2 * erode + 1))
                valid = np.asarray(m) > 127

            n_cam = raw * flip
            n_cam = n_cam / np.maximum(norm, 1e-6)[..., None]
            n_cam = np.where(valid[..., None], n_cam, 0.0).astype(np.float32)

            npy_path = out_dir / f"{name}_normal_cam.npy"
            np.save(npy_path, n_cam)

            # 3) 可视化（保存约定下的编码，alpha=有效区域）
            vis_rgb = np.clip((n_cam + 1.0) * 0.5 * 255.0 + 0.5, 0, 255).astype(np.uint8)
            vis = np.concatenate([vis_rgb, (valid.astype(np.uint8) * 255)[..., None]], axis=-1)
            vis_path = out_dir / f"{name}_normal_cam_vis.png"
            Image.fromarray(vis).save(vis_path)  # H×W×4 uint8 → RGBA

        resp["extra_files"][f"normal_png_{name}"] = str(raw_png)
        resp["extra_files"][f"normal_cam_npy_{name}"] = str(npy_path)
        resp["extra_files"][f"normal_vis_png_{name}"] = str(vis_path)
        index[name] = {
            "normal_png": str(raw_png),
            "normal_cam_npy": str(npy_path),
            "normal_vis_png": str(vis_path),
            "width": int(width),
            "height": int(height),
            "azimuth_deg": view.get("azimuth_deg"),
            "elevation_deg": view.get("elevation_deg"),
            "valid_pixels": int(valid.sum()),
            "foreground_pixels": int(fg.sum()),
            "official_output_resized_back": bool(resized_back),
            "erode_px": int(erode),
        }
        if int(valid.sum()) == 0:
            notes.append(f"视图 {name} 没有任何有效法线像素（检查 alpha/mask）")

    # ---- 元数据 -------------------------------------------------------------
    weights = [f"Stable-X/{yoso_version}"]
    if variant == "full":
        weights += [f"Stable-X/{diffusion_version}", "facebookresearch/dinov2:dinov2_vitl14 (torch.hub)"]
    if variant == "turbo" and num_inference_steps is not None:
        notes.append("turbo(YOSO) 为单步预测，num_inference_steps 只经过官方 check_inputs 校验，不改变采样")
    notes.append(
        "法线为各视图自身相机(屏幕)空间下的单目估计；模型在透视照片上训练，对正交设定图是近似"
    )
    notes.append("npy 由官方 8-bit PNG 解码得到（量化误差约 0.5° 以内），未绕过官方 Predictor")
    meta = {
        "adapter_version": ADAPTER_VERSION,
        "official_entry": f"hubconf.py::{entry} -> Predictor.__call__",
        "camera_model_used": "none（单目法线估计，不使用相机参数）",
        "view_mapping": {v["name"]: v["name"] for v in views},
        "normal_convention_raw": CONVENTION_RAW,
        "normal_convention_saved": CONVENTION_SAVED,
        "raw_to_saved_flip": list(RAW_TO_OPENGL_FLIP),
        "variant": variant,
        "yoso_version": yoso_version,
        "diffusion_version": diffusion_version if variant == "full" else None,
        "weights": weights,
        "local_cache_dir": local_cache_dir,
        "device": device_str,
        "dtype": dtype_used,
        "resolution": int(resolution),
        "processing_resolution_effective": effective_processing_resolution,
        "num_inference_steps": num_inference_steps,
        "data_type": data_type,
        "background_handling": "输入 RGBA：官方用 alpha>128 作前景并合成到白底（hubconf.py:126-149,191-196），未运行分割模型",
        "seed": seed,
        "views": index,
        "notes": notes,
    }
    index_path = out_dir / "normals_index.json"
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    resp["extra_files"]["normals_index_json"] = str(index_path)
    resp["metadata"].update(meta)
    resp["timings"] = timer.as_dict()

    # ---- 释放显存 -----------------------------------------------------------
    del predictor
    C.release_cuda()


# ----------------------------------------------------------------------------
# 分发
# ----------------------------------------------------------------------------
def main(req: Dict[str, Any], resp: Dict[str, Any]) -> None:
    stage = str(req.get("stage", "run")).lower()
    if stage == "normals":
        run_normals(req, resp)
    elif stage == "optimize":
        # 法线引导的网格优化在同目录的 normal_optimize.py 中实现
        from normal_optimize import run_optimize

        run_optimize(req, resp)
    else:
        raise ValueError(f"normal_worker 不支持 stage={stage!r}（可用：'normals'、'optimize'）")


if __name__ == "__main__":
    sys.exit(C.run_worker(main))
