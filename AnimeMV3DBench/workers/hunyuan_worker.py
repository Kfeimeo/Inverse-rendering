# -*- coding: utf-8 -*-
"""Hunyuan3D-2mv Worker（Pipeline ID: hunyuan3d_2mv）。

运行在 Hunyuan3D-2 自己的独立环境里，由主环境以子进程方式调用::

    envs/hunyuan/bin/python workers/hunyuan_worker.py --input request.json --output response.json

协议见 docs/WORKER_PROTOCOL.md；适配依据（带 文件:行号）见 docs/adapters/hunyuan3d_2mv.md。
官方仓库固定在 commit f8db63096c8282cb27354314d896feba5ba6ff8a，下文行号均指该 commit。

本文件只调用官方实现，不重新实现任何网络：

* 几何：``hy3dgen.shapegen.Hunyuan3DDiTFlowMatchingPipeline``（hy3dgen/shapegen/pipelines.py:680），
  多视图输入是 ``{"front"|"left"|"back"|"right": PIL.Image}`` 字典，
  由 ``MVImageProcessorV2``（hy3dgen/shapegen/preprocessors.py:120-159）转成 view index。
* 后处理：``FloaterRemover`` / ``DegenerateFaceRemover`` / ``FaceReducer``
  （hy3dgen/shapegen/postprocessors.py:118-158），顺序取自 api_server.py:216-219。
* 纹理：``hy3dgen.texgen.Hunyuan3DPaintPipeline``（hy3dgen/texgen/pipelines.py:53-240）。

三个容易弄错、必须如实记录的事实：

1. 官方 ``left`` 槽位 = 相机位于物体**自身左侧**（canonical 方位角 90°，相机在 +X，画面里物体面朝左），
   ``right`` 槽位 = 方位角 270°。本 worker 只按 request 里的 ``azimuth_deg`` 映射，绝不按视图名字。
2. 官方纹理生成**不是**多视图纹理融合：输入图只作为参考图（reference attention）去条件化一个多视图扩散模型，
   由它重新生成 6 个固定视角的图像再烘焙到 UV；官方多视图端到端示例只传了 front 一张图
   （examples/textured_shape_gen_multiview.py:42）。实际用了哪些图写在
   ``response.metadata.texture_conditioning_views``。
3. 官方输出网格已经是 +Y 向上、正面朝 +Z（与 canonical 同向），所以 ``raw_to_canonical`` 是单位阵。

本机开发时没有 GPU：本文件只做过静态验证（py_compile + 逐项对照源码），**尚未做过真实推理**。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# 以脚本方式运行时 sys.path[0] 就是 workers/；这里显式加入，方便被测试代码 import。
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common  # noqa: E402  —— 纯标准库，torch 惰性导入

ADAPTER_VERSION = "1.0.0"
PIPELINE_ID = "hunyuan3d_2mv"

# ----------------------------------------------------------------------------
# 官方常量（全部来自源码，括号内是出处）
# ----------------------------------------------------------------------------
# MVImageProcessorV2.view2idx（preprocessors.py:128-133）：front=0, left=1, back=2, right=3。
OFFICIAL_VIEW2IDX = {"front": 0, "left": 1, "back": 2, "right": 3}
SLOT_ORDER = ["front", "left", "back", "right"]

# 官方槽位 → canonical 方位角（证据见 docs/adapters/hunyuan3d_2mv.md 第 3 节）：
#   * assets/example_mv_images/*/left.png 共 14 组，物体全部面朝画面左侧 = 相机在物体自身左侧；
#   * 官方样例网格 assets/1.glb 从 +X 方向正交渲染得到的轮廓与 1/left.png 一致；
#   * 纹理渲染器 azim=90 的相机同样落在网格 +X（camera_utils.py:37-47 + mesh_render.py:249-250）。
# canonical：+Y 上、角色朝 +Z、az 绕 +Y 由 +Z 转向 +X，az=90 相机在 +X（角色自身左侧）。
OFFICIAL_SLOT_AZIMUTH_DEG = {"front": 0.0, "left": 90.0, "back": 180.0, "right": 270.0}

SHAPE_SUBFOLDERS = (
    "hunyuan3d-dit-v2-mv",        # 标准版：FlowMatchEulerDiscreteScheduler，带 CFG
    "hunyuan3d-dit-v2-mv-turbo",  # 步数蒸馏：ConsistencyFlowMatchEulerDiscreteScheduler，guidance_embed
    "hunyuan3d-dit-v2-mv-fast",   # guidance 蒸馏：guidance_embed，不做 CFG
)
DELIGHT_SUBFOLDER = "hunyuan3d-delight-v2-0"  # texgen/pipelines.py:62 写死
# Hunyuan3DTexGenConfig.pipe_dict（texgen/pipelines.py:49）只认这两个子目录。
PAINT_SUBFOLDERS = ("hunyuan3d-paint-v2-0", "hunyuan3d-paint-v2-0-turbo")
# enable_flashvdm 会把 VAE 换成 turbo VAE（shapegen/pipelines.py:268-280）。
FLASHVDM_VAE = {"Hunyuan3D-2mv": ("tencent/Hunyuan3D-2", "hunyuan3d-vae-v2-0-turbo")}

IDENTITY_4X4 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]

# 与 configs/hunyuan3d_2mv.yaml 的 params 保持一致；request.params 会覆盖这里的值。
DEFAULT_PARAMS: Dict[str, Any] = {
    # —— 几何模型 ——
    "shape_repo": "tencent/Hunyuan3D-2mv",
    "shape_revision": None,            # None = main；配置文件里固定为已查到的 commit sha
    "shape_subfolder": "hunyuan3d-dit-v2-mv",
    "shape_variant": "fp16",           # HF 上只有 model.fp16.{safetensors,ckpt}
    "use_safetensors": True,           # from_pretrained 默认值（shapegen/pipelines.py:206）
    "num_inference_steps": 50,         # examples/shape_gen_multiview.py:31
    "guidance_scale": 5.0,             # FlowMatching __call__ 默认值（shapegen/pipelines.py:690）
    "octree_resolution": 380,          # examples/shape_gen_multiview.py:32
    "num_chunks": 20000,               # examples/shape_gen_multiview.py:33
    "box_v": 1.01,                     # shapegen/pipelines.py:692
    "mc_level": 0.0,                   # shapegen/pipelines.py:694
    "mc_algo": None,                   # None = 不改 surface extractor（默认 MCSurfaceExtractor）
    "enable_flashvdm": False,          # turbo 示例里为 True（examples/fast_shape_gen_multiview.py:27）
    "flashvdm": {                      # enable_flashvdm 的官方默认值（shapegen/pipelines.py:258-265）
        "adaptive_kv_selection": True,
        "topk_mode": "mean",
        "mc_algo": "mc",
        "replace_vae": True,
    },
    # —— 视图映射 ——
    "azimuth_tolerance_deg": 1.0,
    "require_front": True,
    # —— 官方后处理（api_server.py:216-219）——
    "postprocess": {
        "remove_floaters": True,
        "remove_degenerate_faces": True,
        "reduce_faces": True,
        "max_facenum": 40000,          # FaceReducer 默认值（postprocessors.py:123）
    },
    # —— 纹理 ——
    "texture_repo": "tencent/Hunyuan3D-2",
    "texture_revision": None,
    # 该 commit 下 Hunyuan3DPaintPipeline.from_pretrained 的默认子目录就是 turbo（texgen/pipelines.py:55）。
    "paint_subfolder": "hunyuan3d-paint-v2-0-turbo",
    "texture_reference_views": "front",   # "front" | "all"
    "texture_input_mesh": "postprocessed",  # "postprocessed" | "raw"
    # —— 仅当 request.low_vram=true 时生效 ——
    "low_vram": {
        "texture_cpu_offload": True,   # gradio_app.py:698-699
        "num_chunks": None,            # 覆盖 num_chunks；None = 不覆盖
        "octree_resolution": None,     # 覆盖 octree_resolution（会改变几何！）；None = 不覆盖
    },
}

CUSTOM_RASTERIZER_HINT = (
    "纹理阶段需要已编译的 custom_rasterizer 扩展（CUDA）。请按 environments/hunyuan.yaml 的 post_install 执行："
    "cd <repo>/hy3dgen/texgen/custom_rasterizer && python setup.py install；"
    "cd <repo>/hy3dgen/texgen/differentiable_renderer && python setup.py install"
    "（需要与 torch 的 CUDA 版本匹配的 nvcc 和 g++）。"
)


# ----------------------------------------------------------------------------
# 参数
# ----------------------------------------------------------------------------
def merge_params(user: Optional[Dict[str, Any]]) -> Tuple[Dict[str, Any], List[str]]:
    """把 request.params 合并到默认值上（字典型参数做一层深合并）。返回 (参数, 未识别的键)。"""
    params: Dict[str, Any] = {}
    for k, v in DEFAULT_PARAMS.items():
        params[k] = dict(v) if isinstance(v, dict) else v
    unknown: List[str] = []
    for k, v in (user or {}).items():
        if k not in DEFAULT_PARAMS:
            unknown.append(k)
            continue
        if isinstance(DEFAULT_PARAMS[k], dict):
            if not isinstance(v, dict):
                raise ValueError(f"params.{k} 必须是字典，收到 {type(v).__name__}")
            for kk, vv in v.items():
                if kk not in DEFAULT_PARAMS[k]:
                    unknown.append(f"{k}.{kk}")
                    continue
                params[k][kk] = vv
        else:
            params[k] = v
    return params, unknown


def validate_params(params: Dict[str, Any]) -> None:
    if params["shape_subfolder"] not in SHAPE_SUBFOLDERS:
        raise ValueError(
            f"shape_subfolder={params['shape_subfolder']!r} 不是 Hunyuan3D-2mv 的多视图模型，"
            f"可选：{list(SHAPE_SUBFOLDERS)}（本 worker 不允许用单图模型代替多视图模型）"
        )
    if params["paint_subfolder"] not in PAINT_SUBFOLDERS:
        raise ValueError(
            f"paint_subfolder={params['paint_subfolder']!r} 无效，官方 Hunyuan3DTexGenConfig.pipe_dict 只支持 "
            f"{list(PAINT_SUBFOLDERS)}"
        )
    if params["texture_reference_views"] not in ("front", "all"):
        raise ValueError("texture_reference_views 只能是 'front' 或 'all'")
    if params["texture_input_mesh"] not in ("postprocessed", "raw"):
        raise ValueError("texture_input_mesh 只能是 'postprocessed' 或 'raw'")
    if params["mc_algo"] not in (None, "mc", "dmc"):
        raise ValueError("mc_algo 只能是 null / 'mc' / 'dmc'（SurfaceExtractors，surface_extractors.py:97-100）")


def effective_params(params: Dict[str, Any], low_vram: bool) -> Dict[str, Any]:
    """应用 low_vram 覆盖后，真正传给官方 pipeline 的参数。"""
    eff = {
        "num_inference_steps": int(params["num_inference_steps"]),
        "guidance_scale": float(params["guidance_scale"]),
        "octree_resolution": int(params["octree_resolution"]),
        "num_chunks": int(params["num_chunks"]),
        "box_v": float(params["box_v"]),
        "mc_level": float(params["mc_level"]),
        "mc_algo": params["mc_algo"],
        "enable_flashvdm": bool(params["enable_flashvdm"]),
        "texture_cpu_offload": False,
    }
    if low_vram:
        lv = params["low_vram"]
        eff["texture_cpu_offload"] = bool(lv.get("texture_cpu_offload", True))
        if lv.get("num_chunks") is not None:
            eff["num_chunks"] = int(lv["num_chunks"])
        if lv.get("octree_resolution") is not None:
            eff["octree_resolution"] = int(lv["octree_resolution"])
    return eff


# ----------------------------------------------------------------------------
# 视图 → 官方槽位（只看方位角）
# ----------------------------------------------------------------------------
def map_views(req: Dict[str, Any], tol_deg: float) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str], List[str]]:
    """按 ``azimuth_deg`` 把基准视图映射到官方 front/left/back/right 槽位。

    返回 (槽位→视图, 基准视图名→槽位, 没有被使用的视图名)。
    仰角不为 0 或方位角不在 0/90/180/270（±tol）的视图不属于任何官方槽位，会被忽略并记录，
    不会被“就近”塞进某个槽位。
    """
    slots: Dict[str, Dict[str, Any]] = {}
    for slot in SLOT_ORDER:
        v = _common.nearest_view(req, OFFICIAL_SLOT_AZIMUTH_DEG[slot], tol_deg=tol_deg)
        if v is not None:
            slots[slot] = v
    view_mapping = {v["name"]: slot for slot, v in slots.items()}
    ignored = [v["name"] for v in req.get("views", []) if v["name"] not in view_mapping]
    return slots, view_mapping, ignored


def check_supported(slots: Dict[str, Dict[str, Any]], params: Dict[str, Any], do_geometry: bool,
                    do_texture: bool, n_views: int) -> None:
    """缺失视角规则（依据见文档第 4 节）。不满足时抛 UnsupportedInput，绝不复制/伪造视图。"""
    if not slots:
        raise _common.UnsupportedInput(
            f"request 里的 {n_views} 个视图没有任何一个落在官方槽位上"
            f"（需要仰角≈0 且方位角≈0/90/180/270°，容差 {params['azimuth_tolerance_deg']}°）"
        )
    if "front" not in slots:
        if do_texture:
            raise _common.UnsupportedInput(
                "缺少正面视图（azimuth=0°）：官方纹理生成以正面图作为参考图"
                "（examples/textured_shape_gen_multiview.py:42，gradio_app.py:238），无法在没有正面图时运行"
            )
        if do_geometry and params["require_front"]:
            raise _common.UnsupportedInput(
                "缺少正面视图（azimuth=0°）：官方所有示例都包含 front，官方 Gradio 在 MV 模式下也会直接取 "
                "image['front']（gradio_app.py:238）。MVImageProcessorV2 的代码本身接受任意非空子集，"
                "如确需在无正面图时只生成几何，请设置 params.require_front=false（属于官方示例未覆盖的用法）"
            )


def load_rgba(path: str):
    """按官方示例的方式读图：Image.open(...).convert("RGBA")（examples/shape_gen_multiview.py:16）。"""
    from PIL import Image

    if not os.path.exists(path):
        raise FileNotFoundError(f"输入图片不存在: {path}")
    img = Image.open(path).convert("RGBA")
    lo, hi = img.getchannel("A").getextrema()
    if hi == 0:
        raise ValueError(f"输入图片 alpha 全为 0（没有前景）: {path}")
    return img, (lo == 255)


# ----------------------------------------------------------------------------
# 权重：按需下载到 checkpoint_dir 的 HF 缓存，再以官方的 HY3DGEN_MODELS 目录结构暴露给官方加载代码
# ----------------------------------------------------------------------------
def shape_weight_files(subfolder: str, variant: Optional[str], use_safetensors: bool) -> List[str]:
    """smart_load_model 实际读取的两个文件（shapegen/utils.py:121-126）。"""
    ext = "safetensors" if use_safetensors else "ckpt"
    var = "" if variant is None else f".{variant}"
    return [f"{subfolder}/config.yaml", f"{subfolder}/model{var}.{ext}"]


def paint_allow_patterns(subfolder: str) -> List[str]:
    """paint 子目录需要的文件。

    UNet 由权重目录自带的 unet/modules.py 加载，它只读 diffusion_pytorch_model.bin，
    所以不下载同目录下体积数 GB 的 diffusion_pytorch_model.safetensors。
    """
    return [
        f"{subfolder}/model_index.json",
        f"{subfolder}/feature_extractor/*",
        f"{subfolder}/image_encoder/*",
        f"{subfolder}/scheduler/*",
        f"{subfolder}/text_encoder/*",
        f"{subfolder}/tokenizer/*",
        f"{subfolder}/unet/config.json",
        f"{subfolder}/unet/modules.py",
        f"{subfolder}/unet/diffusion_pytorch_model.bin",
        f"{subfolder}/vae/*",
    ]


def paint_required_files(subfolder: str) -> List[str]:
    return [
        f"{subfolder}/model_index.json",
        f"{subfolder}/unet/config.json",
        f"{subfolder}/unet/modules.py",
        f"{subfolder}/unet/diffusion_pytorch_model.bin",
    ]


def fetch_snapshot(repo_id: str, revision: Optional[str], allow_patterns: List[str],
                   required_files: List[str]) -> Tuple[str, bool]:
    """返回 (快照目录, 本次是否联网下载)。先只查本地缓存，文件不全才联网。"""
    from huggingface_hub import snapshot_download

    def _complete(root: str) -> bool:
        return all(os.path.exists(os.path.join(root, f)) for f in required_files)

    try:
        local = snapshot_download(repo_id=repo_id, revision=revision, allow_patterns=allow_patterns,
                                  local_files_only=True)
        if _complete(local):
            return local, False
    except Exception:  # noqa: BLE001 —— 本地没有缓存，走下面的联网下载
        pass
    _common.log(f"下载权重 {repo_id}@{revision or 'main'}: {allow_patterns}")
    path = snapshot_download(repo_id=repo_id, revision=revision, allow_patterns=allow_patterns)
    missing = [f for f in required_files if not os.path.exists(os.path.join(path, f))]
    if missing:
        raise FileNotFoundError(f"{repo_id}@{revision or 'main'} 下载后仍缺少文件: {missing}")
    return path, True


def link_local_models(models_root: Path, repo_id: str, snapshot_dir: str, subfolders: List[str],
                      notes: List[str]) -> None:
    """在 ``models_root/<repo_id>/<subfolder>`` 建立指向 HF 快照的符号链接。

    官方加载代码优先读 ``$HY3DGEN_MODELS/<repo_id>/<subfolder>``（shapegen/utils.py:97-98、
    texgen/pipelines.py:59-65），找不到才自己 snapshot_download(allow_patterns=[subfolder/*])——
    那样既无法固定 revision，也会把同一份权重的 .ckpt 和 .safetensors 都下载一遍。
    只会替换本函数自己建立的符号链接，不会删除任何真实文件/目录。
    """
    for sub in subfolders:
        src = Path(snapshot_dir) / sub
        dst = models_root / repo_id / sub
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.is_symlink():
                if os.path.realpath(dst) == os.path.realpath(src):
                    continue
                dst.unlink()
            elif dst.exists():
                notes.append(f"{dst} 是已存在的真实目录，直接使用它（未替换为 HF 快照链接）")
                continue
            os.symlink(str(src), str(dst), target_is_directory=True)
        except OSError as e:
            notes.append(
                f"无法建立符号链接 {dst} -> {src}（{e}）；将退回官方加载代码自带的下载逻辑"
                "（revision 不固定，且可能重复下载 .ckpt）"
            )


def prepare_weights(req: Dict[str, Any], repo_id: str, revision: Optional[str],
                    groups: List[Tuple[str, List[str], List[str]]], notes: List[str]) -> Dict[str, Any]:
    """groups: [(子目录, allow_patterns, 必需文件)]。返回写入 metadata 的权重信息。"""
    info: Dict[str, Any] = {"repo": repo_id, "revision_requested": revision or "main",
                            "subfolders": [g[0] for g in groups], "managed": False}
    ckpt = req.get("checkpoint_dir")
    if not ckpt:
        notes.append("request 没有 checkpoint_dir：权重由官方加载代码自行下载到默认缓存，revision 不固定")
        return info
    allow: List[str] = []
    required: List[str] = []
    for _, a, r in groups:
        allow += a
        required += r
    snapshot, downloaded = fetch_snapshot(repo_id, revision, allow, required)
    models_root = Path(ckpt) / "hy3dgen_models"
    link_local_models(models_root, repo_id, snapshot, [g[0] for g in groups], notes)
    os.environ["HY3DGEN_MODELS"] = str(models_root)
    info.update({"managed": True, "snapshot_dir": snapshot,
                 "snapshot_revision": os.path.basename(snapshot.rstrip("/\\")),
                 "downloaded_this_run": downloaded, "hy3dgen_models": str(models_root)})
    return info


# ----------------------------------------------------------------------------
# 杂项
# ----------------------------------------------------------------------------
def repo_commit(repo_dir: str) -> Optional[str]:
    """读取官方仓库当前 commit（只读 .git 文件，不调用 git、不联网）。"""
    try:
        git_dir = Path(repo_dir) / ".git"
        head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
        if head.startswith("ref:"):
            ref = git_dir / head.split(":", 1)[1].strip()
            return ref.read_text(encoding="utf-8").strip() if ref.exists() else head
        return head
    except Exception:  # noqa: BLE001
        return None


def package_versions() -> Dict[str, Optional[str]]:
    import importlib

    out: Dict[str, Optional[str]] = {"python": sys.version.split()[0]}
    for name in ("torch", "torchvision", "diffusers", "transformers", "accelerate", "huggingface_hub",
                 "trimesh", "pymeshlab", "xatlas", "numpy", "cv2", "skimage"):
        try:
            out[name] = getattr(importlib.import_module(name), "__version__", "unknown")
        except Exception:  # noqa: BLE001
            out[name] = None
    try:
        import torch

        out["torch_cuda"] = torch.version.cuda
    except Exception:  # noqa: BLE001
        out["torch_cuda"] = None
    return out


def mesh_stats(mesh) -> Dict[str, int]:
    return {"vertices": int(len(mesh.vertices)), "faces": int(len(mesh.faces))}


def record_stage_vram(meta: Dict[str, Any], name: str) -> None:
    """记录本阶段的峰值显存并清零计数器，便于几何/纹理分别统计。"""
    meta.setdefault("stage_vram_mb", {})[name] = {
        k: v for k, v in _common.vram_stats().items() if k != "gpu_name"
    }
    _common.reset_vram_stats()


# ----------------------------------------------------------------------------
# 阶段一：几何
# ----------------------------------------------------------------------------
def run_geometry(req: Dict[str, Any], params: Dict[str, Any], eff: Dict[str, Any],
                 images: Dict[str, Any], out_dir: Path, timer: "_common.Timer",
                 resp: Dict[str, Any], notes: List[str]) -> Path:
    """多视图几何生成 + 官方后处理。返回供纹理阶段使用的网格路径。"""
    import torch
    from hy3dgen.shapegen import (  # hy3dgen/shapegen/__init__.py:15-16
        DegenerateFaceRemover,
        FaceReducer,
        FloaterRemover,
        Hunyuan3DDiTFlowMatchingPipeline,
    )

    meta = resp["metadata"]
    seed = int(req["seed"])
    subfolder = params["shape_subfolder"]
    variant = params["shape_variant"]
    use_safetensors = bool(params["use_safetensors"])

    # —— 权重 ——
    with timer("weights_download"):
        files = shape_weight_files(subfolder, variant, use_safetensors)
        meta["shape_model"] = prepare_weights(
            req, params["shape_repo"], params["shape_revision"], [(subfolder, files, files)], notes)
        meta["shape_model"].update({"subfolder": subfolder, "variant": variant,
                                    "use_safetensors": use_safetensors})
        if eff["enable_flashvdm"] and params["flashvdm"]["replace_vae"]:
            model_name = params["shape_repo"].split("/")[-1]
            if model_name in FLASHVDM_VAE:
                vae_repo, vae_sub = FLASHVDM_VAE[model_name]
                # ShapeVAE.from_pretrained 的 variant 默认 'fp16'（autoencoders/model.py:123），
                # use_safetensors 沿用几何 pipeline 的取值（shapegen/pipelines.py:278）。
                vae_files = shape_weight_files(vae_sub, "fp16", use_safetensors)
                vae_rev = params["texture_revision"] if vae_repo == params["texture_repo"] else None
                meta["flashvdm_vae"] = prepare_weights(req, vae_repo, vae_rev,
                                                       [(vae_sub, vae_files, vae_files)], notes)
            else:
                notes.append(f"enable_flashvdm: 官方映射表里没有 {model_name}，不会替换 VAE")

    # —— 加载（dtype 用官方默认的 float16，device=cuda）——
    with timer("model_load_geometry"):
        pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            params["shape_repo"],
            subfolder=subfolder,
            variant=variant,
            use_safetensors=use_safetensors,
            device="cuda",
        )
        # 运行期自检：确认加载到的确实是多视图模型，且槽位编号与本文件的假设一致。
        view2idx = getattr(pipeline.image_processor, "view2idx", None)
        if view2idx is None:
            raise RuntimeError(
                f"{params['shape_repo']}/{subfolder} 的 image_processor 是 "
                f"{type(pipeline.image_processor).__name__}，没有 view2idx，不是多视图模型；拒绝用单图模型冒充多视图"
            )
        if dict(view2idx) != OFFICIAL_VIEW2IDX:
            raise RuntimeError(f"官方 view2idx={dict(view2idx)} 与适配器假设 {OFFICIAL_VIEW2IDX} 不一致，停止以免视图错位")
        if eff["enable_flashvdm"]:
            fv = params["flashvdm"]
            pipeline.enable_flashvdm(
                enabled=True,
                adaptive_kv_selection=bool(fv["adaptive_kv_selection"]),
                topk_mode=fv["topk_mode"],
                mc_algo=fv["mc_algo"],
                replace_vae=bool(fv["replace_vae"]),
            )
        meta["shape_runtime"] = {
            "pipeline_class": type(pipeline).__name__,
            "scheduler_class": type(pipeline.scheduler).__name__,
            "image_processor_class": type(pipeline.image_processor).__name__,
            "image_processor_size": getattr(pipeline.image_processor, "size", None),
            "image_processor_border_ratio": getattr(pipeline.image_processor, "border_ratio", None),
            "view2idx": dict(view2idx),
            "guidance_embed": bool(getattr(pipeline.model, "guidance_embed", False)),
            "dtype": str(pipeline.dtype),
            "volume_decoder_class": type(pipeline.vae.volume_decoder).__name__,
            "surface_extractor_class": type(pipeline.vae.surface_extractor).__name__,
        }
        if meta["shape_runtime"]["guidance_embed"]:
            notes.append("该几何模型是 guidance 蒸馏版（guidance_embed=true）：guidance_scale 以 embedding 形式输入，不做 CFG")

    # —— 采样 + VAE 解码 + Marching Cubes ——
    _common.seed_everything(seed)
    # CPU generator，与官方 gradio_app.py:216-217 相同；初始噪声由 diffusers.randn_tensor 在 CPU 上生成后搬到 GPU。
    generator = torch.Generator().manual_seed(seed)
    call_kwargs: Dict[str, Any] = dict(
        image=images,                                  # {"front"/"left"/"back"/"right": PIL RGBA}
        num_inference_steps=eff["num_inference_steps"],
        guidance_scale=eff["guidance_scale"],
        generator=generator,
        box_v=eff["box_v"],
        octree_resolution=eff["octree_resolution"],
        mc_level=eff["mc_level"],
        num_chunks=eff["num_chunks"],
        output_type="trimesh",
        enable_pbar=True,
    )
    if eff["mc_algo"] is not None:
        call_kwargs["mc_algo"] = eff["mc_algo"]        # 官方标注为 deprecated，但仍然有效
    with timer("geometry"):
        outputs = pipeline(**call_kwargs)
    mesh = outputs[0]
    if mesh is None:
        # SurfaceExtractor.__call__ 在提取失败时返回 None（surface_extractors.py:50-62），官方只打印 traceback。
        raise RuntimeError("官方 surface extractor 没有提取出网格（返回 None），详见上方日志里的 traceback")

    # —— 原始几何：未贴图、未后处理 ——
    raw_path = out_dir / "mesh_raw.glb"
    with timer("export"):
        mesh.export(str(raw_path))
    resp["raw_mesh_path"] = str(raw_path)
    meta.setdefault("mesh_stats", {})["raw"] = mesh_stats(mesh)

    # —— 几何模型用完立刻释放，再做 CPU 后处理 / 加载纹理模型 ——
    del pipeline, outputs
    _common.release_cuda()
    record_stage_vram(meta, "geometry")

    # —— 官方后处理（api_server.py:216-219 的顺序）——
    pp = params["postprocess"]
    applied: List[str] = []
    mesh_pp = mesh
    with timer("postprocess"):
        if pp["remove_floaters"]:
            mesh_pp = FloaterRemover()(mesh_pp)
            applied.append("FloaterRemover")
        if pp["remove_degenerate_faces"]:
            mesh_pp = DegenerateFaceRemover()(mesh_pp)
            applied.append("DegenerateFaceRemover")
        if pp["reduce_faces"]:
            mesh_pp = FaceReducer()(mesh_pp, max_facenum=int(pp["max_facenum"]))
            applied.append(f"FaceReducer(max_facenum={int(pp['max_facenum'])})")
    meta["postprocess_applied"] = applied
    texture_mesh_path = raw_path
    if applied:
        pp_path = out_dir / "mesh_postprocessed.glb"
        with timer("export"):
            mesh_pp.export(str(pp_path))
        resp["extra_files"]["mesh_postprocessed"] = str(pp_path)
        meta["mesh_stats"]["postprocessed"] = mesh_stats(mesh_pp)
        if params["texture_input_mesh"] == "postprocessed":
            texture_mesh_path = pp_path
    else:
        notes.append("postprocess 全部关闭：没有生成 mesh_postprocessed.glb")
    return texture_mesh_path


# ----------------------------------------------------------------------------
# 阶段二：纹理
# ----------------------------------------------------------------------------
def run_texture(req: Dict[str, Any], params: Dict[str, Any], eff: Dict[str, Any], mesh_path: Path,
                ref_images: List[Any], out_dir: Path, timer: "_common.Timer",
                resp: Dict[str, Any], notes: List[str]) -> None:
    """用官方 Hunyuan3DPaintPipeline 给 mesh_path 贴图，导出 textured.glb。"""
    import trimesh

    meta = resp["metadata"]
    paint_sub = params["paint_subfolder"]
    if not Path(mesh_path).exists():
        raise FileNotFoundError(f"纹理阶段的输入网格不存在: {mesh_path}")

    try:
        from hy3dgen.texgen import Hunyuan3DPaintPipeline  # hy3dgen/texgen/__init__.py:16
    except ImportError as e:
        raise ImportError(f"无法导入 hy3dgen.texgen（{e}）。{CUSTOM_RASTERIZER_HINT}") from e

    with timer("weights_download"):
        meta["texture_model"] = prepare_weights(
            req, params["texture_repo"], params["texture_revision"],
            [
                (DELIGHT_SUBFOLDER, [f"{DELIGHT_SUBFOLDER}/*"],
                 [f"{DELIGHT_SUBFOLDER}/model_index.json",
                  f"{DELIGHT_SUBFOLDER}/unet/diffusion_pytorch_model.safetensors"]),
                (paint_sub, paint_allow_patterns(paint_sub), paint_required_files(paint_sub)),
            ],
            notes,
        )
        meta["texture_model"].update({"paint_subfolder": paint_sub, "delight_subfolder": DELIGHT_SUBFOLDER})

    with timer("model_load_texture"):
        try:
            # 构造函数里会创建 MeshRender（import custom_rasterizer）并把 delight / multiview 两个
            # diffusers pipeline 加载到 cuda（texgen/pipelines.py:89-104）。
            paint = Hunyuan3DPaintPipeline.from_pretrained(params["texture_repo"], subfolder=paint_sub)
        except Exception as e:  # noqa: BLE001
            if "custom_rasterizer" in str(e):
                raise RuntimeError(f"{type(e).__name__}: {e}。{CUSTOM_RASTERIZER_HINT}") from e
            raise
        if eff["texture_cpu_offload"]:
            # 官方低显存方案：gradio_app.py:698-699 —— texgen_worker.enable_model_cpu_offload()
            paint.enable_model_cpu_offload()
        cfg = paint.config
        meta["texture_runtime"] = {
            "pipe_name": cfg.pipe_name,
            "render_size": cfg.render_size,
            "texture_size": cfg.texture_size,
            "candidate_camera_azims": list(cfg.candidate_camera_azims),
            "candidate_camera_elevs": list(cfg.candidate_camera_elevs),
            "candidate_view_weights": list(cfg.candidate_view_weights),
            "bake_exp": cfg.bake_exp,
            "merge_method": cfg.merge_method,
            "cpu_offload": bool(eff["texture_cpu_offload"]),
        }

    # 与 examples/fast_texture_gen_multiview.py:29 一样从 GLB 读回；force='mesh' 直接得到单个 Trimesh。
    mesh = trimesh.load(str(mesh_path), force="mesh")
    meta.setdefault("mesh_stats", {})["texture_input"] = mesh_stats(mesh)
    if len(mesh.faces) > 200000:
        notes.append(f"纹理输入网格有 {len(mesh.faces)} 个面：官方用 xatlas 展 UV（uv_warp_utils.py:26），面数过多会非常慢")

    # 官方多视图示例只传一张正面图；多张图时传 list（examples/fast_texture_gen_multiview.py:31）。
    image_arg = ref_images[0] if len(ref_images) == 1 else list(ref_images)
    with timer("texture"):
        textured = paint(mesh, image=image_arg)

    out_path = out_dir / "textured.glb"
    with timer("export"):
        textured.export(str(out_path))
        resp["textured_mesh_path"] = str(out_path)
        try:  # 官方烘焙出的贴图（save_mesh 里放进 SimpleMaterial.image，mesh_utils.py:30-34）
            tex_img = textured.visual.material.image
            if tex_img is not None:
                tex_path = out_dir / "texture.png"
                tex_img.save(str(tex_path))
                resp["extra_files"]["texture_image"] = str(tex_path)
        except Exception as e:  # noqa: BLE001
            notes.append(f"未能单独保存贴图 PNG（不影响 textured.glb）: {e}")
    meta["mesh_stats"]["textured"] = mesh_stats(textured)

    del paint, textured
    _common.release_cuda()
    record_stage_vram(meta, "texture")


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
def main(req: Dict[str, Any], resp: Dict[str, Any]) -> None:
    stage = req.get("stage", "run")
    if stage not in ("run", "geometry", "texture"):
        raise ValueError(f"hunyuan_worker 不支持 stage={stage!r}，可选：run / geometry / texture")
    want_texture = bool(req.get("generate_texture", True))
    if stage == "texture" and not want_texture:
        raise ValueError("请求自相矛盾：stage='texture' 但 generate_texture=false")
    do_geometry = stage in ("run", "geometry")
    do_texture = stage == "texture" or (stage == "run" and want_texture)

    params, unknown = merge_params(req.get("params"))
    validate_params(params)
    low_vram = bool(req.get("low_vram", True))
    eff = effective_params(params, low_vram)
    out_dir = Path(req["output_dir"])

    notes: List[str] = []
    meta = resp["metadata"]
    resp["raw_to_canonical"] = [row[:] for row in IDENTITY_4X4]
    meta.update({
        "method": PIPELINE_ID,
        "adapter_version": ADAPTER_VERSION,
        "stage": stage,
        "stages_executed": [],
        # 几何模型不接收任何相机参数，只接收 4 个离散的 view index；官方没有公开训练渲染用的相机模型。
        "camera_model_used": "none_view_index_embedding（几何模型不使用相机参数，仅用 front/left/back/right 的 view index；"
                             "训练时的相机模型/视场角官方未公开）",
        "texture_render_camera": "orthographic（MeshRender 默认 camera_type='orth'，ortho_scale=1.2，camera_distance=1.45）",
        "official_entry": "examples/textured_shape_gen_multiview.py :: "
                          "Hunyuan3DDiTFlowMatchingPipeline.__call__(image=dict) + Hunyuan3DPaintPipeline.__call__",
        "official_slot_azimuth_deg": dict(OFFICIAL_SLOT_AZIMUTH_DEG),
        "raw_to_canonical_basis": "官方输出已是 +Y 上、正面 +Z（见 docs/adapters/hunyuan3d_2mv.md 第 7 节），取单位阵",
        "params": params,
        "effective_params": eff,
        "low_vram": low_vram,
        "seed": int(req["seed"]),
        "notes": notes,
    })
    if unknown:
        notes.append(f"params 中有未识别的键，已忽略: {unknown}")
    if do_geometry and params["shape_subfolder"].endswith("-turbo") and (
            eff["num_inference_steps"] != 5 or not eff["enable_flashvdm"]):
        notes.append(
            "turbo 几何模型的官方示例是 num_inference_steps=5 且 enable_flashvdm()"
            "（examples/fast_shape_gen_multiview.py:27-31）；当前设置与官方示例不同："
            f"steps={eff['num_inference_steps']}, enable_flashvdm={eff['enable_flashvdm']}"
        )
    if low_vram:
        notes.append(
            "low_vram: 官方只对纹理模型提供 enable_model_cpu_offload（gradio_app.py --low_vram_mode）。"
            "几何 pipeline 的 enable_model_cpu_offload 在该 commit 引用了未定义的 self.components"
            "（shapegen/pipelines.py:379），无法使用，因此几何阶段不做 offload，只做分阶段加载/释放"
        )

    # —— 1. 视图映射与输入检查（先于 CUDA 检查，保证“输入不支持”能被如实报告）——
    slots, view_mapping, ignored = map_views(req, float(params["azimuth_tolerance_deg"]))
    meta["view_mapping"] = view_mapping
    meta["slot_to_view"] = {slot: v["name"] for slot, v in slots.items()}
    meta["slot_view_azimuth_deg"] = {slot: float(v["azimuth_deg"]) for slot, v in slots.items()}
    meta["missing_slots"] = [s for s in SLOT_ORDER if s not in slots]
    meta["ignored_views"] = ignored
    if ignored:
        notes.append(f"以下视图不在官方 0/90/180/270° 槽位上，未使用: {ignored}")
    check_supported(slots, params, do_geometry, do_texture, len(req.get("views", [])))
    if "front" not in slots:
        notes.append("无正面视图的几何生成：官方示例未覆盖此用法（params.require_front=false）")

    # 纹理参考图：默认只用正面图（官方多视图端到端示例的做法）。
    ref_slots: List[str] = []
    if do_texture:
        ref_slots = ["front"] if params["texture_reference_views"] == "front" else [s for s in SLOT_ORDER if s in slots]
        if len(ref_slots) > 1 and params["paint_subfolder"] != "hunyuan3d-paint-v2-0-turbo":
            msg = (
                "texture_reference_views='all' 搭配非 turbo 的 paint 模型：官方只在 turbo 模型上演示过多张参考图"
                "（examples/fast_texture_gen_multiview.py）。静态分析显示非 turbo 走 CFG 分支时 camera_info_ref 的 batch 维"
                "与多张参考图不匹配（hunyuanpaint/pipeline.py:338-359），可能在 UNet 里报形状错误；未经 GPU 验证"
            )
            notes.append(msg)
            _common.log("警告: " + msg)
    meta["texture_conditioning_views"] = [slots[s]["name"] for s in ref_slots]
    meta["texture_conditioning_slots"] = list(ref_slots)
    meta["texture_is_multiview_projection"] = False
    meta["texture_method_description"] = (
        "官方 Hunyuan3D-Paint：参考图（去光照后）经 reference attention 条件化多视图扩散模型，"
        "由模型在 6 个固定视角重新生成图像再烘焙到 UV；输入图不会被直接投影到网格上。"
        "多张参考图时它们共用同一个参考相机编号 0（multiview_utils.py:76），模型并不知道各参考图的拍摄方位。"
        "这不是多视图纹理融合。" if do_texture else "未执行纹理阶段"
    )
    if do_texture:
        notes.append(
            "官方纹理阶段内部固定了随机种子（multiview 扩散: 0，multiview_utils.py:58/69；去光照: 42，"
            "dehighlight_utils.py:96）和步数（30 / 50），不受 request.seed 与 params 影响"
        )

    mesh_for_texture: Optional[Path] = None
    if stage == "texture":
        mp = (req.get("extra") or {}).get("mesh_path")
        if not mp:
            raise ValueError("stage='texture' 需要 request.extra.mesh_path（上一阶段输出的几何）")
        if not Path(mp).exists():
            raise FileNotFoundError(f"request.extra.mesh_path 不存在: {mp}")
        mesh_for_texture = Path(mp)
        resp["extra_files"]["texture_input_mesh"] = str(mp)

    # —— 2. 环境 ——
    _common.require_cuda(req, "Hunyuan3D-2mv")
    repo = _common.add_repo_to_path(req)
    meta["repo_commit"] = repo_commit(repo)
    meta["versions"] = package_versions()

    timer = _common.Timer()
    try:
        # —— 3. 读图（官方预处理 recenter / resize 在 pipeline 内部完成，这里不重复做）——
        with timer("preprocess"):
            pil: Dict[str, Any] = {}
            opaque: List[str] = []
            for slot in SLOT_ORDER:
                if slot in slots and (do_geometry or slot in ref_slots):
                    pil[slot], fully_opaque = load_rgba(slots[slot]["image"])
                    if fully_opaque:
                        opaque.append(slots[slot]["name"])
            if opaque:
                notes.append(f"以下输入图 alpha 全为 255（看起来没有抠图），官方 recenter 将无法裁剪前景: {opaque}")

        # —— 4. 几何 ——
        if do_geometry:
            images = {slot: pil[slot] for slot in SLOT_ORDER if slot in slots}
            meta["geometry_conditioning_views"] = [slots[s]["name"] for s in images]
            mesh_for_texture = run_geometry(req, params, eff, images, out_dir, timer, resp, notes)
            meta["stages_executed"].append("geometry")

        # —— 5. 纹理（此时几何模型已释放）——
        if do_texture:
            assert mesh_for_texture is not None
            meta["texture_input_mesh"] = str(mesh_for_texture)
            run_texture(req, params, eff, mesh_for_texture, [pil[s] for s in ref_slots],
                        out_dir, timer, resp, notes)
            meta["stages_executed"].append("texture")
        elif stage == "run":
            notes.append("generate_texture=false：只生成几何，未加载纹理模型")
    finally:
        # 失败时也保留已完成阶段的计时与显存统计。
        t = timer.as_dict()
        t["model_load"] = t.get("model_load_geometry", 0.0) + t.get("model_load_texture", 0.0)
        resp["timings"] = t
        if _common.cuda_available():
            record_stage_vram(meta, "tail")
            for key in ("peak_vram_allocated_mb", "peak_vram_reserved_mb"):
                vals = [s.get(key) for s in meta.get("stage_vram_mb", {}).values() if s.get(key) is not None]
                if vals:
                    resp[key] = max(vals)


if __name__ == "__main__":
    sys.exit(_common.run_worker(main))
