# -*- coding: utf-8 -*-
"""图像指标：PSNR / SSIM / LPIPS / CLIP 相似度 / DINOv2 相似度 / Mask IoU。

- PSNR、SSIM、Mask IoU 只依赖 numpy / scikit-image；
- LPIPS、CLIP、DINOv2 需要 torch 与对应权重（主环境可选依赖 ``metrics``）。
  不可用时对应指标返回 None（报告中显示 N/A），并在 ``unavailable_reasons`` 里给出原因，绝不伪造数值。
- 每个指标都分 ``full``（整张图，白底合成）与 ``fg``（前景区域）两种口径：
  PSNR 的 fg 只在参考图与预测图前景并集内统计；SSIM / LPIPS / CLIP / DINO 的 fg
  为按参考图前景包围盒裁剪后的图像。
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_MODELS: Dict[str, Any] = {}
_UNAVAILABLE: Dict[str, str] = {}


# ----------------------------------------------------------------------------
# 基础工具
# ----------------------------------------------------------------------------
def composite_white(rgba: np.ndarray) -> np.ndarray:
    """RGBA uint8 → 白底 RGB float32 [0,1]。"""
    f = rgba.astype(np.float32) / 255.0
    if f.shape[2] == 3:
        return f
    a = f[..., 3:4]
    return f[..., :3] * a + (1.0 - a)


def alpha_of(rgba: np.ndarray) -> np.ndarray:
    if rgba.shape[2] == 4:
        return rgba[..., 3].astype(np.float32) / 255.0
    return np.ones(rgba.shape[:2], dtype=np.float32)


def resize_rgba(rgba: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """缩放 RGBA（预乘 alpha）。size = (W, H)。"""
    from PIL import Image

    if (rgba.shape[1], rgba.shape[0]) == tuple(size):
        return rgba
    f = rgba.astype(np.float32) / 255.0
    if f.shape[2] == 3:
        f = np.concatenate([f, np.ones_like(f[..., :1])], 2)
    pm = np.concatenate([f[..., :3] * f[..., 3:4], f[..., 3:4]], 2)
    chans = [np.asarray(Image.fromarray(np.ascontiguousarray(pm[..., c])).resize(size, Image.LANCZOS)) for c in range(4)]
    pm = np.stack(chans, 2)
    a = np.clip(pm[..., 3:4], 0, 1)
    rgb = np.where(a > 1e-4, pm[..., :3] / np.maximum(a, 1e-4), 0.0)
    return (np.concatenate([np.clip(rgb, 0, 1), a], 2) * 255 + 0.5).astype(np.uint8)


def psnr(a: np.ndarray, b: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    diff = (a - b) ** 2
    if mask is not None:
        if mask.sum() == 0:
            return float("nan")
        mse = float(diff[mask].mean())
    else:
        mse = float(diff.mean())
    return float(10.0 * np.log10(1.0 / max(mse, 1e-12)))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    from skimage.metrics import structural_similarity

    if min(a.shape[:2]) < 7:
        return float("nan")
    return float(structural_similarity(a, b, channel_axis=2, data_range=1.0))


def mask_iou(a: np.ndarray, b: np.ndarray, threshold: float = 0.5) -> float:
    x, y = a > threshold, b > threshold
    union = np.logical_or(x, y).sum()
    return float(np.logical_and(x, y).sum() / union) if union > 0 else float("nan")


def _crop_box(alpha: np.ndarray, pad: int = 4) -> Optional[Tuple[int, int, int, int]]:
    m = alpha > 0.5
    if not m.any():
        return None
    ys = np.nonzero(m.any(1))[0]
    xs = np.nonzero(m.any(0))[0]
    h, w = alpha.shape
    return max(0, xs[0] - pad), max(0, ys[0] - pad), min(w, xs[-1] + 1 + pad), min(h, ys[-1] + 1 + pad)


# ----------------------------------------------------------------------------
# 深度特征指标（惰性加载；失败则记录原因）
# ----------------------------------------------------------------------------
def _torch():
    import torch

    return torch


def _device() -> str:
    try:
        torch = _torch()
        return "cuda" if torch.cuda.is_available() and os.environ.get("ANIMEMV3D_METRIC_DEVICE", "auto") != "cpu" else "cpu"
    except Exception:
        return "cpu"


def _load(name: str, cfg: Dict[str, Any]):
    if name in _MODELS:
        return _MODELS[name]
    if name in _UNAVAILABLE:
        return None
    try:
        torch = _torch()
        dev = _device()
        if name == "lpips":
            import lpips

            net = cfg.get("lpips_net", "alex")
            try:
                model = lpips.LPIPS(net=net, verbose=False)
            except Exception:
                # lpips 自带的线性层权重是旧格式（PyTorch 1.6 之前的序列化），在 torch>=2.6 默认的
                # weights_only=True 下无法读取。这里改为手动读取 **lpips 包内自带** 的权重文件
                #（与已安装的 lpips 代码同一来源），骨干网络仍由 torchvision 按官方权重加载。
                model = lpips.LPIPS(net=net, verbose=False, pretrained=False)
                wpath = Path(lpips.__file__).parent / "weights" / "v0.1" / f"{net}.pth"
                model.load_state_dict(torch.load(str(wpath), map_location="cpu", weights_only=False), strict=False)
            model = model.to(dev).eval()
            _MODELS[name] = (model, None, dev)
        elif name == "clip":
            from transformers import CLIPModel, CLIPProcessor

            rid = cfg.get("clip_model", "openai/clip-vit-base-patch32")
            _MODELS[name] = (CLIPModel.from_pretrained(rid).to(dev).eval(), CLIPProcessor.from_pretrained(rid), dev)
        elif name == "dino":
            from transformers import AutoImageProcessor, AutoModel

            rid = cfg.get("dino_model", "facebook/dinov2-small")
            _MODELS[name] = (AutoModel.from_pretrained(rid).to(dev).eval(), AutoImageProcessor.from_pretrained(rid), dev)
        return _MODELS[name]
    except Exception as e:  # 依赖或权重不可用
        _UNAVAILABLE[name] = f"{type(e).__name__}: {str(e)[:200]}"
        return None


def unavailable_reasons() -> Dict[str, str]:
    return dict(_UNAVAILABLE)


def lpips_distance(a: np.ndarray, b: np.ndarray, cfg: Dict[str, Any]) -> Optional[float]:
    m = _load("lpips", cfg)
    if m is None:
        return None
    torch = _torch()
    model, _, dev = m
    if min(a.shape[:2]) < 32:
        return None
    ta = torch.from_numpy(a).permute(2, 0, 1)[None].float().to(dev) * 2 - 1
    tb = torch.from_numpy(b).permute(2, 0, 1)[None].float().to(dev) * 2 - 1
    with torch.no_grad():
        return float(model(ta, tb).item())


def _embed(name: str, img: np.ndarray, cfg: Dict[str, Any]):
    m = _load(name, cfg)
    if m is None:
        return None
    from PIL import Image

    torch = _torch()
    model, proc, dev = m
    pil = Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8))
    with torch.no_grad():
        inputs = proc(images=pil, return_tensors="pt").to(dev)
        if name == "clip":
            feat = model.get_image_features(**inputs)
            if not torch.is_tensor(feat):       # 新版 transformers 可能返回带 pooler_output 的对象
                feat = feat.pooler_output
        else:
            feat = model(**inputs).last_hidden_state[:, 0]     # DINOv2 CLS token
    return torch.nn.functional.normalize(feat.float(), dim=-1)[0].cpu().numpy()


def cosine_similarity(name: str, a: np.ndarray, b: np.ndarray, cfg: Dict[str, Any]) -> Optional[float]:
    ea, eb = _embed(name, a, cfg), _embed(name, b, cfg)
    if ea is None or eb is None:
        return None
    return float((ea * eb).sum())


# ----------------------------------------------------------------------------
# 单对图像 / 一组视图
# ----------------------------------------------------------------------------
def compare_images(pred_rgba: np.ndarray, ref_rgba: np.ndarray, cfg: Optional[Dict[str, Any]] = None,
                   region: Optional[Sequence[int]] = None) -> Dict[str, Optional[float]]:
    """比较一对图像（预测渲染 vs 参考）。两者都应是 RGBA。

    region：可选的 (x0,y0,x1,y1) 像素区域（参考图坐标），只在该区域内评估（如面部区域）。
    """
    cfg = cfg or {}
    if pred_rgba.shape[:2] != ref_rgba.shape[:2]:
        pred_rgba = resize_rgba(pred_rgba, (ref_rgba.shape[1], ref_rgba.shape[0]))
    if region is not None:
        x0, y0, x1, y1 = [int(v) for v in region]
        pred_rgba, ref_rgba = pred_rgba[y0:y1, x0:x1], ref_rgba[y0:y1, x0:x1]
    p, r = composite_white(pred_rgba), composite_white(ref_rgba)
    pa, ra = alpha_of(pred_rgba), alpha_of(ref_rgba)
    union = (pa > 0.5) | (ra > 0.5)
    out: Dict[str, Optional[float]] = {
        "psnr_full": psnr(p, r),
        "ssim_full": ssim(p, r),
        "psnr_fg": psnr(p, r, union),
        "mask_iou": mask_iou(pa, ra),
    }
    box = _crop_box(ra)
    pc, rc = (p, r) if box is None else (p[box[1]:box[3], box[0]:box[2]], r[box[1]:box[3], box[0]:box[2]])
    out["ssim_fg"] = ssim(pc, rc)
    deep = cfg.get("deep_metrics", ["lpips", "clip", "dino"])
    out["lpips_full"] = lpips_distance(p, r, cfg) if "lpips" in deep else None
    out["lpips_fg"] = lpips_distance(pc, rc, cfg) if "lpips" in deep else None
    out["clip_sim_full"] = cosine_similarity("clip", p, r, cfg) if "clip" in deep else None
    out["clip_sim_fg"] = cosine_similarity("clip", pc, rc, cfg) if "clip" in deep else None
    out["dino_sim_full"] = cosine_similarity("dino", p, r, cfg) if "dino" in deep else None
    out["dino_sim_fg"] = cosine_similarity("dino", pc, rc, cfg) if "dino" in deep else None
    return out


def aggregate(per_view: Dict[str, Dict[str, Optional[float]]]) -> Dict[str, Optional[float]]:
    """对各视图取平均；某指标在所有视图都不可用时为 None。"""
    keys: List[str] = sorted({k for d in per_view.values() for k in d})
    out: Dict[str, Optional[float]] = {}
    for k in keys:
        vals = [d[k] for d in per_view.values() if d.get(k) is not None and not np.isnan(d[k])]
        out[k] = float(np.mean(vals)) if vals else None
    return out
