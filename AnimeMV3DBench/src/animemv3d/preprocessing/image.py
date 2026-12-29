# -*- coding: utf-8 -*-
"""输入图像预处理主流程：读图 → Alpha → 包围盒 → 对齐 → 统一画布 → 同步更新相机。"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from ..geometry.cameras import Camera, camera_from_spec, make_camera, view_azimuth
from .alignment import compute_alignment, foreground_bbox, warp_rgba
from .background import extract_alpha

DEFAULT_PREPROCESS = {
    "enabled": True,              # False：关闭全部自动预处理（不缩放、不居中、不抠图以外的任何改动）
    "canvas_size": 1024,
    "foreground_ratio": 0.85,     # 人物高度占画布高度的比例
    "max_width_ratio": 0.96,      # 人物宽度最多占画布宽度的比例（超出则所有视图一起缩小）
    "unify_height": True,         # 各视图人物高度统一
    "remove_background": "auto",  # auto | alpha | solid | rembg | none
    "background_tolerance": 18.0,
    "alpha_threshold": 0.5,
    "rembg_model": "isnet-anime",
}


@dataclass
class PreparedView:
    """单个视图预处理后的结果。"""

    name: str
    image: np.ndarray                 # (S,S,4) uint8，预处理后的 RGBA
    camera: Camera                    # 与 image 对应的相机（内参已同步更新）
    transform: np.ndarray             # 3×3：原图像素 → 预处理后像素
    original: np.ndarray              # 原图 RGBA（含提取出的 alpha）
    bbox_original: List[int]          # 原图中的前景包围盒
    source_path: Optional[str] = None
    info: Dict[str, Any] = field(default_factory=dict)

    @property
    def mask(self) -> np.ndarray:
        return self.image[..., 3]

    @property
    def rgb_on_white(self) -> np.ndarray:
        a = self.image[..., 3:4].astype(np.float32) / 255.0
        return (self.image[..., :3].astype(np.float32) * a + 255.0 * (1 - a) + 0.5).astype(np.uint8)


@dataclass
class PreparedSample:
    """一个角色预处理后的全部视图。所有 Pipeline 共用同一份，保证公平。"""

    name: str
    views: Dict[str, PreparedView]
    camera_type: str
    seed: int
    preprocess: Dict[str, Any]
    camera_cfg: Dict[str, Any]
    calibrated: bool = False
    input_hash: str = ""

    @property
    def view_names(self) -> List[str]:
        return list(self.views.keys())

    @property
    def cameras(self) -> Dict[str, Camera]:
        return {k: v.camera for k, v in self.views.items()}

    @property
    def ortho_scale(self) -> float:
        """评测/渲染用的画面高度（世界单位）。人物高度恒为 1。"""
        cam = next(iter(self.views.values())).camera
        if cam.is_orthographic:
            return float(cam.ortho_scale)
        return float(self.preprocess.get("_effective_ortho_scale", 1.0 / self.preprocess["foreground_ratio"]))

    def save(self, out_dir) -> Dict[str, Any]:
        """保存预处理前后图像、mask、变换矩阵与相机，返回清单。"""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest: Dict[str, Any] = {
            "name": self.name, "camera_type": self.camera_type, "seed": self.seed,
            "preprocess": {k: v for k, v in self.preprocess.items()},
            "calibrated": self.calibrated, "input_hash": self.input_hash, "views": {},
        }
        for name, v in self.views.items():
            Image.fromarray(v.image).save(out_dir / f"{name}.png")
            Image.fromarray(v.mask).save(out_dir / f"{name}_mask.png")
            Image.fromarray(v.original).save(out_dir / f"{name}_original.png")
            manifest["views"][name] = {
                "image": str(out_dir / f"{name}.png"),
                "mask": str(out_dir / f"{name}_mask.png"),
                "original": str(out_dir / f"{name}_original.png"),
                "source_path": v.source_path,
                "transform_original_to_processed": v.transform.tolist(),
                "bbox_original": v.bbox_original,
                "camera": v.camera.to_dict(),
                "info": v.info,
            }
        with open(out_dir / "preprocess.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
        with open(out_dir / "cameras.json", "w", encoding="utf-8") as f:
            json.dump({k: v.camera.to_dict() for k, v in self.views.items()}, f, ensure_ascii=False, indent=2)
        return manifest

    def worker_views(self, out_dir) -> List[Dict[str, Any]]:
        """生成 worker 协议中的 views 列表（文件需已通过 save 写到 out_dir）。"""
        out_dir = Path(out_dir)
        views = []
        for name, v in self.views.items():
            views.append({
                "name": name,
                "image": str(out_dir / f"{name}.png"),
                "mask": str(out_dir / f"{name}_mask.png"),
                "azimuth_deg": v.camera.azimuth_deg,
                "elevation_deg": v.camera.elevation_deg,
                "camera": v.camera.to_dict(),
            })
        return views


def load_image(path) -> Image.Image:
    img = Image.open(path)
    img.load()
    if img.mode not in ("RGB", "RGBA"):
        img = img.convert("RGBA" if ("A" in img.mode or "transparency" in img.info) else "RGB")
    return img


def preprocess_views(
    images: Dict[str, Any],
    name: str = "sample",
    camera_type: str = "orthographic",
    seed: int = 42,
    preprocess: Optional[Dict[str, Any]] = None,
    camera_cfg: Optional[Dict[str, Any]] = None,
    camera_specs: Optional[Dict[str, Dict[str, Any]]] = None,
    input_hash: str = "",
) -> PreparedSample:
    """预处理一组视图。

    images       : ``{视图名: 路径 | PIL.Image}``
    camera_specs : 来自 cameras.json 的每视图相机描述。若含 ``c2w``/``K`` 视为**已标定输入**，
                   预处理对图像做的缩放/平移会同步写入相机内参；否则按标准设定图相机生成。
    """
    pp = {**DEFAULT_PREPROCESS, **(preprocess or {})}
    cam_cfg = dict(camera_cfg or {})
    cam_cfg.setdefault("left_right_convention", "camera")
    cam_cfg.setdefault("fov_y_deg", 30.0)
    specs = camera_specs or {}

    rgba: Dict[str, np.ndarray] = {}
    infos: Dict[str, Dict[str, Any]] = {}
    sources: Dict[str, Optional[str]] = {}
    for vname, src in images.items():
        img = load_image(src) if not isinstance(src, Image.Image) else src
        sources[vname] = str(src) if not isinstance(src, Image.Image) else None
        arr, info = extract_alpha(img, pp["remove_background"], pp["background_tolerance"], pp["rembg_model"],
                                  int(pp.get("background_hole_min_area", 0) or 0))
        rgba[vname] = arr
        infos[vname] = info
    bboxes = {k: foreground_bbox(v[..., 3], pp["alpha_threshold"]) for k, v in rgba.items()}

    calibrated = any(("c2w" in s or "w2c" in s) for s in specs.values())
    views: Dict[str, PreparedView] = {}

    if pp["enabled"]:
        S = int(pp["canvas_size"])
        mats, target_h = compute_alignment(bboxes, S, pp["foreground_ratio"], pp["max_width_ratio"], pp["unify_height"])
        eff_ortho_scale = S / target_h            # 人物高度 = 1 世界单位 → 画面高度对应的世界长度
        pp["_effective_ortho_scale"] = eff_ortho_scale
        pp["_character_height_px"] = target_h
        for vname, arr in rgba.items():
            M = mats[vname]
            out = warp_rgba(arr, M, S)
            spec = specs.get(vname, {})
            if "c2w" in spec or "w2c" in spec:
                h0, w0 = arr.shape[:2]
                cam0 = camera_from_spec({**spec, "width": spec.get("width", w0), "height": spec.get("height", h0)},
                                        {**cam_cfg, "type": camera_type}, vname)
                cam = cam0.with_image_affine(M[0, 0], M[0, 2], M[1, 2], S, S)
            else:
                az = spec.get("azimuth_deg", view_azimuth(vname, cam_cfg["left_right_convention"])
                              if vname in ("front", "back", "left", "right") else None)
                if az is None:
                    raise ValueError(f"视图 {vname} 不是标准名称，需要在 cameras.json 中给出 azimuth_deg 或相机矩阵")
                cam = make_camera(float(az), float(spec.get("elevation_deg", 0.0)), camera_type, S, S,
                                  ortho_scale=eff_ortho_scale,
                                  fov_y_deg=float(spec.get("fov_y_deg", cam_cfg["fov_y_deg"])), name=vname)
            cam.name = vname
            views[vname] = PreparedView(vname, out, cam, M, arr, list(bboxes[vname]), sources[vname], infos[vname])
    else:
        # 关闭全部自动预处理：图像原样使用（仅附带提取出的 alpha），相机按图像尺寸生成
        for vname, arr in rgba.items():
            h0, w0 = arr.shape[:2]
            spec = specs.get(vname, {})
            if "c2w" in spec or "w2c" in spec:
                cam = camera_from_spec({**spec, "width": spec.get("width", w0), "height": spec.get("height", h0)},
                                       {**cam_cfg, "type": camera_type}, vname)
            else:
                az = spec.get("azimuth_deg", view_azimuth(vname, cam_cfg["left_right_convention"]))
                cam = make_camera(float(az), float(spec.get("elevation_deg", 0.0)), camera_type, w0, h0,
                                  ortho_scale=float(spec.get("ortho_scale", cam_cfg.get("ortho_scale", 1.0 / pp["foreground_ratio"]))),
                                  fov_y_deg=float(spec.get("fov_y_deg", cam_cfg["fov_y_deg"])), name=vname)
            cam.name = vname
            views[vname] = PreparedView(vname, arr, cam, np.eye(3), arr, list(bboxes[vname]), sources[vname], infos[vname])

    return PreparedSample(name=name, views=views, camera_type=camera_type, seed=seed,
                          preprocess=pp, camera_cfg=cam_cfg, calibrated=calibrated, input_hash=input_hash)
