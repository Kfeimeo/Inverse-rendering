"""charrecon -- 设定图 -> 可编辑 3D 粗模 -> Mitsuba 3 多视角轮廓拟合 的小型工具模块。

配套 Notebook: character_reconstruction.ipynb。本模块只读取"视图 / 遮罩 / 相机清单"，
不接触任何合成标靶网格（标靶生成在 synthetic_target.py 中，仅用于造参考图和独立评估）。

坐标约定（全模块唯一一套，体素投影 / 关键点投影 / Mitsuba 相机共用）
----------------------------------------------------------------------
* 世界: 右手系, Y 向上, +Z 为角色正面朝向, X 为横向（+X 是角色自己的左手侧）。
* 相机: azimuth_deg=0 时相机位于 +Z 一侧看向 -Z（正面图）；90 时位于 +X（看到角色左侧）；
  180 为背面。elevation_deg>0 表示相机抬高俯视。d = (sin az cos el, sin el, cos az cos el)
  是"目标点 -> 相机"的单位方向, 视线 f = -d, 图像右 r = normalize(f x up), 图像上 u = r x f。
* 像素: 连续坐标 (u, v), 原点在图像左上角的角点, u 向右, v 向下；
  第 i 列像素覆盖 [i, i+1), 像素中心在 i + 0.5。数组索引为 mask[int(v), int(u)]。
* 正交: ortho_height 是画面整高对应的世界长度, ppu = H / ortho_height（像素/世界单位, 方形像素）。
      u = W/2 + cx + ((P - target) . r) * ppu
      v = H/2 + cy - ((P - target) . u) * ppu
  center_offset_px = (cx, cy) 是 target 的成像点相对图像中心的偏移（像素, 右/下为正）。
* 透视: 相机位置 o = target + distance * d, s = (H/2) / tan(fov_y/2)
      u = W/2 + cx + s * x_c / z_c,   v = H/2 + cy - s * y_c / z_c
* 近正交 (near-ortho): 为了 Mitsuba projective sampling 求导而使用的窄视场远距离透视相机,
  fov_y = 2 atan(ortho_height / (2 distance)), 使 target 所在深度平面与正交构图完全一致。
"""
from __future__ import annotations

import copy
import csv
import json
import os
import platform
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

PART_EMPTY, PART_UNKNOWN, PART_OBSERVED = 0, 1, 2

# --------------------------------------------------------------------------------------
# 0. 配置
# --------------------------------------------------------------------------------------

def default_config(mode: str = "quick") -> dict:
    """集中的配置。quick = 低分辨率冒烟配置；full = 高质量配置。"""
    if mode not in ("quick", "full"):
        raise ValueError("mode 必须是 'quick' 或 'full'")
    q = mode == "quick"
    return {
        "mode": mode,
        "seed": 7,
        # ---- 计算设备（GPU 相关的可调项集中在这里，详见 README「GPU」一节）----
        "device": {
            "prefer": "auto",             # "auto"：先试 cuda_ad_rgb，失败回退 llvm_ad_rgb；"cuda"：只用 GPU，失败即报错；"llvm"：只用 CPU
            "gpu_index": None,            # 用哪块显卡（写入 CUDA_VISIBLE_DEVICES；必须在第一次 import drjit/mitsuba 之前生效）
            "backward_per_view": "auto",  # True：每个视图单独渲染+反传，显存峰值 ≈ 1 个视图；False：所有视图一张 AD 图。auto = GPU 上 True、CPU 上 False
            "max_wavefront": 2 ** 26,     # 评估渲染单次波前上限（像素数 × spp）；超过就自动分多遍渲染再平均。显存小就调低
            "flush_malloc_every": "auto", # 每隔多少步调用 dr.flush_malloc_cache() 把缓存的显存还给驱动；0 关闭；auto = GPU 上 10、CPU 上 0
            "gpu_preset": False,          # True 且实际跑在 GPU 上时，把下面 render 里的三个采样数乘以 gpu_spp_scale
            "gpu_spp_scale": 4,
            "llvm_threads": None,         # CPU 后端的线程数（None = 全部核心）
            "launch_blocking": False,     # 调试用：让 CUDA 调用同步执行，报错位置更准，但更慢
        },
        "mask_threshold": 0.5,
        # ---- 视觉外壳 ----
        "hull": {
            "voxel_size": 0.025 if q else 0.0125,   # 世界单位；quick 故意粗，给拟合留出可优化误差
            "tolerance_px": 0.0,                    # 手绘图可设 1~3：允许体素中心落在遮罩外这么多像素
            "max_voxels": 4_000_000,
            "chunk": 200_000,                       # 每块投影的体素数（避免巨大的中间数组）
            "min_view_confidence": 0.5,             # 置信度低于它的视图不参与外壳求交
            "smooth_taubin_iters": 4,               # 0 关闭
            "round_cross_sections": True,           # 水平截面内切椭圆先验（见 round_cross_sections）
            "round_mode": "local",                  # "local"：按体素所在的线段收圆 + 沿高度平滑；"bbox"：旧的逐层包围盒椭圆
            "round_smooth_voxels": 2.0,             # local 模式沿高度方向的平滑（体素）；0 = 不平滑
            "mc_pad": 1,
        },
        # ---- 近正交相机 ----
        "near_ortho": {
            "distance_factor": 50.0,                # 初始 distance = factor * ortho_height
            "max_distance_factor": 800.0,
            "max_dev_frac": 0.004,                  # 允许的最大像素偏差 = frac * 图像高
            "min_fov_deg": 0.05,
            "max_float32_err_px": 0.05,
        },
        # ---- 渲染 / 采样 ----
        "render": {
            "spp_train": 8 if q else 16,            # 主可见（primal）采样
            "sppp": 16 if q else 32,                # 主可见轮廓边界采样 (projective)
            "spp_eval": 32 if q else 64,
            "eval_seed": 12345,
        },
        # ---- 损失权重（缺标注时对应项自动关闭）----
        "weights": {
            "l1": 1.0,
            "soft_iou": 1.0,
            "part": 1.0,
            "keypoint": 0.5,
            "placement_depth_prior": 0.05,          # 仅单视图定深时自动放大
            "displacement": 0.05,
            "depth_line": 0.0,                      # "深度只在线条处不连续"先验；0 = 关。见 Fitter.set_depth_line_prior
        },
        "merge_opposite_ortho_weights": True,
        # ---- 分阶段优化 ----
        "stages": {
            "global": {"iters": 20 if q else 60, "lr_scale": 0.004, "lr_trans": 0.002,
                       "max_log_scale": 0.15, "max_trans": 0.08},
            "parts": {"iters": 40 if q else 120, "lr_trans": 0.002, "lr_rot": 0.03, "lr_scale": 0.005,
                      "max_trans": 0.08, "max_rot_rad": 0.9, "max_log_scale": 0.2, "fit_scale": False},
            "refine": {"iters": 100 if q else 200, "lr": 0.0015 if q else 0.0008, "lambda": 19.0,
                       "max_displacement_voxels": 1.5, "remesh_subdivide": 0,
                       "max_flipped_frac": 0.02, "max_degenerate_frac": 0.02},
        },
        "eval_every": 5,
        "zero_grad_patience": 3,
        "gradient_test": {"res": 64, "spp_fd": 512, "fd_h": 0.02},
    }


# --------------------------------------------------------------------------------------
# 1. 相机
# --------------------------------------------------------------------------------------

@dataclass
class Camera:
    projection: str                 # 'orthographic' | 'perspective'
    width: int
    height: int
    azimuth_deg: float = 0.0
    elevation_deg: float = 0.0
    target: tuple = (0.0, 0.5, 0.0)
    up: tuple = (0.0, 1.0, 0.0)
    ortho_height: float | None = None       # 正交：画面整高的世界长度
    distance: float | None = None           # 透视：相机到 target 的距离
    fov_y_deg: float | None = None          # 透视：竖直视场角
    center_offset_px: tuple = (0.0, 0.0)
    mirrored: bool = False                  # 仅记录：该图是否被 mirror 操作翻转过

    def __post_init__(self):
        if self.projection not in ("orthographic", "perspective"):
            raise ValueError(f"未知 projection: {self.projection!r}")
        if self.projection == "orthographic" and not self.ortho_height:
            raise ValueError("正交相机需要 ortho_height（画面整高对应的世界长度）")
        if self.projection == "perspective" and not (self.distance and self.fov_y_deg):
            raise ValueError("透视相机需要 distance 与 fov_y_deg")

    # -- 基向量 --
    def basis(self):
        az, el = np.radians(self.azimuth_deg), np.radians(self.elevation_deg)
        d = np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)])
        f = -d
        r = np.cross(f, np.asarray(self.up, float))
        n = np.linalg.norm(r)
        if n < 1e-6:
            raise ValueError("up 与视线平行；俯视 / 仰视图请把 camera.up 设为例如 [0,0,-1]")
        r /= n
        u = np.cross(r, f)
        return d, f, r, u

    @property
    def ppu(self):
        """target 深度平面上的 像素 / 世界单位。"""
        if self.projection == "orthographic":
            return self.height / self.ortho_height
        return (self.height / 2) / np.tan(np.radians(self.fov_y_deg) / 2) / self.distance

    def cam_distance(self):
        return self.distance if self.projection == "perspective" else 10.0 * self.ortho_height

    def origin(self):
        d = self.basis()[0]
        return np.asarray(self.target, float) + self.cam_distance() * d

    def project(self, P, dtype=np.float64):
        """世界点 (N,3) -> 像素 (N,2) 与相机深度 (N,)。"""
        P = np.asarray(P, dtype).reshape(-1, 3)
        d, f, r, u = (a.astype(dtype) for a in self.basis())
        W, H = self.width, self.height
        cx, cy = self.center_offset_px
        if self.projection == "orthographic":
            q = P - np.asarray(self.target, dtype)
            k = dtype(self.ppu)
            uu = W / 2 + cx + (q @ r) * k
            vv = H / 2 + cy - (q @ u) * k
            z = q @ f + dtype(self.cam_distance())
        else:
            q = P - self.origin().astype(dtype)
            z = q @ f
            s = dtype((H / 2) / np.tan(np.radians(self.fov_y_deg) / 2))
            zs = np.where(z > 1e-9, z, np.nan)
            uu = W / 2 + cx + s * (q @ r) / zs
            vv = H / 2 + cy - s * (q @ u) / zs
        return np.stack([uu, vv], -1), z

    def pixel_ray(self, uv):
        """像素 -> 世界射线 (origin, dir)。"""
        d, f, r, u = self.basis()
        W, H = self.width, self.height
        cx, cy = self.center_offset_px
        a = (uv[0] - W / 2 - cx)
        b = -(uv[1] - H / 2 - cy)
        if self.projection == "orthographic":
            o = np.asarray(self.target, float) + (a * r + b * u) / self.ppu + self.cam_distance() * d
            return o, f
        s = (H / 2) / np.tan(np.radians(self.fov_y_deg) / 2)
        dirv = f + (a / s) * r + (b / s) * u
        return self.origin(), dirv / np.linalg.norm(dirv)

    def near_ortho(self, distance: float) -> "Camera":
        """与本正交相机在 target 深度平面上构图完全一致的窄视场透视相机。"""
        if self.projection != "orthographic":
            return copy.copy(self)
        fov = float(np.degrees(2 * np.arctan(self.ortho_height / (2 * distance))))
        return Camera("perspective", self.width, self.height, self.azimuth_deg, self.elevation_deg,
                      tuple(self.target), tuple(self.up), None, float(distance), fov,
                      tuple(self.center_offset_px), self.mirrored)

    def to_dict(self):
        d = asdict(self)
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in d.items() if v is not None}

    # -- Mitsuba --
    def mitsuba_sensor(self, clip_radius: float = 3.0, spp: int = 16) -> dict:
        """与 project() 同一约定的 Mitsuba 传感器字典（实测验证见 Notebook 第 4 节）。"""
        import mitsuba as mi
        T = mi.ScalarTransform4f
        d, f, r, u = self.basis()
        W, H = self.width, self.height
        cx, cy = self.center_offset_px
        D = self.cam_distance()
        tgt = np.asarray(self.target, float)
        film = {"type": "hdrfilm", "width": W, "height": H, "pixel_format": "rgb",
                "component_format": "float32", "rfilter": {"type": "box"}, "sample_border": True}
        common = {"near_clip": float(max(D - clip_radius, 1e-3)), "far_clip": float(D + clip_radius),
                  "film": film, "sampler": {"type": "independent", "sample_count": int(spp)}}
        if self.projection == "perspective":
            org = tgt + D * d
            return {"type": "perspective", "fov_axis": "y", "fov": float(self.fov_y_deg),
                    # Mitsuba 的 principal_point_offset 以整幅宽/高为单位，且方向与像素偏移相反（实测）
                    "principal_point_offset_x": float(-cx / W), "principal_point_offset_y": float(-cy / H),
                    "to_world": T().look_at(origin=org.tolist(), target=tgt.tolist(), up=u.tolist()),
                    **common}
        # 正交：Mitsuba 的 orthographic 覆盖相机空间 x∈[-1,1]，y 按长宽比同比例缩放（实测），
        # 所以统一缩放 s = (ortho_height/2) * (W/H)。图像中心偏移通过平移相机实现。
        shift = (-cx * r + cy * u) / self.ppu
        org = tgt + shift + D * d
        s = self.ortho_height / 2 * W / H
        return {"type": "orthographic",
                "to_world": T().look_at(origin=org.tolist(), target=(tgt + shift).tolist(), up=u.tolist())
                            @ T().scale([s, s, 1.0]),
                **common}


def camera_from_manifest(view: dict, width: int, height: int) -> Camera:
    c = dict(view.get("camera", {}))
    c.pop("ad_camera", None)
    c.pop("width", None), c.pop("height", None)
    for k in ("target", "up", "center_offset_px"):
        if k in c:
            c[k] = tuple(float(x) for x in c[k])
    try:
        return Camera(projection=view["projection"], width=width, height=height, **c)
    except TypeError as e:
        raise ValueError(f"视图 {view.get('id')}: 相机参数字段有误: {e}") from e


# --------------------------------------------------------------------------------------
# 2. 清单读取、校验与同步几何变换
# --------------------------------------------------------------------------------------

@dataclass
class View:
    id: str
    use: str                         # 'fit' | 'holdout'
    camera: Camera
    image: np.ndarray                # (H,W,4) uint8，仅用于预览
    mask: np.ndarray                 # (H,W) float32 in [0,1]，保留软边缘
    mask_source: str                 # 'explicit' | 'alpha'
    confidence: float = 1.0
    keypoints: dict = field(default_factory=dict)      # name -> [u, v] (可带第三个数=置信度)
    part_masks: dict = field(default_factory=dict)     # name -> (H,W) uint8 三态
    ad_camera: Camera | None = None                    # 近正交求导相机（正交视图）
    ad_enabled: bool = True
    notes: list = field(default_factory=list)

    @property
    def hard_mask(self):
        return self.mask > 0.5


def _load_gray(path):
    return np.asarray(Image.open(path).convert("L"), np.uint8)


def load_mask(image_path: Path | None, mask_path: Path | None):
    """显式灰度遮罩优先；否则用透明 PNG 的 alpha。返回 (mask float[0,1], 来源, RGBA 预览图)。"""
    rgba = None
    if image_path is not None:
        if not image_path.exists():
            raise FileNotFoundError(f"找不到图像: {image_path}")
        rgba = np.asarray(Image.open(image_path).convert("RGBA"), np.uint8)
    if mask_path is not None:
        if not mask_path.exists():
            raise FileNotFoundError(f"找不到遮罩: {mask_path}（路径相对清单文件所在目录）")
        m = _load_gray(mask_path).astype(np.float32) / 255.0
        src = "explicit"
    elif rgba is not None:
        a = rgba[..., 3]
        if a.min() == 255:
            raise ValueError(
                f"{image_path.name} 是不透明图像且没有提供 mask。请手工分割：在任意绘图软件里把角色涂成白色、"
                f"背景涂成黑色，另存为同尺寸灰度 PNG，并在清单里填写 \"mask\": \"相对路径\"。")
        m = a.astype(np.float32) / 255.0
        src = "alpha"
    else:
        raise ValueError("视图既没有 image 也没有 mask")
    if rgba is None:
        g = (m * 255).astype(np.uint8)
        rgba = np.stack([g, g, g, np.full_like(g, 255)], -1)
    if rgba.shape[:2] != m.shape:
        raise ValueError(f"图像 {rgba.shape[:2]} 与遮罩 {m.shape} 尺寸不一致: {image_path} / {mask_path}")
    return m, src, rgba


def load_tristate(path: Path) -> np.ndarray:
    """部件三态遮罩：灰度 >191 = 已观察到的部件像素；64..191 = 未知（被遮挡）；<64 = 确定不是该部件。"""
    if not path.exists():
        raise FileNotFoundError(f"找不到部件遮罩: {path}")
    g = _load_gray(path)
    t = np.full(g.shape, PART_EMPTY, np.uint8)
    t[g >= 64] = PART_UNKNOWN
    t[g > 191] = PART_OBSERVED
    return t


def load_manifest(path) -> dict:
    """读取清单。所有路径相对清单文件。返回 {'views': [View...], 'accessories': [...], 'raw': dict, ...}"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"找不到清单: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    base = path.parent
    views, seen = [], set()
    for rec in raw.get("views", []):
        for key in ("id", "projection", "camera", "use"):
            if key not in rec:
                raise ValueError(f"视图记录缺少字段 {key!r}: {rec.get('id', rec)}")
        if rec["id"] in seen:
            raise ValueError(f"重复的视图 id: {rec['id']}")
        seen.add(rec["id"])
        if rec["use"] not in ("fit", "holdout"):
            raise ValueError(f"视图 {rec['id']}: use 必须是 'fit' 或 'holdout'")
        ip = base / rec["image"] if rec.get("image") else None
        mp = base / rec["mask"] if rec.get("mask") else None
        mask, src, rgba = load_mask(ip, mp)
        H, W = mask.shape
        cw, ch = rec["camera"].get("width"), rec["camera"].get("height")
        if (cw and cw != W) or (ch and ch != H):
            raise ValueError(f"视图 {rec['id']}: 相机声明尺寸 {cw}x{ch} 与图像 {W}x{H} 不一致；"
                             f"若裁剪/缩放过图像，请用 transform_view() 同步更新相机。")
        cam = camera_from_manifest(rec, W, H)
        parts = {}
        for name, p in (rec.get("part_masks") or {}).items():
            t = load_tristate(base / p)
            if t.shape != mask.shape:
                raise ValueError(f"视图 {rec['id']} 的部件遮罩 {name} 尺寸 {t.shape} != {mask.shape}")
            parts[name] = t
        views.append(View(rec["id"], rec["use"], cam, rgba, mask, src,
                          float(rec.get("confidence", 1.0)), dict(rec.get("keypoints") or {}), parts))
    if not views:
        raise ValueError("清单里没有任何视图")
    accs = []
    for a in raw.get("accessories", []):
        a = dict(a)
        if a.get("image") or a.get("mask"):
            m, src, rgba = load_mask(base / a["image"] if a.get("image") else None,
                                     base / a["mask"] if a.get("mask") else None)
            a["_mask"], a["_mask_source"], a["_rgba"] = m, src, rgba
        accs.append(a)
    return {"views": views, "accessories": accs, "raw": raw, "path": str(path),
            "units": raw.get("units", "unspecified"), "world": raw.get("world", {})}


def validate_views(views, min_component_frac=0.002) -> list:
    """检查空遮罩、图像边界裁切、残留标注（小连通块）。返回逐视图报告；空遮罩直接报错。"""
    rep = []
    for v in views:
        m = v.hard_mask
        H, W = m.shape
        area = int(m.sum())
        if area == 0:
            raise ValueError(f"视图 {v.id}: 遮罩为空（阈值 0.5 后没有前景）")
        border = {"top": bool(m[0].any()), "bottom": bool(m[-1].any()),
                  "left": bool(m[:, 0].any()), "right": bool(m[:, -1].any())}
        lab, n = ndi.label(m)
        sizes = ndi.sum(m, lab, range(1, n + 1)) if n else []
        small = [int(s) for s in sizes if s < min_component_frac * area]
        issues = []
        if any(border.values()):
            issues.append("遮罩贴到图像边界 " + ",".join(k for k, b in border.items() if b)
                          + "：角色可能被裁切，外壳会在该处被错误截断；请 pad 后重填相机偏移")
        if small:
            issues.append(f"{len(small)} 个很小的连通块（面积 {small[:5]} px）：疑似残留标注/文字/色标，请擦除")
        if area > 0.9 * H * W:
            issues.append("遮罩几乎占满全图：是否黑白颠倒？")
        for k, p in v.keypoints.items():
            if not (0 <= p[0] <= W and 0 <= p[1] <= H):
                issues.append(f"关键点 {k} 落在图像之外 {p[:2]}")
        v.notes += issues
        rep.append({"id": v.id, "use": v.use, "size": [W, H], "mask_source": v.mask_source,
                    "area_px": area, "components": int(n), "touches_border": border, "issues": issues})
    return rep


def transform_view(view: View, crop=None, scale=None, mirror=False) -> View:
    """对图像、遮罩、部件遮罩、关键点和相机参数**同步**做 裁剪/填充 -> 缩放 -> 镜像。

    crop = (x0, y0, w, h)，允许超出原图（超出部分用透明/0 填充，即 padding）。
    scale = 统一缩放倍数（方形像素保持）。mirror = 左右镜像（用于修正被翻转的输入图；
    像素、关键点 u -> W-u、相机中心偏移 cx -> -cx 同步，相机姿态保持清单声明值）。
    """
    v = copy.deepcopy(view)
    cam = v.camera

    def _crop(a, x0, y0, w, h, fill=0):
        out = np.full((h, w) + a.shape[2:], fill, a.dtype)
        H, W = a.shape[:2]
        sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + w, W), min(y0 + h, H)
        if sx1 > sx0 and sy1 > sy0:
            out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = a[sy0:sy1, sx0:sx1]
        return out

    if crop is not None:
        x0, y0, w, h = (int(c) for c in crop)
        W, H = cam.width, cam.height
        u0, v0 = W / 2 + cam.center_offset_px[0], H / 2 + cam.center_offset_px[1]
        ppu = cam.ppu
        v.image, v.mask = _crop(v.image, x0, y0, w, h), _crop(v.mask, x0, y0, w, h)
        v.part_masks = {k: _crop(t, x0, y0, w, h, PART_EMPTY) for k, t in v.part_masks.items()}
        v.keypoints = {k: [p[0] - x0, p[1] - y0, *p[2:]] for k, p in v.keypoints.items()}
        cam.width, cam.height = w, h
        cam.center_offset_px = (u0 - x0 - w / 2, v0 - y0 - h / 2)
        if cam.projection == "orthographic":
            cam.ortho_height = h / ppu                       # 像素尺度不变
        else:
            s = (H / 2) / np.tan(np.radians(cam.fov_y_deg) / 2)
            cam.fov_y_deg = float(np.degrees(2 * np.arctan((h / 2) / s)))
    if scale is not None and scale != 1:
        W, H = cam.width, cam.height
        k = float(scale)
        w, h = max(1, int(round(W * k))), max(1, int(round(H * k)))
        u0, v0 = W / 2 + cam.center_offset_px[0], H / 2 + cam.center_offset_px[1]
        ppu = cam.ppu
        # 两个方向用完全相同的倍数 k（角点对齐的仿射重采样），画布取整产生的零头留作空白边，
        # 这样像素保持方形，关键点 / 相机可以精确同步：u' = k u, v' = k v。
        coef = (1 / k, 0, 0, 0, 1 / k, 0)
        rs = lambda a, mode: np.asarray(Image.fromarray(a).transform((w, h), Image.AFFINE, coef, resample=mode))
        v.image = rs(v.image, Image.BILINEAR)
        v.mask = rs((v.mask * 255).astype(np.uint8), Image.BILINEAR).astype(np.float32) / 255
        v.part_masks = {n: rs(t, Image.NEAREST) for n, t in v.part_masks.items()}
        v.keypoints = {n: [p[0] * k, p[1] * k, *p[2:]] for n, p in v.keypoints.items()}
        cam.width, cam.height = w, h
        cam.center_offset_px = (u0 * k - w / 2, v0 * k - h / 2)
        if cam.projection == "orthographic":
            cam.ortho_height = h / (ppu * k)
        else:
            s_ = (H / 2) / np.tan(np.radians(cam.fov_y_deg) / 2) * k
            cam.fov_y_deg = float(np.degrees(2 * np.arctan((h / 2) / s_)))
    if mirror:
        W = cam.width
        v.image, v.mask = v.image[:, ::-1].copy(), v.mask[:, ::-1].copy()
        v.part_masks = {n: t[:, ::-1].copy() for n, t in v.part_masks.items()}
        v.keypoints = {n: [W - p[0], *p[1:]] for n, p in v.keypoints.items()}
        cam.center_offset_px = (-cam.center_offset_px[0], cam.center_offset_px[1])
        cam.mirrored = not cam.mirrored
    v.ad_camera = None
    return v


def split_sheet(sheet_path, boxes: dict, out_dir, pad: int = 8) -> dict:
    """把一张设定表裁成独立视图文件。boxes = {'front': (x0,y0,w,h), ...}（像素）。
    返回 {id: 文件路径}；之后为每个文件各写一条清单记录，相机 center_offset_px 以裁出图的中心为基准。"""
    im = Image.open(sheet_path).convert("RGBA")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {}
    for name, (x0, y0, w, h) in boxes.items():
        canvas = Image.new("RGBA", (w + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
        canvas.paste(im.crop((x0, y0, x0 + w, y0 + h)), (pad, pad))
        p = out_dir / f"{name}.png"
        canvas.save(p)
        res[name] = str(p)
    return res


def sample_nearest(arr, uv, fill=0):
    """按像素约定最近邻采样：像素索引 = floor(u), floor(v)。图像外返回 fill。"""
    H, W = arr.shape[:2]
    with np.errstate(invalid="ignore"):
        ix = np.floor(uv[:, 0]); iy = np.floor(uv[:, 1])
    ok = np.isfinite(ix) & np.isfinite(iy) & (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    out = np.full(len(uv), fill, arr.dtype)
    out[ok] = arr[iy[ok].astype(np.int64), ix[ok].astype(np.int64)]
    return out, ok


def opposite_ortho_pairs(views, tol_deg=0.5):
    """严格正交且视线方向相反（正/背）的视图对。"""
    out = []
    for i, a in enumerate(views):
        for b in views[i + 1:]:
            if a.camera.projection == b.camera.projection == "orthographic":
                da, db = a.camera.basis()[0], b.camera.basis()[0]
                if np.degrees(np.arccos(np.clip(-da @ db, -1, 1))) < tol_deg:
                    out.append((a, b))
    return out


def silhouette_consistency(a: View, b: View):
    """把 b 的轮廓重采样到 a 的像素网格（经 target 深度平面）。正交且同/反方向时两者应一致。
    返回 (IoU, a_mask, b_in_a, 平均轮廓距离 px)。"""
    H, W = a.mask.shape
    vv, uu = np.mgrid[0:H, 0:W] + 0.5
    ca = a.camera
    d, f, r, u = ca.basis()
    P = (np.asarray(ca.target)[None] + ((uu.ravel() - W / 2 - ca.center_offset_px[0]) / ca.ppu)[:, None] * r
         - ((vv.ravel() - H / 2 - ca.center_offset_px[1]) / ca.ppu)[:, None] * u)
    uvb, _ = b.camera.project(P)
    mb, _ = sample_nearest(b.hard_mask, uvb, False)
    mb = mb.reshape(H, W)
    ma = a.hard_mask
    return mask_iou(ma, mb), ma, mb, contour_distance(ma, mb)


# --------------------------------------------------------------------------------------
# 3. 指标
# --------------------------------------------------------------------------------------

def mask_iou(a, b, valid=None):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    if valid is not None:
        a, b = a & valid, b & valid
    un = (a | b).sum()
    return float((a & b).sum() / un) if un else 1.0


def _boundary(m):
    return m & ~ndi.binary_erosion(m, border_value=0)


def contour_distance(a, b):
    """对称平均轮廓距离（像素）：两条边界互相到对方的最近距离的平均。"""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    if not a.any() or not b.any():
        return float("inf")
    ba, bb = _boundary(a), _boundary(b)
    da, db = ndi.distance_transform_edt(~ba), ndi.distance_transform_edt(~bb)
    return float(0.5 * (db[ba].mean() + da[bb].mean()))


# --------------------------------------------------------------------------------------
# 4. 视觉外壳
# --------------------------------------------------------------------------------------

@dataclass
class Grid:
    bbox_min: np.ndarray
    voxel: float
    shape: tuple        # (nx, ny, nz)；占据数组索引 occ[ix, iy, iz]，轴顺序 = (X, Y, Z)

    def centers(self, flat_idx):
        """体素中心世界坐标：bbox_min + (i + 0.5) * voxel。"""
        ix, iy, iz = np.unravel_index(flat_idx, self.shape)
        return self.bbox_min + (np.stack([ix, iy, iz], -1) + 0.5) * self.voxel

    @property
    def bbox_max(self):
        return self.bbox_min + np.asarray(self.shape) * self.voxel


def make_grid(bbox_min, bbox_max, voxel, max_voxels) -> Grid:
    bbox_min, bbox_max = np.asarray(bbox_min, float), np.asarray(bbox_max, float)
    if np.any(bbox_max <= bbox_min):
        raise ValueError("world.bbox_max 必须逐轴大于 bbox_min")
    shape = tuple(int(n) for n in np.ceil((bbox_max - bbox_min) / voxel - 1e-9))
    n = int(np.prod(shape))
    if n > max_voxels:
        need = float(np.cbrt(np.prod(bbox_max - bbox_min) / max_voxels))
        raise ValueError(f"体素网格 {shape} = {n:,} 个体素，超过上限 max_voxels={max_voxels:,}。"
                         f"请把 hull.voxel_size 调到 >= {need:.4f}，或缩小 world 包围盒，或提高上限。")
    return Grid(bbox_min, float(voxel), shape)


def _inside_test(view: View, tol_px: float):
    """返回 (查表数组, 阈值)：tol=0 时为硬遮罩；tol>0 时为到遮罩的外部距离场 <= tol。"""
    m = view.hard_mask
    if tol_px > 0:
        return ndi.distance_transform_edt(~m).astype(np.float32) <= tol_px
    return m


def visual_hull(views, grid: Grid, tol_px=0.0, chunk=200_000, diag_dir=None):
    """严格视觉外壳：体素中心在**所有**启用视图的轮廓内才保留（按块投影）。
    返回 (occ bool[nx,ny,nz], 统计 dict)。空交集时保存诊断图并报错。"""
    for v in views:
        if v.use != "fit":
            raise AssertionError(f"视觉外壳只能使用 fit 视图，收到 {v.id} ({v.use})")
    n = int(np.prod(grid.shape))
    reject_count = np.zeros(n, np.uint8)
    tests = [_inside_test(v, tol_px) for v in views]
    rej_alone = np.zeros(len(views), np.int64)
    out_img = np.zeros(len(views), np.int64)
    excl = np.zeros(len(views), np.int64)
    for s in range(0, n, chunk):
        idx = np.arange(s, min(s + chunk, n))
        P = grid.centers(idx)
        rej = np.zeros((len(views), len(idx)), bool)
        for k, v in enumerate(views):
            uv, z = v.camera.project(P)
            ins, ok = sample_nearest(tests[k], uv, False)
            ins &= z > 0
            rej[k] = ~ins
            rej_alone[k] += int((~ins).sum())
            out_img[k] += int((~ok).sum())
        cnt = rej.sum(0)
        reject_count[idx] = np.minimum(cnt, 255)
        for k in range(len(views)):
            excl[k] += int((rej[k] & (cnt == 1)).sum())
    occ = (reject_count == 0).reshape(grid.shape)
    touch = {}
    for ax, name in enumerate("xyz"):
        lo = bool(np.take(occ, 0, axis=ax).any())
        hi = bool(np.take(occ, -1, axis=ax).any())
        touch[name] = {"min": lo, "max": hi}
    stats = {"grid_shape": list(grid.shape), "voxel_size": grid.voxel, "total_voxels": n,
             "remaining_voxels": int(occ.sum()), "tolerance_px": tol_px,
             "views": [{"id": v.id, "rejected_by_this_view": int(rej_alone[k]),
                        "rejected_only_by_this_view": int(excl[k]),
                        "voxels_projecting_outside_image": int(out_img[k])} for k, v in enumerate(views)],
             "bbox_touch": touch,
             "bbox_touch_any": any(b for t in touch.values() for b in t.values())}
    if stats["remaining_voxels"] == 0:
        if diag_dir is not None:
            save_hull_diagnostics(views, grid, diag_dir)
        raise RuntimeError(
            "视觉外壳为空交集：没有任何体素同时落在所有视图的轮廓内。常见原因：某个视图的方位角/镜像/"
            "中心偏移/尺度填错。每视图剔除量: "
            + ", ".join(f"{s['id']}={s['rejected_by_this_view']}" for s in stats["views"])
            + (f"。诊断图已保存到 {diag_dir}" if diag_dir else ""))
    return occ, stats


def save_hull_diagnostics(views, grid, diag_dir):
    import matplotlib.pyplot as plt
    diag_dir = Path(diag_dir)
    diag_dir.mkdir(parents=True, exist_ok=True)
    corners = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    C = grid.bbox_min + corners * (grid.bbox_max - grid.bbox_min)
    for v in views:
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(v.mask, cmap="gray")
        uv, _ = v.camera.project(C)
        ax.scatter(uv[:, 0], uv[:, 1], c="r", s=12)
        ax.set_title(f"{v.id}: mask + bbox corners")
        fig.savefig(diag_dir / f"hull_diag_{v.id}.png", dpi=90)
        plt.close(fig)


def part_hull(views, part: str, grid: Grid, base_occ, chunk=200_000):
    """部件的三态外壳：在整体外壳内，体素只要在某个视图投到"确定不是该部件"的像素就剔除；
    投到"未知（被遮挡）"的像素不给负约束。少于 2 个带标注的视图时返回 None。"""
    pv = [v for v in views if part in v.part_masks]
    if len(pv) < 2:
        return None, {"part": part, "views": [v.id for v in pv], "note": "带部件标注的拟合视图少于 2 个，无法求交"}
    idx_all = np.flatnonzero(base_occ.ravel())
    keep = np.ones(len(idx_all), bool)
    seen_obs = np.zeros(len(idx_all), np.int32)
    for s in range(0, len(idx_all), chunk):
        sl = slice(s, s + chunk)
        P = grid.centers(idx_all[sl])
        for v in pv:
            uv, _ = v.camera.project(P)
            t, _ = sample_nearest(v.part_masks[part], uv, PART_EMPTY)
            keep[sl] &= t != PART_EMPTY
            seen_obs[sl] += t == PART_OBSERVED
    keep &= seen_obs >= 1            # 至少被一个视图真正看到
    occ = np.zeros(base_occ.size, bool)
    occ[idx_all[keep]] = True
    occ = occ.reshape(base_occ.shape)
    st = {"part": part, "views": [v.id for v in pv], "voxels": int(occ.sum()),
          "voxels_supported_only_by_unknown_in_some_view": int((keep & (seen_obs < len(pv))).sum())}
    return occ, st


def carve_body_for_part(views, part: str, grid: Grid, body_occ, part_occ, chunk=200_000):
    """从 body 占据中去掉属于/遮挡部件的体素。返回 (新 body 占据, 统计)。

    1) 部件外壳内的体素归部件；
    2) 可见性约束：某视图里"已观察到的部件像素"说明该视线上最先碰到的是部件。部件外壳是部件的
       保守超集，所以沿该视线比部件外壳最前端还靠前的 body 体素必然会挡住部件，与观察矛盾 -> 剔除。
       未知（被遮挡）像素不产生任何剔除。
    """
    out = body_occ & ~part_occ
    removed_vis = {}
    pidx = np.flatnonzero(part_occ.ravel())
    if len(pidx) == 0:
        return out, {"part": part, "removed_part_hull": 0, "removed_visibility": {}}
    Pp = grid.centers(pidx)
    for v in views:
        if part not in v.part_masks:
            continue
        H, W = v.mask.shape
        uv, z = v.camera.project(Pp)
        zmin = np.full((H, W), np.inf)
        ix = np.clip(np.floor(uv[:, 0]).astype(int), 0, W - 1)
        iy = np.clip(np.floor(uv[:, 1]).astype(int), 0, H - 1)
        np.minimum.at(zmin, (iy, ix), z)
        k = int(np.ceil(grid.voxel * v.camera.ppu)) | 1                 # 体素在图像上的足迹（像素，奇数）
        zmin = ndi.minimum_filter(zmin, size=k + 2, mode="nearest")
        bidx = np.flatnonzero(out.ravel())
        kill = np.zeros(len(bidx), bool)
        for s in range(0, len(bidx), chunk):
            sl = slice(s, s + chunk)
            uvb, zb = v.camera.project(grid.centers(bidx[sl]))
            t, _ = sample_nearest(v.part_masks[part], uvb, PART_EMPTY)
            zm, _ = sample_nearest(zmin, uvb, np.inf)
            kill[sl] = (t == PART_OBSERVED) & np.isfinite(zm) & (zb < zm - 0.5 * grid.voxel)
        flat = out.ravel().copy()
        flat[bidx[kill]] = False
        out = flat.reshape(out.shape)
        removed_vis[v.id] = int(kill.sum())
    return out, {"part": part, "removed_part_hull": int((body_occ & part_occ).sum()),
                 "removed_visibility": removed_vis}


def _run_extent(occ, axis):
    """每个占据体素所在的连续段（沿 axis）的中心和半长（单位：体素）。非占据处返回 0。"""
    n = occ.shape[axis]
    shape = [1, 1, 1]; shape[axis] = n
    idx = np.arange(n, dtype=np.int32).reshape(shape)
    start = np.maximum.accumulate(np.where(occ, -1, idx), axis=axis) + 1           # 之前最近的空体素 + 1
    flip = [slice(None)] * 3; flip[axis] = slice(None, None, -1); flip = tuple(flip)
    end = np.minimum.accumulate(np.where(occ, n, idx)[flip], axis=axis)[flip] - 1   # 之后最近的空体素 - 1
    centre = (start + end) * 0.5
    half = (end - start + 1) * 0.5
    return np.where(occ, idx - centre, 0.0).astype(np.float32), np.where(occ, half, 1.0).astype(np.float32)


def round_cross_sections(occ, grid: Grid, views, mode: str = "local", smooth_voxels: float = 2.0):
    """可选先验（不是观测）：把水平截面的"矩形角"收圆。

    只有正/侧方向的正交轮廓时，视觉外壳的水平截面是"x 区间 × z 区间"的矩形，转到 45° 会比真实
    形状宽 √2 倍。收圆后在 x、z 两个方向上的投影宽度不变，所以不改变正/侧/背轮廓，却让未观测角度更合理。
    只在所有视图仰角≈0 时启用；返回 (occ, 统计)。

    mode="local"（默认）：对每个体素，取它所在的 x 向连续段和 z 向连续段，
        u = 到 x 段中心的距离 / x 段半长，w = 到 z 段中心的距离 / z 段半长，保留 u² + w² <= 1 的体素。
        对矩形截面它就是内切椭圆；对一般形状它只受体素所在的两条线段影响，所以某一层多伸出一缕头发
        只会在那一缕附近留下小鼓包，不会让整层的椭圆跟着偏移。每条 x 段、z 段的中点始终保留，
        所以平滑前正/侧轮廓严格不变。
        再把 1 − (u² + w²) 沿高度方向做高斯平滑（smooth_voxels，单位体素；0 = 不平滑），
        让相邻层的截面连贯。平滑只在外壳内部取平均，不会削掉顶部和底部。
    mode="bbox"：旧做法，每层每个连通块收成其包围盒的内切椭圆（逐层独立，表面容易出现波纹）。"""
    if any(abs(v.camera.elevation_deg) > 5 for v in views):
        return occ, {"applied": False, "reason": "存在非水平视图，水平切片先验不适用"}
    occ = np.asarray(occ, bool)
    if mode == "bbox":
        out = np.zeros_like(occ)
        for iy in range(occ.shape[1]):
            sl = occ[:, iy, :]
            if not sl.any():
                continue
            lab, n = ndi.label(sl)
            for i, box in enumerate(ndi.find_objects(lab), 1):
                comp = lab[box] == i
                nx, nz = comp.shape
                xx = (np.arange(nx) + 0.5 - nx / 2) / (nx / 2)
                zz = (np.arange(nz) + 0.5 - nz / 2) / (nz / 2)
                out[:, iy, :][box] |= comp & ((xx[:, None] ** 2 + zz[None, :] ** 2) <= 1.0)
    elif mode == "local":
        dx, hx = _run_extent(occ, 0)
        dz, hz = _run_extent(occ, 2)
        # 以体素为单位量距离：段中点所在的体素距离为 0，段端点的体素距离 < 1，
        # 这样每条 x 段、z 段的中点体素一定保留（细到 1~2 个体素的发梢也不会被削短）
        u = np.maximum(np.abs(dx) - 0.5, 0.0) / np.maximum(hx - 0.5, 0.5)
        w = np.maximum(np.abs(dz) - 0.5, 0.0) / np.maximum(hz - 0.5, 0.5)
        f = 1.0 - u ** 2 - w ** 2                            # >= 0：在"局部内切椭圆"里
        f[~occ] = 0.0
        if smooth_voxels and smooth_voxels > 0:
            w = occ.astype(np.float32)
            num = ndi.gaussian_filter1d(f, smooth_voxels, axis=1, mode="constant")
            den = ndi.gaussian_filter1d(w, smooth_voxels, axis=1, mode="constant")
            f = np.where(den > 1e-6, num / np.maximum(den, 1e-6), -1.0)
        out = occ & (f >= -1e-6)
    else:
        raise ValueError(f"round_mode 必须是 'local' 或 'bbox'，收到 {mode!r}")
    return out, {"applied": True, "mode": mode, "smooth_voxels": float(smooth_voxels) if mode == "local" else None,
                 "voxels_before": int(occ.sum()), "voxels_after": int(out.sum())}


# --------------------------------------------------------------------------------------
# 5. 网格：Marching Cubes、清理、检查
# --------------------------------------------------------------------------------------

def occupancy_to_mesh(occ, grid: Grid, pad=1):
    """占据栅格 -> 三角网格（世界坐标）。

    数组轴顺序 (X,Y,Z)；外补 pad 圈空体素保证外壳封闭。skimage 返回的顶点坐标是
    "补边后数组的索引 * voxel"，体素中心在索引整数处，因此
        world = bbox_min + (index_padded - pad + 0.5) * voxel
    """
    from skimage import measure
    if pad < 1:
        raise ValueError("mc_pad 至少为 1，否则贴边的占据体素会产生开口网格")
    vol = np.pad(occ.astype(np.float32), pad)
    V, F, _, _ = measure.marching_cubes(vol, level=0.5, spacing=(grid.voxel,) * 3)
    V = grid.bbox_min + V + (0.5 - pad) * grid.voxel
    return clean_mesh(V, F)


def signed_volume(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def face_areas(V, F):
    return 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)


def clean_mesh(V, F, area_eps=1e-12):
    """合并重复顶点，去掉退化/重复面和未引用顶点，保证法线朝外（带符号体积为正）。"""
    import trimesh
    m = trimesh.Trimesh(np.asarray(V, float), np.asarray(F, np.int64), process=False)
    m.merge_vertices()
    m.update_faces(face_areas(m.vertices, m.faces) > area_eps)
    m.update_faces(m.unique_faces())
    m.remove_unreferenced_vertices()
    V, F = np.asarray(m.vertices, float), np.asarray(m.faces, np.int64)
    if signed_volume(V, F) < 0:
        F = F[:, ::-1].copy()
    return V, F


def taubin_smooth(V, F, iters):
    if iters <= 0:
        return V
    import trimesh
    m = trimesh.Trimesh(V.copy(), F, process=False)
    trimesh.smoothing.filter_taubin(m, lamb=0.5, nu=0.53, iterations=int(iters))
    return np.asarray(m.vertices, float)


def validate_mesh(V, F, name="mesh", raise_on_error=True) -> dict:
    import trimesh
    V, F = np.asarray(V), np.asarray(F)
    rep = {"name": name, "vertices": int(len(V)), "faces": int(len(F))}
    errs = []
    if len(V) == 0 or len(F) == 0:
        errs.append("空网格")
    else:
        rep["finite"] = bool(np.isfinite(V).all())
        rep["index_ok"] = bool(F.min() >= 0 and F.max() < len(V))
        if not rep["finite"]:
            errs.append("存在非有限坐标")
        if not rep["index_ok"]:
            errs.append("面索引越界")
        if not errs:
            ar = face_areas(V, F)
            rep["min_face_area"] = float(ar.min())
            rep["degenerate_faces"] = int((ar <= 1e-14).sum())
            rep["signed_volume"] = signed_volume(V, F)
            m = trimesh.Trimesh(V, F, process=False)
            rep["watertight"] = bool(m.is_watertight)
            rep["components"] = int(len(m.split(only_watertight=False))) if len(F) < 400_000 else -1
            rep["bounds"] = [V.min(0).round(5).tolist(), V.max(0).round(5).tolist()]
            if rep["degenerate_faces"]:
                errs.append(f"{rep['degenerate_faces']} 个零面积面")
            if rep["signed_volume"] <= 0:
                errs.append("带符号体积 <= 0：法线朝内")
    rep["errors"] = errs
    if errs and raise_on_error:
        raise RuntimeError(f"网格 {name} 无效: {errs}")
    return rep


def save_ply(path, V, F):
    import trimesh
    trimesh.Trimesh(np.asarray(V, float), np.asarray(F, np.int64), process=False).export(str(path))


def load_ply(path):
    import trimesh
    m = trimesh.load(str(path), process=False)
    return np.asarray(m.vertices, float), np.asarray(m.faces, np.int64)


# --------------------------------------------------------------------------------------
# 6. 配饰：由独立图生成参数化部件 + 放置初值
# --------------------------------------------------------------------------------------

def head_width_from_keypoints(views):
    for v in views:
        if v.use == "fit" and "head_left" in v.keypoints and "head_right" in v.keypoints:
            du = abs(v.keypoints["head_left"][0] - v.keypoints["head_right"][0])
            return du / v.camera.ppu, v.id
    return None, None


def accessory_from_standalone(acc: dict, views, max_grid=72):
    """由独立配饰图的遮罩生成"充气挤出"的参数化网格（局部坐标）。

    局部坐标：原点 = 锚点（anchor_px，默认遮罩质心）；+x = 独立图的右；+y = 独立图的上；
    +z = 朝向看图的人（配饰正面法线）。厚度沿 z，来自用户设定的 thickness（记录为假设）。
    尺度优先级：real_width > width_rel_head * 头宽(head_left/head_right 关键点) > 独立图相机 ortho_height。
    """
    from skimage import measure
    m = acc["_mask"] > 0.5
    if not m.any():
        raise ValueError(f"配饰 {acc['name']} 的独立图遮罩为空")
    H, W = m.shape
    ys, xs = np.nonzero(m)
    wpx = xs.max() - xs.min() + 1
    assumptions = []
    if acc.get("real_width"):
        px = acc["real_width"] / wpx
        scale_src = f"real_width={acc['real_width']}"
    elif acc.get("width_rel_head"):
        hw, vid = head_width_from_keypoints(views)
        if hw is None:
            raise ValueError("width_rel_head 需要某个 fit 视图里有 head_left / head_right 关键点")
        px = acc["width_rel_head"] * hw / wpx
        scale_src = f"width_rel_head={acc['width_rel_head']} x 头宽 {hw:.4f}（取自视图 {vid}）"
    elif acc.get("camera", {}).get("ortho_height"):
        px = acc["camera"]["ortho_height"] / H
        scale_src = "独立图相机 ortho_height"
    else:
        raise ValueError(f"配饰 {acc['name']}: 需要 real_width / width_rel_head / camera.ortho_height 之一来确定尺度")
    anchor = acc.get("anchor_px") or [float(xs.mean() + 0.5), float(ys.mean() + 0.5)]
    T = float(acc.get("thickness") or 0.15 * wpx * px)
    if not acc.get("thickness"):
        assumptions.append(f"配饰 {acc['name']}: 未给 thickness，按宽度的 15% 假设厚度 {T:.4f}")
    else:
        assumptions.append(f"配饰 {acc['name']}: 厚度 {T:.4f} 来自用户设定（单张独立图无法观测厚度）")
    # 降采样到 <= max_grid，并做"充气"剖面：半厚度随到边界距离平滑增大
    k = max(1, int(np.ceil(max(H, W) / max_grid)))
    if k > 1:
        Hc, Wc = (H // k) * k, (W // k) * k
        m2 = m[:Hc, :Wc].reshape(Hc // k, k, Wc // k, k).mean((1, 3)) > 0.5
    else:
        m2 = m
    cell = px * k
    dist = ndi.distance_transform_edt(np.pad(m2, 1))[1:-1, 1:-1] * cell
    half = (T / 2) * np.sqrt(np.clip(dist / (T / 2), 0, 1))
    nz = max(3, int(np.ceil(T / cell)) + 2)
    zc = (np.arange(nz) - (nz - 1) / 2) * cell
    vol = (np.abs(zc)[None, None, :] <= half[:, :, None] + 1e-9) & m2[:, :, None]   # [row(v), col(u), z]
    vol = np.transpose(vol, (1, 0, 2))[:, ::-1, :]                                   # -> [x(u), y(up), z]
    pad = 1
    V, F, _, _ = measure.marching_cubes(np.pad(vol.astype(np.float32), pad), 0.5, spacing=(cell,) * 3)
    V = V + (0.5 - pad) * cell                       # 现在 x∈[0,W*px], y∈[0,H*px]（y 向上）, z∈[0,nz*cell]
    hy = vol.shape[1] * cell
    V[:, 0] -= anchor[0] * px
    V[:, 1] -= hy - anchor[1] * px
    V[:, 2] -= nz * cell / 2
    V, F = clean_mesh(V, F)
    V = taubin_smooth(V, F, 6)
    info = {"name": acc["name"], "pixel_size": px, "scale_source": scale_src, "thickness": T,
            "width": float(wpx * px), "anchor_px": anchor, "grid_cell": cell}
    return V, F, info, assumptions


def triangulate(rays):
    """最小二乘求多条射线的最近点。rays = [(o, d), ...]"""
    A, b = np.zeros((3, 3)), np.zeros(3)
    for o, d in rays:
        M = np.eye(3) - np.outer(d, d)
        A += M
        b += M @ o
    return np.linalg.solve(A + 1e-12 * np.eye(3), b)


def initial_placement(acc: dict, views):
    """配饰放置初值（世界 <- 局部）：返回 {'A': 3x3, 'T': 3, 'normal', 'method', 'depth_locked'} 或 None。

    1) >=2 个 fit 视图有锚点关键点：三角化；2) 否则用部件遮罩质心三角化；
    3) 只有一个视图：屏幕位置定出射线，深度取射线上离 placement.anchor_hint 最近的点（记录假设）；
    4) 都没有：返回 None，部件保留在局部坐标。
    """
    name, kp = acc["name"], acc.get("anchor_keypoint")
    fit = [v for v in views if v.use == "fit"]
    pl = acc.get("placement") or {}
    ax = pl.get("local_axes") or {"x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1]}
    A = np.stack([np.asarray(ax["x"], float), np.asarray(ax["y"], float), np.asarray(ax["z"], float)], 1)
    A /= np.linalg.norm(A, axis=0, keepdims=True)
    if abs(np.linalg.det(A) - 1) > 0.05:
        raise ValueError(f"配饰 {name}: placement.local_axes 必须是右手正交基（det≈1）")
    normal = A[:, 2]
    rays, src = [], None
    if kp:
        rays = [v.camera.pixel_ray(v.keypoints[kp][:2]) for v in fit if kp in v.keypoints]
        src = f"锚点关键点 {kp}"
    if len(rays) < 2:
        rays2 = []
        for v in fit:
            if name in v.part_masks and (v.part_masks[name] == PART_OBSERVED).any():
                ys, xs = np.nonzero(v.part_masks[name] == PART_OBSERVED)
                rays2.append(v.camera.pixel_ray((xs.mean() + 0.5, ys.mean() + 0.5)))
        if len(rays2) > len(rays):
            rays, src = rays2, "部件遮罩质心"
    if len(rays) >= 2:
        return {"A": A, "T": triangulate(rays), "normal": normal, "depth_locked": False,
                "method": f"{len(rays)} 个视图的{src}三角化", "assumptions": []}
    if len(rays) == 1:
        hint = pl.get("anchor_hint")
        if hint is None:
            return None
        o, d = rays[0]
        Tp = o + d * float((np.asarray(hint, float) - o) @ d)
        return {"A": A, "T": Tp, "normal": d, "depth_locked": True,
                "method": f"单视图{src}定屏幕位置 + anchor_hint 定深度",
                "assumptions": [f"配饰 {name}: 只有一张佩戴图，沿视线的深度无法观测，"
                                f"取射线上离 anchor_hint={list(hint)} 最近的点，并在拟合中锁定该方向"]}
    return None


# --------------------------------------------------------------------------------------
# 7. Mitsuba：后端、近正交验证、场景、渲染
# --------------------------------------------------------------------------------------

RUNTIME = {"variant": None, "max_wavefront": 2 ** 26, "backward_per_view": False, "flush_malloc_every": 0,
           "device_log": []}

_VARIANT_OF = {"cuda": "cuda_ad_rgb", "llvm": "llvm_ad_rgb"}


def _device_smoke_test():
    """在当前 variant 上实测：标量 AD + 一次带主可见边界采样的可微渲染（GPU 上会真正初始化 OptiX）。"""
    import mitsuba as mi, drjit as dr
    x = mi.Float([1.0, 2.0])
    dr.enable_grad(x)
    dr.backward(dr.sum(x * x))
    assert abs(float(dr.grad(x)[1]) - 4.0) < 1e-5
    import tempfile
    T = mi.ScalarTransform4f
    with tempfile.TemporaryDirectory() as td:
        fn = os.path.join(td, "quad.ply")
        save_ply(fn, np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float), np.array([[0, 1, 2], [0, 2, 3]]))
        scene = mi.load_dict({
            "type": "scene",
            "integrator": {"type": "direct_projective", "sppc": 0, "sppp": 8, "sppi": 0, "max_depth": 2},
            "sensor": {"type": "perspective", "fov": 40.0,
                       "to_world": T().look_at(origin=[0, 0, 4], target=[0, 0, 0], up=[0, 1, 0]),
                       "film": {"type": "hdrfilm", "width": 16, "height": 16, "pixel_format": "rgb",
                                "rfilter": {"type": "box"}, "sample_border": True}},
            "m": {"type": "ply", "filename": fn, "face_normals": True,
                  "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": 0.0}},
                  "emitter": {"type": "area", "radiance": {"type": "rgb", "value": 1.0}}}})
    p = mi.traverse(scene)
    v0 = dr.unravel(mi.Point3f, mi.Float(p["m.vertex_positions"]))
    t = mi.Float(0.1)
    dr.enable_grad(t)
    p["m.vertex_positions"] = dr.ravel(v0 + mi.Vector3f(1, 0, 0) * t)
    p.update()
    img = mi.render(scene, p, spp=4, seed=0)
    dr.backward(dr.mean(img, axis=None))
    val, g = float(np.array(img).max()), float(dr.grad(t)[0])
    assert np.isfinite(val) and val > 0.5 and np.isfinite(g) and abs(g) > 0, f"测试渲染结果异常: max={val}, grad={g}"


def gpu_info() -> list:
    """用 nvidia-smi 查询显卡（没有该命令时返回空列表；只用于报告）。"""
    import shutil as _sh, subprocess
    if not _sh.which("nvidia-smi"):
        return []
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,driver_version",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        keys = ["index", "name", "memory_total_mib", "memory_used_mib", "driver"]
        return [dict(zip(keys, [c.strip() for c in ln.split(",")])) for ln in out.strip().splitlines() if ln.strip()]
    except Exception:                    # noqa: BLE001
        return []


def select_variant(cfg_or_preference=None) -> str:
    """选择并实测 AD 后端，同时把 cfg["device"] 里的设备相关设置落到运行时 (RUNTIME)。

    传入完整 cfg（推荐）或旧式的 variant 名称列表。失败时给出具体错误与修复提示。
    必须在第一次 import mitsuba / drjit 之前调用，gpu_index 才能生效。
    """
    if isinstance(cfg_or_preference, dict):
        cfg = cfg_or_preference
        dev = cfg.setdefault("device", {})
    else:
        cfg, dev = None, {}
    prefer = dev.get("prefer", "auto")
    if cfg is None and cfg_or_preference is not None:
        order = list(cfg_or_preference)
    elif prefer == "auto":
        order = ["cuda_ad_rgb", "llvm_ad_rgb"]
    elif prefer in _VARIANT_OF:
        order = [_VARIANT_OF[prefer]]
    else:
        raise ValueError("device.prefer 必须是 'auto' / 'cuda' / 'llvm'")
    log = RUNTIME["device_log"] = []
    if dev.get("gpu_index") is not None:
        if "drjit" in sys.modules:
            log.append("警告: drjit 已经被导入，gpu_index 不会生效；请重启内核后在最开始设置")
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(dev["gpu_index"])
            log.append(f"CUDA_VISIBLE_DEVICES={dev['gpu_index']}")
    try:
        import mitsuba as mi
        import drjit as dr
    except ImportError as e:
        raise RuntimeError(f"无法导入 Mitsuba/Dr.Jit: {e}\n修复: pip install -r requirements.txt，"
                           f"并确认 Notebook 使用的是装了依赖的那个内核。") from e
    errors, chosen = {}, None
    for var in order:
        if var not in mi.variants():
            errors[var] = "此 Mitsuba 构建不包含该 variant"
            continue
        try:
            mi.set_variant(var)
            if var.startswith("cuda") and dev.get("launch_blocking"):
                dr.set_flag(dr.JitFlag.LaunchBlocking, True)
            _device_smoke_test()
            chosen = var
            break
        except Exception as e:           # noqa: BLE001
            errors[var] = f"{type(e).__name__}: {str(e).strip()[:300]}"
            log.append(f"{var} 不可用 -> {errors[var]}")
    if chosen is None:
        hint = ("\n修复提示:\n"
                "  * cuda_ad_rgb 需要 NVIDIA 显卡、较新的驱动 (>= 535，自带 OptiX 7.x/8.x) 。先确认 `nvidia-smi` 能正常输出；"
                "容器里要用 --gpus all 并挂载驱动库（libnvoptix.so.1、libnvidia-rtcore.so）。"
                "没有 GPU 时把 device.prefer 设为 'auto' 或 'llvm'。\n"
                "  * llvm_ad_rgb 需要系统里能找到 LLVM 动态库（libLLVM.so / LLVM-C.dll）。Linux: `apt install llvm`"
                " 或 `conda install llvmdev`；macOS: `brew install llvm`；也可设置环境变量 DRJIT_LIBLLVM_PATH 指向该库。\n"
                "  * scalar_* variant 不支持自动微分，不能用于本流程。")
        raise RuntimeError("没有可用的 Mitsuba AD 后端。\n" +
                           "\n".join(f"  - {k}: {v}" for k, v in errors.items()) + hint)
    on_gpu = chosen.startswith("cuda")
    if not on_gpu and dev.get("llvm_threads"):
        dr.set_thread_count(int(dev["llvm_threads"]))
    bpv, fme = dev.get("backward_per_view", "auto"), dev.get("flush_malloc_every", "auto")
    RUNTIME.update({"variant": chosen, "on_gpu": on_gpu,
                    "max_wavefront": int(dev.get("max_wavefront", 2 ** 26)),
                    "backward_per_view": on_gpu if bpv == "auto" else bool(bpv),
                    "flush_malloc_every": (10 if on_gpu else 0) if fme == "auto" else int(fme)})
    if cfg is not None and on_gpu and dev.get("gpu_preset"):
        k = int(dev.get("gpu_spp_scale", 4))
        for key in ("spp_train", "sppp", "spp_eval"):
            cfg["render"][key] *= k
        log.append(f"gpu_preset: spp_train/sppp/spp_eval 乘以 {k} -> {cfg['render']}")
    log.append(f"使用 {chosen}; backward_per_view={RUNTIME['backward_per_view']}, "
               f"max_wavefront={RUNTIME['max_wavefront']}, flush_malloc_every={RUNTIME['flush_malloc_every']}")
    return chosen


def versions() -> dict:
    import mitsuba as mi, drjit as dr, scipy, skimage, trimesh, matplotlib, PIL
    import drjit as _dr
    out = {"gpus": gpu_info(), "llvm_threads": _dr.thread_count() if not RUNTIME.get("on_gpu") else None,
           "python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
           "cpu_count": os.cpu_count(), "mitsuba": mi.__version__, "drjit": dr.__version__,
           "variant": mi.variant(), "numpy": np.__version__, "scipy": scipy.__version__,
           "scikit-image": skimage.__version__, "trimesh": trimesh.__version__,
           "matplotlib": matplotlib.__version__, "pillow": PIL.__version__}
    try:
        import cholespy
        from importlib.metadata import version
        out["cholespy"] = version("cholespy")
    except Exception as e:               # noqa: BLE001
        out["cholespy"] = f"不可用: {e}"
    return out


def near_ortho_deviation(cam: Camera, cam_ad: Camera, points) -> dict:
    """真正正交与近正交投影在诊断点上的像素偏差。"""
    a, _ = cam.project(points)
    b, _ = cam_ad.project(points)
    dev = np.linalg.norm(a - b, axis=1)
    b32, _ = cam_ad.project(points, np.float32)
    return {"max_px": float(dev.max()), "p50_px": float(np.percentile(dev, 50)),
            "p95_px": float(np.percentile(dev, 95)), "p99_px": float(np.percentile(dev, 99)),
            "float32_err_px": float(np.abs(b32.astype(np.float64) - b).max()),
            "distance": cam_ad.distance, "fov_y_deg": cam_ad.fov_y_deg}


def setup_ad_cameras(views, points, cfg) -> list:
    """为每个视图确定 AD 相机。正交视图 -> 近正交透视；偏差超阈值时先加大距离并复测数值稳定性，
    仍超限则 ad_enabled=False（该视图不做 AD 拟合，粗模保留）。返回逐视图报告。"""
    c = cfg["near_ortho"]
    rep = []
    for v in views:
        cam = v.camera
        if cam.projection == "perspective":
            v.ad_camera, v.ad_enabled = cam, True
            rep.append({"id": v.id, "projection": "perspective", "ad_enabled": True,
                        "note": "清单相机本身是透视，直接用于求导"})
            continue
        thr = c["max_dev_frac"] * cam.height
        D = c["distance_factor"] * cam.ortho_height
        tried = []
        while True:
            ad = cam.near_ortho(D)
            dv = near_ortho_deviation(cam, ad, points)
            stable = dv["float32_err_px"] <= c["max_float32_err_px"] and ad.fov_y_deg >= c["min_fov_deg"]
            tried.append({**dv, "stable": bool(stable)})
            if dv["max_px"] <= thr and stable:
                ok = True
                break
            if not stable or D * 2 > c["max_distance_factor"] * cam.ortho_height:
                ok = False
                break
            D *= 2
        v.ad_camera, v.ad_enabled = ad, ok
        r = {"id": v.id, "projection": "orthographic", "threshold_px": thr, "ad_enabled": ok,
             **tried[-1], "attempts": len(tried)}
        if not ok:
            r["note"] = "近正交偏差超限或数值不稳定：该视图停止 AD 拟合，仅保留粗模约束"
            v.notes.append(r["note"])
        rep.append(r)
    return rep


class SceneBundle:
    """一组带平涂发光色的网格 + Mitsuba 场景。

    轮廓代理：黑背景上的发光三角网格（area emitter，辐亮度 = 平涂色，BSDF 为黑色漫反射）。
    通道编码：R = 所有部件（整体轮廓）；G / B = 第 1 / 2 个配饰的**可见**像素（遮挡由渲染器处理）。
    """

    def __init__(self, parts, workdir, sppp=16, clip_radius=3.0):
        import mitsuba as mi
        self.mi = mi
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.clip_radius = clip_radius
        self.names = [p["name"] for p in parts]
        d = {"type": "scene",
             "integrator": {"type": "direct_projective", "sppc": 0, "sppp": int(sppp), "sppi": 0,
                            "max_depth": 2}}
        for p in parts:
            fn = self.workdir / f"_scene_{p['name']}.ply"
            save_ply(fn, p["V"], p["F"])
            d[p["name"]] = {"type": "ply", "filename": str(fn), "face_normals": True,
                            "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": 0.0}},
                            "emitter": {"type": "area",
                                        "radiance": {"type": "rgb", "value": [float(c) for c in p["rgb"]]}}}
        self.scene = mi.load_dict(d)
        self.params = mi.traverse(self.scene)
        self._sensors = {}
        self.eval_integrator = mi.load_dict({"type": "path", "max_depth": 1})

    def key(self, name):
        return f"{name}.vertex_positions"

    def describe_vertex_params(self):
        """通过 mi.traverse() 发现实际的顶点参数并检查形状、类型和标志。"""
        mi = self.mi
        out = []
        for n in self.names:
            k = self.key(n)
            if k not in self.params:
                raise RuntimeError(f"场景参数中找不到 {k}；现有键: {list(self.params.keys())}")
            val = self.params[k]
            fl = int(self.params.flags(k))
            nv = len(val) // 3
            nf = len(self.params[f"{n}.faces"]) // 3
            out.append({"key": k, "type": type(val).__name__, "len": len(val), "vertices": nv, "faces": nf,
                        "differentiable": not bool(fl & mi.ParamFlags.NonDifferentiable.value),
                        "discontinuous": bool(fl & mi.ParamFlags.Discontinuous.value)})
            if len(val) % 3 or not out[-1]["differentiable"] or not out[-1]["discontinuous"]:
                raise RuntimeError(f"顶点参数 {k} 不符合预期: {out[-1]}")
        return out

    def sensor(self, cam: Camera):
        k = id(cam)
        if k not in self._sensors:
            self._sensors[k] = (cam, self.mi.load_dict(cam.mitsuba_sensor(self.clip_radius)))
        return self._sensors[k][1]

    def render_np(self, cam: Camera, spp=32, seed=0):
        """不求导的独立评估渲染（path, max_depth=1：只看直接可见的发光）。返回 (H,W,3) numpy。"""
        import drjit as dr
        # 波前 = 像素数 × spp。超过 RUNTIME["max_wavefront"] 时分多遍渲染再平均，控制（显）存峰值。
        px = cam.width * cam.height
        per = max(1, min(int(spp), RUNTIME["max_wavefront"] // px))
        passes = int(np.ceil(spp / per))
        acc = None
        with dr.suspend_grad():
            for i in range(passes):
                img = np.array(self.mi.render(self.scene, sensor=self.sensor(cam), integrator=self.eval_integrator,
                                              spp=per, seed=int(seed) + 7919 * i), dtype=np.float32)
                acc = img if acc is None else acc + img
        return acc / passes

    def set_vertices_np(self, name, V):
        self.params[self.key(name)] = self.mi.Float(np.asarray(V, np.float32).ravel())
        self.params.update()

    def vertices_np(self, name):
        return np.array(self.params[self.key(name)], dtype=np.float64).reshape(-1, 3)


ACC_COLORS = [(1.0, 1.0, 0.0), (1.0, 0.0, 1.0)]
BODY_COLOR = (1.0, 0.0, 0.0)


def make_parts(body, accessories_world):
    """body=(V,F)；accessories_world=[(name,V,F), ...] -> SceneBundle 的 parts 列表。"""
    if len(accessories_world) > len(ACC_COLORS):
        raise ValueError("平涂色通道编码一次最多支持 2 个配饰；更多配饰请分批拟合")
    parts = [{"name": "body", "V": body[0], "F": body[1], "rgb": BODY_COLOR}]
    for i, (n, V, F) in enumerate(accessories_world):
        parts.append({"name": n, "V": V, "F": F, "rgb": ACC_COLORS[i]})
    return parts


# --------------------------------------------------------------------------------------
# 8. 评估
# --------------------------------------------------------------------------------------

def evaluate_model(bundle: SceneBundle, views, cfg, acc_names=(), anchors_world=None, acc_kp=None):
    """用清单声明的相机（正交视图用**真正的正交**传感器）、固定阈值与采样配置评估。
    返回 (逐视图指标 list, {id: 渲染图})。"""
    thr, spp, seed = cfg["mask_threshold"], cfg["render"]["spp_eval"], cfg["render"]["eval_seed"]
    rows, imgs = [], {}
    for v in views:
        img = bundle.render_np(v.camera, spp, seed)
        imgs[v.id] = img
        pred, ref = img[..., 0] > thr, v.mask > thr
        row = {"id": v.id, "use": v.use, "iou": mask_iou(pred, ref),
               "contour_dist_px": contour_distance(pred, ref)}
        for i, n in enumerate(acc_names):
            if n in v.part_masks:
                t = v.part_masks[n]
                row[f"part_iou_{n}"] = mask_iou(img[..., 1 + i] > thr, t == PART_OBSERVED, t != PART_UNKNOWN)
            if anchors_world and acc_kp and acc_kp.get(n) in v.keypoints and n in anchors_world:
                uv, _ = v.camera.project(anchors_world[n])
                row[f"anchor_err_px_{n}"] = float(np.linalg.norm(uv[0] - np.asarray(v.keypoints[acc_kp[n]][:2])))
        rows.append(row)
    return rows, imgs


def summarize(rows):
    out = {}
    for use in ("fit", "holdout"):
        sel = [r for r in rows if r["use"] == use]
        if not sel:
            continue
        keys = sorted({k for r in sel for k in r if k not in ("id", "use")})
        out[use] = {k: float(np.mean([r[k] for r in sel if k in r])) for k in keys}
    return out


# --------------------------------------------------------------------------------------
# 9. 拟合器
# --------------------------------------------------------------------------------------

def _f(x) -> float:
    return float(np.array(x).ravel()[0])


class StageAbort(Exception):
    pass


class Fitter:
    """由整体到局部的 Mitsuba 拟合。训练损失与反传路径全程是 Dr.Jit 张量；
    NumPy 只用于读入参考图、独立评估与导出。只接受 use == 'fit' 的视图。"""

    def __init__(self, cfg, views, body, accessories, workdir, voxel, log=print):
        import mitsuba as mi, drjit as dr
        self.mi, self.dr = mi, dr
        self.cfg, self.log, self.workdir, self.voxel = cfg, log, Path(workdir), float(voxel)
        bad = [v.id for v in views if v.use != "fit"]
        if bad:
            raise AssertionError(f"Fitter 只能接收 fit 视图，收到留出视图: {bad}")
        self.views = [v for v in views if v.ad_enabled]
        self.skipped_views = [v.id for v in views if not v.ad_enabled]
        if not self.views:
            raise RuntimeError("没有可用于 AD 拟合的视图")
        self.used_view_ids = [v.id for v in self.views]
        self.body = (np.asarray(body[0], float), np.asarray(body[1], np.int64))
        # 配饰: {'name','V_local','F','A'(3x3),'T'(3),'normal','depth_locked','anchor_keypoint'}
        self.acc = [dict(a) for a in accessories]
        self.center = self.body[0].mean(0)
        self.rows = []
        self.step = 0
        self.var = {}
        self.depth = {}                 # view id -> 线条先验用的射线与像素对（set_depth_line_prior 填）
        self._reset_globals()
        self._view_weights()
        self._build()

    # ---------------- 构建 ----------------
    def _reset_globals(self):
        mi = self.mi
        self.var["g_logs"] = mi.Vector3f(0, 0, 0)
        self.var["g_t"] = mi.Vector3f(0, 0, 0)
        for a in self.acc:
            self.var[f"{a['name']}_t"] = mi.Vector3f(0, 0, 0)
            self.var[f"{a['name']}_r"] = mi.Vector3f(0, 0, 0)
            self.var[f"{a['name']}_logs"] = mi.Float(0.0)

    def _view_weights(self):
        w = {v.id: v.confidence for v in self.views}
        self.merged_pairs = []
        if self.cfg["merge_opposite_ortho_weights"]:
            for a, b in opposite_ortho_pairs(self.views):
                # 正/背外轮廓是同一投影方向的约束：两张图各取一半权重
                w[a.id] *= 0.5
                w[b.id] *= 0.5
                self.merged_pairs.append([a.id, b.id])
        s = sum(w.values())
        self.vw = {k: x / s for k, x in w.items()}

    def _acc_world_np(self, a):
        return a["V_local"] @ a["A"].T + a["T"]

    def _build(self):
        """(重)建场景、参考张量。拓扑变化（重新网格化）后必须调用。"""
        mi, dr = self.mi, self.dr
        parts = make_parts(self.body, [(a["name"], self._acc_world_np(a), a["F"]) for a in self.acc])
        self.bundle = SceneBundle(parts, self.workdir, sppp=self.cfg["render"]["sppp"])
        self.param_report = self.bundle.describe_vertex_params()
        self.V0 = {"body": mi.Float(self.body[0].astype(np.float32).ravel())}
        for a in self.acc:
            a["_Vl"] = mi.Point3f(*[mi.Float(a["V_local"][:, i].astype(np.float32)) for i in range(3)])
        self.ref = {}
        for v in self.views:
            r = {"sil": mi.TensorXf(v.mask.astype(np.float32)), "parts": {}}
            for i, a in enumerate(self.acc):
                if a["name"] in v.part_masks:
                    t = v.part_masks[a["name"]]
                    r["parts"][a["name"]] = (1 + i, mi.TensorXf((t == PART_OBSERVED).astype(np.float32)),
                                             mi.TensorXf((t != PART_UNKNOWN).astype(np.float32)))
            self.ref[v.id] = r
        self.ls = None
        self.n0_faces = None

    # ---------------- 可微几何 ----------------
    def _get(self, k):
        return self.opt[k] if (self.opt is not None and k in self.opt) else self.var[k]

    def _global(self, P):
        mi, dr = self.mi, self.dr
        c = mi.Point3f(*[float(x) for x in self.center])
        return c + (P - c) * dr.exp(self._get("g_logs")) + self._get("g_t")

    def _rot(self, r, P):
        dr, mi = self.dr, self.mi
        sx, cx, sy, cy, sz, cz = dr.sin(r.x), dr.cos(r.x), dr.sin(r.y), dr.cos(r.y), dr.sin(r.z), dr.cos(r.z)
        x, y, z = P.x, cx * P.y - sx * P.z, sx * P.y + cx * P.z          # Rx
        x, y, z = cy * x + sy * z, y, -sy * x + cy * z                    # Ry
        x, y, z = cz * x - sz * y, sz * x + cz * y, z                     # Rz
        return mi.Vector3f(x, y, z)

    def _body_vertices(self):
        mi, dr = self.mi, self.dr
        if self.opt is not None and "u" in self.opt:
            v = dr.unravel(mi.Point3f, self.ls.from_differential(self.opt["u"]))
            v0 = dr.unravel(mi.Point3f, self.V0["body"])
            d = v - v0
            n = dr.norm(d)
            # 前向硬限幅：位移模长不超过 max_disp（不重置优化器状态）
            d = d * dr.minimum(1.0, self.max_disp / dr.maximum(n, 1e-9))
            v = v0 + d
            self._disp = d
        else:
            v = dr.unravel(mi.Point3f, self.V0["body"])
            self._disp = None
        return self._global(v)

    def _acc_anchor(self, a):
        mi = self.mi
        T = mi.Point3f(*[float(x) for x in a["T"]]) + self._get(f"{a['name']}_t")
        return T

    def _acc_vertices(self, a):
        mi, dr = self.mi, self.dr
        A = a["A"]
        L = a["_Vl"]
        q = mi.Vector3f(*[float(A[i, 0]) * L.x + float(A[i, 1]) * L.y + float(A[i, 2]) * L.z for i in range(3)])
        q = self._rot(self._get(f"{a['name']}_r"), q) * dr.exp(self._get(f"{a['name']}_logs"))
        return self._global(self._acc_anchor(a) + q)

    def _project_dr(self, cam: Camera, P):
        """与 Camera.project 相同的透视投影公式（Dr.Jit 版，用于关键点重投影损失）。"""
        mi = self.mi
        d, f, r, u = cam.basis()
        o = cam.origin()
        q = P - mi.Point3f(*[float(x) for x in o])
        dot = lambda a: q.x * float(a[0]) + q.y * float(a[1]) + q.z * float(a[2])
        s = (cam.height / 2) / np.tan(np.radians(cam.fov_y_deg) / 2)
        z = dot(f)
        return (cam.width / 2 + cam.center_offset_px[0] + s * dot(r) / z,
                cam.height / 2 + cam.center_offset_px[1] - s * dot(u) / z)

    def _write_params(self):
        """步骤 1+2：由潜变量算顶点 -> 写回 Mitsuba 参数 -> params.update() 更新场景。"""
        dr = self.dr
        p = self.bundle.params
        p[self.bundle.key("body")] = dr.ravel(self._body_vertices())
        for a in self.acc:
            p[self.bundle.key(a["name"])] = dr.ravel(self._acc_vertices(a))
        p.update()

    # ---------------- 损失 ----------------
    def _image_terms(self, img, ref, enabled):
        dr = self.dr
        t = {}
        R = dr.minimum(img[:, :, 0], 1.0)
        sil = ref["sil"]
        if "l1" in enabled:
            t["l1"] = dr.mean(dr.abs(R - sil), axis=None)
        if "soft_iou" in enabled:
            inter = dr.sum(R * sil, axis=None)
            union = dr.sum(R + sil - R * sil, axis=None)
            t["soft_iou"] = 1.0 - inter / (union + 1e-6)
        if "part" in enabled:
            for name, (ch, obs, valid) in ref["parts"].items():
                G = dr.minimum(img[:, :, ch], 1.0)
                lp = dr.sum(dr.abs(G - obs) * valid, axis=None) / dr.maximum(dr.sum(valid, axis=None), 1.0)
                t["part"] = t["part"] + lp if "part" in t else lp
        return t

    def _loss(self, seed, enabled, only_view=None, with_reg=True):
        """步骤 3：逐视图可微渲染并累加损失（Dr.Jit）。返回 (total, {term: 值})。
        only_view=i 时只算第 i 个视图的图像项（逐视图反传用）；with_reg 控制是否加上与视图无关的先验/正则。"""
        mi, dr = self.mi, self.dr
        w = self.cfg["weights"]
        terms = {}

        def add(k, val):
            terms[k] = terms[k] + val if k in terms else val

        for vi, v in enumerate(self.views):
            if only_view is not None and vi != only_view:
                continue
            img = mi.render(self.bundle.scene, self.bundle.params, sensor=self.bundle.sensor(v.ad_camera),
                            spp=self.cfg["render"]["spp_train"], seed=int(seed * 131 + vi))
            for k, val in self._image_terms(img, self.ref[v.id], enabled).items():
                add(k, self.vw[v.id] * val)
            if "depth_line" in enabled and v.id in self.depth:
                add("depth_line", self.vw[v.id] * depth_line_loss(mi, dr, self.bundle.scene, self.depth[v.id]))
            if "keypoint" in enabled:
                for a in self.acc:
                    kp = a.get("anchor_keypoint")
                    if kp and kp in v.keypoints:
                        uu, vv = self._project_dr(v.ad_camera, self._global(self._acc_anchor(a)))
                        e2 = (dr.square(uu - float(v.keypoints[kp][0])) +
                              dr.square(vv - float(v.keypoints[kp][1]))) / float(v.camera.height) ** 2
                        add("keypoint", self.vw[v.id] * dr.sum(e2))
        if "placement_depth_prior" in enabled and with_reg:
            for a in self.acc:
                n = a["normal"]
                t = self._get(f"{a['name']}_t")
                dn = t.x * float(n[0]) + t.y * float(n[1]) + t.z * float(n[2])
                scale = 200.0 if a.get("depth_locked") else 1.0     # 单视图定深：近似锁死法线方向
                add("placement_depth_prior", scale * dr.sum(dr.square(dn / self.voxel)))
        if "displacement" in enabled and with_reg and self._disp is not None:
            add("displacement", dr.mean(dr.squared_norm(self._disp)) / self.voxel ** 2)
        total = None
        for k, val in terms.items():
            total = w[k] * val if total is None else total + w[k] * val
        return total, terms

    def eval_train_loss(self, enabled):
        """与训练分离的独立评估：只在 fit 视图上，固定种子、较高采样、不求导（NumPy）。"""
        w = self.cfg["weights"]
        tot = 0.0
        for v in self.views:
            img = self.bundle.render_np(v.ad_camera, self.cfg["render"]["spp_eval"], self.cfg["render"]["eval_seed"])
            R = np.minimum(img[..., 0], 1.0)
            s = v.mask
            if "l1" in enabled:
                tot += self.vw[v.id] * w["l1"] * float(np.abs(R - s).mean())
            if "soft_iou" in enabled:
                tot += self.vw[v.id] * w["soft_iou"] * float(1 - (R * s).sum() / ((R + s - R * s).sum() + 1e-6))
            if "part" in enabled:
                for i, a in enumerate(self.acc):
                    if a["name"] in v.part_masks:
                        t = v.part_masks[a["name"]]
                        valid = t != PART_UNKNOWN
                        G = np.minimum(img[..., 1 + i], 1.0)
                        tot += self.vw[v.id] * w["part"] * float(
                            (np.abs(G - (t == PART_OBSERVED)) * valid).sum() / max(valid.sum(), 1))
            if "depth_line" in enabled and v.id in self.depth:
                with self.dr.suspend_grad():
                    tot += self.vw[v.id] * w["depth_line"] * _f(
                        depth_line_loss(self.mi, self.dr, self.bundle.scene, self.depth[v.id]))
        return tot

    # ---------------- 线条先验 ----------------
    def set_depth_line_prior(self, view_id, line, tau_px: float = 3.0, stride: int = 1, dilate_px: int = 1):
        """给一个 fit 视图登记"深度只在线条处不连续"的先验。line: (H,W) bool 线条图（extract_lines 的输出）。
        返回像素对数量。只有 cfg["weights"]["depth_line"] > 0 时才真正进入损失（细化阶段）。"""
        v = {x.id: x for x in self.views}[view_id]
        self.depth[view_id] = depth_line_pairs(self.mi, v, line, self.voxel, tau_px, stride, dilate_px)
        return self.depth[view_id]["n_pairs"]

    def depth_jump_stats(self):
        """当前网格在各登记视图里：不隔线的相邻像素对中，深度差超过容差的比例与平均超出量（体素）。"""
        out = {}
        for vid, d in self.depth.items():
            with self.dr.suspend_grad():
                e = np.array(depth_line_loss(self.mi, self.dr, self.bundle.scene, d, per_pair=True))
            out[vid] = {"pairs": int(d["n_pairs"]), "jump_fraction": round(float((e > 0).mean()), 5),
                        "mean_excess_voxels": round(float(e.mean()), 5)}
        return out

    # ---------------- 网格健康检查 ----------------
    def _mesh_health(self, V=None):
        V = self.bundle.vertices_np("body") if V is None else V
        F = self.body[1]
        rep = {"finite": bool(np.isfinite(V).all())}
        if not rep["finite"]:
            return rep
        n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        ar = 0.5 * np.linalg.norm(n, axis=1)
        if self.n0_faces is None:
            self.n0_faces, self.a0_med = n, float(np.median(ar))
            self._nbr = None
        rep["degenerate_frac"] = float((ar < 1e-4 * self.a0_med).mean())
        rep["flipped_frac"] = float((np.einsum("ij,ij->i", n, self.n0_faces) < 0).mean())
        disp = np.linalg.norm(V - self.body[0], axis=1)
        rep["max_disp"] = float(disp.max())
        # 孤立异常：某顶点位移远大于其邻居的平均位移
        if self._nbr is None:
            import scipy.sparse as sp
            e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
            A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V), len(V))).tocsr()
            A = ((A + A.T) > 0).astype(float)
            self._nbr = sp.diags(1.0 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
        rep["isolated_outliers"] = int(((disp - self._nbr @ disp) > 0.75 * self.voxel).sum())
        return rep

    # ---------------- 阶段循环 ----------------
    def run_stage(self, name, keys, lrs, iters, enabled, bounds=None, refine=False):
        """通用阶段循环。每轮顺序：
           1) 由优化变量计算顶点  2) 写回 Mitsuba 参数并 params.update()（场景更新）
           3) 渲染 fit 视图       4) 损失 -> dr.backward 反传   5) 检查梯度后 opt.step()
           6) 把变量投影回允许范围；每 eval_every 步做独立评估并保存最佳有效检查点。"""
        mi, dr = self.mi, self.dr
        cfg = self.cfg
        if iters <= 0 or not keys:
            self.log(f"[{name}] 跳过（iters={iters}, 参数={keys}）")
            return {"stage": name, "status": "skipped"}
        enabled = set(enabled)
        if not self.acc or not any(self.ref[v.id]["parts"] for v in self.views):
            enabled.discard("part")
        if not any(a.get("anchor_keypoint") and any(a["anchor_keypoint"] in v.keypoints for v in self.views)
                   for a in self.acc):
            enabled.discard("keypoint")
        if not self.acc:
            enabled.discard("placement_depth_prior")
        if not self.depth or cfg["weights"].get("depth_line", 0.0) <= 0:
            enabled.discard("depth_line")
        self.opt = mi.ad.Adam(lr=1e-3)
        for k in keys:
            self.opt[k] = self.var[k]
        self.opt.set_learning_rate(lrs)
        snapshot = lambda: {k: np.array(self.opt[k]) for k in keys}
        self._write_params()
        best = {"loss": self.eval_train_loss(enabled), "state": snapshot(), "step": self.step}
        first_eval = best["loss"]
        self.log(f"[{name}] 启用损失项 {sorted(enabled)}；参数 {keys}；起始独立训练损失 {first_eval:.5f}")
        status, zero_run, t0 = "ok", 0, time.time()
        try:
            for it in range(iters):
                seed = self.step + cfg["seed"] * 1000
                if RUNTIME["backward_per_view"]:
                    # 逐视图：每个视图各自 写参数 -> 渲染 -> 反传，梯度在优化变量上累加；
                    # AD 图和波前只有一个视图那么大（省显存），数学上与一次性反传等价。
                    lv, terms = 0.0, {}
                    for vi in range(len(self.views)):
                        self._write_params()                                # 1) + 2)
                        tot_v, t_v = self._loss(seed, enabled, only_view=vi,
                                                with_reg=(vi == len(self.views) - 1))    # 3)
                        dr.backward(tot_v)                                  # 4)
                        lv += _f(tot_v)
                        for k, val in t_v.items():
                            terms[k] = terms.get(k, 0.0) + _f(val)
                        del tot_v, t_v
                    total = lv
                else:
                    self._write_params()                                    # 1) + 2)
                    total, terms = self._loss(seed, enabled)                # 3)
                    dr.backward(total)                                      # 4)
                gn2 = 0.0
                for k in keys:
                    g = np.array(dr.grad(self.opt[k]))
                    if not np.isfinite(g).all():
                        raise StageAbort(f"参数 {k} 的梯度出现 NaN/Inf")
                    gn2 += float((g.astype(np.float64) ** 2).sum())
                lv = _f(total)
                if not np.isfinite(lv):
                    raise StageAbort("损失为 NaN/Inf")
                zero_run = zero_run + 1 if gn2 == 0.0 else 0
                if zero_run >= cfg["zero_grad_patience"]:
                    raise StageAbort(f"梯度连续 {zero_run} 步为零（轮廓边界采样没有命中？）")
                self.opt.step()                                             # 5)
                fme = RUNTIME["flush_malloc_every"]
                if fme and (it + 1) % fme == 0:
                    dr.flush_malloc_cache()
                if bounds:                                                  # 6)
                    for k, b in bounds.items():
                        if k in self.opt and float(np.abs(np.array(self.opt[k])).max()) > b:
                            self.opt[k] = dr.clip(self.opt[k], -b, b)
                row = {"step": self.step, "stage": name, "total": lv, "grad_norm": gn2 ** 0.5}
                for k, val in terms.items():
                    row[k] = _f(val)
                if (it + 1) % cfg["eval_every"] == 0 or it == iters - 1:
                    self._write_params()
                    health = self._mesh_health() if refine else {"finite": True}
                    if not health["finite"]:
                        raise StageAbort("顶点出现非有限坐标")
                    if refine:
                        row.update({f"mesh_{k}": v for k, v in health.items() if k != "finite"})
                        rc = cfg["stages"]["refine"]
                        if health["flipped_frac"] > rc["max_flipped_frac"]:
                            raise StageAbort(f"翻面比例 {health['flipped_frac']:.3f} 超限")
                        if health["degenerate_frac"] > rc["max_degenerate_frac"]:
                            raise StageAbort(f"退化面比例 {health['degenerate_frac']:.3f} 超限")
                    ev = self.eval_train_loss(enabled)
                    row["eval_train_loss"] = ev
                    if ev < best["loss"]:
                        best = {"loss": ev, "state": snapshot(), "step": self.step}
                    self.log(f"[{name}] it {it + 1:3d}/{iters}  loss {lv:.5f}  |grad| {gn2 ** 0.5:.3e}  "
                             f"独立训练损失 {ev:.5f}  (最佳 {best['loss']:.5f} @ {best['step']})")
                self.rows.append(row)
                self.step += 1
        except StageAbort as e:
            status = f"aborted: {e}"
            self.log(f"[{name}] 诊断并停止该阶段: {e} —— 回退到最佳有效检查点 (step {best['step']})")
        # 恢复最佳检查点并固化
        for k in keys:
            arr = best["state"][k].ravel()
            self.var[k] = mi.Float(arr) if isinstance(self.var[k], mi.Float) else mi.Vector3f(*map(float, arr))
        self.opt = None
        self._write_params()
        info = {"stage": name, "status": status, "iters_run": sum(r["stage"] == name for r in self.rows),
                "eval_train_loss_start": first_eval, "eval_train_loss_best": best["loss"],
                "best_step": best["step"], "enabled_terms": sorted(enabled), "seconds": time.time() - t0,
                "params": {k: np.round(best["state"][k].ravel(), 5).tolist() for k in keys if k != "u"}}
        return info

    # ---------------- 三个阶段 ----------------
    def stage_global(self):
        c = self.cfg["stages"]["global"]
        info = self.run_stage("global", ["g_logs", "g_t"], {"g_logs": c["lr_scale"], "g_t": c["lr_trans"]},
                              c["iters"], ["l1", "soft_iou", "part", "keypoint"],
                              bounds={"g_logs": c["max_log_scale"], "g_t": c["max_trans"]})
        self.bake_global()
        return info

    def stage_parts(self):
        c = self.cfg["stages"]["parts"]
        if not self.acc:
            return {"stage": "parts", "status": "skipped (没有已放置的配饰)"}
        keys, lrs, bounds = [], {}, {}
        for a in self.acc:
            n = a["name"]
            keys += [f"{n}_t", f"{n}_r"]
            lrs.update({f"{n}_t": c["lr_trans"], f"{n}_r": c["lr_rot"]})
            bounds.update({f"{n}_t": c["max_trans"], f"{n}_r": c["max_rot_rad"]})
            if c["fit_scale"]:
                keys.append(f"{n}_logs")
                lrs[f"{n}_logs"] = c["lr_scale"]
                bounds[f"{n}_logs"] = c["max_log_scale"]
        info = self.run_stage("parts", keys, lrs, c["iters"],
                              ["l1", "soft_iou", "part", "keypoint", "placement_depth_prior"], bounds=bounds)
        self.bake_parts()
        return info

    def stage_refine(self):
        """小幅网格细化：按官方 shape_optimization 教程用 mi.ad.LargeSteps 的微分坐标作潜变量。"""
        mi, dr = self.mi, self.dr
        c = self.cfg["stages"]["refine"]
        if c["iters"] <= 0:
            return {"stage": "refine", "status": "skipped"}
        p = self.bundle.params
        self.ls = mi.ad.LargeSteps(p[self.bundle.key("body")], p["body.faces"], c["lambda"])
        self.var["u"] = self.ls.to_differential(self.V0["body"])
        self.max_disp = float(c["max_displacement_voxels"] * self.voxel)
        self.n0_faces = None
        info = self.run_stage("refine", ["u"], {"u": c["lr"]}, c["iters"],
                              ["l1", "soft_iou", "part", "displacement", "depth_line"], refine=True)
        # 固化：把限幅后的顶点写成新的基准
        self.opt = mi.ad.Adam(lr=1e-3); self.opt["u"] = self.var["u"]
        V = np.array(dr.ravel(self._body_vertices()), dtype=np.float64).reshape(-1, 3)
        self.opt = None
        info["final_health"] = self._mesh_health(V)
        info["max_displacement_allowed"] = self.max_disp
        self.body = (V, self.body[1])
        del self.var["u"]
        self.ls = None
        self.V0["body"] = mi.Float(V.astype(np.float32).ravel())
        self._disp = None
        self._write_params()
        return info

    # ---------------- 固化 / 重新网格化 ----------------
    def global_matrix(self):
        s = np.exp(np.array(self.var["g_logs"], dtype=np.float64).ravel())
        t = np.array(self.var["g_t"], dtype=np.float64).ravel()
        M = np.eye(4)
        M[:3, :3] = np.diag(s)
        M[:3, 3] = self.center - s * self.center + t
        return M

    def bake_global(self):
        """把整体变换固化进 body 顶点与配饰放置，然后把整体参数归零。"""
        M = self.global_matrix()
        self.body = (self.body[0] @ M[:3, :3].T + M[:3, 3], self.body[1])
        for a in self.acc:
            a["A"] = M[:3, :3] @ a["A"]
            a["T"] = M[:3, :3] @ a["T"] + M[:3, 3]
        self.center = self.body[0].mean(0)
        self.var["g_logs"], self.var["g_t"] = self.mi.Vector3f(0, 0, 0), self.mi.Vector3f(0, 0, 0)
        self.V0["body"] = self.mi.Float(self.body[0].astype(np.float32).ravel())
        self._write_params()

    def bake_parts(self):
        mi = self.mi
        for a in self.acc:
            n = a["name"]
            r = np.array(self.var[f"{n}_r"], dtype=np.float64).ravel()
            t = np.array(self.var[f"{n}_t"], dtype=np.float64).ravel()
            s = float(np.exp(np.array(self.var[f"{n}_logs"]).ravel()[0]))
            cx, sx, cy, sy, cz, sz = np.cos(r[0]), np.sin(r[0]), np.cos(r[1]), np.sin(r[1]), np.cos(r[2]), np.sin(r[2])
            Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
            Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
            Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
            a["A"] = (Rz @ Ry @ Rx) @ a["A"] * s
            a["T"] = a["T"] + t
            self.var[f"{n}_t"], self.var[f"{n}_r"] = mi.Vector3f(0, 0, 0), mi.Vector3f(0, 0, 0)
            self.var[f"{n}_logs"] = mi.Float(0.0)
        self._write_params()

    def remesh_boundary(self, subdivide=0):
        """阶段边界：清理（可选细分）body 网格。拓扑若变化则重建映射、场景和优化器状态。"""
        import trimesh
        V, F = clean_mesh(*self.body)
        for _ in range(int(subdivide)):
            V, F = trimesh.remesh.subdivide(V, F)
            V, F = clean_mesh(V, F)
        changed = (len(V) != len(self.body[0])) or (len(F) != len(self.body[1])) or not np.array_equal(F, self.body[1])
        rep = validate_mesh(V, F, "body@remesh")
        self.body = (V, F)
        if changed:
            self._build()                      # 新 PLY、新场景、新参数、新参考张量；优化器在下个阶段新建
            self._write_params()
        return {"topology_changed": bool(changed), "vertices": len(V), "faces": len(F), "mesh": rep}

    # ---------------- 导出 ----------------
    def accessory_matrix(self, a):
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = a["A"], a["T"]
        return M

    def current_parts_np(self):
        return self.body, [(a["name"], self._acc_world_np(a), a["F"]) for a in self.acc]

    def write_csv(self, path):
        cols = []
        for r in self.rows:
            for k in r:
                if k not in cols:
                    cols.append(k)
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(self.rows)
        return cols


# --------------------------------------------------------------------------------------
# 10. 梯度冒烟测试（与训练分离）
# --------------------------------------------------------------------------------------

def gradient_smoke_test(cfg, workdir, signal="silhouette_l1") -> dict:
    """在一个带背景对比度的小场景里验证主可见轮廓梯度。

    signal ∈ {'silhouette_l1', 'silhouette_soft_iou', 'part'}：分别检查实际训练用到的每种信号。
    检查：损失有限、梯度有限且非零、与足够采样的中心有限差分同号且量级接近、
    沿负梯度走一小步能降低独立评估损失。任何一项失败都抛出异常。
    """
    import mitsuba as mi, drjit as dr, trimesh
    g = cfg["gradient_test"]
    res = g["res"]
    cam = Camera("orthographic", res, res, 30.0, 10.0, (0, 0, 0), (0, 1, 0), ortho_height=2.0).near_ortho(100.0)
    body = trimesh.creation.icosphere(subdivisions=3, radius=0.5)
    body.apply_scale([0.7, 1.0, 0.6])
    acc = trimesh.creation.icosphere(subdivisions=2, radius=0.22)
    acc.apply_translation([0.45, 0.45, 0.2])
    parts = make_parts((body.vertices, body.faces), [("acc", acc.vertices, acc.faces)])
    b = SceneBundle(parts, Path(workdir) / "_gradtest", sppp=32)
    b.describe_vertex_params()
    sensor = b.sensor(cam)
    ref_img = b.render_np(cam, 256, 1)
    assert ref_img[..., 0].max() > 0.9 and ref_img[..., 0].min() < 0.05, "前景应亮、背景应暗"
    ch = 1 if signal == "part" else 0
    ref = mi.TensorXf(ref_img[..., ch])
    moved = ["acc"] if signal == "part" else ["body", "acc"]
    base = {n: dr.unravel(mi.Point3f, mi.Float(b.params[b.key(n)])) for n in moved}
    offset0 = 0.07

    def apply(t):
        for n in moved:
            b.params[b.key(n)] = dr.ravel(base[n] + mi.Vector3f(1, 0.5, 0) * t)
        b.params.update()

    def loss_dr(img):
        R = dr.minimum(img[:, :, ch], 1.0)
        if signal == "silhouette_soft_iou":
            return 1.0 - dr.sum(R * ref, axis=None) / (dr.sum(R + ref - R * ref, axis=None) + 1e-6)
        return dr.mean(dr.abs(R - ref), axis=None)

    def loss_np(tv, seed=99):
        apply(mi.Float(tv))
        img = b.render_np(cam, g["spp_fd"], seed)
        R = np.minimum(img[..., ch], 1.0)
        rf = ref_img[..., ch]
        if signal == "silhouette_soft_iou":
            return float(1 - (R * rf).sum() / ((R + rf - R * rf).sum() + 1e-6))
        return float(np.abs(R - rf).mean())

    t = mi.Float(offset0)
    dr.enable_grad(t)
    apply(t)
    img = mi.render(b.scene, b.params, sensor=sensor, spp=64, seed=5)
    L = loss_dr(img)
    dr.backward(L)
    lv = _f(L)
    gv = float(dr.grad(t)[0])
    h = g["fd_h"]
    fd = (loss_np(offset0 + h) - loss_np(offset0 - h)) / (2 * h)
    l0 = loss_np(offset0)
    step = min(0.03, 0.5 * l0 / max(abs(gv), 1e-9))
    l1 = loss_np(offset0 - np.sign(gv) * step)
    out = {"signal": signal, "loss": lv, "grad": gv, "finite_difference": fd,
           "rel_err": abs(gv - fd) / max(abs(fd), 1e-9), "loss_before_step": l0, "loss_after_neg_grad_step": l1,
           "checks": {"loss_finite": bool(np.isfinite(lv)), "grad_finite": bool(np.isfinite(gv)),
                      "grad_nonzero": bool(abs(gv) > 1e-8), "sign_matches_fd": bool(np.sign(gv) == np.sign(fd)),
                      "magnitude_within_35pct": bool(abs(gv - fd) <= 0.35 * abs(fd)),
                      "descent_step_lowers_loss": bool(l1 < l0)}}
    out["passed"] = all(out["checks"].values())
    if not out["passed"]:
        raise RuntimeError(f"梯度冒烟测试未通过 ({signal}): {json.dumps(out, ensure_ascii=False)}\n"
                           f"请勿继续主优化。检查：积分器是否为 direct_projective 且 sppp>0、相机是否为透视、"
                           f"前景/背景是否有对比度。")
    return out


# --------------------------------------------------------------------------------------
# 11. 导出与小工具
# --------------------------------------------------------------------------------------

def merge_meshes(meshes):
    Vs, Fs, off = [], [], 0
    for V, F in meshes:
        Vs.append(np.asarray(V, float))
        Fs.append(np.asarray(F, np.int64) + off)
        off += len(V)
    return np.concatenate(Vs), np.concatenate(Fs)


def export_glb(path, body, accessories):
    """带节点名称的 GLB：body 在世界坐标；每个配饰保留局部网格 + 节点放置矩阵。
    accessories = [(name, V_local, F, M4x4), ...]"""
    import trimesh
    sc = trimesh.Scene()
    sc.add_geometry(trimesh.Trimesh(body[0], body[1], process=False), node_name="body", geom_name="body")
    for name, V, F, M in accessories:
        sc.add_geometry(trimesh.Trimesh(V, F, process=False), node_name=name, geom_name=name, transform=M)
    sc.export(str(path))


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    return o


# --------------------------------------------------------------------------------------
# 12. 直接以图片为输入：自动抠背景 + 自动对齐 + 自动生成清单
# --------------------------------------------------------------------------------------

VIEW_AZIMUTH = {"front": 0.0, "back": 180.0, "side": 90.0, "side_left": 90.0, "left": 90.0,
                "side_right": -90.0, "right": -90.0, "oblique45": 45.0, "front_left": 45.0,
                "front_right": -45.0, "back_left": 135.0, "back_right": -135.0}


def auto_mask(rgba: np.ndarray, bg_tol: int = 18, min_component_frac: float = 0.002):
    """从一张图得到轮廓遮罩（不使用任何预训练模型）。返回 (mask float[0,1], 说明 dict)。

    1) 图像带透明通道 -> 直接用 alpha；
    2) 否则按"纯色背景"处理：背景色 = 图像四周边框像素的中位色；与背景色相差不超过 bg_tol（0~255）
       且**与图像边界连通**的像素算背景（所以角色内部同色的区域，比如白衣服，不会被挖掉）；
       再去掉面积极小的碎块（残留文字/色标）。渐变、有纹理或带投影的背景不适用，请手工给遮罩。
    """
    a = rgba[..., 3]
    if a.min() < 250:
        return a.astype(np.float32) / 255.0, {"method": "alpha"}
    rgb = rgba[..., :3].astype(np.int16)
    border = np.concatenate([rgb[:2].reshape(-1, 3), rgb[-2:].reshape(-1, 3),
                             rgb[:, :2].reshape(-1, 3), rgb[:, -2:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    spread = float(np.abs(border - bg).max(1).mean())
    cand = np.abs(rgb - bg).max(-1) <= bg_tol
    lab, n = ndi.label(cand)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    fg = ~np.isin(lab, edge[edge > 0])
    lab2, n2 = ndi.label(fg)
    removed = 0
    if n2:
        sizes = ndi.sum(fg, lab2, range(1, n2 + 1))
        small = np.flatnonzero(sizes < min_component_frac * fg.sum()) + 1
        removed = len(small)
        fg &= ~np.isin(lab2, small)
    info = {"method": "flat_background", "background_rgb": [int(x) for x in bg], "bg_tol": bg_tol,
            "border_color_spread": round(spread, 2), "small_components_removed": int(removed)}
    if spread > bg_tol:
        info["warning"] = "边框颜色不均匀（平均偏差 %.1f > bg_tol）：背景可能不是纯色，自动遮罩不可靠，请手工提供 mask" % spread
    return fg.astype(np.float32), info


def manifest_from_images(images: dict, out_dir, canvas_h: int = 320, margin: float = 0.08, bg_tol: int = 18,
                         register_voxel: float = 0.02) -> Path:
    """只给图片就生成可用的清单（正交、归一化身高）。返回清单路径。

    images = {"front": "a.png", "side": "b.png", "back": {"path": "c.png"},
              "oblique45": {"path": "d.png", "azimuth_deg": 45, "use": "holdout"}, ...}
    每项可以是路径，或 dict：path（必需）、mask（可选的显式遮罩）、azimuth_deg（名字不在 VIEW_AZIMUTH 里时必需）、
    use（默认 fit）、confidence。

    假设（会写进清单的 assumptions）：各图是同一姿势的**正交**视图，相机水平（仰角 0），每张图里角色完整。
    自动对齐：每张图按遮罩包围盒裁剪，并缩放到同一身高（包围盒高 = 1 个世界单位，脚底 y=0）；
    正/背/侧视图把包围盒水平中心当作世界原点（正与背互为镜像，侧视图只决定 z 的原点，所以这是自洽的）；
    斜视图的水平位置无法这样确定，改为与"其余视图的视觉外壳"做一维配准。
    至少需要两个不平行方向的正交视图（例如 正 + 侧）。配饰 / 部件 / 关键点需要手写清单。
    """
    out_dir = Path(out_dir)
    (out_dir / "views").mkdir(parents=True, exist_ok=True)
    body_px = int(round(canvas_h * (1 - 2 * margin)))
    recs, assumptions = [], ["输入被当作同一姿势的正交视图，仰角 0；各图按遮罩包围盒高度归一化到同一身高",
                             "正/背/侧视图以遮罩包围盒的水平中心作为世界原点"]
    for vid, spec in images.items():
        spec = {"path": spec} if isinstance(spec, (str, Path)) else dict(spec)
        if "azimuth_deg" not in spec and vid not in VIEW_AZIMUTH:
            raise ValueError(f"视图 {vid!r}: 名字不在 {sorted(VIEW_AZIMUTH)} 中，请给出 azimuth_deg")
        az_auto = None
        if spec.get("azimuth_deg") == "auto":            # 方位角未知：在给定范围内搜索（见下面的斜视图配准）
            az_auto = tuple(float(x) for x in spec.get("azimuth_range", (0.0, 360.0)))
            az = sum(az_auto) / 2 + 0.123
        else:
            az = float(spec.get("azimuth_deg", VIEW_AZIMUTH.get(vid, 0.0)))
        p = Path(spec["path"])
        if not p.exists():
            raise FileNotFoundError(f"找不到图片: {p}")
        rgba = np.asarray(Image.open(p).convert("RGBA"), np.uint8)
        if spec.get("mask"):
            m = _load_gray(Path(spec["mask"])).astype(np.float32) / 255.0
            if m.shape != rgba.shape[:2]:
                raise ValueError(f"视图 {vid}: mask 尺寸 {m.shape} 与图片 {rgba.shape[:2]} 不一致")
            minfo = {"method": "explicit"}
        else:
            m, minfo = auto_mask(rgba, bg_tol)
        hard = m > 0.5
        if not hard.any():
            raise ValueError(f"视图 {vid}: 自动遮罩为空（{minfo}）。请提供带透明通道的 PNG 或显式 mask。")
        ys, xs = np.nonzero(hard)
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        touch = x0 == 0 or y0 == 0 or x1 == hard.shape[1] or y1 == hard.shape[0]
        if touch:
            minfo["warning_crop"] = "遮罩贴到图像边界：角色可能被裁切，身高归一化会不准"
        k = body_px / (y1 - y0)
        lay = {}
        for lname, lp in (spec.get("layers") or {}).items():
            lm = _load_gray(Path(lp))
            if lm.shape != rgba.shape[:2]:
                raise ValueError(f"视图 {vid}: 分层遮罩 {lname} 尺寸 {lm.shape} 与图片 {rgba.shape[:2]} 不一致")
            lay[lname] = lm
        recs.append({"id": vid, "az": az, "use": spec.get("use", "fit"), "conf": float(spec.get("confidence", 1.0)), "lay": lay,
                     "align": spec.get("align_to"), "rows": spec.get("color_rows"), "az_auto": az_auto,
                     "rgba": rgba, "m": m, "box": (x0, y0, x1, y1), "k": k, "minfo": minfo,
                     "w_px": (x1 - x0) * k, "src": str(p)})
    by_id = {r["id"]: r for r in recs}
    for r in recs:
        if r["use"] not in ("fit", "holdout", "color"):
            raise ValueError(f"视图 {r['id']}: use 必须是 fit / holdout / color")
        if r["align"]:                                   # 局部图（例如没画头的服装图）：沿用参照视图的缩放，脚底对齐
            if r["align"] not in by_id or by_id[r["align"]]["align"]:
                raise ValueError(f"视图 {r['id']}: align_to={r['align']!r} 不是一个普通视图")
            if r["use"] != "color":
                raise ValueError(f"视图 {r['id']}: align_to 只用于 use='color' 的取色视图")
            r["k"] = by_id[r["align"]]["k"]
            r["w_px"] = (r["box"][2] - r["box"][0]) * r["k"]
    W = int(np.ceil(max(r["w_px"] for r in recs) * 1.35 / 2) * 2 + 2 * round(canvas_h * margin))
    H = int(canvas_h)
    views = []
    for r in recs:
        x0, y0, x1, y1 = r["box"]
        k = r["k"]
        # 输出像素 (x,y) 取自输入 ((x - tx)/k, (y - ty)/k)：把包围盒中心放到画布中心
        tx = W / 2 - k * (x0 + x1) / 2
        ty = H / 2 - k * (y0 + y1) / 2
        if r["align"]:
            rb = by_id[r["align"]]["box"]
            ty = H / 2 + k * (rb[3] - rb[1]) / 2 - k * y1
        if r["rows"]:                                    # 只取这几行的颜色（例如只要头部）
            m2 = np.zeros_like(r["m"]); a, b = int(r["rows"][0]), int(r["rows"][1])
            m2[a:b] = r["m"][a:b]; r["m"] = m2
        coef = (1 / k, 0, -tx / k, 0, 1 / k, -ty / k)
        mm = np.asarray(Image.fromarray((np.clip(r["m"], 0, 1) * 255).astype(np.uint8)).transform(
            (W, H), Image.AFFINE, coef, resample=Image.BILINEAR), np.uint8)
        im = np.asarray(Image.fromarray(r["rgba"]).transform((W, H), Image.AFFINE, coef, resample=Image.BILINEAR)).copy()
        im[..., 3] = mm
        Image.fromarray(im, "RGBA").save(out_dir / "views" / f"{r['id']}.png")
        Image.fromarray(mm, "L").save(out_dir / "views" / f"{r['id']}_mask.png")
        lay_rel = {}
        for lname, lm in r["lay"].items():
            lt = np.asarray(Image.fromarray(lm).transform((W, H), Image.AFFINE, coef, resample=Image.BILINEAR), np.uint8)
            Image.fromarray(((lt > 127) * 255).astype(np.uint8), "L").save(out_dir / "views" / f"{r['id']}_layer_{lname}.png")
            lay_rel[lname] = f"views/{r['id']}_layer_{lname}.png"
        views.append({"id": r["id"], "image": f"views/{r['id']}.png", "mask": f"views/{r['id']}_mask.png",
                      **({"layers": lay_rel} if lay_rel else {}),
                      "projection": "orthographic", "use": r["use"], "confidence": r["conf"],
                      "camera": {"azimuth_deg": r["az"], "elevation_deg": 0.0, "target": [0.0, 0.5, 0.0],
                                 "up": [0, 1, 0], "ortho_height": H / body_px, "center_offset_px": [0.0, 0.0]},
                      "_source": r["src"], "_auto_mask": r["minfo"], "_scale_applied": round(float(k), 5)})
    # 世界包围盒：x 来自正/背视图的宽度，z 来自侧视图的宽度
    def is_axis(az, a):
        return abs(((az - a + 180) % 360) - 180) < 1.0
    color_ids = {r["id"] for r in recs if r["use"] == "color"}
    fx = [r["w_px"] for r in recs if r["use"] == "fit" and (is_axis(r["az"], 0) or is_axis(r["az"], 180))]
    fz = [r["w_px"] for r in recs if r["use"] == "fit" and (is_axis(r["az"], 90) or is_axis(r["az"], -90))]
    if not fx or not fz:
        raise ValueError("自动对齐至少需要一张正面或背面图 **和** 一张侧面图（都作为 fit）。"
                         "其他组合请手写清单（见 examples/scene.example.json）。")
    hx, hz = max(fx) / 2 / body_px + 3 * register_voxel, max(fz) / 2 / body_px + 3 * register_voxel
    world = {"bbox_min": [round(-hx, 4), -0.04, round(-hz, 4)], "bbox_max": [round(hx, 4), 1.04, round(hz, 4)]}
    manifest = {"description": "由 manifest_from_images 自动生成", "units": "归一化身高：1 个世界单位 = 角色身高（由遮罩包围盒高度定义）",
                "world": world, "views": [v for v in views if v["id"] not in color_ids],
                "color_views": [v for v in views if v["id"] in color_ids],
                "accessories": [], "assumptions": assumptions}
    if color_ids:
        assumptions.append("取色视图（只提供颜色，不参与外壳和拟合）: " + ", ".join(sorted(color_ids)))
    mp = out_dir / "scene.json"
    mp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    # 斜视图：与轴对齐视图的外壳做一维水平配准
    obl = [v for v, r in zip(views, recs) if r["use"] != "color"
           and (r["az_auto"] or not any(is_axis(r["az"], a) for a in (0, 90, 180, -90)))]
    if obl:
        man = load_manifest(mp)
        axis_fit = [v for v in man["views"] if v.use == "fit" and v.id not in {o["id"] for o in obl}]
        grid = make_grid(world["bbox_min"], world["bbox_max"], register_voxel, 4_000_000)
        occ, _ = visual_hull(axis_fit, grid)
        P = grid.centers(np.flatnonzero(occ.ravel()))
        from dataclasses import replace as _dc_replace
        auto = {r["id"]: r["az_auto"] for r in recs if r["az_auto"]}

        def _register(v, cam):
            uv, _ = cam.project(P)
            proj = np.zeros((H, W), bool)
            ix, iy = np.floor(uv[:, 0]).astype(int), np.floor(uv[:, 1]).astype(int)
            ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
            proj[iy[ok], ix[ok]] = True
            proj = ndi.binary_dilation(proj, iterations=max(1, int(np.ceil(register_voxel * cam.ppu / 2))))
            # 只有水平平移：先比较每列的像素数粗定位，再在附近用 IoU 精确比较
            cm, cp = v.hard_mask.sum(0).astype(float), proj.sum(0).astype(float)
            shifts = list(range(-W // 4, W // 4 + 1))
            sc = [float(np.minimum(np.roll(cm, -sh), cp).sum()) for sh in shifts]
            s0 = shifts[int(np.argmax(sc))]
            best = max(range(s0 - 3, s0 + 4), key=lambda sh: mask_iou(np.roll(v.hard_mask, -sh, axis=1), proj))
            return best, mask_iou(np.roll(v.hard_mask, -best, axis=1), proj)

        for o in obl:
            v = next(x for x in man["views"] if x.id == o["id"])
            cam = _dc_replace(v.camera, center_offset_px=(0.0, 0.0))
            reg = {"method": "与其余 fit 视图的视觉外壳做一维水平配准"}
            if o["id"] in auto:
                lo, hi = auto[o["id"]]
                cand, scan = list(np.arange(lo, hi + 1e-6, 10.0)), {}
                for step in (10.0, 2.0, 0.5):
                    for a in cand:
                        if a not in scan:
                            scan[a] = _register(v, _dc_replace(cam, azimuth_deg=float(a)))[1]
                    a0 = max(scan, key=scan.get)
                    nxt = step / 5 if step > 0.5 else None
                    cand = [] if nxt is None else [float(x) for x in np.arange(max(lo, a0 - step), min(hi, a0 + step) + 1e-6, nxt)]
                a0 = max(scan, key=scan.get)
                cam = _dc_replace(cam, azimuth_deg=float(a0))
                o["camera"]["azimuth_deg"] = float(a0)
                srt = sorted(scan.items())
                reg.update({"method": "方位角在给定范围内搜索（与其余 fit 视图外壳投影的 IoU 最大），再做一维水平配准",
                            "azimuth_deg": float(a0), "azimuth_range": [lo, hi],
                            "azimuth_scan": {f"{a:g}": round(q, 4) for a, q in srt},
                            "hit_range_boundary": bool(a0 <= lo + 1e-6 or a0 >= hi - 1e-6)})
                assumptions.append(f"视图 {o['id']} 的方位角是估计值 {a0:g}°（不是标注）；左右对称的角色在 θ 与 180°−θ… 等镜像角度上轮廓相近，范围要给对")
            best, q = _register(v, cam)
            # 遮罩向左移 best 像素后与外壳投影最吻合 <=> 世界原点在该图中成像于 中心 + best
            o["camera"]["center_offset_px"] = [float(best), 0.0]
            o["_registration"] = {**reg, "shift_px": int(best), "iou_with_hull_projection": round(q, 4)}
        assumptions.append("斜视图的水平位置由与其余视图外壳的一维配准估计: " + ", ".join(o["id"] for o in obl))
        mp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return mp


# --------------------------------------------------------------------------------------
# 13. 可交互的 3D 查看页面（离线、自包含 HTML）
# --------------------------------------------------------------------------------------

VIEWER_COLORS = {"body": (140, 158, 204, 255), "_acc": [(230, 64, 90, 255), (240, 170, 40, 255)],
                 "_default": (200, 200, 200, 255)}


def _scene_html(parts) -> str:
    """parts = [(name, V, F), ...] -> trimesh 自带的 three.js 查看器（three.js 已内嵌，不联网）。"""
    import trimesh
    from trimesh.viewer.notebook import scene_to_html
    sc = trimesh.Scene()
    ai = 0
    for name, V, F, *rest in parts:
        if rest:                                     # 第 4 项 = 顶点颜色
            sc.add_geometry(trimesh.Trimesh(np.asarray(V, float), np.asarray(F, np.int64),
                                            vertex_colors=np.asarray(rest[0], np.uint8), process=False),
                            node_name=name, geom_name=name)
            continue
        if name == "body":
            col = VIEWER_COLORS["body"]
        elif name in ("hull", "coarse", "mesh"):
            col = VIEWER_COLORS["_default"]
        else:
            col = VIEWER_COLORS["_acc"][ai % 2]
            ai += 1
        m = trimesh.Trimesh(np.asarray(V, float), np.asarray(F, np.int64), process=False)
        m.visual.face_colors = np.tile(np.array(col, np.uint8), (len(m.faces), 1))
        sc.add_geometry(m, node_name=name, geom_name=name)
    page = scene_to_html(sc)
    if any(len(p) > 3 for p in parts):
        # 带顶点色的模型用不受光照影响的材质显示，否则白色会被灯光压成灰色
        hook = "scene.add(gltf.scene)"
        if hook in page:
            page = page.replace(hook, "gltf.scene.traverse(function(o){if(o.isMesh&&o.geometry.attributes.color){"
                                      "o.material=new THREE.MeshBasicMaterial({vertexColors:true,side:THREE.DoubleSide});}});" + hook, 1)
    return page


def export_viewer(path, models: dict, title="3D model viewer", info: dict | None = None) -> str:
    """写出一个自包含的交互查看页面：鼠标左键拖动旋转、滚轮缩放、右键拖动平移；顶部按钮切换模型。

    models = {"细化模型": [(name, V, F), ...], "粗模": [...], ...}（第一个为默认显示）。
    info = {"标签": "值", ...} 会显示在侧栏。返回页面 HTML 字符串。
    """
    import base64, html as _html
    blobs = {k: base64.b64encode(_scene_html(v).encode("utf-8")).decode("ascii") for k, v in models.items()}
    stats = {k: {"v": int(sum(len(p[1]) for p in v)), "f": int(sum(len(p[2]) for p in v)),
                 "parts": [p[0] for p in v]} for k, v in models.items()}
    rows = "".join(f"<tr><td>{_html.escape(str(k))}</td><td>{_html.escape(str(v))}</td></tr>"
                   for k, v in (info or {}).items())
    buttons = "".join(f'<button data-k="{_html.escape(k)}">{_html.escape(k)}</button>' for k in models)
    page = f"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_html.escape(title)}</title>
<style>
  :root {{ color-scheme: light dark; --bg:#f4f5f7; --panel:#ffffff; --fg:#1d2330; --muted:#667085; --line:#d9dde5; --accent:#3b5bdb; }}
  @media (prefers-color-scheme: dark) {{ :root {{ --bg:#14171d; --panel:#1d222b; --fg:#e7eaf0; --muted:#98a2b3; --line:#2e3542; --accent:#7c96ff; }} }}
  * {{ box-sizing: border-box; }}
  html, body {{ height:100%; margin:0; }}
  body {{ display:flex; flex-direction:column; background:var(--bg); color:var(--fg);
         font:14px/1.5 system-ui, -apple-system, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif; }}
  header {{ display:flex; flex-wrap:wrap; align-items:center; gap:10px 16px; padding:10px 16px;
           background:var(--panel); border-bottom:1px solid var(--line); }}
  h1 {{ font-size:15px; margin:0 8px 0 0; font-weight:600; }}
  .tabs {{ display:flex; flex-wrap:wrap; gap:6px; }}
  button {{ font:inherit; padding:5px 12px; border:1px solid var(--line); border-radius:6px;
           background:transparent; color:var(--fg); cursor:pointer; }}
  button:hover {{ border-color:var(--accent); }}
  button:focus-visible {{ outline:2px solid var(--accent); outline-offset:2px; }}
  button[aria-pressed="true"] {{ background:var(--accent); border-color:var(--accent); color:#fff; }}
  main {{ flex:1; display:flex; min-height:0; }}
  #stage {{ flex:1; min-width:0; position:relative; }}
  #stage iframe {{ position:absolute; inset:0; width:100%; height:100%; border:0; background:#fff; }}
  aside {{ width:250px; padding:14px 16px; background:var(--panel); border-left:1px solid var(--line); overflow:auto; }}
  aside h2 {{ font-size:12px; letter-spacing:.04em; color:var(--muted); margin:0 0 6px; font-weight:600; }}
  aside section + section {{ margin-top:18px; }}
  table {{ border-collapse:collapse; width:100%; }}
  td {{ padding:3px 0; vertical-align:top; overflow-wrap:anywhere; }}
  td:first-child {{ color:var(--muted); padding-right:10px; }}
  td:last-child {{ text-align:right; font-variant-numeric:tabular-nums; }}
  ul {{ margin:0; padding-left:18px; }}
  @media (max-width: 720px) {{ main {{ flex-direction:column; }} aside {{ width:auto; border-left:0; border-top:1px solid var(--line); max-height:40%; }} }}
</style></head>
<body>
<header><h1>{_html.escape(title)}</h1><div class="tabs" role="group" aria-label="模型">{buttons}</div></header>
<main>
  <div id="stage"><iframe id="view" title="3D 视图"></iframe></div>
  <aside>
    <section><h2>操作</h2><ul><li>左键拖动：旋转</li><li>滚轮 / 双指：缩放</li><li>右键拖动：平移</li></ul></section>
    <section><h2>当前模型</h2><table><tr><td>顶点</td><td id="nv"></td></tr><tr><td>三角面</td><td id="nf"></td></tr><tr><td>部件</td><td id="np"></td></tr></table></section>
    {"<section><h2>信息</h2><table>" + rows + "</table></section>" if rows else ""}
  </aside>
</main>
<script>
const BLOBS = {json.dumps(blobs)};
const STATS = {json.dumps(stats, ensure_ascii=False)};
const urls = {{}};
function b64ToUtf8(b) {{ const bin = atob(b); const u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return u; }}
function show(k) {{
  if (!urls[k]) urls[k] = URL.createObjectURL(new Blob([b64ToUtf8(BLOBS[k])], {{type: "text/html"}}));
  document.getElementById("view").src = urls[k];
  document.querySelectorAll(".tabs button").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.k === k)));
  document.getElementById("nv").textContent = STATS[k].v.toLocaleString();
  document.getElementById("nf").textContent = STATS[k].f.toLocaleString();
  document.getElementById("np").textContent = STATS[k].parts.join(", ");
}}
document.querySelectorAll(".tabs button").forEach(b => b.addEventListener("click", () => show(b.dataset.k)));
show(Object.keys(BLOBS)[0]);
</script>
</body></html>"""
    Path(path).write_text(page, encoding="utf-8")
    return page


def viewer_iframe_html(parts, height=520) -> str:
    """在 Notebook 里内嵌显示单个模型（Jupyter / Colab 通用）：display(HTML(viewer_iframe_html(...)))。"""
    import html as _html
    return (f'<iframe srcdoc="{_html.escape(_scene_html(parts))}" width="100%" height="{int(height)}" '
            f'style="border:1px solid #ccc;border-radius:6px" title="3D viewer"></iframe>')


# --------------------------------------------------------------------------------------
# 14. 一张设定表自动拆成多个视图
# --------------------------------------------------------------------------------------

def split_sheet_auto(sheet_path, out_dir, bg_tol: int = 18, min_height_frac: float = 0.6,
                     attach_gap_frac: float = 0.05, pad: int = 8, mask_path=None, ignore_boxes=()):
    """把"一张图里画了所有视角"的设定表自动拆成每个视角一张透明 PNG。

    做法是前景连通块分析（比边缘检测稳：边缘检测给的是线条，还得再闭合成区域）：
      1) auto_mask() 得到前景（透明通道，或与边界连通的纯色背景）；ignore_boxes 里的矩形先抹掉（水印等）；
      2) 对前景直接做连通块标记（不膨胀，所以靠得很近但没接触的人物不会被并在一起）；
      3) 高度 >= min_height_frac × 最高连通块 的算"人物视图"；
      4) 其余小块若离某个人物不超过 attach_gap_frac × 人物高度，就归给最近的人物（悬浮的头饰、飘带）；
         更远的（文字、色标、头像特写、单独画的配饰）忽略并报告；
      5) 按行、再按从左到右排序，每个人物单独存成 RGBA（alpha 只保留属于它的像素）。
    返回 (views, ignored, info)：views = [{"index", "path", "box": (x0,y0,x1,y1), "area_px"}, ...]。
    人物互相接触 / 重叠时会连成一块（会给出警告），这种情况请改用 split_sheet() 手工给框。
    """
    sheet_path, out_dir = Path(sheet_path), Path(out_dir)
    if not sheet_path.exists():
        raise FileNotFoundError(f"找不到设定表: {sheet_path}")
    out_dir.mkdir(parents=True, exist_ok=True)
    rgba = np.asarray(Image.open(sheet_path).convert("RGBA"), np.uint8)
    if mask_path:
        m = _load_gray(Path(mask_path)).astype(np.float32) / 255.0
        minfo = {"method": "explicit"}
    else:
        m, minfo = auto_mask(rgba, bg_tol, min_component_frac=0.0)
    m = m.copy()
    for (x0, y0, x1, y1) in ignore_boxes:
        m[int(y0):int(y1), int(x0):int(x1)] = 0
    hard = m > 0.5
    if not hard.any():
        raise ValueError(f"设定表的前景为空（{minfo}）。请提供透明 PNG 或手工遮罩。")
    H, W = hard.shape
    lab, n = ndi.label(hard, structure=np.ones((3, 3)))
    objs = ndi.find_objects(lab)
    areas = ndi.sum(hard, lab, range(1, n + 1))
    heights = np.array([o[0].stop - o[0].start for o in objs])
    hmax = int(heights.max())
    fig_ids = [i + 1 for i in range(n) if heights[i] >= min_height_frac * hmax]
    # 小块归属：到最近人物的距离
    fig_lab = np.where(np.isin(lab, fig_ids), lab, 0)
    dist, (iy, ix) = ndi.distance_transform_edt(fig_lab == 0, return_indices=True)
    nearest = fig_lab[iy, ix]
    gap = attach_gap_frac * hmax
    owner = fig_lab.copy()
    ignored, attached = [], 0
    for i in range(n):
        if (i + 1) in fig_ids or areas[i] < 12:
            continue
        sl = objs[i]
        sel = lab[sl] == i + 1
        d = dist[sl][sel]
        k = int(np.argmin(d))
        if d[k] <= gap:
            owner[sl][sel] = nearest[sl][sel][k]
            attached += 1
        else:
            ignored.append({"box": (int(sl[1].start), int(sl[0].start), int(sl[1].stop), int(sl[0].stop)),
                            "area_px": int(areas[i])})
    comps = []
    for fid in fig_ids:
        ys, xs = np.nonzero(owner == fid)
        comps.append({"label": fid, "box": (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1),
                      "area_px": int(len(ys)), "core_h": int(heights[fid - 1])})
    # 按行分组（竖直中心相差小于半个人物高算同一行），行内从左到右
    comps.sort(key=lambda c: (c["box"][1] + c["box"][3]) / 2)
    rows = []
    for c in comps:
        cy = (c["box"][1] + c["box"][3]) / 2
        if rows and abs(cy - rows[-1]["cy"]) < 0.5 * hmax:
            rows[-1]["items"].append(c)
        else:
            rows.append({"cy": cy, "items": [c]})
    ordered = [c for r in rows for c in sorted(r["items"], key=lambda c: c["box"][0])]
    warnings = []
    if "warning" in minfo:
        warnings.append(minfo["warning"])
    widths = np.array([c["box"][2] - c["box"][0] for c in ordered], float)
    for k, c in enumerate(ordered):
        if len(ordered) > 1 and widths[k] > 2.2 * np.median(widths):
            warnings.append(f"第 {k} 块宽度是中位数的 {widths[k] / np.median(widths):.1f} 倍：可能是两个视图连在了一起，"
                            f"请改用 split_sheet() 手工给框")
    views = []
    for k, c in enumerate(ordered):
        x0, y0, x1, y1 = c["box"]
        crop = rgba[y0:y1, x0:x1].copy()
        own = owner[y0:y1, x0:x1] == c["label"]
        crop[..., 3] = (np.clip(m[y0:y1, x0:x1], 0, 1) * 255 * own).astype(np.uint8)
        canvas = np.zeros((y1 - y0 + 2 * pad, x1 - x0 + 2 * pad, 4), np.uint8)
        canvas[pad:-pad, pad:-pad] = crop
        p = out_dir / f"view_{k}.png"
        Image.fromarray(canvas, "RGBA").save(p)
        views.append({"index": k, "path": str(p), "box": c["box"], "area_px": c["area_px"]})
    info = {"sheet": str(sheet_path), "size": [W, H], "mask": minfo, "rows": len(rows),
            "figures": len(views), "ignored_components": len(ignored), "attached_small_components": attached,
            "attach_gap_px": round(float(gap), 1), "warnings": warnings}
    return views, ignored, info


# --------------------------------------------------------------------------------------
# 15. 分层外壳：把互相遮挡/并排的结构（身体、长发、飘带……）分别求交，消除两视图外壳的"幽灵柱"
# --------------------------------------------------------------------------------------
# 只有正 + 侧两个视图时，外壳是"正面轮廓 × 侧面轮廓"。正面有 N 根竖条、侧面有 M 根竖条，就会留下 N×M 根，
# 其中多数并不存在。给每个结构单独的区域遮罩（可以互相重叠，表示"该结构可能在这里，包括被挡住的部分"），
# 每层只和自己的区域求交，再取并集，就不会出现"正面的腿 × 侧面的马尾"这种组合。区域是人工标注，不是观测。

def _polys_to_mask(polys, size):
    from PIL import ImageDraw
    im = Image.new("L", size, 0)
    d = ImageDraw.Draw(im)
    for p in polys:
        if len(p) < 3:
            raise ValueError("分层多边形至少需要 3 个点")
        d.polygon([(float(x), float(y)) for x, y in p], fill=255)
    return np.asarray(im, np.uint8) > 0


def _register_aux_mask(aux, target, search=14):
    """把局部图（同一比例）的遮罩贴到目标视图上：先脚底 + 包围盒水平中心对齐，再小范围平移使它尽量落在目标轮廓内。
    返回 (目标尺寸的 bool 遮罩, 信息)。"""
    ya, xa = np.nonzero(aux); yt, xt = np.nonzero(target)
    dx0 = int(round((xt.min() + xt.max()) / 2 - (xa.min() + xa.max()) / 2)); dy0 = int(yt.max() - ya.max())
    Ht, Wt = target.shape

    def place(dx, dy):
        out = np.zeros_like(target)
        yy, xx = ya + dy, xa + dx
        ok = (yy >= 0) & (yy < Ht) & (xx >= 0) & (xx < Wt)
        out[yy[ok], xx[ok]] = True
        return out
    best = max(((dx, dy) for dx in range(dx0 - search, dx0 + search + 1) for dy in range(dy0 - 4, dy0 + 5)),
               key=lambda t: int((place(*t) & target).sum()) - 0.01 * (abs(t[0] - dx0) + abs(t[1] - dy0)))
    pl = place(*best)
    return pl, {"offset_px": [int(best[0]), int(best[1])], "initial_offset_px": [dx0, dy0],
                "fraction_inside_target": round(float((pl & target).sum() / max(1, aux.sum())), 4), "top_row": int(np.nonzero(pl)[0].min())}


def rasterize_layers(spec: dict, images: dict, out_dir, aux_images=None, bg_tol: int = 18) -> dict:
    """把多边形标注变成每个视图、每层一张区域遮罩，并写回 images 规格（供 manifest_from_images 使用）。

    spec = {视图名: {层名: {"include": "all" 或 [多边形, ...], "exclude": [多边形, ...]}}}
    多边形 = [[x, y], ...]，坐标是**该视图图片**的像素。区域 = include − exclude；各层区域可以重叠。
    可选 "limit_to_image": {"image": 路径 或 aux_images 的下标/键, "below_row": r, "grow_px": 2, "mirror": false, "search": 14}：
    第 r 行以下，区域还要落在另一张**同比例**局部图（例如没画头发的服装图）的轮廓内——那张图直接画出了被头发挡住的身体边界。
    没有出现在 spec 里的视图不约束任何层（等于该层在那个视图用整张轮廓）。返回新的 images 字典；
    配准信息写在 out_dir/layers_info.json。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out, info = {}, {}
    spec = dict(spec)
    k = float(spec.pop("scale", 1.0))                    # 标注是在低分辨率图上画的：所有像素量乘以 k
    spec = {vid: v for vid, v in spec.items() if not str(vid).startswith("_")}
    sc = lambda polys: [[[x * k, y * k] for x, y in poly] for poly in polys]
    unknown = set(spec) - set(images)
    if unknown:
        raise ValueError(f"分层标注里的视图 {sorted(unknown)} 不在输入图片 {sorted(images)} 中")
    for vid, s in images.items():
        s = {"path": s} if isinstance(s, (str, Path)) else dict(s)
        if vid in spec:
            size = Image.open(s["path"]).size
            lay = {}
            for name, d in spec[vid].items():
                inc = d.get("include", "all")
                m = np.ones(size[::-1], bool) if inc == "all" else _polys_to_mask(sc(inc), size)
                if d.get("exclude"):
                    m &= ~_polys_to_mask(sc(d["exclude"]), size)
                if d.get("limit_to_image"):
                    L = d["limit_to_image"]
                    src = L["image"]
                    if aux_images is not None and not (isinstance(src, str) and Path(src).exists()):
                        src = aux_images[src]
                    tgt = auto_mask(np.asarray(Image.open(s["path"]).convert("RGBA"), np.uint8), bg_tol)[0] > 0.5
                    aux = auto_mask(np.asarray(Image.open(src).convert("RGBA"), np.uint8), bg_tol)[0] > 0.5
                    if L.get("mirror"):                  # 例如用右侧面图去约束左侧面视图
                        aux = aux[:, ::-1]
                    pl, inf = _register_aux_mask(aux, tgt, int(round(L.get("search", 14) * k)))
                    g = int(round(L.get("grow_px", 2) * k))
                    if g > 0:
                        pl = ndi.binary_dilation(pl, iterations=g)
                    r0 = int(round(L["below_row"] * k)) if "below_row" in L else int(inf["top_row"])
                    lim = np.ones_like(m); lim[r0:] = pl[r0:]
                    m &= lim
                    info[f"{vid}/{name}"] = {**inf, "scale": k, "image": str(src), "below_row": r0, "grow_px": g, "mirror": bool(L.get("mirror"))}
                p = out_dir / f"{vid}_layer_{name}.png"
                Image.fromarray((m * 255).astype(np.uint8), "L").save(p)
                lay[name] = str(p)
            s["layers"] = lay
        out[vid] = s
    (out_dir / "layers_info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


def load_layer_masks(manifest_path, views) -> dict:
    """读取清单里每个视图的 "layers": {层名: 区域遮罩路径}。返回 {层名: {视图 id: bool 数组}}（已与轮廓求交）。"""
    manifest_path = Path(manifest_path)
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_id = {v.id: v for v in views}
    layers = {}
    for rv in raw["views"]:
        if rv["id"] not in by_id:
            continue
        v = by_id[rv["id"]]
        for name, rel in (rv.get("layers") or {}).items():
            m = _load_gray(manifest_path.parent / rel) > 127
            if m.shape != v.mask.shape:
                raise ValueError(f"视图 {v.id} 的分层遮罩 {name} 尺寸 {m.shape} 与轮廓 {v.mask.shape} 不一致")
            layers.setdefault(name, {})[v.id] = m & v.hard_mask
    return layers


def layered_hull(views, layers: dict, grid: Grid, base_occ, tol_px=0.0, chunk=200_000):
    """每层单独求交：体素要在每个视图里都落进该层的区域（没有标注该层的视图用整张轮廓）。
    返回 ({层名: occ}, 统计)。并集一定是 base_occ（整体外壳）的子集。"""
    idx_all = np.flatnonzero(base_occ.ravel())
    occs, st = {}, {"layers": {}, "base_voxels": int(len(idx_all))}
    for name, per in layers.items():
        tests = []
        for v in views:
            m = per.get(v.id, v.hard_mask)
            tests.append(ndi.distance_transform_edt(~m) <= tol_px if tol_px > 0 else m)
        keep = np.ones(len(idx_all), bool)
        for s in range(0, len(idx_all), chunk):
            sl = slice(s, s + chunk)
            P = grid.centers(idx_all[sl])
            for v, t in zip(views, tests):
                uv, z = v.camera.project(P)
                ins, _ = sample_nearest(t, uv, False)
                keep[sl] &= ins & (z > 0)
        o = np.zeros(base_occ.size, bool)
        o[idx_all[keep]] = True
        occs[name] = o.reshape(base_occ.shape)
        st["layers"][name] = {"voxels": int(keep.sum()), "annotated_views": [v.id for v in views if v.id in per]}
    union = np.zeros_like(base_occ)
    for o in occs.values():
        union |= o
    st["union_voxels"] = int(union.sum())
    st["removed_vs_plain_hull"] = int(len(idx_all) - union.sum())
    # 每个视图里，分层后的并集还能盖住多少轮廓像素（标注画错会在这里露出缺口）
    def coverage(o):
        P = grid.centers(np.flatnonzero(o.ravel()))
        cov = {}
        for v in views:
            H, W = v.mask.shape
            uv, _ = v.camera.project(P)
            proj = np.zeros((H, W), bool)
            ix, iy = np.floor(uv[:, 0]).astype(int), np.floor(uv[:, 1]).astype(int)
            ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
            proj[iy[ok], ix[ok]] = True
            proj = ndi.binary_dilation(proj, iterations=max(1, int(np.ceil(grid.voxel * v.camera.ppu / 2))))
            cov[v.id] = round(float((proj & v.hard_mask).sum() / max(1, v.hard_mask.sum())), 4)
        return cov
    st["silhouette_coverage"] = coverage(union)
    st["silhouette_coverage_plain_hull"] = coverage(base_occ)
    return occs, st


def split_mesh_by_layers(V, F, layer_occs: dict, grid: Grid):
    """把一张网格按"最近的分层体素"切成几块（重叠处排在前面的层优先）。返回 [(层名, V, F), ...]。
    切口处是开口的：这只是给各层单独命名/隐藏用，不是各自封闭的实体。"""
    names = list(layer_occs)
    label = np.zeros(next(iter(layer_occs.values())).shape, np.int32)
    for k in range(len(names) - 1, -1, -1):
        label[layer_occs[names[k]]] = k + 1
    _, ind = ndi.distance_transform_edt(label == 0, return_indices=True)
    ijk = np.floor((np.asarray(V) - grid.bbox_min) / grid.voxel).astype(int)
    ijk = np.clip(ijk, 0, np.array(label.shape) - 1)
    near = ind[:, ijk[:, 0], ijk[:, 1], ijk[:, 2]]
    vl = label[near[0], near[1], near[2]]
    fl = np.sort(vl[F], axis=1)[:, 1]                  # 三个顶点标签的中位数 = 多数票
    out = []
    for k, name in enumerate(names, 1):
        f = F[fl == k]
        if len(f) == 0:
            continue
        used, inv = np.unique(f, return_inverse=True)
        out.append((name, np.asarray(V)[used], inv.reshape(f.shape)))
    return out


# --------------------------------------------------------------------------------------
# 16. 颜色：把参考图投影到网格顶点（投影贴色，不是可微渲染拟合）
# --------------------------------------------------------------------------------------

def load_color_views(manifest_path):
    """读取清单里的 "color_views"（只提供颜色的视图，格式同 views）。没有则返回 []。"""
    manifest_path = Path(manifest_path)
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    cv = raw.get("color_views") or []
    if not cv:
        return []
    tmp = dict(raw, views=[dict(v, use="fit") for v in cv], accessories=[])
    tmp.pop("color_views")
    tp = manifest_path.parent / "_color_views.json"
    tp.write_text(json.dumps(tmp, ensure_ascii=False), encoding="utf-8")
    return load_manifest(tp)["views"]


def _mirrored_view(v):
    """左右对称假设下的虚拟视图：把视图 v 关于 X=0 平面镜像（方位角取反、图像水平翻转）。"""
    from dataclasses import replace as _r
    cx, cy = v.camera.center_offset_px
    cam = _r(v.camera, azimuth_deg=-float(v.camera.azimuth_deg), center_offset_px=(-float(cx), float(cy)))
    return View(v.id + "~mirror", v.use, cam, np.ascontiguousarray(v.image[:, ::-1]), np.ascontiguousarray(v.mask[:, ::-1]),
                v.mask_source, v.confidence)


def project_vertex_colors(V, F, views, subdivide: int = 1, power: float = 3.0, edge_erode_px=None,
                          fill: str = "diffuse", near_px=None, mirror: bool = True, mirror_weight: float = 0.6,
                          seed_min_weight: float = 0.125):
    """给网格每个顶点一个颜色：从各参考图里取该顶点投影处的像素，按"法线朝向相机的程度"加权混合，
    被挡住的视图不参与（用网格自身的深度图判断），投影点离该图前景超过 near_px 的也不参与（局部图只管自己画了的部分）。
    没有任何视图正对着看到的顶点（例如只有正 + 侧时的背面）是**填充**而不是观测：
    fill="diffuse"（默认）沿网格表面把附近已上色顶点的颜色延伸过去；fill="project" 退回到"最正对的那个视图"，
    等于把那张图穿透过去（正面的脸会印到后脑勺上）。

    线稿的处理：轮廓处的像素是黑色描边。贴着轮廓的顶点（表面几乎侧对相机）取到的就是描边色，如果拿它当填充的起点，
    整片没被看到的区域都会被染黑。所以 (1) 取色前把前景向内收缩 edge_erode_px（默认按图高的 0.6%，至少 2 px）；
    (2) 填充的起点只用足够正对相机的顶点（权重 >= seed_min_weight），并且用"去掉细线"的图（灰度闭运算）取色。

    mirror=True（默认）：假设角色左右对称，给每个斜/侧视图补一个镜像的虚拟视图（只在那个方向 60° 内没有真实视图时），
    权重乘 mirror_weight。只有左侧面图时，右侧就用左侧面的镜像上色，而不是靠填充。这是假设，不是观测。

    subdivide：先把网格细分几次再取色（顶点色的分辨率取决于顶点密度）。
    返回 (V, F, 颜色 uint8[n,4], 统计)。只应传入 fit / color 视图。"""
    import trimesh
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    for _ in range(int(subdivide)):
        V, F = trimesh.remesh.subdivide(V, F)
    m = trimesh.Trimesh(V, F, process=False)
    N = np.asarray(m.vertex_normals, float)
    n = len(V)
    acc, wsum = np.zeros((n, 3)), np.zeros(n)
    acc_s, wsum_real = np.zeros((n, 3)), np.zeros(n)      # acc_s：去线后的颜色，只用于填充的起点
    best_w, best_c = np.full(n, -1.0), np.zeros((n, 3))
    views = [v for v in views if v.image is not None and v.image.shape[:2] == v.mask.shape]
    work = [(v, 1.0) for v in views]
    mirrored = []
    if mirror:
        def adiff(a, b):
            return abs(((a - b + 180.0) % 360.0) - 180.0)
        for v in views:
            az = float(v.camera.azimuth_deg)
            if abs(np.sin(np.radians(az))) < 0.3:        # 正/背面图的镜像就是它自己翻转，不补
                continue
            if all(adiff(-az, float(o.camera.azimuth_deg)) > 60.0 for o in views):
                work.append((_mirrored_view(v), float(mirror_weight))); mirrored.append(v.id)
    edge = np.linalg.norm(V[m.edges_unique[:, 0]] - V[m.edges_unique[:, 1]], axis=1).mean()
    samples = np.concatenate([V, V[F].mean(1), (V[F[:, [0, 1, 2]]] + V[F[:, [1, 2, 0]]]).reshape(-1, 3) / 2])
    diag = float(np.linalg.norm(V.max(0) - V.min(0)))
    used = []
    for v, vw in work:
        H, W = v.mask.shape
        erode = int(edge_erode_px) if edge_erode_px is not None else max(2, int(round(0.006 * H)))
        near = float(near_px) if near_px is not None else max(3.0, 0.008 * H)
        # 相机前向 = 深度对位置的梯度（数值求，正交/透视通用；透视时是光轴方向的近似）
        p0 = V.mean(0)
        z0 = v.camera.project(p0[None])[1][0]
        fwd = np.array([v.camera.project((p0 + e)[None])[1][0] - z0 for e in np.eye(3)])
        fwd /= np.linalg.norm(fwd) + 1e-12
        facing = -(N @ fwd)
        # 参考图：去掉抗锯齿边缘（混了背景色），背景处填最近的前景色，再按顶点间距略微模糊以免走样
        fg = ndi.binary_erosion(v.hard_mask, iterations=erode) if erode > 0 else v.hard_mask
        if not fg.any():
            fg = v.hard_mask
        dist, ind = ndi.distance_transform_edt(~fg, return_indices=True)
        rgb = v.image[..., :3].astype(np.float32)[ind[0], ind[1]]
        k_line = 2 * max(2, int(round(0.008 * H))) + 1                       # 比线条宽：闭运算抹掉暗的细线
        rgb_s = np.stack([ndi.grey_closing(rgb[..., c], size=(k_line, k_line)) for c in range(3)], -1)
        sig = max(0.0, 0.35 * edge * v.camera.ppu)
        if sig > 0.3:
            rgb = np.stack([ndi.gaussian_filter(rgb[..., c], sig) for c in range(3)], -1)
        rgb_s = np.stack([ndi.gaussian_filter(rgb_s[..., c], max(sig, 1.0)) for c in range(3)], -1)
        # 深度图：顶点 + 面心 + 边中点 的最小深度
        uvs, zs = v.camera.project(samples)
        zb = np.full((H, W), np.inf)
        ix = np.floor(uvs[:, 0]).astype(int); iy = np.floor(uvs[:, 1]).astype(int)
        ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        np.minimum.at(zb, (iy[ok], ix[ok]), zs[ok])
        k = int(np.ceil(0.5 * edge * v.camera.ppu)) * 2 + 3
        zb = ndi.minimum_filter(zb, size=k, mode="nearest")
        uv, z = v.camera.project(V)
        jx = np.clip(np.floor(uv[:, 0]).astype(int), 0, W - 1); jy = np.clip(np.floor(uv[:, 1]).astype(int), 0, H - 1)
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        vis = inside & (z <= zb[jy, jx] + 0.02 * diag) & (dist[jy, jx] <= near + erode)
        col = rgb[jy, jx]
        w = vw * np.where(vis, np.clip(facing, 0, 1) ** power, 0.0)
        acc += w[:, None] * col; wsum += w
        acc_s += w[:, None] * rgb_s[jy, jx]
        if vw == 1.0:
            wsum_real += w
        fb = np.where(inside, np.abs(facing), -1.0)
        upd = fb > best_w
        best_w[upd] = fb[upd]; best_c[upd] = rgb_s[jy, jx][upd]
        used.append(v.id)
    if not used:
        raise ValueError("没有可用于取色的视图（需要与遮罩同尺寸的参考图）")
    seen = wsum >= seed_min_weight                       # 足够正对某个视图才算"看到"；更斜的一律按填充处理
    out = np.where(seen[:, None], acc / np.maximum(wsum, 1e-9)[:, None], best_c)
    seed = acc_s / np.maximum(wsum, 1e-9)[:, None]
    if fill == "diffuse" and seen.any() and not seen.all():
        import scipy.sparse as sp
        e = m.edges_unique
        A = sp.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
        have = seen.copy()
        col = np.where(have[:, None], seed, 0.0)
        for _ in range(4000):                           # 一圈一圈往外延伸
            cnt = A @ have.astype(float)
            new = (~have) & (cnt > 0)
            if not new.any():
                break
            col[new] = (A @ col)[new] / cnt[new, None]
            have |= new
        deg = np.maximum(A.sum(1).A1, 1)
        for _ in range(30):                             # 只平滑填充的部分，去掉延伸留下的条纹
            sm = (A @ col) / deg[:, None]
            col[have & ~seen] = sm[have & ~seen]
        out = np.where(seen[:, None], out, np.where(have[:, None], col, out))   # 完全孤立的碎块仍用穿透
    elif fill not in ("diffuse", "project"):
        raise ValueError("fill 必须是 'diffuse' 或 'project'")
    C = np.concatenate([np.clip(out, 0, 255), np.full((n, 1), 255.0)], 1).astype(np.uint8)
    st = {"views": used, "vertices": int(n), "faces": int(len(F)), "subdivide": int(subdivide),
          "observed_fraction": round(float((seen & (wsum_real >= 0.5 * wsum)).mean()), 4),
          "mirrored_fraction": round(float((seen & (wsum_real < 0.5 * wsum)).mean()), 4),
          "filled_fraction": round(float(1 - seen.mean()), 4), "fill": fill, "mirrored_views": mirrored,
          "assumes_left_right_symmetry": bool(mirrored)}
    return V, F, C, st


def save_colored(path, V, F, C):
    """带顶点色的 PLY / GLB（按扩展名）。"""
    import trimesh
    m = trimesh.Trimesh(np.asarray(V, float), np.asarray(F, np.int64), vertex_colors=np.asarray(C, np.uint8), process=False)
    m.export(str(path))


# --------------------------------------------------------------------------------------
# 17. 线稿诊断与"只允许在线条处深度不连续"的先验
# --------------------------------------------------------------------------------------

def extract_lines(view, width_frac: float = 0.008, min_contrast: float = 0.12):
    """从参考图里取"暗且细"的线条（不要求纯黑：深蓝、深灰的描线也算）。

    亮度图做灰度闭运算（核比线条宽）会把细的暗结构填平；闭运算结果 − 原图 = 暗细结构的强度（黑顶帽）。
    强度超过 min_contrast（0~1）的前景像素算线条。大片的深色区域（深色裙子）不是细结构，不会被当成线。
    返回 (line bool[H,W], strength float[H,W], 核大小)。"""
    H = view.mask.shape[0]
    k = 2 * max(2, int(round(width_frac * H))) + 1
    lum = (view.image[..., :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)) / 255.0
    fg = view.hard_mask
    _, ind = ndi.distance_transform_edt(~fg, return_indices=True)
    lum = lum[ind[0], ind[1]]                             # 背景填成最近的前景亮度，避免把轮廓外侧当成对比
    strength = ndi.grey_closing(lum, size=(k, k)) - lum
    line = (strength > min_contrast) & fg
    return line, strength, k


def line_diagnostics(view, width_frac: float = 0.008, min_contrast: float = 0.12, flat_std: float = 0.10):
    """检验一张画稿能不能支撑"深度只在线条处不连续"的先验。返回 (指标 dict, 图层 dict)。

    * 线条是否清晰：线宽（像素）、对比度、模糊程度（线条像素里"半深不浅"的比例）。
    * 外轮廓是否描了线：轮廓边界上有多大比例在线条 2 px 以内。
    * 封闭区域是否良定义：用线条把前景切成区域后——
        - leak_fraction：把线条加粗 1 px（补上小缺口）后，原来的一个区域会不会裂成几块。会裂说明线条有缺口，
          区域是"漏"的。按面积计的比例。
        - impure_fraction：平涂画稿里一个区域应该是一种颜色。区域内颜色标准差超过 flat_std 的面积比例；
          大说明线条没把不同颜色的部分隔开（或者画稿不是平涂）。
    阈值是经验值，判断结果只说明"值不值得启用先验"，不是硬性保证。"""
    from skimage.morphology import skeletonize
    fg = view.hard_mask
    H = fg.shape[0]
    line, strength, k = extract_lines(view, width_frac, min_contrast)
    n_line = int(line.sum())
    out = {"view": view.id, "image_height": int(H), "figure_height_px": int(np.ptp(np.nonzero(fg)[0]) + 1),
           "kernel_px": int(k), "line_pixel_fraction": round(n_line / max(1, fg.sum()), 4)}
    if n_line < 50:
        out.update({"ok": False, "reason": "几乎没有检测到线条"})
        return out, {"line": line, "labels": np.zeros(fg.shape, np.int32)}
    sk = skeletonize(line)
    width = n_line / max(1, int(sk.sum()))
    core = strength[line]
    out["line_width_px"] = round(float(width), 2)
    out["line_contrast_median"] = round(float(np.median(core)), 3)
    # 模糊：线条附近（加粗 1 px 的范围内）强度落在 [0.3, 0.7]×阈值上方中位数 的"过渡"像素占比
    near = ndi.binary_dilation(line, iterations=1) & fg
    ref = float(np.median(core))
    out["soft_edge_fraction"] = round(float(((strength[near] > 0.25 * ref) & (strength[near] < 0.6 * ref)).mean()), 3)
    # 外轮廓描线覆盖率
    edge = fg & ~ndi.binary_erosion(fg)
    d_line = ndi.distance_transform_edt(~line)
    out["outline_coverage"] = round(float((d_line[edge] <= 2.5).mean()), 3)
    # 区域
    st4 = ndi.generate_binary_structure(2, 1)
    lab, n = ndi.label(fg & ~line, structure=st4)
    lab2, _ = ndi.label(fg & ~ndi.binary_dilation(line, iterations=1), structure=st4)
    area = np.bincount(lab.ravel(), minlength=n + 1).astype(float)
    area[0] = 0
    big = area >= max(20.0, 2e-4 * fg.sum())              # 太小的碎片不计
    out["regions"] = int(big.sum())
    out["tiny_fragment_area_fraction"] = round(float(area[~big].sum() / max(1.0, area.sum())), 4)
    # 漏：区域在补缺口后的最大连通块占它（未被加粗线条吃掉的部分）的比例
    m = (lab > 0) & (lab2 > 0)
    pair = lab[m].astype(np.int64) * (int(lab2.max()) + 1) + lab2[m]
    up, cnt = np.unique(pair, return_counts=True)
    owner = up // (int(lab2.max()) + 1)
    tot = np.bincount(owner, weights=cnt, minlength=n + 1)
    mx = np.zeros(n + 1); np.maximum.at(mx, owner, cnt)
    leaky = big & (tot > 0) & (mx < 0.85 * np.maximum(tot, 1))
    out["leak_fraction"] = round(float(area[leaky].sum() / max(1.0, area[big].sum())), 4)
    # 颜色纯度
    rgb = view.image[..., :3].astype(np.float32) / 255.0
    idx = np.arange(1, n + 1)
    var = sum(ndi.variance(rgb[..., c], lab, idx) for c in range(3))
    std = np.zeros(n + 1); std[1:] = np.sqrt(np.maximum(var, 0))
    impure = big & (std > flat_std)
    out["impure_fraction"] = round(float(area[impure].sum() / max(1.0, area[big].sum())), 4)
    checks = {"line_width_px>=1.5": out["line_width_px"] >= 1.5,
              "line_contrast_median>=0.2": out["line_contrast_median"] >= 0.2,
              "outline_coverage>=0.8": out["outline_coverage"] >= 0.8,
              "leak_fraction<=0.15": out["leak_fraction"] <= 0.15,
              "impure_fraction<=0.25": out["impure_fraction"] <= 0.25}
    out["checks"] = {k2: bool(v) for k2, v in checks.items()}
    out["ok"] = bool(all(checks.values()))
    flag = np.zeros(fg.shape, np.uint8)                   # 1 = 正常区域, 2 = 漏, 3 = 颜色不纯, 4 = 线条
    flag[lab > 0] = 1
    flag[leaky[lab] & (lab > 0)] = 2
    flag[impure[lab] & (lab > 0)] = 3
    flag[line] = 4
    return out, {"line": line, "labels": lab, "flag": flag, "strength": strength}


def depth_line_pairs(mi, view, line, unit, tau_px: float = 3.0, stride: int = 1, dilate_px: int = 1):
    """为一个视图准备线条先验的数据：前景像素的固定射线，以及"相邻且中间没有线条"的像素对。

    * 射线取自求导相机（与轮廓拟合用的是同一台），方向固定，不随网格变。
    * 相邻 = 水平或竖直相隔 stride 个像素；两端都在参考轮廓内，且连线上（含两端，线条先加粗 dilate_px）没有线条。
    * 容差 tau = tau_px × stride × 像素的世界尺寸：相邻像素深度差在这以内算"连续的斜面"，不罚
      （tau_px=3 相当于允许约 72° 以内的倾斜）。
    unit 是损失的长度单位（体素边长）。"""
    cam = view.ad_camera or view.camera
    H, W = view.mask.shape
    s = max(1, int(stride))
    fg = view.hard_mask
    blk = ndi.binary_dilation(line, iterations=dilate_px) if dilate_px > 0 else np.asarray(line, bool)
    ys, xs = np.mgrid[0:H:s, 0:W:s]
    node = fg[ys, xs] & ~blk[ys, xs]
    idx = -np.ones(node.shape, np.int64)
    idx[node] = np.arange(int(node.sum()))
    # 两个网格点之间（不含端点）有没有线条
    bh = np.zeros(node.shape, bool); bv = np.zeros(node.shape, bool)
    for k in range(1, s):
        xx = np.minimum(xs + k, W - 1); yy = np.minimum(ys + k, H - 1)
        bh |= blk[ys, xx]; bv |= blk[yy, xs]
    ph = node[:, :-1] & node[:, 1:] & ~bh[:, :-1]
    pv = node[:-1, :] & node[1:, :] & ~bv[:-1, :]
    ia = np.concatenate([idx[:, :-1][ph], idx[:-1, :][pv]])
    ib = np.concatenate([idx[:, 1:][ph], idx[1:, :][pv]])
    uv = np.stack([xs[node] + 0.5, ys[node] + 0.5], -1).astype(np.float64)
    d, f, r, u = cam.basis()
    if cam.projection == "orthographic":
        a = uv[:, 0] - W / 2 - cam.center_offset_px[0]
        b = -(uv[:, 1] - H / 2 - cam.center_offset_px[1])
        O = np.asarray(cam.target, float) + (a[:, None] * r + b[:, None] * u) / cam.ppu + cam.cam_distance() * d
        D = np.repeat(f[None], len(uv), 0)
        px = 1.0 / cam.ppu
    else:
        sc = (H / 2) / np.tan(np.radians(cam.fov_y_deg) / 2)
        a = uv[:, 0] - W / 2 - cam.center_offset_px[0]
        b = -(uv[:, 1] - H / 2 - cam.center_offset_px[1])
        D = f[None] + (a[:, None] / sc) * r + (b[:, None] / sc) * u
        D /= np.linalg.norm(D, axis=1, keepdims=True)
        O = np.repeat(np.asarray(cam.origin(), float)[None], len(uv), 0)
        px = float(cam.distance) / sc                    # target 深度处一个像素的世界尺寸
    F32 = lambda x: mi.Float(np.ascontiguousarray(x, np.float32))
    return {"o": mi.Point3f(F32(O[:, 0]), F32(O[:, 1]), F32(O[:, 2])),
            "d": mi.Vector3f(F32(D[:, 0]), F32(D[:, 1]), F32(D[:, 2])),
            "cos": F32(D @ f), "ia": mi.UInt32(ia.astype(np.uint32)), "ib": mi.UInt32(ib.astype(np.uint32)),
            "tau": float(tau_px * s * px), "unit": float(unit), "n_pairs": int(len(ia)), "n_rays": int(len(uv)),
            "uv": uv, "pairs_np": (ia, ib)}


def depth_line_loss(mi, dr, scene, data, per_pair: bool = False):
    """线条先验的损失：对每一对"中间没有线条"的相邻像素，罚 max(0, |Δ深度| − tau) / unit，取平均。

    深度用固定射线与场景求交得到（scene.ray_intersect），si.t 对顶点位置可导，所以梯度会把断开的两片表面
    沿视线方向互相拉近；命中哪个三角形的"切换"不求导。两端有一端没打到网格的像素对不计（那是轮廓项管的）。"""
    if data["n_pairs"] == 0:
        return mi.Float(0.0)
    si = scene.ray_intersect(mi.Ray3f(data["o"], data["d"]))
    z = dr.select(si.is_valid(), si.t * data["cos"], 0.0)          # 沿相机前向的深度
    hit = si.is_valid()
    za, zb = dr.gather(mi.Float, z, data["ia"]), dr.gather(mi.Float, z, data["ib"])
    ok = dr.gather(mi.Bool, hit, data["ia"]) & dr.gather(mi.Bool, hit, data["ib"])
    e = dr.select(ok, dr.maximum(dr.abs(za - zb) - data["tau"], 0.0), 0.0) / data["unit"]
    return e if per_pair else dr.sum(e) / data["n_pairs"]


def depth_line_selftest(workdir, log=print):
    """线条先验的自检（不依赖任何画稿）：正对相机的两块平板，前后错开一段，中间是一道深度台阶。

    1) 不给线条：损失 > 0；对"后板的深度"求导，自动微分与中心差分一致；沿负梯度走，台阶变小。
    2) 在台阶处给一条线：损失 = 0，梯度 = 0（台阶被允许）。
    3) 斜面（没有台阶、坡度在容差内）：损失 = 0（不会把正常的斜面压平）。
    任何一项不成立都抛 AssertionError。"""
    import mitsuba as mi, drjit as dr

    def quad(x0, x1, z0, z1):                              # x∈[x0,x1], y∈[0,1]，左边深度 z0、右边 z1
        V = np.array([[x0, 0, z0], [x1, 0, z1], [x1, 1, z1], [x0, 1, z0]], float)
        return V, np.array([[0, 1, 2], [0, 2, 3]])

    def run(step, slope, with_line):
        Va, Fa = quad(-0.5, 0.0, 0.0, 0.0)
        Vb, Fb = quad(0.0, 0.5, -step, -step - slope)
        V = np.concatenate([Va, Vb]); F = np.concatenate([Fa, Fb + 4])
        b = SceneBundle(make_parts((V, F), []), Path(workdir) / "depth_line_selftest", sppp=4)
        cam = Camera("orthographic", 64, 64, 0.0, 0.0, (0.0, 0.5, 0.0), ortho_height=1.25)
        mask = np.zeros((64, 64), np.float32)
        uv, _ = cam.project(V)
        mask[int(np.ceil(uv[:, 1].min())) + 1:int(uv[:, 1].max()) - 1, int(np.ceil(uv[:, 0].min())) + 1:int(uv[:, 0].max()) - 1] = 1
        view = View("t", "fit", cam, np.zeros((64, 64, 4), np.uint8), mask, "explicit")
        line = np.zeros((64, 64), bool)
        if with_line:
            line[:, 31:33] = True                          # 台阶在 x=0，即第 32 列的左边界
        data = depth_line_pairs(mi, view, line, unit=0.02, tau_px=3.0, dilate_px=1)
        key = b.key("body")
        base = mi.Float(V.astype(np.float32).ravel())
        sel = np.zeros(V.shape, np.float32); sel[4:, 2] = 1.0     # 后板整体沿 z 平移
        selj = mi.Float(sel.ravel())

        def loss(off):
            b.params[key] = base + selj * off
            b.params.update()
            return depth_line_loss(mi, dr, b.scene, data)
        off = mi.Float(0.0); dr.enable_grad(off)
        L = loss(off); dr.backward(L)
        g = float(np.array(dr.grad(off))[0]); L0 = _f(L)
        h = 1e-3
        with dr.suspend_grad():
            fd = (_f(loss(mi.Float(h))) - _f(loss(mi.Float(-h)))) / (2 * h)
            L_after = _f(loss(mi.Float(-0.02 * np.sign(g)))) if g != 0 else L0
        return {"loss": L0, "grad_ad": g, "grad_fd": fd, "loss_after_step": L_after, "pairs": data["n_pairs"]}

    r1 = run(0.2, 0.0, False)
    assert r1["loss"] > 0 and r1["grad_ad"] != 0, r1
    assert abs(r1["grad_ad"] - r1["grad_fd"]) <= 0.02 * abs(r1["grad_fd"]) + 1e-6, r1
    assert r1["loss_after_step"] < r1["loss"], r1
    r2 = run(0.2, 0.0, True)
    assert r2["loss"] == 0.0 and r2["grad_ad"] == 0.0, r2
    r3 = run(0.0, 0.02, False)
    assert r3["loss"] == 0.0, r3
    out = {"step_no_line": r1, "step_with_line": r2, "slope_no_line": r3, "passed": True}
    log(f"线条先验自检: 无线台阶 loss={r1['loss']:.4f} grad AD/FD={r1['grad_ad']:.4f}/{r1['grad_fd']:.4f} "
        f"走一步后 {r1['loss_after_step']:.4f}；有线台阶 loss={r2['loss']}；斜面 loss={r3['loss']}")
    return out
