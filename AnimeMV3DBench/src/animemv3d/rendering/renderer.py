# -*- coding: utf-8 -*-
"""所有方法共享的统一离线渲染器。

后端：本项目自带的 CPU 软件光栅化器（``rasterizer.py``，numba）。选择它的原因：
本机/很多评测机没有 GPU 或 OpenGL 上下文；软件光栅化在任何机器上都得到**逐像素一致**
的结果，保证所有方法使用完全相同的相机、灯光、材质、背景与分辨率。

支持的渲染模式（``mode``）：

==============  =====================================================
textured        带纹理 + 固定灯光
unlit           只输出反照率（评估纹理忠实度时使用，避免光照干扰）
clay            统一灰色材质 + 固定灯光（纯几何比较）
normal          相机空间法线图（OpenGL 约定：+X 右, +Y 上, +Z 朝向相机）
depth           深度图（近亮远暗，固定量程）
silhouette      前景轮廓
wireframe       灰模 + 线框
==============  =====================================================
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from ..geometry.cameras import Camera
from ..geometry.mesh import MeshData
from .rasterizer import rasterize

RENDER_MODES = ("textured", "unlit", "clay", "normal", "depth", "silhouette", "wireframe")

# 固定灯光（相机空间方向，指向光源），所有方法完全一致
_LIGHTS = [
    (np.array([0.35, 0.55, 1.0]), 0.62),   # 主光
    (np.array([-0.6, 0.15, 0.7]), 0.22),   # 补光
]
_AMBIENT = 0.34
_CLAY = np.array([0.72, 0.72, 0.72])
_DEFAULT_ALBEDO = np.array([0.72, 0.72, 0.72])


def screen_vertices(mesh_vertices: np.ndarray, camera: Camera, scale: int = 1) -> np.ndarray:
    """世界顶点 → 光栅化器需要的 (u, v, depth, w)。scale 为超采样倍数。"""
    uv, depth = camera.project(mesh_vertices)
    w = np.ones_like(depth) if camera.is_orthographic else depth
    return np.concatenate([uv * scale, depth[:, None], w[:, None]], axis=1)


def rasterize_mesh(mesh: MeshData, camera: Camera, scale: int = 1) -> Dict[str, np.ndarray]:
    """光栅化并返回缓冲：face_id / bary / depth（分辨率 = 相机分辨率 × scale）。"""
    sv = screen_vertices(mesh.vertices, camera, scale)
    near = -1e30 if camera.is_orthographic else max(camera.near, 1e-6)
    face_id, bary, depth = rasterize(sv, mesh.faces, camera.height * scale, camera.width * scale, near=near)
    return {"face_id": face_id, "bary": bary, "depth": depth, "screen_verts": sv}


def _sample_texture(tex: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """双线性采样（repeat 寻址）。uv 的 v 轴向上。返回 (N,3) float [0,1]。"""
    h, w = tex.shape[:2]
    u = uv[:, 0] - np.floor(uv[:, 0])
    v = uv[:, 1] - np.floor(uv[:, 1])
    x = u * w - 0.5
    y = (1.0 - v) * h - 0.5
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx = (x - x0)[:, None]
    fy = (y - y0)[:, None]
    x1 = (x0 + 1) % w
    y1 = np.clip(y0 + 1, 0, h - 1)
    x0 = x0 % w
    y0 = np.clip(y0, 0, h - 1)
    t = tex[..., :3].astype(np.float32) / 255.0
    c = (t[y0, x0] * (1 - fx) * (1 - fy) + t[y0, x1] * fx * (1 - fy)
         + t[y1, x0] * (1 - fx) * fy + t[y1, x1] * fx * fy)
    return c


def _albedo(mesh: MeshData, fid: np.ndarray, bary: np.ndarray) -> np.ndarray:
    """前景像素的反照率 (N,3)。"""
    tri = mesh.faces[fid]
    out = np.tile(_DEFAULT_ALBEDO, (len(fid), 1)).astype(np.float32)
    if mesh.vertex_colors is not None:
        vc = mesh.vertex_colors[tri]                       # (N,3,3)
        out = (vc * bary[:, :, None]).sum(1).astype(np.float32)
    if mesh.has_texture:
        uv = (mesh.uvs[tri] * bary[:, :, None]).sum(1)
        fm = mesh.face_material[fid] if mesh.face_material is not None else np.zeros(len(fid), np.int64)
        for mi, tex in enumerate(mesh.textures):
            if tex is None:
                continue
            sel = fm == mi
            if not sel.any():
                continue
            col = _sample_texture(tex, uv[sel])
            if mi < len(mesh.base_colors):
                col = col * np.asarray(mesh.base_colors[mi][:3], dtype=np.float32)
            out[sel] = col
    return np.clip(out, 0.0, 1.0)


def _camera_normals(mesh: MeshData, camera: Camera, fid: np.ndarray, bary: np.ndarray,
                    smooth: bool, two_sided: bool, view_dirs_cam: Optional[np.ndarray]) -> np.ndarray:
    """前景像素的相机空间法线 (N,3)。"""
    if smooth:
        vn = mesh.vertex_normals()
        n = (vn[mesh.faces[fid]] * bary[:, :, None]).sum(1)
    else:
        n = mesh.face_normals()[fid]
    n_cam = n @ camera.c2w[:3, :3]           # R^T n  （行向量右乘 R）
    n_cam /= np.maximum(np.linalg.norm(n_cam, axis=1, keepdims=True), 1e-12)
    if two_sided:
        # 朝向观察者一侧：正交相机视线为 (0,0,1)；透视相机用逐像素视线
        if view_dirs_cam is None:
            flip = n_cam[:, 2] < 0
        else:
            flip = (n_cam * view_dirs_cam).sum(1) < 0
        n_cam[flip] *= -1.0
    return n_cam


def _lighting(n_cam: np.ndarray) -> np.ndarray:
    shade = np.full(len(n_cam), _AMBIENT, dtype=np.float32)
    for d, inten in _LIGHTS:
        d = d / np.linalg.norm(d)
        shade += inten * np.clip(n_cam @ d, 0.0, None).astype(np.float32)
    return shade


def _downsample(img: np.ndarray, s: int) -> np.ndarray:
    if s == 1:
        return img
    h, w = img.shape[0] // s, img.shape[1] // s
    return img[: h * s, : w * s].reshape(h, s, w, s, -1).mean(axis=(1, 3))


def depth_range(camera: Camera, radius: float = 0.75) -> Tuple[float, float]:
    """深度图的固定量程：以原点为中心、半径 radius 的球。所有方法一致。"""
    d0 = float(-camera.world_to_camera(np.zeros((1, 3)))[0, 2])
    return d0 - radius, d0 + radius


def render_mesh(
    mesh: MeshData,
    camera: Camera,
    mode: str = "textured",
    supersample: int = 2,
    background: Optional[Sequence[float]] = (1.0, 1.0, 1.0),
    smooth_normals: bool = True,
    two_sided: bool = True,
    wire_width: float = 1.0,
    return_float: bool = False,
    buffers: Optional[Dict[str, np.ndarray]] = None,
) -> np.ndarray:
    """渲染单张图。

    返回 ``uint8 (H,W,4)`` RGBA；``background`` 不为 None 时 RGB 已与背景合成（alpha 仍保留前景覆盖率）。
    ``return_float=True`` 时返回 float32 [0,1]。
    """
    if mode not in RENDER_MODES:
        raise ValueError(f"未知渲染模式 {mode}，支持 {RENDER_MODES}")
    s = max(1, int(supersample))
    buf = buffers if buffers is not None else rasterize_mesh(mesh, camera, s)
    face_id, bary_img, depth_img = buf["face_id"], buf["bary"], buf["depth"]
    H, W = face_id.shape
    fg = face_id >= 0
    rgb = np.zeros((H, W, 3), dtype=np.float32)
    alpha = fg.astype(np.float32)
    if fg.any():
        fid = face_id[fg].astype(np.int64)
        bary = bary_img[fg].astype(np.float64)
        view_dirs = None
        if not camera.is_orthographic and mode in ("textured", "clay", "normal", "wireframe"):
            ys, xs = np.nonzero(fg)
            x = ((xs + 0.5) / s - camera.cx) / camera.fx
            y = (camera.cy - (ys + 0.5) / s) / camera.fy
            vd = np.stack([-x, -y, np.ones_like(x)], 1)     # 表面点 → 相机（相机空间）
            view_dirs = vd / np.linalg.norm(vd, axis=1, keepdims=True)
        if mode == "silhouette":
            col = np.ones((len(fid), 3), dtype=np.float32)
        elif mode == "unlit":
            col = _albedo(mesh, fid, bary)
        elif mode == "depth":
            near, far = depth_range(camera)
            d = depth_img[fg]
            g = 1.0 - np.clip((d - near) / (far - near), 0.0, 1.0)
            col = np.repeat((0.08 + 0.92 * g)[:, None], 3, 1).astype(np.float32)
        else:
            n_cam = _camera_normals(mesh, camera, fid, bary, smooth_normals, two_sided, view_dirs)
            if mode == "normal":
                col = (n_cam * 0.5 + 0.5).astype(np.float32)
            else:
                base = _albedo(mesh, fid, bary) if mode == "textured" else np.tile(_CLAY, (len(fid), 1)).astype(np.float32)
                col = np.clip(base * _lighting(n_cam)[:, None], 0.0, 1.0)
                if mode == "wireframe":
                    sv = buf["screen_verts"]
                    tri = sv[mesh.faces[fid]][:, :, :2]                     # (N,3,2) 像素坐标
                    e = np.stack([tri[:, 2] - tri[:, 1], tri[:, 0] - tri[:, 2], tri[:, 1] - tri[:, 0]], 1)
                    area2 = np.abs(e[:, 0, 0] * e[:, 1, 1] - e[:, 0, 1] * e[:, 1, 0])
                    heights = area2[:, None] / np.maximum(np.linalg.norm(e, axis=2), 1e-9)  # 顶点到对边的像素高度
                    # 透视校正重心坐标近似当作屏幕重心坐标使用（线框只做可视化）
                    dist = (bary * heights).min(1)
                    line = np.clip(1.0 - dist / (wire_width * s), 0.0, 1.0)[:, None].astype(np.float32)
                    col = col * (1 - line) + np.array([0.05, 0.08, 0.15], np.float32) * line
        rgb[fg] = col
    rgba = np.concatenate([rgb * alpha[..., None], alpha[..., None]], axis=2)  # 预乘 alpha 后再降采样
    rgba = _downsample(rgba, s).astype(np.float32)
    a = rgba[..., 3:4]
    if background is None:
        rgb_out = np.where(a > 1e-6, rgba[..., :3] / np.maximum(a, 1e-6), 0.0)
    elif mode == "silhouette":
        rgb_out = np.repeat(a, 3, axis=2)       # 轮廓图：黑底白前景
    else:
        bg = np.asarray(background, dtype=np.float32).reshape(1, 1, 3)
        rgb_out = rgba[..., :3] + (1.0 - a) * bg
    out = np.concatenate([np.clip(rgb_out, 0, 1), a], axis=2)
    if return_float:
        return out.astype(np.float32)
    return (out * 255.0 + 0.5).astype(np.uint8)


def render_depth_raw(mesh: MeshData, camera: Camera) -> Tuple[np.ndarray, np.ndarray]:
    """原始深度（浮点，背景 inf）与前景 mask，不做超采样。用于遮挡检测。"""
    buf = rasterize_mesh(mesh, camera, 1)
    return buf["depth"], buf["face_id"] >= 0


def render_silhouette(mesh: MeshData, camera: Camera, supersample: int = 1) -> np.ndarray:
    """前景覆盖率 (H,W) float32 [0,1]。"""
    return render_mesh(mesh, camera, "silhouette", supersample=supersample, return_float=True)[..., 3]


def render_multiview(
    mesh: MeshData,
    cameras: Union[Dict[str, Camera], Sequence[Camera]],
    modes: Iterable[str] = ("textured",),
    supersample: int = 2,
    background: Optional[Sequence[float]] = (1.0, 1.0, 1.0),
    **kwargs: Any,
) -> Dict[str, Dict[str, np.ndarray]]:
    """对一组相机、一组模式渲染。返回 ``{view_name: {mode: uint8 RGBA}}``。

    同一相机的多个模式复用一次光栅化结果。
    """
    if not isinstance(cameras, dict):
        cameras = {c.name or f"view_{i:03d}": c for i, c in enumerate(cameras)}
    out: Dict[str, Dict[str, np.ndarray]] = {}
    for name, cam in cameras.items():
        buf = rasterize_mesh(mesh, cam, max(1, int(supersample)))
        out[name] = {
            m: render_mesh(mesh, cam, m, supersample=supersample, background=background, buffers=buf, **kwargs)
            for m in modes
        }
    return out
