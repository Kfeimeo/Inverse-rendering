# -*- coding: utf-8 -*-
"""转台渲染与视频写出。"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..geometry.cameras import turntable_cameras
from ..geometry.mesh import MeshData
from .renderer import render_mesh


def write_video(frames: Sequence[np.ndarray], path, fps: int = 12) -> Path:
    """写 H.264 MP4（yuv420p，浏览器 / Notebook 可直接播放）。帧尺寸会被裁成偶数。"""
    import imageio.v2 as imageio

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    h2, w2 = h - h % 2, w - w % 2
    with imageio.get_writer(str(path), fps=fps, codec="libx264", quality=8, macro_block_size=1,
                            pixelformat="yuv420p", ffmpeg_log_level="error") as wr:
        for f in frames:
            wr.append_data(np.ascontiguousarray(f[:h2, :w2, :3]))
    return path


def turntable_frames(mesh: MeshData, n_frames: int = 36, size: int = 512, mode: str = "textured",
                     camera_type: str = "orthographic", ortho_scale: float = 1.0 / 0.85,
                     fov_y_deg: float = 30.0, elevation_deg: float = 0.0, convention: str = "camera",
                     supersample: int = 2, background=(1.0, 1.0, 1.0)) -> List[np.ndarray]:
    cams = turntable_cameras(n_frames, camera_type, size, ortho_scale, fov_y_deg, elevation_deg, convention)
    return [render_mesh(mesh, c, mode, supersample=supersample, background=background)[..., :3] for c in cams]


def render_turntable(mesh: MeshData, path, n_frames: int = 36, fps: int = 12, size: int = 512,
                     mode: str = "textured", **kwargs: Any) -> Path:
    """渲染 360° 水平环绕视频。所有方法使用完全相同的相机轨迹与灯光。"""
    return write_video(turntable_frames(mesh, n_frames, size, mode, **kwargs), path, fps)


def label_frame(frame: np.ndarray, text: str, height: int = 26) -> np.ndarray:
    """在帧上方加一条文字标签。"""
    from PIL import Image, ImageDraw

    from .visualization import get_font

    bar = Image.new("RGB", (frame.shape[1], height), (255, 255, 255))
    d = ImageDraw.Draw(bar)
    d.text((6, 4), text, fill=(20, 20, 20), font=get_font(15))
    return np.concatenate([np.asarray(bar), frame[..., :3]], axis=0)


def combined_turntable(meshes: Dict[str, MeshData], path, n_frames: int = 36, fps: int = 12, size: int = 320,
                       mode: str = "textured", **kwargs: Any) -> Optional[Path]:
    """所有方法同步旋转的合并视频（横向拼接，每列一个方法）。"""
    if not meshes:
        return None
    cols = {name: turntable_frames(m, n_frames, size, mode, **kwargs) for name, m in meshes.items()}
    frames = []
    for i in range(n_frames):
        frames.append(np.concatenate([label_frame(fr[i], name) for name, fr in cols.items()], axis=1))
    return write_video(frames, path, fps)
