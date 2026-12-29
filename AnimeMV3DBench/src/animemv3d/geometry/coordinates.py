# -*- coding: utf-8 -*-
"""坐标系转换工具。

本文件只放**通用**的坐标变换（相机约定互转、轴置换、法线变换）。
各模型专属的坐标转换写在对应 worker 里（它们运行在独立环境中），并通过
response 的 ``raw_to_canonical`` 把结果告诉主环境；主环境侧的对应说明见
``MODEL_CONVENTIONS``（仅作文档/自检用途，真实矩阵以 worker 返回为准）。
"""
from __future__ import annotations

import math
from typing import Dict

import numpy as np

# 相机约定互转（右乘到 c2w 上）：OpenCV 相机 (+X 右, +Y 下, 看向 +Z) ↔ OpenGL 相机 (+X 右, +Y 上, 看向 −Z)
OPENCV_TO_OPENGL_CAM = np.diag([1.0, -1.0, -1.0, 1.0])
OPENGL_TO_OPENCV_CAM = OPENCV_TO_OPENGL_CAM  # 自逆


def c2w_opengl_to_opencv(c2w: np.ndarray) -> np.ndarray:
    return np.asarray(c2w, dtype=np.float64) @ OPENGL_TO_OPENCV_CAM


def c2w_opencv_to_opengl(c2w: np.ndarray) -> np.ndarray:
    return np.asarray(c2w, dtype=np.float64) @ OPENCV_TO_OPENGL_CAM


def rotation_x(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1.0]])


def rotation_y(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1.0]])


def rotation_z(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])


# Z-up 右手系（Blender 风格：+Z 上，物体正面朝 −Y）→ canonical（+Y 上，正面朝 +Z）
#   x' = x, y' = z, z' = -y
ZUP_FRONT_NEG_Y_TO_CANONICAL = np.array(
    [[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1.0]]
)


def axis_permutation(src_up: str, src_front: str) -> np.ndarray:
    """由“源坐标系中哪个轴朝上、哪个轴是物体正面朝向”构造到 canonical 的旋转。

    例::

        axis_permutation("+z", "-y")  # Blender 风格
        axis_permutation("+y", "+z")  # 已经是 canonical → 单位阵

    要求 up 与 front 正交；结果保证是右手旋转（det=+1）。
    """
    def vec(s: str) -> np.ndarray:
        sign = -1.0 if s[0] == "-" else 1.0
        v = np.zeros(3)
        v["xyz".index(s[-1].lower())] = sign
        return v

    up, front = vec(src_up), vec(src_front)
    if abs(float(up @ front)) > 1e-9:
        raise ValueError("up 与 front 必须正交")
    left = np.cross(up, front)  # canonical: X = Y × Z
    R = np.stack([left, up, front], axis=0)  # 行向量：源坐标 → canonical 分量
    T = np.eye(4)
    T[:3, :3] = R
    assert abs(np.linalg.det(R) - 1.0) < 1e-9
    return T


def transform_points(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    T = np.asarray(T, dtype=np.float64)
    pts = np.asarray(pts, dtype=np.float64)
    return pts @ T[:3, :3].T + T[:3, 3]


def transform_normals(T: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """用 4×4 变换的线性部分变换法线（逆转置），并重新单位化。"""
    A = np.asarray(T, dtype=np.float64)[:3, :3]
    n = np.asarray(normals, dtype=np.float64) @ np.linalg.inv(A)
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)


def is_rotation(T: np.ndarray, allow_reflection: bool = False, tol: float = 1e-6) -> bool:
    R = np.asarray(T, dtype=np.float64)[:3, :3]
    ok = np.allclose(R @ R.T, np.eye(3), atol=tol)
    det = np.linalg.det(R)
    return bool(ok and (abs(abs(det) - 1.0) < tol if allow_reflection else abs(det - 1.0) < tol))


# 各模型坐标约定备忘（文档用途；以各 worker 返回的 raw_to_canonical 及 docs/adapters/*.md 为准）
MODEL_CONVENTIONS: Dict[str, str] = {
    "pixal3d_mv": "见 docs/adapters/pixal3d_mv.md",
    "hunyuan3d_2mv": "见 docs/adapters/hunyuan3d_2mv.md",
    "trellis": "见 docs/adapters/trellis.md",
    "instantmesh": "见 docs/adapters/instantmesh.md",
    "lgm": "见 docs/adapters/lgm.md",
}
