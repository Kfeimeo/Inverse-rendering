# -*- coding: utf-8 -*-
"""统一相机系统。

基准（canonical）世界坐标系
--------------------------
- 右手系，+Y 向上，X 为水平轴，Z 为深度轴；
- 角色正面朝 +Z：正面相机在 +Z，背面相机在 −Z，全部朝向原点；
- 方位角 ``azimuth_deg`` 绕 +Y 旋转：0° 相机在 +Z，90° 在 +X，180° 在 −Z，270° 在 −X；
- 角色面朝 +Z 时，角色**自身的左手**在 +X。

相机坐标约定
------------
内部统一使用 **OpenGL 相机约定**：相机 +X 向右、+Y 向上、**看向 −Z**。
``c2w`` 把相机坐标变到世界坐标。

像素约定
--------
``u`` 向右、``v`` 向下，像素中心在 ``(i+0.5, j+0.5)``::

    透视:  u = fx * x_c / (-z_c) + cx      v = cy - fy * y_c / (-z_c)
    正交:  u = fx * x_c + cx               v = cy - fy * y_c        (fx, fy 单位：px / 世界单位)

left / right 的含义
-------------------
默认 ``left_right_convention = "camera"``：left/right 表示**相机所在位置（观察者视角）**，
即从正面看过去画面左侧的方向。left 相机在 −X（az=270°），看到的是角色自身的右半身，
画面中角色面朝右；right 相机在 +X（az=90°）。
设为 ``"character"`` 时 left 表示角色自身左侧（相机在 +X，az=90°）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

VIEW_ORDER = ["front", "back", "left", "right"]

# “朝 left 相机方向转过的角度” → 视图名（用于 8 方向对比矩阵）
_TOWARD_LEFT_ANGLE = {
    "front": 0.0,
    "front_left": 45.0,
    "left": 90.0,
    "back_left": 135.0,
    "back": 180.0,
    "back_right": 225.0,
    "right": 270.0,
    "front_right": 315.0,
}

COMPARISON_VIEWS = [
    "front", "front_left", "left", "back_left", "back", "back_right", "right", "front_right",
]


def view_azimuth(name: str, convention: str = "camera") -> float:
    """视图名 → canonical 方位角（度）。

    convention="camera"   : left 相机在 −X（az=270°）
    convention="character": left 相机在 +X（az=90°，角色自身左侧）
    """
    if name not in _TOWARD_LEFT_ANGLE:
        raise KeyError(f"未知视图名: {name}（支持 {list(_TOWARD_LEFT_ANGLE)}）")
    theta = _TOWARD_LEFT_ANGLE[name]
    if convention == "camera":
        return (-theta) % 360.0
    if convention == "character":
        return theta % 360.0
    raise ValueError(f"left_right_convention 只能是 camera 或 character，收到 {convention!r}")


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """构造 OpenGL 约定的 c2w（相机看向 −Z）。"""
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    back = eye - target
    back /= np.linalg.norm(back)
    right = np.cross(up, back)
    n = np.linalg.norm(right)
    if n < 1e-8:  # 视线与 up 平行（正俯视/仰视），换一个辅助 up
        right = np.cross(np.array([0.0, 0.0, -1.0 if back[1] > 0 else 1.0]), back)
        n = np.linalg.norm(right)
    right /= n
    true_up = np.cross(back, right)
    c2w = np.eye(4)
    c2w[:3, 0] = right
    c2w[:3, 1] = true_up
    c2w[:3, 2] = back
    c2w[:3, 3] = eye
    return c2w


def orbit_position(azimuth_deg: float, elevation_deg: float, distance: float) -> np.ndarray:
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    return distance * np.array([math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)])


@dataclass
class Camera:
    """统一相机（正交 / 透视）。"""

    type: str                      # "orthographic" | "perspective"
    c2w: np.ndarray                # 4x4，OpenGL 约定
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    near: float = 0.01
    far: float = 100.0
    name: str = ""
    azimuth_deg: Optional[float] = None
    elevation_deg: Optional[float] = None

    def __post_init__(self) -> None:
        self.c2w = np.asarray(self.c2w, dtype=np.float64).reshape(4, 4)
        if self.type not in ("orthographic", "perspective"):
            raise ValueError(f"未知相机类型: {self.type}")

    # ---- 基本属性 ----------------------------------------------------------
    @property
    def w2c(self) -> np.ndarray:
        R = self.c2w[:3, :3]
        t = self.c2w[:3, 3]
        out = np.eye(4)
        out[:3, :3] = R.T
        out[:3, 3] = -R.T @ t
        return out

    @property
    def position(self) -> np.ndarray:
        return self.c2w[:3, 3].copy()

    @property
    def forward(self) -> np.ndarray:
        """世界坐标下的观察方向（相机 −Z）。"""
        return -self.c2w[:3, 2].copy()

    @property
    def right(self) -> np.ndarray:
        return self.c2w[:3, 0].copy()

    @property
    def up(self) -> np.ndarray:
        return self.c2w[:3, 1].copy()

    @property
    def distance(self) -> float:
        return float(np.linalg.norm(self.position))

    @property
    def is_orthographic(self) -> bool:
        return self.type == "orthographic"

    @property
    def ortho_scale(self) -> Optional[float]:
        """正交相机画面高度对应的世界长度。"""
        return self.height / self.fy if self.is_orthographic else None

    @property
    def fov_y_deg(self) -> Optional[float]:
        if self.is_orthographic:
            return None
        return math.degrees(2.0 * math.atan(self.height / (2.0 * self.fy)))

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    # ---- 投影 / 反投影 ------------------------------------------------------
    def world_to_camera(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, dtype=np.float64)
        w2c = self.w2c
        return pts @ w2c[:3, :3].T + w2c[:3, 3]

    def project(self, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """世界点 → (像素坐标 (N,2)，深度 (N,))。深度沿观察方向为正。"""
        pc = self.world_to_camera(pts)
        depth = -pc[..., 2]
        if self.is_orthographic:
            u = self.fx * pc[..., 0] + self.cx
            v = self.cy - self.fy * pc[..., 1]
        else:
            safe = np.where(np.abs(depth) < 1e-12, 1e-12, depth)
            u = self.fx * pc[..., 0] / safe + self.cx
            v = self.cy - self.fy * pc[..., 1] / safe
        return np.stack([u, v], axis=-1), depth

    def unproject(self, uv: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """(像素坐标, 深度) → 世界点。project 的逆运算。"""
        uv = np.asarray(uv, dtype=np.float64)
        depth = np.asarray(depth, dtype=np.float64)
        if self.is_orthographic:
            x = (uv[..., 0] - self.cx) / self.fx
            y = (self.cy - uv[..., 1]) / self.fy
        else:
            x = (uv[..., 0] - self.cx) / self.fx * depth
            y = (self.cy - uv[..., 1]) / self.fy * depth
        pc = np.stack([x, y, -depth], axis=-1)
        return pc @ self.c2w[:3, :3].T + self.c2w[:3, 3]

    def pixel_rays(self) -> Tuple[np.ndarray, np.ndarray]:
        """每个像素中心的世界空间光线 (origin (H,W,3), direction (H,W,3))。"""
        us, vs = np.meshgrid(np.arange(self.width) + 0.5, np.arange(self.height) + 0.5)
        x = (us - self.cx) / self.fx
        y = (self.cy - vs) / self.fy
        R, t = self.c2w[:3, :3], self.c2w[:3, 3]
        if self.is_orthographic:
            o_c = np.stack([x, y, np.zeros_like(x)], -1)
            origins = o_c @ R.T + t
            dirs = np.broadcast_to(self.forward, origins.shape).copy()
        else:
            d_c = np.stack([x, y, -np.ones_like(x)], -1)
            d_c /= np.linalg.norm(d_c, axis=-1, keepdims=True)
            dirs = d_c @ R.T
            origins = np.broadcast_to(t, dirs.shape).copy()
        return origins, dirs

    def view_dirs_to(self, pts: np.ndarray) -> np.ndarray:
        """从表面点指向相机的单位方向（用于法线朝向加权）。"""
        if self.is_orthographic:
            return np.broadcast_to(-self.forward, np.asarray(pts).shape).copy()
        d = self.position - np.asarray(pts, dtype=np.float64)
        return d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-12)

    # ---- 变换 --------------------------------------------------------------
    def with_image_affine(self, scale: float, tx: float, ty: float,
                          width: Optional[int] = None, height: Optional[int] = None) -> "Camera":
        """图像做了各向同性缩放 + 平移 ``u' = s*u + tx, v' = s*v + ty`` 后的新相机。

        预处理（裁剪/缩放/居中）必须通过它同步更新内参。
        """
        return replace(
            self,
            fx=self.fx * scale, fy=self.fy * scale,
            cx=self.cx * scale + tx, cy=self.cy * scale + ty,
            width=int(width if width is not None else self.width),
            height=int(height if height is not None else self.height),
            c2w=self.c2w.copy(),
        )

    def resized(self, width: int, height: int) -> "Camera":
        """整幅图等比例缩放到新分辨率。"""
        sx, sy = width / self.width, height / self.height
        return replace(self, fx=self.fx * sx, fy=self.fy * sy, cx=self.cx * sx, cy=self.cy * sy,
                       width=int(width), height=int(height), c2w=self.c2w.copy())

    def transformed(self, T: np.ndarray) -> "Camera":
        """世界做刚体变换 T（x' = T x）后的等价相机。"""
        return replace(self, c2w=np.asarray(T, dtype=np.float64) @ self.c2w)

    # ---- 序列化 ------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.type,
            "width": int(self.width),
            "height": int(self.height),
            "c2w": self.c2w.tolist(),
            "K": self.K.tolist(),
            "ortho_scale": self.ortho_scale,
            "fov_y_deg": self.fov_y_deg,
            "distance": self.distance,
            "near": self.near,
            "far": self.far,
            "name": self.name,
            "azimuth_deg": self.azimuth_deg,
            "elevation_deg": self.elevation_deg,
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Camera":
        K = np.asarray(d["K"], dtype=np.float64)
        return Camera(
            type=d["type"], c2w=np.asarray(d["c2w"], dtype=np.float64),
            width=int(d["width"]), height=int(d["height"]),
            fx=float(K[0, 0]), fy=float(K[1, 1]), cx=float(K[0, 2]), cy=float(K[1, 2]),
            near=float(d.get("near", 0.01)), far=float(d.get("far", 100.0)),
            name=d.get("name", ""), azimuth_deg=d.get("azimuth_deg"), elevation_deg=d.get("elevation_deg"),
        )


def make_camera(
    azimuth_deg: float,
    elevation_deg: float = 0.0,
    camera_type: str = "orthographic",
    width: int = 512,
    height: int = 512,
    ortho_scale: float = 1.0 / 0.85,
    fov_y_deg: float = 30.0,
    distance: Optional[float] = None,
    name: str = "",
    target: Sequence[float] = (0.0, 0.0, 0.0),
) -> Camera:
    """按方位角/俯仰角构造朝向原点的相机。

    - 正交：``ortho_scale`` 为画面高度对应的世界长度；
    - 透视：若未给 ``distance``，按 ``distance = (ortho_scale/2)/tan(fov/2)`` 计算，
      使位于原点处的物体与正交相机下的投影大小一致（长焦近正交近似）。
    """
    if camera_type == "perspective":
        if distance is None:
            distance = (ortho_scale / 2.0) / math.tan(math.radians(fov_y_deg) / 2.0)
        fy = (height / 2.0) / math.tan(math.radians(fov_y_deg) / 2.0)
        fx = fy
    elif camera_type == "orthographic":
        if distance is None:
            distance = 3.0
        fy = height / ortho_scale
        fx = fy
    else:
        raise ValueError(f"未知相机类型: {camera_type}")
    eye = orbit_position(azimuth_deg, elevation_deg, distance) + np.asarray(target, dtype=np.float64)
    c2w = look_at(eye, np.asarray(target, dtype=np.float64), np.array([0.0, 1.0, 0.0]))
    return Camera(
        type=camera_type, c2w=c2w, width=int(width), height=int(height),
        fx=fx, fy=fy, cx=width / 2.0, cy=height / 2.0,
        near=max(0.01, distance - 2.5), far=distance + 2.5,
        name=name, azimuth_deg=float(azimuth_deg) % 360.0, elevation_deg=float(elevation_deg),
    )


def camera_from_spec(spec: Dict[str, Any], defaults: Dict[str, Any], name: str = "") -> Camera:
    """从 cameras.json 的单个视图描述构造相机。

    支持三种写法（优先级从高到低）：
    1. 完整矩阵：``{"c2w": 4x4, "K": 3x3, "type": ..., "width": .., "height": ..}``
       其中 ``c2w_convention`` 可为 ``opengl``（默认）或 ``opencv``；
    2. 轨道参数：``{"azimuth_deg": .., "elevation_deg": .., "fov_y_deg"/"ortho_scale": ..}``；
    3. 空：使用视图名对应的默认方位角。
    """
    ctype = spec.get("type", defaults.get("type", "orthographic"))
    width = int(spec.get("width", defaults.get("width", 1024)))
    height = int(spec.get("height", defaults.get("height", 1024)))
    if "c2w" in spec or "w2c" in spec:
        if "c2w" in spec:
            c2w = np.asarray(spec["c2w"], dtype=np.float64).reshape(4, 4)
        else:
            c2w = np.linalg.inv(np.asarray(spec["w2c"], dtype=np.float64).reshape(4, 4))
        if spec.get("c2w_convention", "opengl") == "opencv":
            from .coordinates import OPENCV_TO_OPENGL_CAM
            c2w = c2w @ OPENCV_TO_OPENGL_CAM
        if "K" in spec:
            K = np.asarray(spec["K"], dtype=np.float64)
            fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        elif ctype == "perspective":
            fov = float(spec.get("fov_y_deg", defaults.get("fov_y_deg", 30.0)))
            fy = (height / 2.0) / math.tan(math.radians(fov) / 2.0)
            fx, cx, cy = fy, width / 2.0, height / 2.0
        else:
            s = float(spec.get("ortho_scale", defaults.get("ortho_scale", 1.0 / 0.85)))
            fy = height / s
            fx, cx, cy = fy, width / 2.0, height / 2.0
        pos = c2w[:3, 3]
        d = float(np.linalg.norm(pos))
        az = math.degrees(math.atan2(pos[0], pos[2])) % 360.0 if d > 1e-9 else None
        el = math.degrees(math.asin(np.clip(pos[1] / d, -1, 1))) if d > 1e-9 else None
        return Camera(type=ctype, c2w=c2w, width=width, height=height, fx=fx, fy=fy, cx=cx, cy=cy,
                      near=float(spec.get("near", 0.01)), far=float(spec.get("far", max(d + 2.5, 10.0))),
                      name=name, azimuth_deg=az, elevation_deg=el)
    az = spec.get("azimuth_deg")
    if az is None:
        az = view_azimuth(name, defaults.get("left_right_convention", "camera"))
    return make_camera(
        azimuth_deg=float(az),
        elevation_deg=float(spec.get("elevation_deg", 0.0)),
        camera_type=ctype, width=width, height=height,
        ortho_scale=float(spec.get("ortho_scale", defaults.get("ortho_scale", 1.0 / 0.85))),
        fov_y_deg=float(spec.get("fov_y_deg", defaults.get("fov_y_deg", 30.0))),
        distance=spec.get("distance", defaults.get("distance")),
        name=name,
    )


def standard_cameras(
    names: Iterable[str],
    camera_type: str = "orthographic",
    size: int = 512,
    ortho_scale: float = 1.0 / 0.85,
    fov_y_deg: float = 30.0,
    convention: str = "camera",
    elevation_deg: float = 0.0,
) -> Dict[str, Camera]:
    """按视图名生成一组标准相机（评测 / 渲染用）。"""
    return {
        n: make_camera(view_azimuth(n, convention), elevation_deg, camera_type, size, size,
                       ortho_scale, fov_y_deg, name=n)
        for n in names
    }


def turntable_cameras(
    n_frames: int = 36,
    camera_type: str = "orthographic",
    size: int = 512,
    ortho_scale: float = 1.0 / 0.85,
    fov_y_deg: float = 30.0,
    elevation_deg: float = 0.0,
    convention: str = "camera",
) -> List[Camera]:
    """水平环绕相机。从正面出发，朝 left 相机方向转（与对比矩阵的列顺序一致）。"""
    sign = -1.0 if convention == "camera" else 1.0
    return [
        make_camera((sign * 360.0 * i / n_frames) % 360.0, elevation_deg, camera_type, size, size,
                    ortho_scale, fov_y_deg, name=f"turn_{i:03d}")
        for i in range(n_frames)
    ]
