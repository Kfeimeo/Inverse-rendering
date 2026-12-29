# -*- coding: utf-8 -*-
"""网格容器、读写与标准化。

``MeshData`` 是主环境内部统一的网格表示：
- 支持多材质（每个面一个纹理索引）、UV 贴图、顶点色；
- 读取时**不做任何拓扑处理**（不合并顶点、不删小连通域、不简化），
  头饰、发丝、蝴蝶结等独立小部件全部保留。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class MeshData:
    vertices: np.ndarray                         # (V,3) float64
    faces: np.ndarray                            # (F,3) int64
    uvs: Optional[np.ndarray] = None             # (V,2)，glTF 约定已转换成 v 向上（v=0 在图像底部）
    vertex_colors: Optional[np.ndarray] = None   # (V,3) float [0,1]
    textures: List[np.ndarray] = field(default_factory=list)  # 每个材质一张 (H,W,3|4) uint8；None 表示无贴图
    face_material: Optional[np.ndarray] = None   # (F,) int，指向 textures / base_colors 的索引
    base_colors: List[np.ndarray] = field(default_factory=list)  # 每个材质的 baseColorFactor (4,) float
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.vertices = np.ascontiguousarray(self.vertices, dtype=np.float64).reshape(-1, 3)
        self.faces = np.ascontiguousarray(self.faces, dtype=np.int64).reshape(-1, 3)

    # ---- 基本量 ------------------------------------------------------------
    @property
    def n_vertices(self) -> int:
        return int(len(self.vertices))

    @property
    def n_faces(self) -> int:
        return int(len(self.faces))

    @property
    def has_texture(self) -> bool:
        return self.uvs is not None and any(t is not None for t in self.textures)

    @property
    def has_vertex_colors(self) -> bool:
        return self.vertex_colors is not None

    @property
    def has_appearance(self) -> bool:
        return self.has_texture or self.has_vertex_colors

    @property
    def bounds(self) -> np.ndarray:
        if self.n_vertices == 0:
            return np.zeros((2, 3))
        used = self.vertices[np.unique(self.faces)] if self.n_faces else self.vertices
        return np.stack([used.min(0), used.max(0)])

    def face_normals(self) -> np.ndarray:
        v = self.vertices
        f = self.faces
        n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)

    def face_areas(self) -> np.ndarray:
        v, f = self.vertices, self.faces
        return 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)

    def vertex_normals(self, weld: bool = True) -> np.ndarray:
        """面积加权顶点法线。

        weld=True 时把**位置相同**的顶点（如 UV 接缝处被拆分的顶点）视为同一顶点累加法线，
        这样带贴图的网格在灰模 / 法线渲染中不会出现接缝。不改变网格本身的拓扑。
        """
        key = (id(self.vertices), id(self.faces), self.vertices.shape, bool(weld))
        cached = self.__dict__.get("_vn_cache")
        if cached is not None and cached[0] == key:
            return cached[1]
        v, f = self.vertices, self.faces
        fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])  # 模长 = 2*面积
        if weld and len(v) > 0:
            scale = max(float(np.abs(v).max()), 1e-12)
            q = np.round(v / scale * 1e6).astype(np.int64)
            _, inv = np.unique(q, axis=0, return_inverse=True)
            inv = inv.reshape(-1)
            acc = np.zeros((int(inv.max()) + 1, 3))
            for k in range(3):
                np.add.at(acc, inv[f[:, k]], fn)
            vn = acc[inv]
        else:
            vn = np.zeros_like(v)
            for k in range(3):
                np.add.at(vn, f[:, k], fn)
        vn = vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-20)
        self.__dict__["_vn_cache"] = (key, vn)
        return vn

    def copy(self) -> "MeshData":
        return MeshData(
            vertices=self.vertices.copy(), faces=self.faces.copy(),
            uvs=None if self.uvs is None else self.uvs.copy(),
            vertex_colors=None if self.vertex_colors is None else self.vertex_colors.copy(),
            textures=list(self.textures),
            face_material=None if self.face_material is None else self.face_material.copy(),
            base_colors=list(self.base_colors), metadata=dict(self.metadata),
        )

    def geometry_only(self) -> "MeshData":
        return MeshData(vertices=self.vertices.copy(), faces=self.faces.copy(), metadata=dict(self.metadata))

    def transformed(self, T: np.ndarray) -> "MeshData":
        """应用 4×4 变换。若变换含镜像（det<0），翻转面绕向以保持法线朝外。"""
        T = np.asarray(T, dtype=np.float64)
        out = self.copy()
        out.vertices = self.vertices @ T[:3, :3].T + T[:3, 3]
        if np.linalg.det(T[:3, :3]) < 0:
            out.faces = out.faces[:, ::-1].copy()
        return out

    # ---- 与 trimesh 互转 ----------------------------------------------------
    def to_trimesh(self, with_visual: bool = True):
        import trimesh
        from PIL import Image

        mesh = trimesh.Trimesh(vertices=self.vertices, faces=self.faces, process=False)
        if not with_visual:
            return mesh
        if self.has_texture:
            # 多材质时导出为 Scene（见 save_mesh）；这里只处理单材质
            tex = next(t for t in self.textures if t is not None)
            material = trimesh.visual.material.PBRMaterial(
                baseColorTexture=Image.fromarray(tex), metallicFactor=0.0, roughnessFactor=1.0,
                doubleSided=True,
            )
            mesh.visual = trimesh.visual.TextureVisuals(uv=self.uvs, material=material)
        elif self.has_vertex_colors:
            rgba = np.concatenate(
                [np.clip(self.vertex_colors, 0, 1), np.ones((self.n_vertices, 1))], axis=1
            )
            mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh, vertex_colors=(rgba * 255).astype(np.uint8))
        return mesh

    def is_watertight(self) -> bool:
        try:
            return bool(self.to_trimesh(with_visual=False).is_watertight)
        except Exception:
            return False


# ----------------------------------------------------------------------------
# 读取
# ----------------------------------------------------------------------------
def _image_to_array(img) -> Optional[np.ndarray]:
    if img is None:
        return None
    arr = np.asarray(img.convert("RGBA") if img.mode not in ("RGB", "RGBA") else img)
    return np.ascontiguousarray(arr)


def _material_texture(material) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """从 trimesh 材质取 (baseColor 贴图, baseColorFactor)。"""
    tex, factor = None, np.ones(4)
    if material is None:
        return tex, factor
    img = getattr(material, "baseColorTexture", None)
    if img is None:
        img = getattr(material, "image", None)
    tex = _image_to_array(img)
    f = getattr(material, "baseColorFactor", None)
    if f is None:
        f = getattr(material, "diffuse", None) if tex is None else None
    if f is not None:
        f = np.asarray(f, dtype=np.float64).reshape(-1)
        if f.max() > 1.0:
            f = f / 255.0
        factor = np.concatenate([f[:3], [f[3] if len(f) > 3 else 1.0]])
    return tex, factor


def load_mesh(path) -> MeshData:
    """读取 GLB/GLTF/OBJ/PLY 等网格（保留全部部件、材质与贴图，不做 process）。"""
    import trimesh

    path = Path(path)
    loaded = trimesh.load(str(path), process=False, maintain_order=True)
    geoms: List[Tuple[Any, np.ndarray]] = []
    if isinstance(loaded, trimesh.Scene):
        for node in loaded.graph.nodes_geometry:
            T, gname = loaded.graph[node]
            g = loaded.geometry[gname]
            if isinstance(g, trimesh.Trimesh) and len(g.faces) > 0:
                geoms.append((g, np.asarray(T, dtype=np.float64)))
    elif isinstance(loaded, trimesh.Trimesh):
        geoms.append((loaded, np.eye(4)))
    else:
        raise ValueError(f"{path} 不包含三角网格（类型 {type(loaded).__name__}）")
    if not geoms:
        raise ValueError(f"{path} 中没有任何三角面")

    V, F, UV, VC, FM = [], [], [], [], []
    textures: List[Optional[np.ndarray]] = []
    base_colors: List[np.ndarray] = []
    any_uv = any_vc = False
    offset = 0
    for g, T in geoms:
        v = np.asarray(g.vertices, dtype=np.float64) @ T[:3, :3].T + T[:3, 3]
        f = np.asarray(g.faces, dtype=np.int64)
        if np.linalg.det(T[:3, :3]) < 0:
            f = f[:, ::-1]
        uv = None
        vc = None
        tex, factor = None, np.ones(4)
        vis = g.visual
        if getattr(vis, "kind", None) == "texture":
            if vis.uv is not None and len(vis.uv) == len(v):
                uv = np.asarray(vis.uv, dtype=np.float64)
            tex, factor = _material_texture(getattr(vis, "material", None))
        elif getattr(vis, "kind", None) in ("vertex", "face"):
            try:
                c = np.asarray(vis.vertex_colors, dtype=np.float64)
                if len(c) == len(v):
                    vc = c[:, :3] / 255.0
            except Exception:
                vc = None
        textured = uv is not None and tex is not None
        V.append(v)
        F.append(f + offset)
        UV.append(uv if textured else np.zeros((len(v), 2)))
        if vc is not None:
            VC.append(vc)
            any_vc = True
        elif textured:
            VC.append(np.ones((len(v), 3)))          # 贴图部件：颜色来自贴图，不重复乘 factor
        else:
            VC.append(np.tile(factor[:3], (len(v), 1)))  # 纯色材质：用 baseColorFactor 当顶点色
            any_vc |= not np.allclose(factor[:3], 1.0)
        any_uv |= textured
        FM.append(np.full(len(f), len(textures), dtype=np.int64))
        textures.append(tex if textured else None)
        base_colors.append(factor if textured else np.ones(4))
        offset += len(v)

    mesh = MeshData(
        vertices=np.concatenate(V), faces=np.concatenate(F),
        uvs=np.concatenate(UV) if any_uv else None,
        vertex_colors=np.concatenate(VC) if any_vc else None,
        textures=textures if any_uv else [],
        face_material=np.concatenate(FM) if any_uv else None,
        base_colors=base_colors if any_uv else [],
        metadata={"source": str(path), "n_parts": len(geoms)},
    )
    return mesh


# ----------------------------------------------------------------------------
# 写出
# ----------------------------------------------------------------------------
def save_mesh(mesh: MeshData, path, with_visual: bool = True) -> Path:
    """按扩展名写出网格。GLB 带纹理/顶点色；OBJ/PLY 默认只写几何（PLY 可带顶点色）。"""
    import trimesh
    from PIL import Image

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    multi = mesh.has_texture and mesh.face_material is not None and len(mesh.textures) > 1
    if ext in (".glb", ".gltf") and with_visual and multi:
        scene = trimesh.Scene()
        for mi, tex in enumerate(mesh.textures):
            sel = np.nonzero(mesh.face_material == mi)[0]
            if len(sel) == 0:
                continue
            f = mesh.faces[sel]
            uniq, inv = np.unique(f.reshape(-1), return_inverse=True)
            sub = trimesh.Trimesh(vertices=mesh.vertices[uniq], faces=inv.reshape(-1, 3), process=False)
            factor = mesh.base_colors[mi] if mi < len(mesh.base_colors) else np.ones(4)
            if tex is not None:
                mat = trimesh.visual.material.PBRMaterial(
                    baseColorTexture=Image.fromarray(tex), baseColorFactor=(np.asarray(factor) * 255).astype(np.uint8),
                    metallicFactor=0.0, roughnessFactor=1.0, doubleSided=True)
                sub.visual = trimesh.visual.TextureVisuals(uv=mesh.uvs[uniq], material=mat)
            elif mesh.vertex_colors is not None:
                rgba = np.concatenate([mesh.vertex_colors[uniq], np.ones((len(uniq), 1))], 1)
                sub.visual = trimesh.visual.ColorVisuals(mesh=sub, vertex_colors=(np.clip(rgba, 0, 1) * 255).astype(np.uint8))
            scene.add_geometry(sub, geom_name=f"part_{mi}")
        scene.export(str(path))
        return path
    tm = mesh.to_trimesh(with_visual=with_visual and ext in (".glb", ".gltf", ".ply"))
    if ext == ".ply" and with_visual and mesh.has_texture and not mesh.has_vertex_colors:
        tm = mesh.to_trimesh(with_visual=False)  # PLY 不写贴图
    if ext == ".obj":
        tm = mesh.to_trimesh(with_visual=False)
        tm.export(str(path), include_normals=False)
    else:
        tm.export(str(path))
    return path


# ----------------------------------------------------------------------------
# 标准化
# ----------------------------------------------------------------------------
def normalization_transform(mesh: MeshData, target_height: float = 1.0, mode: str = "height",
                            pre_rotation: Optional[np.ndarray] = None) -> np.ndarray:
    """计算“原始坐标 → 标准坐标”的 4×4 相似变换。

    步骤：先应用 ``pre_rotation``（模型坐标系 → canonical 朝向），再把包围盒中心移到原点，
    再各向同性缩放使 **Y 方向高度**（mode="height"）或最长边（mode="max_extent"）等于 ``target_height``。
    只做相似变换，不改变拓扑与比例。
    """
    R = np.eye(4) if pre_rotation is None else np.asarray(pre_rotation, dtype=np.float64)
    rotated = mesh.transformed(R)
    lo, hi = rotated.bounds
    center = (lo + hi) / 2.0
    extent = hi - lo
    ref = extent[1] if mode == "height" else extent.max()
    scale = target_height / ref if ref > 1e-12 else 1.0
    S = np.eye(4)
    S[:3, :3] *= scale
    S[:3, 3] = -center * scale
    return S @ R


def normalize_mesh(mesh: MeshData, target_height: float = 1.0, mode: str = "height",
                   pre_rotation: Optional[np.ndarray] = None) -> Tuple[MeshData, np.ndarray]:
    T = normalization_transform(mesh, target_height, mode, pre_rotation)
    return mesh.transformed(T), T


def mesh_stats(mesh: MeshData) -> Dict[str, Any]:
    lo, hi = mesh.bounds
    tm = mesh.to_trimesh(with_visual=False)
    try:
        n_comp = int(len(tm.split(only_watertight=False))) if mesh.n_faces < 2_000_000 else None
    except Exception:
        n_comp = None
    return {
        "vertex_count": mesh.n_vertices,
        "face_count": mesh.n_faces,
        "bounds_min": lo.tolist(),
        "bounds_max": hi.tolist(),
        "watertight": mesh.is_watertight(),
        "connected_components": n_comp,
        "has_texture": mesh.has_texture,
        "has_vertex_colors": mesh.has_vertex_colors,
        "surface_area": float(mesh.face_areas().sum()),
    }


def sample_surface(mesh: MeshData, n: int, seed: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按面积均匀采样表面点（固定随机种子）。返回 (点, 法线, 面索引)。"""
    rng = np.random.default_rng(seed)
    areas = mesh.face_areas()
    total = areas.sum()
    if total <= 0 or mesh.n_faces == 0:
        raise ValueError("网格面积为 0，无法采样")
    fid = rng.choice(mesh.n_faces, size=n, p=areas / total)
    r1 = np.sqrt(rng.random(n))
    r2 = rng.random(n)
    b = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], axis=1)
    tri = mesh.vertices[mesh.faces[fid]]
    pts = (tri * b[:, :, None]).sum(1)
    return pts, mesh.face_normals()[fid], fid
