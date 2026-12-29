# -*- coding: utf-8 -*-
"""统一的输入 / 输出数据类型。"""
from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .config import to_plain

STANDARD_VIEWS = ("front", "back", "left", "right")
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")

# 结果状态
STATUS_SUCCESS = "success"
STATUS_FAILED = "failed"            # 运行时报错
STATUS_UNSUPPORTED = "unsupported"  # 输入不满足该方法要求（如视图数量不对）
STATUS_UNAVAILABLE = "unavailable"  # 环境 / 权重 / CUDA 不可用，未运行


def _file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class ReconstructionInput:
    """一个角色的多视图输入。

    front/back/left/right 可以缺省（缺失的视图不会被生成式补全；各方法自行判断是否支持）。
    ``extra_views`` 用于额外的自定义视图（必须在 cameras.json 里给出相机）。
    """

    front: Optional[str] = None
    back: Optional[str] = None
    left: Optional[str] = None
    right: Optional[str] = None
    camera_type: str = "orthographic"       # orthographic | perspective
    seed: int = 42
    name: Optional[str] = None
    cameras: Optional[Dict[str, Dict[str, Any]]] = None   # cameras.json 的 views 节
    camera_overrides: Dict[str, Any] = field(default_factory=dict)  # cameras.json 的全局设置
    extra_views: Dict[str, str] = field(default_factory=dict)
    ground_truth_dir: Optional[str] = None  # 可选：真实三维 GT / 未见视角参考图所在目录
    preprocess: Dict[str, Any] = field(default_factory=dict)  # 覆盖 default.yaml 的 preprocess 节
    source_dir: Optional[str] = None

    def __post_init__(self) -> None:
        for k in STANDARD_VIEWS:
            v = getattr(self, k)
            if v is not None:
                setattr(self, k, str(v))
        if self.name is None:
            first = next(iter(self.view_paths.values()), None)
            self.name = Path(first).parent.name if first else "sample"
        if self.camera_type not in ("orthographic", "perspective"):
            raise ValueError("camera_type 只能是 orthographic 或 perspective")

    # ---- 构造 --------------------------------------------------------------
    @classmethod
    def from_directory(cls, directory, camera_type: Optional[str] = None, seed: int = 42,
                       ground_truth_root=None, **kwargs) -> "ReconstructionInput":
        """从目录读取 front/back/left/right.(png|jpg|...) 与可选的 cameras.json。"""
        from .paths import resolve

        d = resolve(directory)
        if not d.is_dir():
            raise FileNotFoundError(f"输入目录不存在: {d}")
        paths: Dict[str, Optional[str]] = {}
        for v in STANDARD_VIEWS:
            paths[v] = None
            for ext in IMAGE_EXTS:
                p = d / f"{v}{ext}"
                if p.exists():
                    paths[v] = str(p)
                    break
        cams, overrides, extra = None, {}, {}
        cj = d / "cameras.json"
        if cj.exists():
            with open(cj, "r", encoding="utf-8") as f:
                data = json.load(f)
            cams = data.get("views")
            overrides = {k: v for k, v in data.items() if k != "views"}
            for vname, spec in (cams or {}).items():
                if vname not in STANDARD_VIEWS and isinstance(spec, dict) and spec.get("image"):
                    extra[vname] = str((d / spec["image"]).resolve())
        if not any(paths.values()) and not extra:
            raise FileNotFoundError(f"{d} 下没有找到 front/back/left/right 图片")
        ctype = camera_type or overrides.get("camera_type") or "orthographic"
        gt_dir = None
        gt_root = resolve(ground_truth_root) if ground_truth_root else d.parent.parent / "ground_truth"
        if (gt_root / d.name).is_dir():
            gt_dir = str(gt_root / d.name)
        return cls(camera_type=ctype, seed=seed, name=d.name, cameras=cams, camera_overrides=overrides,
                   extra_views=extra, ground_truth_dir=gt_dir, source_dir=str(d), **paths, **kwargs)

    @classmethod
    def from_sheet(cls, sheet_path, work_dir, view_names: Sequence[str] = ("front", "left", "back", "right"),
                   boundaries: Optional[Sequence[int]] = None, mode: str = "equal", **kwargs) -> "ReconstructionInput":
        """从一张横向排列的人设图切分得到各视图（切分结果保存到 work_dir）。"""
        from .paths import resolve
        from .preprocessing.segmentation import split_sheet

        work = resolve(work_dir)
        work.mkdir(parents=True, exist_ok=True)
        parts = split_sheet(resolve(sheet_path), view_names, boundaries, mode)
        paths = {}
        for vname, img in parts.items():
            p = work / f"{vname}.png"
            img.save(p)
            paths[vname] = str(p)
        std = {k: v for k, v in paths.items() if k in STANDARD_VIEWS}
        return cls(name=kwargs.pop("name", work.name), source_dir=str(work), **std, **kwargs)

    # ---- 属性 --------------------------------------------------------------
    @property
    def view_paths(self) -> Dict[str, str]:
        out = {k: getattr(self, k) for k in STANDARD_VIEWS if getattr(self, k)}
        out.update(self.extra_views)
        return out

    @property
    def available_views(self) -> List[str]:
        return list(self.view_paths.keys())

    def content_hash(self) -> str:
        """输入图片内容 + 相机描述的哈希（用于实验缓存）。"""
        h = hashlib.sha256()
        for name, p in sorted(self.view_paths.items()):
            h.update(name.encode())
            h.update(_file_sha256(p).encode())
        h.update(json.dumps(to_plain(self.cameras), sort_keys=True).encode())
        h.update(json.dumps(to_plain(self.camera_overrides), sort_keys=True).encode())
        h.update(self.camera_type.encode())
        return h.hexdigest()[:16]

    def prepare(self, config: Optional[Dict[str, Any]] = None):
        """执行预处理，返回 PreparedSample（同一配置下带内存缓存）。"""
        from .config import default_config, deep_merge, stable_hash
        from .preprocessing.image import preprocess_views

        cfg = config or default_config()
        pp = deep_merge(cfg.get("preprocess", {}), self.preprocess)
        cam_cfg = deep_merge(cfg.get("camera", {}), self.camera_overrides)
        key = stable_hash([pp, cam_cfg, self.camera_type, self.content_hash()])
        cache = self.__dict__.setdefault("_prepared_cache", {})
        if key not in cache:
            cache[key] = preprocess_views(
                self.view_paths, name=self.name, camera_type=self.camera_type, seed=self.seed,
                preprocess=pp, camera_cfg=cam_cfg, camera_specs=self.cameras, input_hash=self.content_hash(),
            )
        return cache[key]

    def to_dict(self) -> Dict[str, Any]:
        d = {f.name: getattr(self, f.name) for f in fields(self)}
        return to_plain(d)


@dataclass
class ReconstructionResult:
    """统一的重建结果。非必要字段允许为空。"""

    method_name: str
    status: str = STATUS_FAILED
    sample_name: str = ""
    display_name: str = ""
    output_dir: Optional[str] = None
    mesh_path: Optional[str] = None              # 标准化后的几何（geometry/mesh.obj）
    textured_mesh_path: Optional[str] = None     # 标准化后的带纹理模型（textured/model.glb，官方纹理 native_texture）
    projected_mesh_path: Optional[str] = None    # 统一多视图投影纹理（textured/model_projected.glb）
    raw_mesh_path: Optional[str] = None          # 模型原始输出几何
    raw_textured_mesh_path: Optional[str] = None # 模型原始带纹理输出
    gaussian_path: Optional[str] = None
    texture_paths: List[str] = field(default_factory=list)
    normal_paths: List[str] = field(default_factory=list)
    render_paths: Dict[str, Any] = field(default_factory=dict)
    preview_path: Optional[str] = None
    turntable_path: Optional[str] = None
    viewer_path: Optional[str] = None
    runtime_seconds: Optional[float] = None
    timings: Dict[str, float] = field(default_factory=dict)
    peak_vram_mb: Optional[float] = None
    vertex_count: Optional[int] = None
    face_count: Optional[int] = None
    seed: Optional[int] = None
    config: Dict[str, Any] = field(default_factory=dict)
    error_message: Optional[str] = None
    log_path: Optional[str] = None
    metrics: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    cache_key: Optional[str] = None
    from_cache: bool = False

    # ---- 序列化 ------------------------------------------------------------
    @property
    def ok(self) -> bool:
        return self.status == STATUS_SUCCESS

    def to_dict(self) -> Dict[str, Any]:
        return to_plain(asdict(self))

    def save(self, path=None) -> Path:
        path = Path(path) if path else Path(self.output_dir) / "result.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
        return path

    @classmethod
    def load(cls, path) -> "ReconstructionResult":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})

    # ---- 展示 --------------------------------------------------------------
    def _best_mesh(self) -> Optional[str]:
        for p in (self.textured_mesh_path, self.projected_mesh_path, self.mesh_path):
            if p and Path(p).exists():
                return p
        return None

    def load_mesh(self, which: str = "auto"):
        """读取标准化后的网格。which: auto | native | projected | geometry"""
        from .geometry.mesh import load_mesh

        path = {
            "native": self.textured_mesh_path, "projected": self.projected_mesh_path,
            "geometry": self.mesh_path, "auto": self._best_mesh(),
        }[which]
        if not path or not Path(path).exists():
            raise FileNotFoundError(f"{self.method_name}: 没有可用的网格（which={which}, status={self.status}）")
        return load_mesh(path)

    def show(self):
        """显示预览图（Notebook 中内嵌显示；脚本里返回 PIL.Image）。"""
        if not self.ok:
            print(f"[{self.method_name}] 状态={self.status}：{self.error_message}（日志: {self.log_path}）")
            return None
        if not self.preview_path or not Path(self.preview_path).exists():
            print(f"[{self.method_name}] 没有预览图")
            return None
        from PIL import Image

        img = Image.open(self.preview_path)
        try:
            from IPython.display import display

            display(img)
        except Exception:
            pass
        return img

    def show_mesh(self, height: int = 520, which: str = "auto"):
        """交互式三维查看器（three.js，带真实纹理）。同时写出独立 HTML 作为兼容路径。"""
        if not self.ok:
            print(f"[{self.method_name}] 状态={self.status}：{self.error_message}")
            return None
        from .rendering.viewer import show_viewer

        entries = self.viewer_entries(which)
        out = Path(self.output_dir) / "viewer.html"
        return show_viewer(entries, out, height=height)

    def viewer_entries(self, which: str = "auto") -> List[Dict[str, str]]:
        path = {
            "native": self.textured_mesh_path, "projected": self.projected_mesh_path,
            "geometry": self.mesh_path, "auto": self._best_mesh(),
        }[which]
        label = self.display_name or self.method_name
        return [{"label": label, "path": path}] if path and Path(path).exists() else []

    def show_turntable(self, width: int = 420):
        if not self.turntable_path or not Path(self.turntable_path).exists():
            print(f"[{self.method_name}] 没有转台视频（status={self.status}）")
            return None
        from IPython.display import Video, display

        v = Video(self.turntable_path, embed=True, width=width, html_attributes="controls loop autoplay muted")
        display(v)
        return v

    def export(self, dest_dir, include_raw: bool = True) -> Path:
        """把该方法的主要产物复制到 dest_dir（不移动、不删除原文件）。"""
        dest = Path(dest_dir)
        dest.mkdir(parents=True, exist_ok=True)
        items = [self.mesh_path, self.textured_mesh_path, self.projected_mesh_path, self.preview_path,
                 self.turntable_path, self.log_path]
        if include_raw:
            items += [self.raw_mesh_path, self.raw_textured_mesh_path, self.gaussian_path]
        for p in items:
            if p and Path(p).exists():
                shutil.copy2(p, dest / Path(p).name)
        self.save(dest / "result.json")
        return dest

    def summary(self) -> str:
        if self.ok:
            return (f"{self.method_name}: success  V={self.vertex_count} F={self.face_count} "
                    f"t={self.runtime_seconds:.1f}s" if self.runtime_seconds is not None else f"{self.method_name}: success")
        return f"{self.method_name}: {self.status} — {self.error_message}"
