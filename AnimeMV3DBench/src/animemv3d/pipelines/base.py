# -*- coding: utf-8 -*-
"""Pipeline 抽象基类。

``BasePipeline.run`` 是模板方法，统一处理：输入校验 → 可用性检查 → 缓存 → 预处理 →
``reconstruct``（子类实现，产出原始模型输出）→ ``postprocess``（标准化、统一投影纹理、
统一渲染、转台、评测、落盘）→ ``cleanup``。

接入新算法时通常只需要实现 ``reconstruct``（以及可选的 ``prepare`` / ``cleanup`` /
``check_available`` / ``validate_input``），其余全部复用。
"""
from __future__ import annotations

import json
import time
import traceback
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .. import cache as cache_mod
from ..config import deep_merge, method_config, save_yaml, to_plain
from ..geometry.cameras import COMPARISON_VIEWS, Camera, make_camera, view_azimuth
from ..geometry.mesh import MeshData, load_mesh, mesh_stats, normalization_transform, save_mesh
from ..paths import OUTPUT_DIR, resolve
from ..types import (STATUS_FAILED, STATUS_SUCCESS, STATUS_UNAVAILABLE, STATUS_UNSUPPORTED,
                     ReconstructionInput, ReconstructionResult)


@dataclass
class RawOutput:
    """``reconstruct`` 的返回值：模型的**原始**输出（尚未标准化）。

    网格可以用路径给出，也可以直接给内存中的 MeshData（会被保存到 raw/）。
    """

    mesh_path: Optional[str] = None                 # 原始几何（未贴图 / 官方后处理前）
    textured_mesh_path: Optional[str] = None        # 官方带纹理结果
    gaussian_path: Optional[str] = None
    mesh: Optional[MeshData] = None
    textured_mesh: Optional[MeshData] = None
    raw_to_canonical: Optional[np.ndarray] = None   # 4×4：模型输出坐标 → canonical 朝向（textured / 最终几何）
    raw_mesh_to_canonical: Optional[np.ndarray] = None  # 原始几何若与 textured 坐标系不同，单独给出
    extra_files: Dict[str, str] = field(default_factory=dict)
    normal_paths: List[str] = field(default_factory=list)
    timings: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


class RunContext:
    """一次运行的上下文：输出目录、日志、阶段汇报、配置。"""

    def __init__(self, output_dir: Path, cfg: Dict[str, Any], seed: int, verbose: bool = False,
                 progress: Optional[Callable[[Dict[str, Any]], None]] = None, method: str = ""):
        self.output_dir = Path(output_dir)
        self.input_dir = self.output_dir / "input"
        self.raw_dir = self.output_dir / "raw"
        self.log_path = self.output_dir / "run.log"
        self.cfg = cfg
        self.seed = seed
        self.verbose = verbose
        self.method = method
        self._progress = progress
        self.t0 = time.perf_counter()
        self.current_stage = "init"
        self.stage_times: Dict[str, float] = {}
        self._stage_t0 = self.t0
        self.peak_vram_mb: Optional[float] = None
        for d in (self.output_dir, self.input_dir, self.raw_dir):
            d.mkdir(parents=True, exist_ok=True)

    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        if self.verbose:
            print(f"[{self.method}] {msg}", flush=True)

    def stage(self, name: str) -> None:
        """切换当前阶段（同时累计上一阶段耗时并通知进度回调）。"""
        now = time.perf_counter()
        self.stage_times[self.current_stage] = self.stage_times.get(self.current_stage, 0.0) + now - self._stage_t0
        self._stage_t0 = now
        self.current_stage = name
        self.log(f"阶段: {name}")
        self.notify()

    def notify(self, **extra: Any) -> None:
        if self._progress:
            self._progress({"method": self.method, "stage": self.current_stage,
                            "elapsed": time.perf_counter() - self.t0, "vram_mb": self.peak_vram_mb,
                            "log_path": str(self.log_path), **extra})

    def elapsed(self) -> float:
        return time.perf_counter() - self.t0


class BasePipeline(ABC):
    """所有重建方法的统一基类。"""

    name: str = "base"
    display_name: str = ""
    adapter_version: str = "1"
    requires_cuda: bool = False
    # True：输出已经处于由输入相机定义的 canonical 世界坐标（如 Visual Hull），标准化时不再按包围盒重新归一
    output_in_world_frame: bool = False
    min_views: int = 1
    required_views: Tuple[str, ...] = ()

    def __init__(self, config: Optional[Dict[str, Any]] = None, low_vram: bool = True,
                 generate_texture: bool = True, verbose: bool = False, runner: Any = None):
        self.overrides = config or {}
        self.low_vram = low_vram
        self.generate_texture = generate_texture
        self.verbose = verbose
        self.runner = runner
        self.cfg = method_config(self.name, self.overrides)
        self.mcfg: Dict[str, Any] = self.cfg.get("method_config", {}) or {}
        self.params: Dict[str, Any] = dict(self.mcfg.get("params", {}) or {})
        if self.mcfg.get("display_name"):
            self.display_name = self.mcfg["display_name"]

    # ------------------------------------------------------------------ 可重写的钩子
    def check_available(self) -> Tuple[bool, str]:
        """环境 / 权重 / CUDA 是否就绪。返回 (是否可用, 原因)。"""
        return True, ""

    def validate_input(self, sample: ReconstructionInput) -> Tuple[bool, str]:
        """输入是否满足该方法要求（视图数量等）。返回 (是否支持, 原因)。"""
        views = sample.available_views
        sv = self.mcfg.get("supported_views") or {}       # configs/<method>.yaml 可覆盖类属性
        min_views = int(sv.get("min", self.min_views))
        max_views = sv.get("max")
        required = tuple(sv.get("required") or self.required_views)
        if len(views) < min_views:
            return False, f"{self.display_name} 至少需要 {min_views} 个视图，当前只有 {len(views)} 个: {views}"
        if max_views is not None and len(views) > int(max_views):
            return False, (f"{self.display_name} 最多支持 {int(max_views)} 个视图，当前有 {len(views)} 个: {views}"
                           "（不会自动丢弃视图，请显式选择要使用的视图）")
        missing = [v for v in required if v not in views]
        if missing:
            return False, f"{self.display_name} 需要视图 {list(required)}，缺少 {missing}（不会用生成或复制的方式补全）"
        return True, ""

    def prepare(self, prepared, ctx: RunContext) -> None:
        """运行前准备（加载模型等）。默认什么都不做。"""

    @abstractmethod
    def reconstruct(self, prepared, ctx: RunContext) -> RawOutput:
        """核心：由预处理后的多视图输入得到原始模型输出。"""

    def cleanup(self) -> None:
        """释放资源（GPU 显存等）。子进程型 Pipeline 由进程退出自动释放。"""

    def cache_payload(self, sample: ReconstructionInput, prepared) -> Dict[str, Any]:
        """参与实验哈希的全部内容。子类可追加（如官方仓库 commit、权重版本）。"""
        return {
            "method": self.name,
            "adapter_version": self.adapter_version,
            "input_hash": sample.content_hash(),
            "seed": int(sample.seed),
            "camera_type": sample.camera_type,
            "cameras": {k: c.to_dict() for k, c in prepared.cameras.items()},
            "preprocess": {k: v for k, v in prepared.preprocess.items()},
            "params": self.params,
            "low_vram": bool(self.low_vram),
            "generate_texture": bool(self.generate_texture),
            "standardize": self.cfg.get("standardize", {}),
            "texture_projection": self.cfg.get("texture_projection", {}),
            "render": self.cfg.get("render", {}),
        }

    # ------------------------------------------------------------------ 模板方法
    def default_output_dir(self, sample: ReconstructionInput) -> Path:
        root = resolve(self.cfg.get("output_root", "outputs"))
        return root / sample.name / self.name

    def run(self, sample: ReconstructionInput, output_dir=None, use_cache: bool = True,
            force_rerun: bool = False, progress: Optional[Callable[[Dict[str, Any]], None]] = None,
            ) -> ReconstructionResult:
        out_dir = resolve(output_dir) if output_dir else self.default_output_dir(sample)
        base = dict(method_name=self.name, display_name=self.display_name or self.name,
                    sample_name=sample.name, output_dir=str(out_dir), seed=int(sample.seed))

        ok, reason = self.validate_input(sample)
        if not ok:
            return self._early_exit(out_dir, STATUS_UNSUPPORTED, reason, base)
        ok, reason = self.check_available()
        if not ok:
            return self._early_exit(out_dir, STATUS_UNAVAILABLE, reason, base, persist=False)

        prepared = sample.prepare(self.cfg)
        payload = self.cache_payload(sample, prepared)
        key = cache_mod.make_cache_key(payload)
        if use_cache and not force_rerun:
            cached = cache_mod.load_cached(out_dir, key)
            if cached is not None:
                if progress:
                    progress({"method": self.name, "stage": "cached", "elapsed": 0.0, "vram_mb": cached.peak_vram_mb,
                              "log_path": cached.log_path})
                return cached
        archived = cache_mod.archive_existing(out_dir)
        ctx = RunContext(out_dir, self.cfg, int(sample.seed), self.verbose, progress, self.name)
        if archived:
            ctx.log(f"已有旧结果（哈希不同或强制重跑），已移动到 {archived}")
        ctx.log(f"开始运行 {self.name}（{self.display_name}），cache_key={key}")
        cache_mod.write_json(out_dir / "cache_payload.json", payload)
        save_yaml(out_dir / "config.yaml", {"method": self.name, "seed": int(sample.seed), **self.cfg})
        result = ReconstructionResult(**base, cache_key=key, log_path=str(ctx.log_path),
                                      config=to_plain({"params": self.params, "method_config": self.mcfg}))
        result.metadata["ground_truth_dir"] = sample.ground_truth_dir
        try:
            ctx.stage("preprocess")
            prepared.save(ctx.input_dir)
            self.prepare(prepared, ctx)
            ctx.stage("reconstruct")
            t_rec = time.perf_counter()
            raw = self.reconstruct(prepared, ctx)
            # 方法本身的耗时（不含所有方法共用的标准化 / 投影纹理 / 渲染 / 评测）
            result.timings["method_total"] = time.perf_counter() - t_rec
            ctx.stage("postprocess")
            self.postprocess(raw, prepared, ctx, result)
            result.status = STATUS_SUCCESS
        except UnsupportedInputError as e:
            result.status = STATUS_UNSUPPORTED
            result.error_message = str(e)
            ctx.log(f"不支持的输入: {e}")
        except Exception as e:  # noqa: BLE001
            result.status = STATUS_FAILED
            result.error_message = f"{type(e).__name__}: {e}"
            ctx.log("运行失败:\n" + traceback.format_exc())
        finally:
            try:
                self.cleanup()
            except Exception:
                ctx.log("cleanup 出错:\n" + traceback.format_exc())
            ctx.stage("done")
            result.runtime_seconds = ctx.elapsed()
            stage_t = {f"stage_{k}": v for k, v in ctx.stage_times.items() if k not in ("init", "done")}
            result.timings = {**stage_t, **result.timings}
            result.save()
            ctx.log(f"结束: status={result.status} 用时 {result.runtime_seconds:.1f}s")
            ctx.notify(status=result.status)
        return result

    def _early_exit(self, out_dir: Path, status: str, reason: str, base: Dict[str, Any],
                    persist: bool = True) -> ReconstructionResult:
        res = ReconstructionResult(**base, status=status, error_message=reason)
        if persist and not (out_dir / "result.json").exists():
            out_dir.mkdir(parents=True, exist_ok=True)
            res.log_path = str(out_dir / "run.log")
            with open(res.log_path, "a", encoding="utf-8") as f:
                f.write(f"[{time.strftime('%H:%M:%S')}] {status}: {reason}\n")
            res.save()
        return res

    # ------------------------------------------------------------------ 标准化与统一后处理
    def postprocess(self, raw: RawOutput, prepared, ctx: RunContext, result: ReconstructionResult) -> None:
        from .standardize import standardize_and_render

        standardize_and_render(self, raw, prepared, ctx, result)


class UnsupportedInputError(Exception):
    """输入不满足方法要求（运行中才发现的情况）。"""
