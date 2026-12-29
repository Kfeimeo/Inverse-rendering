# -*- coding: utf-8 -*-
"""BenchmarkRunner：批量调度、比较、评测与报告导出的统一入口。

所有方法**串行**运行（防止 GPU OOM），每个模型在独立子进程中执行；
单个方法失败不会影响其它方法（continue_on_error）。
"""
from __future__ import annotations

import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from .config import deep_merge, default_config
from .paths import resolve
from .registry import PipelineRegistry
from .types import (STATUS_FAILED, STATUS_SUCCESS, ReconstructionInput, ReconstructionResult)

DEFAULT_METHODS = [
    "pixal3d_mv", "hunyuan3d_2mv", "trellis", "instantmesh", "lgm",
    "visual_hull", "normal_remesh", "generative_refine",
]


class BenchmarkRunner:
    """示例::

        runner = BenchmarkRunner(methods=["visual_hull", "trellis"], seed=42, use_cache=True)
        results = runner.run(sample)
        runner.compare(results)
        df = runner.evaluate(results)
        runner.export_report(results)
    """

    def __init__(self, methods: Optional[Sequence[str]] = None, seed: int = 42, use_cache: bool = True,
                 force_rerun: bool = False, continue_on_error: bool = True, low_vram: bool = True,
                 generate_texture: bool = True, camera_type: Optional[str] = None, resolution: Optional[int] = None,
                 output_root: Optional[str] = None, config: Optional[Dict[str, Any]] = None,
                 method_configs: Optional[Dict[str, Dict[str, Any]]] = None, verbose: bool = False):
        self.methods = list(methods) if methods is not None else list(DEFAULT_METHODS)
        self.seed = int(seed)
        self.use_cache = use_cache
        self.force_rerun = force_rerun
        self.continue_on_error = continue_on_error
        self.low_vram = low_vram
        self.generate_texture = generate_texture
        self.camera_type = camera_type
        self.verbose = verbose
        overrides: Dict[str, Any] = dict(config or {})
        if resolution is not None:       # RESOLUTION：统一渲染 / 评测分辨率
            overrides = deep_merge(overrides, {"render": {"resolution": int(resolution), "turntable_resolution": int(resolution)},
                                               "evaluation": {"resolution": int(resolution)}})
        if output_root is not None:
            overrides["output_root"] = str(output_root)
        self.overrides = overrides
        self.method_configs = method_configs or {}
        self.cfg = deep_merge(default_config(), overrides)
        self.output_root = resolve(self.cfg.get("output_root", "outputs"))
        self.last_sample: Optional[ReconstructionInput] = None
        self.last_results: Dict[str, ReconstructionResult] = {}
        self._imported: Dict[str, Dict[str, ReconstructionResult]] = {}

    # ------------------------------------------------------------------ 基础
    def _adapt_sample(self, sample: ReconstructionInput) -> ReconstructionInput:
        if self.camera_type and sample.camera_type != self.camera_type:
            sample.camera_type = self.camera_type
            sample.__dict__.pop("_prepared_cache", None)
        sample.seed = self.seed
        self.last_sample = sample
        return sample

    def prepare(self, sample: ReconstructionInput):
        """预处理（所有方法共用同一份结果）。"""
        return self._adapt_sample(sample).prepare(self.cfg)

    def create_pipeline(self, method: str):
        cfg = deep_merge(self.overrides, self.method_configs.get(method))
        return PipelineRegistry.create(method, config=cfg, low_vram=self.low_vram,
                                       generate_texture=self.generate_texture, verbose=self.verbose, runner=self)

    def environment_table(self, methods: Optional[Sequence[str]] = None, refresh: bool = False):
        from .environment import environment_table

        return environment_table(list(methods or self.methods), refresh, factory=self.create_pipeline)

    def output_dir(self, sample: ReconstructionInput, method: str) -> Path:
        return self.output_root / sample.name / method

    # ------------------------------------------------------------------ 运行
    def run_one(self, method: str, sample: ReconstructionInput, progress: Optional[Callable] = None,
                force_rerun: Optional[bool] = None) -> ReconstructionResult:
        """运行单个方法（同样使用结果缓存）。任何异常都会被转成 failed 结果。"""
        sample = self._adapt_sample(sample)
        try:
            pipe = self.create_pipeline(method)
            res = pipe.run(sample, output_dir=self.output_dir(sample, method), use_cache=self.use_cache,
                           force_rerun=self.force_rerun if force_rerun is None else force_rerun, progress=progress)
            if not isinstance(res, ReconstructionResult):
                # 自定义 Pipeline 重写了 run 并直接返回网格路径 / MeshData：走统一导入流程
                res = self.import_mesh(method, res, sample)
        except Exception as e:  # noqa: BLE001
            if not self.continue_on_error:
                raise
            res = ReconstructionResult(method_name=method, display_name=PipelineRegistry.display_name(method),
                                       sample_name=sample.name, status=STATUS_FAILED, seed=self.seed,
                                       error_message=f"{type(e).__name__}: {e}",
                                       metadata={"traceback": traceback.format_exc()})
        if not res.ok and not self.continue_on_error and res.status == STATUS_FAILED:
            raise RuntimeError(f"{method} 失败: {res.error_message}（日志: {res.log_path}）")
        self.last_results[method] = res
        return res

    def run(self, sample: ReconstructionInput, methods: Optional[Sequence[str]] = None,
            show_progress: bool = True) -> Dict[str, ReconstructionResult]:
        """串行运行所有方法。显示 tqdm 进度条与每个方法的阶段 / 用时 / 显存 / 状态 / 日志位置。"""
        methods = list(methods or self.methods)
        results: Dict[str, ReconstructionResult] = {}
        bar = None
        if show_progress:
            try:
                from tqdm.auto import tqdm

                bar = tqdm(total=len(methods), desc="Benchmark", unit="method")
            except Exception:
                bar = None

        def make_cb(m: str):
            def cb(ev: Dict[str, Any]) -> None:
                if bar is not None:
                    vram = ev.get("vram_mb")
                    bar.set_postfix_str(f"{m} | {ev.get('stage')} | {ev.get('elapsed', 0):.0f}s"
                                        + (f" | VRAM {vram:.0f}MB" if vram else ""), refresh=True)
            return cb

        for m in methods:
            if bar is not None:
                bar.set_description(f"Benchmark [{m}]")
            t0 = time.perf_counter()
            res = self.run_one(m, sample, progress=make_cb(m))
            results[m] = res
            line = self._status_line(res, time.perf_counter() - t0)
            if bar is not None:
                bar.write(line)
                bar.update(1)
            else:
                print(line, flush=True)
        if bar is not None:
            bar.set_description("Benchmark")
            bar.close()
        for name, res in self._imported.get(sample.name, {}).items():
            results.setdefault(name, res)
        self.last_results = results
        return results

    @staticmethod
    def _status_line(res: ReconstructionResult, wall: float) -> str:
        mark = {"success": "✓", "failed": "✗", "unsupported": "∅", "unavailable": "–"}.get(res.status, "?")
        cache = "（缓存）" if res.from_cache else ""
        if res.ok:
            vram = f" VRAM={res.peak_vram_mb:.0f}MB" if res.peak_vram_mb else ""
            t = res.runtime_seconds if res.runtime_seconds is not None else wall
            return (f"{mark} {res.method_name:<18} success{cache}  {t:7.1f}s{vram}  "
                    f"V={res.vertex_count} F={res.face_count}  日志: {res.log_path}")
        return f"{mark} {res.method_name:<18} {res.status}: {res.error_message}" + (f"  日志: {res.log_path}" if res.log_path else "")

    def run_dataset(self, input_dir, methods: Optional[Sequence[str]] = None, pattern: str = "*",
                    show_progress: bool = True) -> Dict[str, Dict[str, ReconstructionResult]]:
        """对目录下的每个角色子目录运行所有方法。返回 ``{角色名: {方法: 结果}}``。"""
        root = resolve(input_dir)
        chars = sorted(d for d in root.glob(pattern) if d.is_dir() and not d.name.startswith(("_", ".")))
        out: Dict[str, Dict[str, ReconstructionResult]] = {}
        for d in chars:
            try:
                sample = ReconstructionInput.from_directory(d, seed=self.seed)
            except Exception as e:
                print(f"跳过 {d.name}: {e}")
                continue
            print(f"=== {d.name} ===", flush=True)
            out[d.name] = self.run(sample, methods, show_progress)
        self.last_dataset = out
        return out

    def dataset_summary(self, dataset_results: Dict[str, Dict[str, ReconstructionResult]]):
        """多角色统计：每个方法各指标的 Mean / Std、Success Rate、Failure Count。"""
        from .evaluation.report import dataset_summary

        return dataset_summary(dataset_results)

    # ------------------------------------------------------------------ 外部网格 / 自定义算法
    def import_mesh(self, method_name: str, mesh_path, sample: Optional[ReconstructionInput] = None,
                    display_name: Optional[str] = None, raw_to_canonical=None,
                    in_world_frame: bool = False) -> ReconstructionResult:
        """导入外部已有网格，使其参与统一渲染与评价（尚未集成的算法也能对比）。

        raw_to_canonical：把该网格转到 canonical 朝向（+Y 上、正面朝 +Z）的 4×4 矩阵，默认单位阵；
        in_world_frame  ：网格是否已处于输入相机定义的世界坐标（True 则不再按包围盒归一化）。
        """
        from .pipelines.custom import ExternalMeshPipeline

        sample = self._adapt_sample(sample or self.last_sample)
        if sample is None:
            raise ValueError("import_mesh 需要 sample（或先运行过 runner.run / runner.prepare）")
        pipe = ExternalMeshPipeline(method_name, mesh_path, display_name=display_name,
                                    raw_to_canonical=raw_to_canonical, in_world_frame=in_world_frame,
                                    config=self.overrides, generate_texture=self.generate_texture, verbose=self.verbose)
        res = pipe.run(sample, output_dir=self.output_dir(sample, method_name), use_cache=self.use_cache,
                       force_rerun=self.force_rerun)
        self._imported.setdefault(sample.name, {})[method_name] = res
        self.last_results[method_name] = res
        return res

    # ------------------------------------------------------------------ 比较 / 评测 / 报告
    def _prepared(self, sample: Optional[ReconstructionInput] = None):
        sample = sample or self.last_sample
        if sample is None:
            raise ValueError("需要 sample")
        return sample.prepare(self.cfg)

    def reports_dir(self, sample: Optional[ReconstructionInput] = None) -> Path:
        sample = sample or self.last_sample
        d = self.output_root / "_reports" / (sample.name if sample else "dataset")
        d.mkdir(parents=True, exist_ok=True)
        return d

    def compare(self, results: Optional[Dict[str, ReconstructionResult]] = None, mode: str = "textured",
                sample: Optional[ReconstructionInput] = None, tile: int = 256, save: bool = True, show: bool = True):
        """多方法 × 8 视角对比矩阵（每行一个方法，每列一个固定视角）。返回 PIL.Image。"""
        from PIL import Image

        from .rendering.visualization import render_comparison_grid

        results = results or self.last_results
        name = {"textured": "comparison.png"}.get(mode, f"comparison_{mode}.png")
        path = self.reports_dir(sample) / name if save else None
        grid = render_comparison_grid(results, self._prepared(sample), mode=mode, tile=tile, save_path=path,
                                      title=f"{(sample or self.last_sample).name} — {mode}")
        img = Image.fromarray(grid)
        if show:
            _display(img)
        return img

    def compare_geometry(self, results=None, sample=None, tile: int = 224, show: bool = True) -> Dict[str, Any]:
        """纯几何比较：Clay / Normal / Depth / Silhouette / Wireframe 五张网格图。"""
        out = {}
        for mode in ("clay", "normal", "depth", "silhouette", "wireframe"):
            out[mode] = self.compare(results, mode=mode, sample=sample, tile=tile, show=show)
        return out

    def compare_textures(self, results=None, sample=None, tile: int = 256, show: bool = True):
        from PIL import Image

        from .rendering.visualization import texture_comparison_grid

        results = results or self.last_results
        path = self.reports_dir(sample) / "texture_comparison.png"
        img = Image.fromarray(texture_comparison_grid(results, self._prepared(sample), tile=tile, save_path=path))
        if show:
            _display(img)
        return img

    def viewer(self, results=None, sample=None, height: int = 560, which: str = "auto"):
        """交互式三维查看器：可切换方法、线框、纯色材质、预设视角、自动旋转、双模型同步对比。"""
        from .rendering.viewer import show_viewer

        results = results or self.last_results
        entries = []
        for res in results.values():
            if res.ok:
                entries += res.viewer_entries(which)
                if which == "auto" and res.projected_mesh_path and res.textured_mesh_path:
                    entries.append({"label": f"{res.display_name or res.method_name} (projected)",
                                    "path": res.projected_mesh_path})
        return show_viewer(entries, self.reports_dir(sample) / "viewer.html", height=height)

    def combined_turntable(self, results=None, sample=None, mode: str = "textured", size: int = 320, show: bool = True):
        """所有方法同步旋转的合并视频。"""
        from .rendering.turntable import combined_turntable

        results = results or self.last_results
        prepared = self._prepared(sample)
        meshes = {}
        for res in results.values():
            if res.ok:
                try:
                    meshes[res.display_name or res.method_name] = res.load_mesh("auto")
                except Exception:
                    continue
        rc = self.cfg.get("render", {})
        path = combined_turntable(meshes, self.reports_dir(sample) / "comparison.mp4",
                                  int(rc.get("turntable_frames", 36)), int(rc.get("turntable_fps", 12)), size, mode,
                                  camera_type=prepared.camera_type, ortho_scale=prepared.ortho_scale,
                                  fov_y_deg=float(prepared.camera_cfg.get("fov_y_deg", 30.0)),
                                  convention=prepared.camera_cfg.get("left_right_convention", "camera"))
        if show and path is not None:
            try:
                from IPython.display import Video, display

                display(Video(str(path), embed=True, html_attributes="controls loop autoplay muted"))
            except Exception:
                pass
        return path

    def evaluate(self, results: Optional[Dict[str, ReconstructionResult]] = None,
                 sample: Optional[ReconstructionInput] = None, deep: bool = True, styled: bool = False,
                 sort_by: Optional[str] = None):
        """定量评估，返回 pandas DataFrame（styled=True 返回高亮最佳 / 次佳的 Styler）。

        deep=True 时补算 LPIPS / CLIP / DINOv2（需要主环境安装 torch 等可选依赖；不可用则为 N/A）。
        没有 GT 的指标为 N/A；失败的方法保留失败原因。
        """
        from .cache import write_json
        from .evaluation.evaluate import evaluate_result, flatten_metrics
        from .evaluation.performance import performance_summary
        from .evaluation.report import results_dataframe, style_dataframe

        results = results or self.last_results
        prepared = self._prepared(sample)
        for res in results.values():
            if not res.ok:
                continue
            # 上次有深度指标因依赖 / 权重不可用而缺失时，下次会重新尝试
            has_deep = res.metadata.get("deep_metrics_done", False) and not res.metadata.get("deep_metrics_unavailable")
            if deep and not has_deep:
                m = evaluate_result(res, prepared, self.cfg, deep=True)
                m["performance"] = performance_summary(res)
                write_json(Path(res.output_dir) / "metrics.json", m)
                res.metrics = {**flatten_metrics(m), **m["performance"]}
                res.metadata["deep_metrics_done"] = True
                res.metadata["deep_metrics_unavailable"] = m.get("notes", {}).get("deep_metrics_unavailable")
                res.save()
        df = results_dataframe(results)
        if sort_by and sort_by in df.columns:
            from .evaluation.evaluate import FLAT_COLUMNS

            asc = not FLAT_COLUMNS.get(sort_by, ("", True))[1]
            df = df.sort_values(sort_by, ascending=asc, na_position="last").reset_index(drop=True)
        return style_dataframe(df) if styled else df

    def performance(self, results=None, sample=None, show: bool = True):
        """性能对比图表（时间、显存、面数、文件大小；有有效质量指标时再画质量-时间散点图）。"""
        from .evaluation.report import results_dataframe
        from .rendering.visualization import performance_figure, quality_time_scatter

        results = results or self.last_results
        df = results_dataframe(results)
        ok = df[df["status"] == STATUS_SUCCESS]
        d = self.reports_dir(sample)
        figs = [performance_figure(ok, d / "performance.png")]
        for q in ("geo_fscore@0.02", "nv_psnr_fg", "in_psnr_fg"):
            f = quality_time_scatter(ok, q, d / "quality_vs_time.png")
            if f is not None:
                figs.append(f)
                break
        return figs

    def export_report(self, results: Optional[Dict[str, ReconstructionResult]] = None,
                      sample: Optional[ReconstructionInput] = None, out_dir=None, video: bool = True) -> Dict[str, str]:
        """导出完整实验报告：csv / json / xlsx / 对比图 / 合并视频 / html / LaTeX 表格。"""
        from .evaluation.report import export_report

        results = results or self.last_results
        sample = sample or self.last_sample
        d = resolve(out_dir) if out_dir else self.reports_dir(sample)
        return export_report(self, results, sample, d, video=video)


def _display(obj) -> None:
    try:
        from IPython.display import display

        display(obj)
    except Exception:
        pass
