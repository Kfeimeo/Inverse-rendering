# -*- coding: utf-8 -*-
"""Pipeline 注册表测试：内置方法都已注册且可创建；自定义 Pipeline 可注册并通过 BenchmarkRunner 运行；
``runner.import_mesh`` 可用；InstantMesh / LGM 的显示名带 “Adapted”。

本文件只**创建** Pipeline 对象并检查元数据，不运行任何深度学习模型。
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from animemv3d.config import CONFIG_DIR, load_yaml
from animemv3d.geometry.mesh import MeshData, load_mesh, save_mesh
from animemv3d.pipelines.base import BasePipeline, RawOutput
from animemv3d.registry import PipelineRegistry, register_pipeline
from animemv3d.runner import DEFAULT_METHODS, BenchmarkRunner
from animemv3d.types import ReconstructionResult
from helpers.common import box_mesh

BUILTIN = ["pixal3d_mv", "hunyuan3d_2mv", "trellis", "instantmesh", "lgm", "visual_hull", "normal_remesh",
           "generative_refine"]
WORKER_METHODS = [m for m in BUILTIN if m != "visual_hull"]


# ----------------------------------------------------------------------------
# 内置方法
# ----------------------------------------------------------------------------
def test_all_builtin_pipelines_are_registered():
    names = PipelineRegistry.names()
    for m in BUILTIN:
        assert m in names, f"内置方法 {m} 没有注册"
        assert PipelineRegistry.has(m)
    assert set(DEFAULT_METHODS) == set(BUILTIN), "BenchmarkRunner 的默认方法列表应与内置方法一致"
    assert len(DEFAULT_METHODS) == len(set(DEFAULT_METHODS))


@pytest.mark.parametrize("method", BUILTIN)
def test_builtin_pipeline_can_be_created(method):
    pipe = PipelineRegistry.create(method)
    assert isinstance(pipe, BasePipeline)
    assert pipe.name == method and type(pipe) is PipelineRegistry.get(method)
    assert pipe.display_name, f"{method} 应有显示名"
    assert pipe.adapter_version, f"{method} 应有 adapter_version（参与缓存哈希）"
    assert pipe.mcfg.get("method") == method, f"configs/{method}.yaml 的 method 字段应为 {method}"
    assert isinstance(pipe.params, dict)
    # check_available 不抛异常，返回 (bool, 原因)；不可用时必须给出原因
    ok, reason = pipe.check_available()
    assert isinstance(ok, bool) and isinstance(reason, str)
    if not ok:
        assert reason.strip(), f"{method} 不可用时应说明原因"
    # 创建时的参数
    pipe2 = PipelineRegistry.create(method, config={"method_config": {"params": {"pytest_extra_param": 7}}},
                                    low_vram=False, generate_texture=False, verbose=False)
    assert pipe2.params["pytest_extra_param"] == 7 and pipe2.low_vram is False and pipe2.generate_texture is False
    assert set(pipe.params) <= set(pipe2.params), "覆盖一个参数不应丢掉 yaml 里的其它参数"


def test_unknown_pipeline_raises_clear_error():
    with pytest.raises(KeyError) as ei:
        PipelineRegistry.create("pytest_no_such_method")
    msg = str(ei.value)
    assert "pytest_no_such_method" in msg and "visual_hull" in msg, "报错信息应包含未知名字与已注册列表"
    with pytest.raises(KeyError):
        PipelineRegistry.get("")
    assert PipelineRegistry.has("pytest_no_such_method") is False
    assert PipelineRegistry.display_name("pytest_no_such_method") == "pytest_no_such_method"


def test_adapted_methods_are_labelled():
    """InstantMesh / LGM 不是按官方方式使用（跳过了多视图扩散），显示名必须带 Adapted。"""
    for m in ("instantmesh", "lgm"):
        assert "Adapted" in PipelineRegistry.create(m).display_name, f"{m} 的显示名必须包含 Adapted"
        assert "Adapted" in load_yaml(CONFIG_DIR / f"{m}.yaml")["display_name"]
        assert "Adapted" in PipelineRegistry.display_name(m), "类属性上的显示名也必须带 Adapted（报告里可能直接用它）"
    for m in ("pixal3d_mv", "hunyuan3d_2mv", "trellis", "visual_hull"):
        assert "Adapted" not in PipelineRegistry.create(m).display_name
    names = [PipelineRegistry.create(m).display_name for m in BUILTIN]
    assert len(set(names)) == len(names), f"显示名不应重复: {names}"


@pytest.mark.parametrize("method", BUILTIN)
def test_method_config_schema(method, project_root):
    cfg = load_yaml(CONFIG_DIR / f"{method}.yaml")
    assert cfg["method"] == method and cfg["display_name"]
    assert isinstance(cfg.get("params", {}), dict)
    sv = cfg.get("supported_views") or {}
    assert int(sv.get("min", 1)) >= 1
    if sv.get("max") is not None:
        assert int(sv["max"]) >= int(sv.get("min", 1))
    for v in sv.get("required") or []:
        assert v in ("front", "back", "left", "right")
    if method == "visual_hull":
        assert cfg["env"] == "main" and cfg["requires_cuda"] is False
        return
    assert cfg["env"] != "main", "深度学习方法必须在独立环境中运行"
    worker = project_root / cfg["worker"]
    assert worker.exists(), f"{method} 的 worker 不存在: {worker}"
    assert (project_root / "environments" / f"{cfg['env']}.yaml").exists(), f"缺少 environments/{cfg['env']}.yaml"


def test_view_requirements_from_config():
    sv = {m: (PipelineRegistry.create(m).mcfg.get("supported_views") or {}) for m in BUILTIN}
    assert sv["lgm"]["min"] == 4 and sv["lgm"]["max"] == 4
    assert set(sv["lgm"]["required"]) == {"front", "back", "left", "right"}, "LGM 必须恰好四个正交视图"
    assert "front" in sv["hunyuan3d_2mv"]["required"], "Hunyuan3D-2mv 必须有 front"
    assert "front" in sv["trellis"]["required"]
    assert sv["visual_hull"]["min"] == 2 and sv["visual_hull"].get("max") is None


@pytest.mark.parametrize("method", WORKER_METHODS)
def test_worker_pipelines_use_isolated_envs(method, project_root):
    from animemv3d.pipelines.worker_base import WorkerPipeline

    pipe = PipelineRegistry.create(method)
    assert isinstance(pipe, WorkerPipeline), f"{method} 应通过子进程 worker 运行"
    assert pipe.env_name != "main"
    assert pipe.worker_path.exists() and pipe.worker_path.parent == project_root / "workers"
    st = pipe.status()
    assert set(st) >= {"Method", "Installed", "Weights", "CUDA", "Available", "Reason"}
    assert st["Method"] == method
    if st["CUDA"] is False and not pipe.allow_cpu:
        assert st["Available"] is False and ("CUDA" in st["Reason"] or "GPU" in st["Reason"]), \
            "没有 CUDA 时需要 GPU 的方法应标为不可用并说明原因"


@pytest.mark.parametrize("worker", sorted(p.name for p in (Path(__file__).resolve().parents[1] / "workers").glob("*.py")))
def test_workers_do_not_import_main_package_or_heavy_modules_at_top_level(worker, project_root):
    """worker 运行在各模型自己的环境里：不能 import animemv3d；模块顶层只能 import 标准库和 _common
    （torch 等必须惰性导入，这样“视图数量不对”之类的检查不需要先加载模型依赖）。"""
    tree = ast.parse((project_root / "workers" / worker).read_text(encoding="utf-8"))
    everywhere = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            everywhere |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            everywhere.add((node.module or "").split(".")[0])
    assert "animemv3d" not in everywhere, f"{worker} 不允许 import animemv3d"
    top = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            top += [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            top.append((node.module or "").split(".")[0])
    third_party = [m for m in top if m not in sys.stdlib_module_names and m != "_common"]
    assert not third_party, f"{worker} 在模块顶层 import 了第三方包 {third_party}（应惰性导入）"


def test_main_package_does_not_import_model_code():
    """主环境不 import 任何第三方模型代码（模型只在 worker 子进程里加载）。"""
    import subprocess

    code = ("import sys, animemv3d\n"
            "from animemv3d.registry import PipelineRegistry\n"
            "PipelineRegistry.names()\n"
            "import animemv3d.runner\n"
            "bad = [m for m in ('torch','diffusers','transformers','trellis','hy3dgen','lgm','pixal3d','nvdiffrast','kiui') if m in sys.modules]\n"
            "print(','.join(bad))\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip() == "", f"导入主包并加载全部 Pipeline 时不应 import: {out.stdout.strip()}"


# ----------------------------------------------------------------------------
# 自定义 Pipeline
# ----------------------------------------------------------------------------
def test_register_custom_pipeline_and_run_with_runner(registry_cleanup, full_sample, small_config):
    seen = {}

    @register_pipeline("pytest_custom_box")
    class BoxPipeline(BasePipeline):
        """测试用：返回一个固定的盒子（Z-up 坐标），不是任何模型。"""

        display_name = "自定义盒子（测试）"
        adapter_version = "3"
        min_views = 2

        def prepare(self, prepared, ctx):
            seen["prepared_views"] = sorted(prepared.views)
            seen["size"] = prepared.views["front"].image.shape
            ctx.log("自定义 pipeline 的 prepare 被调用")

        def reconstruct(self, prepared, ctx):
            seen["params"] = dict(self.params)
            seen["seed"] = ctx.seed
            ctx.stage("pytest_custom_stage")
            mesh = box_mesh((0.6, 0.4, 2.0))                       # Z 方向最长：Z-up 的“原始输出”
            mesh.vertex_colors = np.tile([0.2, 0.6, 0.9], (mesh.n_vertices, 1))
            from animemv3d.geometry.coordinates import rotation_x

            return RawOutput(textured_mesh=mesh, raw_to_canonical=rotation_x(-90.0), metadata={"pytest_note": "hello"})

        def cleanup(self):
            seen["cleanup"] = seen.get("cleanup", 0) + 1

    assert BoxPipeline.name == "pytest_custom_box", "装饰器应把注册名写到类上"
    assert PipelineRegistry.has("pytest_custom_box") and "pytest_custom_box" in PipelineRegistry.names()
    assert PipelineRegistry.get("pytest_custom_box") is BoxPipeline
    assert PipelineRegistry.display_name("pytest_custom_box") == "自定义盒子（测试）"

    runner = BenchmarkRunner(methods=["pytest_custom_box", "visual_hull"], seed=7, config=small_config,
                             method_configs={"pytest_custom_box": {"method_config": {"params": {"alpha": 0.5}}},
                                             "visual_hull": {"method_config": {"params": {"resolution": 48}}}})
    results = runner.run(full_sample, show_progress=False)
    assert list(results) == ["pytest_custom_box", "visual_hull"], "结果顺序应与方法列表一致"
    res = results["pytest_custom_box"]
    assert isinstance(res, ReconstructionResult)
    assert res.status == "success", res.error_message
    assert res.method_name == "pytest_custom_box" and res.display_name == "自定义盒子（测试）"
    assert seen["params"] == {"alpha": 0.5} and seen["seed"] == 7 and seen["cleanup"] == 1
    assert seen["prepared_views"] == ["back", "front", "left", "right"] and seen["size"] == (256, 256, 4)
    assert res.seed == 7 and res.sample_name == full_sample.name
    # 自定义方法自动获得：标准化、统一渲染、投影纹理、评测
    out = Path(res.output_dir)
    assert out == runner.output_dir(full_sample, "pytest_custom_box")
    for rel in ("result.json", "run.log", "metrics.json", "standardization.json", "geometry/mesh.obj", "preview.png",
                "cache_payload.json", "config.yaml"):
        assert (out / rel).exists(), f"自定义 pipeline 的输出缺少 {rel}"
    geo = load_mesh(res.mesh_path)
    ext = geo.bounds[1] - geo.bounds[0]
    np.testing.assert_allclose(ext, [0.3, 1.0, 0.2], atol=1e-5, err_msg="raw_to_canonical + 高度归一 应把 Z-up 盒子转成 Y-up、高度 1")
    assert res.face_count == 12 and res.vertex_count == 8
    assert res.textured_mesh_path and res.projected_mesh_path
    assert res.metadata["pytest_note"] == "hello", "RawOutput.metadata 应并入结果"
    assert res.metrics["in_mask_iou"] is not None and res.metrics["geo_chamfer_l1"] is not None
    assert "stage_pytest_custom_stage" in res.timings and "method_total" in res.timings
    log = (out / "run.log").read_text(encoding="utf-8")
    assert "自定义 pipeline 的 prepare 被调用" in log and "pytest_custom_stage" in log
    payload = json.loads((out / "cache_payload.json").read_text(encoding="utf-8"))
    assert payload["adapter_version"] == "3" and payload["params"] == {"alpha": 0.5}
    assert results["visual_hull"].status == "success"
    # 第二次运行命中缓存
    again = runner.run(full_sample, show_progress=False)
    assert again["pytest_custom_box"].from_cache and seen["cleanup"] == 1
    # 评测表里有两行
    df = runner.evaluate(deep=False)
    assert list(df["method"]) == ["pytest_custom_box", "visual_hull"]
    assert list(df["display_name"])[0] == "自定义盒子（测试）"


def test_reregistering_same_name_overrides(registry_cleanup):
    @register_pipeline("pytest_custom_dup")
    class A(BasePipeline):
        def reconstruct(self, prepared, ctx):
            return RawOutput(mesh=box_mesh())

    @PipelineRegistry.register("pytest_custom_dup")
    class B(BasePipeline):
        display_name = "第二版"

        def reconstruct(self, prepared, ctx):
            return RawOutput(mesh=box_mesh())

    assert PipelineRegistry.get("pytest_custom_dup") is B, "重复注册同名 ID 应覆盖（方便在 Notebook 里反复调试）"
    assert A.display_name == "pytest_custom_dup", "没写 display_name 时默认用注册名"
    assert PipelineRegistry.display_name("pytest_custom_dup") == "第二版"


def test_registry_cleanup_fixture_restores_registry():
    assert not PipelineRegistry.has("pytest_custom_box") and not PipelineRegistry.has("pytest_custom_dup"), \
        "测试里注册的自定义 pipeline 不应泄漏到其它测试"
    assert set(PipelineRegistry.names()) >= set(BUILTIN)


def test_custom_pipeline_overriding_run_and_returning_mesh(registry_cleanup, full_sample, small_config, tmp_path):
    """README 里最简单的接入方式：重写 run，直接返回网格路径或 MeshData，runner 会走统一导入流程。"""
    mesh_file = save_mesh(box_mesh((0.4, 1.3, 0.3)), tmp_path / "my_result.obj")

    @register_pipeline("pytest_custom_path")
    class ReturnsPath(BasePipeline):
        display_name = "直接返回路径（测试）"

        def reconstruct(self, prepared, ctx):  # pragma: no cover - 不会被调用
            raise AssertionError("重写了 run，不应调用 reconstruct")

        def run(self, sample, output_dir=None, **kwargs):
            return str(mesh_file)

    @register_pipeline("pytest_custom_meshdata")
    class ReturnsMesh(BasePipeline):
        def reconstruct(self, prepared, ctx):  # pragma: no cover
            raise AssertionError

        def run(self, sample, output_dir=None, **kwargs):
            return box_mesh((0.5, 2.0, 0.5))

    runner = BenchmarkRunner(methods=["pytest_custom_path", "pytest_custom_meshdata"], config=small_config)
    results = runner.run(full_sample, show_progress=False)
    for name in ("pytest_custom_path", "pytest_custom_meshdata"):
        r = results[name]
        assert isinstance(r, ReconstructionResult) and r.status == "success", f"{name}: {r.error_message}"
        assert r.method_name == name
        geo = load_mesh(r.mesh_path)
        assert (geo.bounds[1] - geo.bounds[0])[1] == pytest.approx(1.0, abs=1e-5)
        assert r.metrics.get("in_mask_iou") is not None
    assert set(results) == {"pytest_custom_path", "pytest_custom_meshdata"}, "同一个结果不应在结果表里出现两次"


def test_custom_pipeline_errors_do_not_stop_other_methods(registry_cleanup, full_sample, small_config):
    @register_pipeline("pytest_custom_broken")
    class Broken(BasePipeline):
        display_name = "会出错的方法（测试）"

        def reconstruct(self, prepared, ctx):
            raise ValueError("故意出错")

    @register_pipeline("pytest_custom_ctor_broken")
    class CtorBroken(BasePipeline):
        def __init__(self, *a, **k):
            raise RuntimeError("构造函数出错")

        def reconstruct(self, prepared, ctx):  # pragma: no cover
            return RawOutput()

    @register_pipeline("pytest_custom_empty")
    class Empty(BasePipeline):
        def reconstruct(self, prepared, ctx):
            return RawOutput()                      # 什么都没产出

    runner = BenchmarkRunner(methods=["pytest_custom_broken", "pytest_custom_ctor_broken", "pytest_custom_empty",
                                      "pytest_no_such_method", "visual_hull"], config=small_config,
                             method_configs={"visual_hull": {"method_config": {"params": {"resolution": 48}}}})
    results = runner.run(full_sample, show_progress=False)
    assert results["pytest_custom_broken"].status == "failed"
    assert "ValueError: 故意出错" in results["pytest_custom_broken"].error_message
    log = Path(results["pytest_custom_broken"].log_path).read_text(encoding="utf-8")
    assert "Traceback" in log and "故意出错" in log, "完整堆栈应写入该方法自己的 run.log"
    assert results["pytest_custom_ctor_broken"].status == "failed"
    assert "构造函数出错" in results["pytest_custom_ctor_broken"].error_message
    assert results["pytest_custom_empty"].status == "failed", "没有产出任何网格应判为失败"
    assert results["pytest_custom_empty"].error_message
    assert results["pytest_no_such_method"].status == "failed"
    assert "未注册" in results["pytest_no_such_method"].error_message
    assert results["visual_hull"].status == "success", "前面的方法失败不应影响后面的方法"
    # continue_on_error=False：第一个失败就抛出
    strict = BenchmarkRunner(methods=["pytest_custom_broken", "visual_hull"], config=small_config,
                             continue_on_error=False)
    with pytest.raises(RuntimeError, match="pytest_custom_broken"):
        strict.run(full_sample, show_progress=False)
    with pytest.raises(KeyError):
        BenchmarkRunner(methods=["pytest_no_such_method"], config=small_config,
                        continue_on_error=False).run(full_sample, show_progress=False)
    # 失败的方法在评测表里仍有一行（status=failed，指标为空）
    df = runner.evaluate(deep=False)
    row = df[df["method"] == "pytest_custom_broken"].iloc[0]
    assert row["status"] == "failed" and "故意出错" in row["error"] and row.isna()["in_psnr_fg"]


# ----------------------------------------------------------------------------
# runner.import_mesh
# ----------------------------------------------------------------------------
def test_import_mesh_from_path_and_meshdata(full_sample, small_config, test_mesh, tmp_path):
    runner = BenchmarkRunner(methods=["visual_hull"], config=small_config,
                             method_configs={"visual_hull": {"method_config": {"params": {"resolution": 48}}}})
    p = save_mesh(test_mesh, tmp_path / "ours.glb")
    res = runner.import_mesh(method_name="pytest_ours", mesh_path=p, sample=full_sample, display_name="Ours（外部网格）")
    assert res.status == "success", res.error_message
    assert res.method_name == "pytest_ours" and res.display_name == "Ours（外部网格）"
    assert Path(res.output_dir) == runner.output_dir(full_sample, "pytest_ours")
    assert res.metadata["imported"] is True and res.metadata["source_mesh"] == str(p)
    assert res.face_count == test_mesh.n_faces
    assert Path(res.textured_mesh_path).exists() and load_mesh(res.textured_mesh_path).has_vertex_colors
    assert not PipelineRegistry.has("pytest_ours"), "导入的外部网格不应注册成全局 Pipeline"
    # 内存里的 MeshData（无外观）
    res2 = runner.import_mesh("pytest_ours_geo", box_mesh((0.3, 1.0, 0.2)), full_sample)
    assert res2.status == "success" and res2.textured_mesh_path is None, "没有外观的网格不应凭空生成 native 纹理"
    assert res2.projected_mesh_path and Path(res2.projected_mesh_path).exists(), "但会得到统一投影纹理"
    assert res2.metrics["texture_source"] == "projected"
    # 导入的结果会出现在之后的 runner.run 结果里，参与统一对比
    results = runner.run(full_sample, show_progress=False)
    assert list(results) == ["visual_hull", "pytest_ours", "pytest_ours_geo"]
    assert results["pytest_ours"] is res
    df = runner.evaluate(deep=False)
    assert set(df["method"]) == {"visual_hull", "pytest_ours", "pytest_ours_geo"}
    # 省略 sample 时使用上一次的样本
    res3 = runner.import_mesh("pytest_ours_again", p)
    assert res3.status == "success" and res3.sample_name == full_sample.name


def test_import_mesh_errors(full_sample, small_config, tmp_path):
    runner = BenchmarkRunner(methods=[], config=small_config)
    with pytest.raises(FileNotFoundError):
        runner.import_mesh("pytest_missing", tmp_path / "nope.glb", full_sample)
    bad = tmp_path / "broken.obj"
    bad.write_text("这不是一个网格文件\n", encoding="utf-8")
    res = runner.import_mesh("pytest_broken", bad, full_sample)
    assert res.status == "failed" and res.error_message, "损坏的网格文件应得到 failed 结果与明确原因"
    fresh = BenchmarkRunner(methods=[], config=small_config)
    with pytest.raises(Exception):
        fresh.import_mesh("pytest_nosample", bad)                 # 既没给 sample 也没有上一次的样本
