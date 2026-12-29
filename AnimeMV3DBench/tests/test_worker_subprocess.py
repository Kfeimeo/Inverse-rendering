# -*- coding: utf-8 -*-
"""Worker 子进程协议测试（docs/WORKER_PROTOCOL.md v1）。

(a) 用 ``tests/helpers/protocol_stub_worker.py``（**协议测试桩，不是任何模型**）验证
    ``WorkerPipeline.call_worker`` 的 success / failed / unsupported 路径、``[[STAGE]]`` 解析、
    日志落盘、response → ``RawOutput`` 的字段映射；
(b)(c) 用主环境解释器直接启动**真实**的 ``workers/lgm_worker.py`` / ``hunyuan_worker.py`` 等，
    只走到它们的“输入检查 / 设备检查”为止（本机没有 GPU，不会加载任何模型、不会下载权重）。

所有 output_dir / checkpoint_dir / repo_dir 都指向 pytest 的临时目录。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from animemv3d.config import deep_merge
from animemv3d.geometry.mesh import load_mesh
from animemv3d.pipelines.base import RawOutput, RunContext, UnsupportedInputError
from animemv3d.pipelines.worker_base import WorkerError, WorkerPipeline
from animemv3d.registry import PipelineRegistry, register_pipeline
from animemv3d.runner import BenchmarkRunner
from conftest import PROJECT_ROOT
from helpers.common import list_images as list_images_recursive

STUB_WORKER = Path(__file__).resolve().parent / "helpers" / "protocol_stub_worker.py"
WORKERS = PROJECT_ROOT / "workers"


class StubWorkerPipeline(WorkerPipeline):
    """仅用于协议测试的 Pipeline：调用协议测试桩 worker（不是任何模型）。"""

    name = "pytest_protocol_stub"
    display_name = "协议测试桩（不是模型）"
    adapter_version = "1"
    requires_cuda = False
    min_views = 1


def _stub_config(base_cfg, tmp_path, mode="success", **mcfg_extra):
    params = {"mode": mode, "answer": 42, "nested": {"k": [1, 2.5, "s"]}}
    params.update(mcfg_extra.pop("params", {}))
    mcfg = {"env": "main", "worker": str(STUB_WORKER), "requires_cuda": False,
            "checkpoint_dir": str(tmp_path / "checkpoints" / "stub"), "params": params}
    mcfg.update(mcfg_extra)
    return deep_merge(base_cfg, {"method_config": mcfg})


def _make_ctx(pipe, sample, tmp_path, events=None, tag="direct"):
    """像 BasePipeline.run 那样准备上下文：预处理 → 写 input/ → RunContext。"""
    prepared = sample.prepare(pipe.cfg)
    out = tmp_path / "outputs" / sample.name / f"{pipe.name}_{tag}"
    ctx = RunContext(out, pipe.cfg, 123, False, (events.append if events is not None else None), pipe.name)
    prepared.save(ctx.input_dir)
    return prepared, ctx


@pytest.fixture
def stub_pipe(small_config, tmp_path):
    def make(mode="success", **kw):
        pipe_kwargs = {k: kw.pop(k) for k in ("low_vram", "generate_texture") if k in kw}
        return StubWorkerPipeline(config=_stub_config(small_config, tmp_path, mode, **kw), **pipe_kwargs)

    return make


# ============================================================================
# (a) 协议测试桩
# ============================================================================
def test_stub_worker_is_clearly_labelled_as_stub():
    text = STUB_WORKER.read_text(encoding="utf-8")
    head = text[:600]
    assert "协议测试桩" in head and "不是任何模型" in head, "桩 worker 的 docstring 必须写明它是协议测试桩、不是任何模型"
    assert "stub" in STUB_WORKER.name and STUB_WORKER.parent.name == "helpers"
    import ast

    imported = set()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])
    assert "animemv3d" not in imported, "worker 不允许 import animemv3d"
    assert imported <= set(sys.stdlib_module_names) | {"_common"}, f"桩 worker 只能依赖标准库与 _common: {imported}"
    assert not (WORKERS / STUB_WORKER.name).exists(), "桩 worker 只能放在 tests/ 下，不能混进真实 workers/"
    assert not PipelineRegistry.has("pytest_protocol_stub"), "桩 Pipeline 不注册到全局表"


def test_stub_pipeline_status_and_request(stub_pipe, full_sample, tmp_path):
    pipe = stub_pipe()
    assert pipe.env_name == "main" and pipe.worker_path == STUB_WORKER and pipe.requires_cuda is False
    assert pipe.checkpoint_dir == tmp_path / "checkpoints" / "stub", "checkpoint_dir 必须指向临时目录"
    st = pipe.status()
    assert st["Available"] is True and st["Installed"] is True, st["Reason"]
    assert pipe.check_available() == (True, st["Reason"])
    prepared, ctx = _make_ctx(pipe, full_sample, tmp_path)
    req = pipe.build_request(prepared, ctx, stage="geometry", extra={"mesh_path": Path("/x/y.obj"), "arr": np.arange(3)},
                             params={"p": np.float32(1.5)})
    assert json.loads(json.dumps(req)) == req, "request 必须是纯 JSON 可序列化的结构"
    assert req["protocol_version"] == 1 and req["method"] == "pytest_protocol_stub" and req["stage"] == "geometry"
    assert req["seed"] == 123 and req["device"] in ("cpu", "cuda")
    assert req["low_vram"] is True and req["generate_texture"] is True
    assert req["output_dir"] == str(ctx.raw_dir) and req["checkpoint_dir"] == str(pipe.checkpoint_dir)
    assert req["repo_dir"] is None
    assert req["params"] == {"p": 1.5} and req["extra"] == {"mesh_path": "/x/y.obj", "arr": [0, 1, 2]}
    assert [v["name"] for v in req["views"]] == ["front", "back", "left", "right"]
    for v in req["views"]:
        assert set(v) >= {"name", "image", "mask", "azimuth_deg", "elevation_deg", "camera"}
        assert Path(v["image"]).is_file() and Path(v["mask"]).is_file(), "views 里的图片必须已写到 input/"
        assert Path(v["image"]).parent == ctx.input_dir
        cam = v["camera"]
        assert cam["type"] == "orthographic" and cam["width"] == cam["height"] == 256
        assert np.array(cam["c2w"]).shape == (4, 4) and np.array(cam["K"]).shape == (3, 3)
    az = {v["name"]: v["azimuth_deg"] for v in req["views"]}
    assert az == {"front": 0.0, "back": 180.0, "left": 270.0, "right": 90.0}, "默认约定：left 相机在 −X（az=270°）"
    # 不传 params 时用配置里的 params
    assert pipe.build_request(prepared, ctx)["params"]["answer"] == 42


def test_call_worker_success_path(stub_pipe, full_sample, tmp_path):
    pipe = stub_pipe("success")
    events = []
    prepared, ctx = _make_ctx(pipe, full_sample, tmp_path, events)
    resp = pipe.call_worker(prepared, ctx, "run")

    # ---- response 本身 ----
    assert resp["status"] == "success" and resp["protocol_version"] == 1
    assert resp["error_message"] is None and resp["traceback"] is None
    assert resp["_wall_seconds"] > 0 and "_peak_vram_process_mb" in resp
    assert set(resp["timings"]) >= {"model_load", "geometry", "texture", "total"}
    raw_dir = ctx.raw_dir
    assert Path(resp["raw_mesh_path"]) == raw_dir / "stub_box.obj" and Path(resp["raw_mesh_path"]).exists()
    assert Path(resp["textured_mesh_path"]).exists() and Path(resp["extra_files"]["note"]).exists()

    # ---- request / response 文件落在 raw/ ----
    req_file, resp_file = raw_dir / "request_run.json", raw_dir / "response_run.json"
    assert req_file.exists() and resp_file.exists()
    assert not (raw_dir / "response_run.json.tmp").exists(), "response 应原子写入，不留临时文件"
    req = json.loads(req_file.read_text(encoding="utf-8"))
    on_disk = json.loads(resp_file.read_text(encoding="utf-8"))
    assert on_disk["status"] == "success" and "_wall_seconds" not in on_disk

    # ---- worker 确实收到了主进程发出的内容 ----
    echo = resp["metadata"]["echo"]
    assert echo["protocol_version"] == 1 and echo["method"] == "pytest_protocol_stub" and echo["stage"] == "run"
    assert echo["seed"] == 123 == req["seed"]
    assert echo["params"] == {"mode": "success", "answer": 42, "nested": {"k": [1, 2.5, "s"]}}
    assert echo["output_dir"] == str(raw_dir) and echo["checkpoint_dir"] == str(pipe.checkpoint_dir)
    assert [v["name"] for v in echo["views"]] == ["front", "back", "left", "right"]
    assert all(v["image_exists"] and v["mask_exists"] and v["has_c2w"] for v in echo["views"])
    assert echo["low_vram"] is True and echo["generate_texture"] is True

    # ---- 子进程环境 ----
    env = resp["metadata"]["env"]
    assert env["executable"] == sys.executable, "env=main 时用当前解释器启动 worker"
    assert env["argv"] == ["--input", str(req_file), "--output", str(resp_file)]
    assert Path(env["cwd"]) == PROJECT_ROOT
    assert env["PYTHONPATH"] is None, "不应把主环境的 PYTHONPATH 泄漏给 worker"
    assert env["PYTHONUNBUFFERED"] == "1"
    assert env["HF_HOME"] == str(pipe.checkpoint_dir / "hf_home"), "HF 缓存应指向该方法的 checkpoint_dir"
    assert env["TORCH_HOME"] == str(pipe.checkpoint_dir / "torch_home")
    assert Path(env["ANIMEMV3D_ROOT"]) == PROJECT_ROOT
    assert env["animemv3d_imported"] is False

    # ---- [[STAGE]] 解析 ----
    stages = [e["stage"] for e in events]
    for s in ("run:stub_load", "run:stub_geometry", "run:stub_texture"):
        assert s in stages, f"进度回调里缺少阶段 {s}: {stages}"
    assert stages.index("run:stub_load") < stages.index("run:stub_geometry") < stages.index("run:stub_texture")
    assert not any("done" in s for s in stages), "[[STAGE]] done:<status> 只是结束标记，不应成为一个阶段"
    assert ctx.current_stage == "run:stub_texture"
    assert all(e["method"] == "pytest_protocol_stub" and e["log_path"] == str(ctx.log_path) for e in events)
    assert "run:stub_load" in ctx.stage_times and "run:stub_geometry" in ctx.stage_times

    # ---- 日志落盘 ----
    log = ctx.log_path.read_text(encoding="utf-8")
    assert f"启动 worker[run]: {sys.executable} -u {STUB_WORKER}" in log
    assert "    | [[STAGE]] stub_load" in log and "    | [[STAGE]] done:success" in log
    assert "    | [worker] 协议测试桩启动：mode=success" in log, "worker 的标准输出应逐行转存到 run.log"
    assert "worker[run] 退出码 0" in log
    assert "阶段: run:stub_geometry" in log


def test_response_to_raw_mapping(stub_pipe, full_sample, tmp_path):
    pipe = stub_pipe("success")
    prepared, ctx = _make_ctx(pipe, full_sample, tmp_path)
    resp = pipe.call_worker(prepared, ctx, "run")
    raw = pipe.response_to_raw(resp)
    assert isinstance(raw, RawOutput)
    assert raw.mesh_path == resp["raw_mesh_path"] and raw.textured_mesh_path == resp["textured_mesh_path"]
    assert raw.gaussian_path is None and raw.mesh is None and raw.textured_mesh is None
    assert isinstance(raw.raw_to_canonical, np.ndarray) and raw.raw_to_canonical.dtype == np.float64
    np.testing.assert_allclose(raw.raw_to_canonical, [[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]])
    assert raw.raw_mesh_to_canonical is None
    assert raw.extra_files == {"note": resp["extra_files"]["note"]}
    # timings：worker 没给 inference 时 = preprocess + geometry + texture + postprocess
    t = raw.timings
    assert t["model_load"] == resp["timings"]["model_load"] and t["total"] == resp["timings"]["total"]
    assert t["inference"] == pytest.approx(resp["timings"]["geometry"] + resp["timings"]["texture"])
    # metadata：worker 的 metadata + 主进程补充的性能字段
    md = raw.metadata
    assert md["is_protocol_stub"] is True and md["camera_model_used"] == "none (protocol test stub)"
    assert md["view_mapping"] == {v: v for v in ("front", "back", "left", "right")}
    for k in ("peak_vram_allocated_mb", "peak_vram_reserved_mb", "peak_vram_process_mb", "gpu_name",
              "worker_wall_seconds", "device"):
        assert k in md, f"RawOutput.metadata 缺少 {k}"
    assert md["worker_wall_seconds"] == resp["_wall_seconds"] and md["device"] == pipe.device()
    assert md["peak_vram_allocated_mb"] is None, "CPU 上没有显存统计，应为 None 而不是 0"

    # 人工构造的 response：其它字段的映射
    fake = {"raw_mesh_path": None, "textured_mesh_path": "/a/t.glb", "gaussian_path": "/a/g.ply",
            "raw_to_canonical": None, "extra_files": None,
            "timings": {"inference": 9.0, "geometry": 1.0, "texture": 2.0},
            "metadata": {"raw_mesh_to_canonical": np.eye(4).tolist(), "notes": ["n"]},
            "peak_vram_allocated_mb": 1234.5, "peak_vram_reserved_mb": 2000.0, "gpu_name": "Fake GPU",
            "_peak_vram_process_mb": 2100.0, "_wall_seconds": 3.0}
    raw2 = pipe.response_to_raw(fake)
    assert raw2.mesh_path is None and raw2.textured_mesh_path == "/a/t.glb" and raw2.gaussian_path == "/a/g.ply"
    assert raw2.raw_to_canonical is None, "worker 没给 raw_to_canonical 时保持 None（由标准化决定）"
    np.testing.assert_allclose(raw2.raw_mesh_to_canonical, np.eye(4))
    assert raw2.extra_files == {}
    assert raw2.timings["inference"] == 9.0, "worker 已给出 inference 时不重新计算"
    assert raw2.metadata["peak_vram_allocated_mb"] == 1234.5 and raw2.metadata["peak_vram_process_mb"] == 2100.0
    assert raw2.metadata["gpu_name"] == "Fake GPU" and raw2.metadata["notes"] == ["n"]
    raw3 = pipe.response_to_raw({})
    assert raw3.mesh_path is None and raw3.timings == {"inference": 0} and raw3.extra_files == {}


def test_call_worker_failed_path(stub_pipe, full_sample, tmp_path):
    pipe = stub_pipe("failed")
    events = []
    prepared, ctx = _make_ctx(pipe, full_sample, tmp_path, events)
    with pytest.raises(WorkerError) as ei:
        pipe.call_worker(prepared, ctx, "run")
    msg = str(ei.value)
    assert "RuntimeError: 协议测试桩：故意失败" in msg, "异常信息应包含 worker 报告的具体原因"
    assert str(ctx.log_path) in msg, "异常信息应指出日志位置"
    assert not isinstance(ei.value, UnsupportedInputError)
    resp = json.loads((ctx.raw_dir / "response_run.json").read_text(encoding="utf-8"))
    assert resp["status"] == "failed" and "故意失败" in resp["error_message"]
    assert "Traceback" in resp["traceback"] and "protocol_stub_worker.py" in resp["traceback"]
    assert resp["raw_mesh_path"] is None
    assert resp["timings"]["total"] > 0, "失败时也要记录总用时"
    log = ctx.log_path.read_text(encoding="utf-8")
    assert "    | Traceback (most recent call last):" in log, "worker 的完整堆栈应出现在 run.log"
    assert "    | [[STAGE]] done:failed" in log and "worker[run] 退出码 1" in log
    seq = [e["stage"] for e in events if e["stage"].startswith("run:")]
    assert list(dict.fromkeys(seq)) == ["run:stub_load", "run:stub_geometry"], f"失败前经过的阶段: {seq}"
    assert not (ctx.raw_dir / "stub_box.obj").exists()


def test_call_worker_unsupported_path(stub_pipe, sample_factory, tmp_path):
    pipe = stub_pipe("unsupported")
    sample = sample_factory(views=("front", "back", "left"))
    prepared, ctx = _make_ctx(pipe, sample, tmp_path)
    with pytest.raises(UnsupportedInputError) as ei:
        pipe.call_worker(prepared, ctx, "run")
    assert "故意返回 unsupported（收到 3 个视图）" in str(ei.value)
    resp = json.loads((ctx.raw_dir / "response_run.json").read_text(encoding="utf-8"))
    assert resp["status"] == "unsupported" and resp["traceback"] is None
    log = ctx.log_path.read_text(encoding="utf-8")
    assert "worker[run] 退出码 0" in log, "unsupported 不是崩溃，退出码应为 0"
    assert "[[STAGE]] done:unsupported" in log
    assert list_images_recursive(ctx.raw_dir) == [], "unsupported 时 raw/ 里不应出现任何图片"


def test_call_worker_without_response_file(stub_pipe, full_sample, tmp_path):
    pipe = stub_pipe("no_response")
    prepared, ctx = _make_ctx(pipe, full_sample, tmp_path)
    with pytest.raises(WorkerError) as ei:
        pipe.call_worker(prepared, ctx, "run")
    msg = str(ei.value)
    assert "没有写出 response.json" in msg and "退出码 3" in msg
    assert "不写 response 直接退出" in msg, "异常信息应带上 worker 最后的输出，便于定位"
    assert not (ctx.raw_dir / "response_run.json").exists()


def test_call_worker_unknown_status_is_an_error(stub_pipe, full_sample, tmp_path):
    pipe = stub_pipe("bad_status")
    prepared, ctx = _make_ctx(pipe, full_sample, tmp_path)
    with pytest.raises(WorkerError, match="协议之外的状态"):
        pipe.call_worker(prepared, ctx, "run")


def test_call_worker_timeout_kills_process(stub_pipe, full_sample, tmp_path):
    import time

    pipe = stub_pipe("sleep", params={"sleep_seconds": 60}, timeout_seconds=1.5)
    prepared, ctx = _make_ctx(pipe, full_sample, tmp_path)
    t0 = time.perf_counter()
    with pytest.raises(WorkerError, match="超时"):
        pipe.call_worker(prepared, ctx, "run")
    assert time.perf_counter() - t0 < 20, "超时后应立即终止 worker，而不是等它自己结束"
    assert not (ctx.raw_dir / "response_run.json").exists()


def test_call_worker_tags_stages_and_stale_response(stub_pipe, full_sample, tmp_path):
    """分阶段调用：tag 决定 request/response 文件名与阶段前缀；旧的 response 不会被误读。"""
    pipe = stub_pipe("success")
    events = []
    prepared, ctx = _make_ctx(pipe, full_sample, tmp_path, events)
    other_out = ctx.output_dir / "stage_b"
    r1 = pipe.call_worker(prepared, ctx, stage="geometry", tag="geo", extra={"k": 1})
    r2 = pipe.call_worker(prepared, ctx, stage="texture", tag="tex", params={"mode": "success", "only": "tex"},
                          output_dir=other_out)
    assert (ctx.raw_dir / "request_geo.json").exists() and (ctx.raw_dir / "response_geo.json").exists()
    assert (other_out / "request_tex.json").exists() and (other_out / "response_tex.json").exists()
    assert r1["metadata"]["echo"]["stage"] == "geometry" and r1["metadata"]["echo"]["extra"] == {"k": 1}
    assert r2["metadata"]["echo"]["stage"] == "texture" and r2["metadata"]["echo"]["params"]["only"] == "tex"
    assert Path(r2["raw_mesh_path"]).parent == other_out, "output_dir 参数应传给 worker"
    stages = [e["stage"] for e in events]
    assert "geo:stub_geometry" in stages and "tex:stub_geometry" in stages
    # 上一次成功留下的 response 不能让这一次（没写 response 的）调用看起来成功
    assert (ctx.raw_dir / "response_geo.json").exists()
    with pytest.raises(WorkerError, match="没有写出 response.json"):
        pipe.call_worker(prepared, ctx, stage="geometry", tag="geo", params={"mode": "no_response"})
    assert (other_out / "response_tex.json").exists(), "只清理本次调用自己的旧响应文件"


def test_generate_texture_and_low_vram_flags_reach_worker(stub_pipe, full_sample, tmp_path):
    pipe = stub_pipe("success", low_vram=False, generate_texture=False)
    prepared, ctx = _make_ctx(pipe, full_sample, tmp_path)
    resp = pipe.call_worker(prepared, ctx, "run")
    assert resp["metadata"]["echo"]["low_vram"] is False and resp["metadata"]["echo"]["generate_texture"] is False
    assert resp["textured_mesh_path"] is None
    assert pipe.response_to_raw(resp).textured_mesh_path is None


def test_missing_env_and_missing_worker_are_reported(small_config, tmp_path, full_sample):
    cfg = _stub_config(small_config, tmp_path, env="pytest_env_that_does_not_exist")
    pipe = StubWorkerPipeline(config=cfg)
    ok, reason = pipe.check_available()
    assert ok is False and "未安装" in reason and "pytest_env_that_does_not_exist" in reason
    res = pipe.run(full_sample)
    assert res.status == "unavailable" and "未安装" in res.error_message
    assert not Path(res.output_dir).exists(), "环境不可用时不应创建输出目录（也不写缓存）"
    prepared = full_sample.prepare(pipe.cfg)
    ctx = RunContext(tmp_path / "ctx_missing_env", pipe.cfg, 0, False, None, pipe.name)
    with pytest.raises(WorkerError, match="未安装"):
        pipe.call_worker(prepared, ctx)
    cfg2 = _stub_config(small_config, tmp_path, worker=str(tmp_path / "no_such_worker.py"))
    ok2, reason2 = StubWorkerPipeline(config=cfg2).check_available()
    assert ok2 is False and "worker 不存在" in reason2
    # 需要 CUDA 而本机没有 → unavailable（本机若有 GPU 则可用）
    cfg3 = _stub_config(small_config, tmp_path, requires_cuda=True)
    pipe3 = StubWorkerPipeline(config=cfg3)
    st = pipe3.status()
    if st["CUDA"] is False:
        assert st["Available"] is False and "CUDA" in st["Reason"]
        cfg4 = _stub_config(small_config, tmp_path, requires_cuda=True, allow_cpu=True)
        st4 = StubWorkerPipeline(config=cfg4).status()
        assert st4["Available"] is True and "CPU" in st4["Reason"], "allow_cpu 的方法没有 CUDA 时可用但要提示很慢"


# ---------------------------------------------------------------------------- 端到端
def test_stub_pipeline_end_to_end_through_runner(registry_cleanup, full_sample, small_config, tmp_path):
    """桩 Pipeline 走完整流程：worker 输出 → 标准化（raw_to_canonical）→ 渲染 → 评测 → 缓存。

    这里只验证“管道是通的”，桩的输出与输入图片无关，指标数值没有任何意义。
    """
    register_pipeline("pytest_protocol_stub")(StubWorkerPipeline)
    runner = BenchmarkRunner(methods=["pytest_protocol_stub"], seed=5, config=small_config,
                             method_configs={"pytest_protocol_stub": _stub_config({}, tmp_path, "success")})
    res = runner.run(full_sample, show_progress=False)["pytest_protocol_stub"]
    assert res.status == "success", res.error_message
    assert res.display_name == "协议测试桩（不是模型）"
    out = Path(res.output_dir)
    assert str(tmp_path) in str(out)
    # 原始输出保留在 raw/
    assert Path(res.raw_mesh_path) == out / "raw" / "stub_box.obj"
    assert Path(res.raw_textured_mesh_path) == out / "raw" / "stub_box_colored.ply"
    raw = load_mesh(res.raw_mesh_path)
    np.testing.assert_allclose(raw.bounds[1] - raw.bounds[0], [0.6, 0.4, 2.0], atol=1e-6)
    # 标准化：Z-up 的桩长方体 → Y-up、高度 1、居中
    geo = load_mesh(res.mesh_path)
    np.testing.assert_allclose(geo.bounds[1] - geo.bounds[0], [0.3, 1.0, 0.2], atol=1e-5,
                               err_msg="worker 返回的 raw_to_canonical 应在标准化时生效")
    np.testing.assert_allclose((geo.bounds[0] + geo.bounds[1]) / 2, 0, atol=1e-5)
    assert res.face_count == 12
    assert load_mesh(res.textured_mesh_path).has_vertex_colors, "worker 给的带色网格应作为 native 纹理保留"
    # 计时 / 元数据
    assert res.timings["model_load"] >= 0 and res.timings["inference"] >= 0 and "method_total" in res.timings
    assert "stage_run:stub_geometry" in res.timings
    assert res.metadata["is_protocol_stub"] is True and res.metadata["echo"]["seed"] == 5
    assert res.metadata["extra_files"]["note"].endswith("stub_note.txt")
    assert res.metadata["device"] in ("cpu", "cuda") and res.peak_vram_mb is None
    assert res.metrics["time_model_load_s"] is not None and res.metrics["time_inference_s"] is not None
    payload = json.loads((out / "cache_payload.json").read_text(encoding="utf-8"))
    assert payload["worker_hash"] and payload["worker_common_hash"], "worker 源码哈希参与实验哈希"
    assert payload["device"] == res.metadata["device"] and payload["repo_commit"] is None
    log = (out / "run.log").read_text(encoding="utf-8")
    assert "    | [[STAGE]] stub_geometry" in log
    # 缓存
    assert runner.run(full_sample, show_progress=False)["pytest_protocol_stub"].from_cache is True


@pytest.mark.parametrize("mode,status,needle", [("failed", "failed", "故意失败"), ("unsupported", "unsupported", "故意返回 unsupported"),
                                                 ("no_response", "failed", "没有写出 response.json")])
def test_stub_pipeline_run_maps_worker_outcome_to_result_status(stub_pipe, full_sample, mode, status, needle):
    pipe = stub_pipe(mode)
    res = pipe.run(full_sample)
    assert res.status == status, f"worker {mode} 应映射为结果状态 {status}，实际 {res.status}: {res.error_message}"
    assert needle in res.error_message
    out = Path(res.output_dir)
    stored = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert stored["status"] == status and stored["mesh_path"] is None
    assert res.log_path and Path(res.log_path).exists()
    assert res.runtime_seconds > 0
    assert not (out / "geometry").exists(), "没有成功就不应产生标准化网格"


# ============================================================================
# (b)(c) 真实 worker：只走到输入检查 / 设备检查
# ============================================================================
def _run_real_worker(worker: str, tmp_path: Path, sample, cfg, *, method: str, device: str = "cuda",
                     params=None, stage: str = "run", generate_texture: bool = True, mutate=None):
    """像 WorkerPipeline.call_worker 一样构造 request 并用主环境解释器启动真实 worker。"""
    worker_path = WORKERS / worker
    if not worker_path.exists():
        pytest.skip(f"{worker} 不存在")
    prepared = sample.prepare(cfg)
    work = tmp_path / f"real_{method}"
    input_dir, out_dir = work / "input", work / "raw"
    prepared.save(input_dir)
    out_dir.mkdir(parents=True)
    if params is None:
        params = dict(PipelineRegistry.create(method).params)      # 与真实运行相同的 configs/<method>.yaml 参数
    req = {"protocol_version": 1, "method": method, "stage": stage, "seed": 42, "device": device, "low_vram": True,
           "generate_texture": generate_texture, "output_dir": str(out_dir),
           "repo_dir": str(work / "no_such_repo"), "checkpoint_dir": str(work / "checkpoints"),
           "views": prepared.worker_views(input_dir), "params": params, "extra": {}}
    if mutate:
        mutate(req)
    req_path, resp_path = out_dir / "request_run.json", out_dir / "response_run.json"
    req_path.write_text(json.dumps(req, ensure_ascii=False), encoding="utf-8")
    env = dict(os.environ)
    env.update({"PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", "ANIMEMV3D_ROOT": str(PROJECT_ROOT),
                "HF_HOME": str(work / "checkpoints" / "hf_home"), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    env.pop("PYTHONPATH", None)
    proc = subprocess.run([sys.executable, "-u", str(worker_path), "--input", str(req_path), "--output", str(resp_path)],
                          capture_output=True, text=True, encoding="utf-8", errors="replace", env=env,
                          cwd=str(PROJECT_ROOT), timeout=300)
    assert resp_path.exists(), f"{worker} 没有写出 response.json（协议规则 1）。输出:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
    resp = json.loads(resp_path.read_text(encoding="utf-8"))
    return resp, proc, out_dir, req


def _assert_no_copied_images(out_dir: Path, req):
    imgs = list_images_recursive(out_dir)
    assert imgs == [], f"worker 不允许在输出目录里复制 / 生成视图图片来补全缺失视角: {imgs}"
    on_disk = json.loads((out_dir / "request_run.json").read_text(encoding="utf-8"))
    assert [v["name"] for v in on_disk["views"]] == [v["name"] for v in req["views"]], "worker 不应改写 request"


def test_real_lgm_worker_three_views_is_unsupported(sample_factory, small_config, tmp_path, main_python):
    assert Path(sys.executable).resolve() == Path(main_python).resolve() or Path(sys.executable).exists()
    sample = sample_factory(views=("front", "back", "left"))
    resp, proc, out_dir, req = _run_real_worker("lgm_worker.py", tmp_path, sample, small_config, method="lgm")
    assert len(req["views"]) == 3
    assert resp["status"] == "unsupported", f"LGM 只有 3 个视图时应为 unsupported，实际 {resp['status']}: {resp['error_message']}"
    assert proc.returncode == 0, "unsupported 不是崩溃，退出码应为 0"
    msg = resp["error_message"]
    assert "3 个视图" in msg and "4" in msg, f"原因应说明需要 4 个视图而只有 3 个: {msg}"
    assert "不允许复制" in msg, "原因应明确说明不会复制图片充当缺失视角"
    assert resp["traceback"] is None and resp["raw_mesh_path"] is None and resp["gaussian_path"] is None
    assert resp["protocol_version"] == 1
    assert "[[STAGE]] done:unsupported" in proc.stdout
    _assert_no_copied_images(out_dir, req)
    assert sorted(p.name for p in out_dir.iterdir()) == ["request_run.json", "response_run.json"], \
        "unsupported 时输出目录里只应有 request / response"


@pytest.mark.parametrize("views", [("front", "back"), ("front",), ("back", "left", "right")])
def test_real_lgm_worker_fewer_views_is_unsupported(sample_factory, small_config, tmp_path, views):
    sample = sample_factory(views=views)
    resp, proc, out_dir, req = _run_real_worker("lgm_worker.py", tmp_path, sample, small_config, method="lgm")
    assert resp["status"] == "unsupported" and proc.returncode == 0
    assert f"{len(views)} 个视图" in resp["error_message"]
    _assert_no_copied_images(out_dir, req)


def test_real_lgm_worker_four_views_without_cuda_fails_clearly(full_sample, small_config, tmp_path):
    resp, proc, out_dir, req = _run_real_worker("lgm_worker.py", tmp_path, full_sample, small_config, method="lgm",
                                                device="cuda")
    assert len(req["views"]) == 4
    if resp["status"] == "success":       # 只有在带 CUDA 且主环境恰好装了 LGM 依赖的机器上才可能发生
        pytest.skip("本机有可用的 CUDA 且 LGM 可以在主环境运行，无法测试“没有 CUDA”的路径")
    assert resp["status"] == "failed", f"4 个视图但没有 CUDA 时应为 failed，实际 {resp['status']}: {resp['error_message']}"
    assert proc.returncode == 1, "failed 时 worker 退出码应为 1"
    msg = resp["error_message"]
    assert any(k in msg for k in ("CUDA", "GPU", "torch")), f"错误信息应提到 CUDA / GPU / torch 之一: {msg}"
    assert resp["traceback"] and "Traceback" in resp["traceback"]
    assert "Traceback" in proc.stdout + proc.stderr, "worker 应把堆栈打印出来（主进程会转存到 run.log）"
    assert resp["raw_mesh_path"] is None and resp["textured_mesh_path"] is None and resp["gaussian_path"] is None
    assert resp["timings"]["total"] > 0
    assert "[[STAGE]] done:failed" in proc.stdout
    _assert_no_copied_images(out_dir, req)
    assert not (Path(req["repo_dir"])).exists(), "worker 不应自己去克隆官方仓库"


def test_real_lgm_worker_rejects_inconsistent_camera_convention(full_sample, small_config, tmp_path):
    """把 left/right 的方位角对调但 c2w 不变：worker 应发现 c2w 与方位角不一致，而不是悄悄用错方向的图。"""
    def swap(req):
        by = {v["name"]: v for v in req["views"]}
        by["left"]["azimuth_deg"], by["right"]["azimuth_deg"] = by["right"]["azimuth_deg"], by["left"]["azimuth_deg"]

    resp, proc, out_dir, req = _run_real_worker("lgm_worker.py", tmp_path, full_sample, small_config, method="lgm",
                                                mutate=swap)
    assert resp["status"] == "failed"
    assert "相机约定不一致" in resp["error_message"] or "canonical look-at" in resp["error_message"], resp["error_message"]


def test_real_lgm_worker_unknown_stage_is_unsupported(full_sample, small_config, tmp_path):
    resp, proc, _, _ = _run_real_worker("lgm_worker.py", tmp_path, full_sample, small_config, method="lgm",
                                        stage="texture")
    assert resp["status"] == "unsupported" and "stage" in resp["error_message"]


def test_real_hunyuan_worker_missing_front_is_unsupported(sample_factory, small_config, tmp_path):
    sample = sample_factory(views=("back", "left", "right"))
    resp, proc, out_dir, req = _run_real_worker("hunyuan_worker.py", tmp_path, sample, small_config,
                                                method="hunyuan3d_2mv")
    assert "front" not in [v["name"] for v in req["views"]]
    assert resp["status"] == "unsupported", f"缺少 front 时应为 unsupported，实际 {resp['status']}: {resp['error_message']}"
    assert proc.returncode == 0
    assert "正面" in resp["error_message"] or "front" in resp["error_message"]
    assert resp["metadata"]["missing_slots"] == ["front"]
    assert set(resp["metadata"]["view_mapping"]) == {"back", "left", "right"}
    assert "front" not in resp["metadata"]["view_mapping"].values(), "不应把别的视图塞进 front 槽位"
    _assert_no_copied_images(out_dir, req)
    # 只要几何、不要纹理时同样需要 front（默认 require_front=true）
    resp2, proc2, out2, req2 = _run_real_worker("hunyuan_worker.py", tmp_path / "geo", sample, small_config,
                                                method="hunyuan3d_2mv", stage="geometry", generate_texture=False)
    assert resp2["status"] == "unsupported" and "require_front" in resp2["error_message"]


def test_real_hunyuan_worker_view_mapping_and_cuda_check(full_sample, small_config, tmp_path):
    """四个视图齐全：输入检查通过，随后因为没有 CUDA 而 failed；同时核对槽位映射（按方位角而不是名字）。"""
    resp, proc, out_dir, req = _run_real_worker("hunyuan_worker.py", tmp_path, full_sample, small_config,
                                                method="hunyuan3d_2mv")
    if resp["status"] == "success":
        pytest.skip("本机可以真实运行 Hunyuan3D-2mv，无法测试“没有 CUDA”的路径")
    assert resp["status"] == "failed" and proc.returncode == 1
    assert any(k in resp["error_message"] for k in ("CUDA", "GPU", "torch")), resp["error_message"]
    md = resp["metadata"]
    assert md["missing_slots"] == [] and md["ignored_views"] == []
    # 官方槽位：front=0°, left=90°, back=180°, right=270°（官方的 left 指角色自身的左侧，即相机在 +X）
    assert md["slot_view_azimuth_deg"] == {s: float(a) for s, a in md["official_slot_azimuth_deg"].items()}
    az_of = {v["name"]: v["azimuth_deg"] % 360 for v in req["views"]}
    for view_name, slot in md["view_mapping"].items():
        assert az_of[view_name] == pytest.approx(md["official_slot_azimuth_deg"][slot]), \
            f"基准视图 {view_name}（az={az_of[view_name]}）被映射到了方位角不同的官方槽位 {slot}"
    assert md["view_mapping"]["front"] == "front" and md["view_mapping"]["back"] == "back"
    _assert_no_copied_images(out_dir, req)


def test_real_instantmesh_worker_single_view_is_unsupported(sample_factory, small_config, tmp_path):
    sample = sample_factory(views=("front",))
    resp, proc, out_dir, req = _run_real_worker("instantmesh_worker.py", tmp_path, sample, small_config,
                                                method="instantmesh")
    assert resp["status"] == "unsupported" and proc.returncode == 0, resp["error_message"]
    assert "1 个" in resp["error_message"]
    _assert_no_copied_images(out_dir, req)


def test_real_trellis_worker_empty_views_is_unsupported(full_sample, small_config, tmp_path):
    resp, proc, out_dir, req = _run_real_worker("trellis_worker.py", tmp_path, full_sample, small_config,
                                                method="trellis", mutate=lambda r: r.update(views=[]))
    assert resp["status"] == "unsupported" and proc.returncode == 0, resp["error_message"]
    assert "至少需要 1 个" in resp["error_message"]


@pytest.mark.parametrize("worker,method", [("lgm_worker.py", "lgm"), ("hunyuan_worker.py", "hunyuan3d_2mv"),
                                            ("instantmesh_worker.py", "instantmesh"), ("trellis_worker.py", "trellis"),
                                            ("pixal3d_worker.py", "pixal3d_mv")])
def test_real_workers_always_write_response_and_never_fake_success(worker, method, full_sample, small_config, tmp_path):
    """协议规则 1：任何情况下都写出 response.json。本机没有 GPU / 官方仓库不在给定位置，
    所以四视图请求不可能成功——状态只能是 failed 或 unsupported，且必须给出具体原因、不产出任何网格。"""
    resp, proc, out_dir, req = _run_real_worker(worker, tmp_path, full_sample, small_config, method=method)
    assert resp["protocol_version"] == 1
    if resp["status"] == "success":
        pytest.skip(f"{method} 在本机主环境里真实运行成功（有 GPU 且依赖齐全），不属于本测试的场景")
    assert resp["status"] in ("failed", "unsupported"), resp["status"]
    assert resp["error_message"] and len(resp["error_message"]) > 10, "failed/unsupported 时必须给出具体原因"
    assert proc.returncode == (1 if resp["status"] == "failed" else 0)
    for k in ("raw_mesh_path", "textured_mesh_path", "gaussian_path"):
        assert resp[k] is None, f"{method} 没有成功却返回了 {k}={resp[k]}"
    meshes = [p for p in out_dir.rglob("*") if p.suffix.lower() in (".glb", ".obj", ".ply", ".gltf")]
    assert meshes == [], f"{method} 没有成功却写出了网格文件: {meshes}"
    # 有的 worker（如 pixal3d）会把“喂给官方代码的输入图”另存一份到输出目录，这是允许的；
    # 但数量不能超过实际提供的视图数（不能凭空多出视图）
    imgs = list_images_recursive(out_dir)
    assert len(imgs) <= len(req["views"]), f"{method} 写出的图片比提供的视图还多（疑似伪造视图）: {imgs}"
