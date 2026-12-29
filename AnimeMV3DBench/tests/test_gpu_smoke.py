# -*- coding: utf-8 -*-
"""GPU 冒烟测试：在 ``data/inputs/character_001`` 上**真实运行**各深度学习方法。

默认跳过（没有 ``--run-gpu`` 时不会运行）。加 ``--run-gpu`` 后：

* 方法不可用（环境没装 / 没有 CUDA / 官方仓库缺失）→ ``pytest.skip(原因)``；
* 可用 → 用官方权重真实推理，断言 ``status == "success"``、网格文件存在、面数 > 0。

输出写到 pytest 的临时目录，不会写进项目的 ``outputs/``。
这里的结果是各模型在合成测试角色上的真实输出，仅用于确认适配器跑通，不用于任何效果对比。
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from animemv3d.geometry.mesh import load_mesh
from animemv3d.registry import PipelineRegistry
from animemv3d.runner import BenchmarkRunner
from animemv3d.types import ReconstructionInput

GPU_METHODS = ["pixal3d_mv", "hunyuan3d_2mv", "trellis", "instantmesh", "lgm", "normal_remesh", "generative_refine"]
SAMPLE_DIR = "data/inputs/character_001"

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def smoke_output_root(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("gpu_smoke_outputs")


def _log_tail(path, n: int = 40) -> str:
    try:
        return "\n".join(Path(path).read_text(encoding="utf-8", errors="replace").splitlines()[-n:])
    except Exception:
        return "(没有日志)"


@pytest.mark.parametrize("method", GPU_METHODS)
def test_gpu_smoke(method, project_root, smoke_output_root):
    sample_dir = project_root / SAMPLE_DIR
    if not sample_dir.is_dir():
        pytest.skip(f"示例输入 {SAMPLE_DIR} 不存在")
    pipe = PipelineRegistry.create(method, config={"output_root": str(smoke_output_root)})
    ok, reason = pipe.check_available()
    if not ok:
        pytest.skip(f"{method} 不可用: {reason}")
    # normal_remesh / generative_refine 在没有 CUDA 时有一条很慢的 CPU 后备路径（allow_cpu），
    # 它不属于“GPU 冒烟”；需要时可用 ANIMEMV3D_SMOKE_ALLOW_CPU=1 显式放行。
    if getattr(pipe, "device", None) and pipe.device() != "cuda" and os.environ.get("ANIMEMV3D_SMOKE_ALLOW_CPU") != "1":
        pytest.skip(f"{method}: 本机没有可用的 CUDA GPU（{reason or '仅 CPU 后备路径'}）；"
                    "如需在 CPU 上冒烟请设置 ANIMEMV3D_SMOKE_ALLOW_CPU=1")

    sample = ReconstructionInput.from_directory(sample_dir)
    runner = BenchmarkRunner(methods=[method], output_root=str(smoke_output_root), use_cache=False,
                             continue_on_error=True)
    res = runner.run_one(method, sample)
    assert str(smoke_output_root) in str(res.output_dir), "GPU 冒烟的输出必须写在临时目录"
    assert res.status == "success", (f"{method} 真实运行失败: status={res.status}\n原因: {res.error_message}\n"
                                     f"--- run.log 末尾 ---\n{_log_tail(res.log_path)}")
    assert res.mesh_path and Path(res.mesh_path).is_file(), f"{method} 没有产出标准化网格文件"
    assert res.face_count and res.face_count > 0, f"{method} 的面数应 > 0"
    mesh = load_mesh(res.mesh_path)
    assert mesh.n_faces > 0 and mesh.n_vertices > 0
    assert mesh.n_faces == res.face_count
    assert res.raw_mesh_path or res.raw_textured_mesh_path, "应保留模型的原始输出"
    assert res.metadata.get("device") == "cuda" or os.environ.get("ANIMEMV3D_SMOKE_ALLOW_CPU") == "1"
    assert res.from_cache is False, "冒烟测试必须是真实运行，不能来自缓存"
