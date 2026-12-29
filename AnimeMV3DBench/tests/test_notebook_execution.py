# -*- coding: utf-8 -*-
"""Notebook 执行测试。

``notebooks/benchmark.ipynb`` 存在时，用 nbclient 在**当前解释器**的 kernel 里完整执行一遍
（快速模式 ``ANIMEMV3D_NOTEBOOK_QUICK=1``，输出目录通过 ``ANIMEMV3D_OUTPUT_ROOT`` 指到临时目录），
断言没有任何 cell 抛错。该测试较慢，标记为 slow，默认跳过（``--run-slow`` 才运行）。

另有一个很快的自检：用同样的执行函数跑一个临时生成的小 notebook，确认 kernel 可用、
并且“cell 抛错”确实能被检测出来（避免执行函数本身失效导致大测试假通过）。
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

import pytest

nbformat = pytest.importorskip("nbformat", reason="主环境未安装 nbformat")
nbclient = pytest.importorskip("nbclient", reason="主环境未安装 nbclient")
pytest.importorskip("ipykernel", reason="主环境未安装 ipykernel")

KERNEL_NAME = "animemv3d_pytest"
NOTEBOOK_TIMEOUT = 1800          # 单个 cell 的超时（秒）


@pytest.fixture(scope="module")
def kernel_env(tmp_path_factory):
    """把当前解释器注册成一个临时 kernelspec（装在 pytest 临时目录里，不动用户的 Jupyter 配置）。"""
    prefix = tmp_path_factory.mktemp("jupyter_kernel")
    proc = subprocess.run([sys.executable, "-m", "ipykernel", "install", "--prefix", str(prefix), "--name", KERNEL_NAME,
                           "--display-name", "AnimeMV3DBench pytest"], capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, f"安装临时 kernelspec 失败:\n{proc.stdout}\n{proc.stderr}"
    spec_dir = prefix / "share" / "jupyter"
    assert (spec_dir / "kernels" / KERNEL_NAME / "kernel.json").exists()
    old = os.environ.get("JUPYTER_PATH")
    os.environ["JUPYTER_PATH"] = str(spec_dir) + (os.pathsep + old if old else "")
    try:
        yield spec_dir
    finally:
        if old is None:
            os.environ.pop("JUPYTER_PATH", None)
        else:
            os.environ["JUPYTER_PATH"] = old


def execute_notebook(nb, cwd: Path, timeout: int = NOTEBOOK_TIMEOUT) -> List[Tuple[int, str, str, str]]:
    """执行 notebook（就地写入输出），返回所有出错的 cell：``[(序号, 异常名, 异常信息, 源码开头)]``。

    用 ``allow_errors=True`` 跑完全部 cell，这样一次就能看到所有出错的位置。
    """
    from nbclient import NotebookClient

    client = NotebookClient(nb, timeout=timeout, kernel_name=KERNEL_NAME, allow_errors=True,
                            resources={"metadata": {"path": str(cwd)}})
    client.execute()
    errors = []
    for i, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        for out in cell.get("outputs", []):
            if out.get("output_type") == "error":
                errors.append((i, out.get("ename", ""), out.get("evalue", ""), cell.source[:300]))
    return errors


def _all_text_outputs(nb) -> str:
    chunks = []
    for cell in nb.cells:
        for out in cell.get("outputs", []) if cell.cell_type == "code" else []:
            if out.get("output_type") == "stream":
                chunks.append(out.get("text", ""))
            elif "data" in out and "text/plain" in out["data"]:
                chunks.append(out["data"]["text/plain"])
    return "\n".join(chunks)


# ----------------------------------------------------------------------------
# 快速自检（默认运行）
# ----------------------------------------------------------------------------
def test_notebook_runner_selfcheck(kernel_env, tmp_path, monkeypatch):
    monkeypatch.setenv("ANIMEMV3D_NOTEBOOK_QUICK", "1")
    nb = nbformat.v4.new_notebook()
    nb.cells = [
        nbformat.v4.new_markdown_cell("# 自检用的临时 notebook"),
        nbformat.v4.new_code_cell("import os, sys\nprint('EXE=' + sys.executable)\nprint('QUICK=' + os.environ.get('ANIMEMV3D_NOTEBOOK_QUICK', ''))\n"
                                  "print('CWD=' + os.getcwd())"),
        nbformat.v4.new_code_cell("import animemv3d\nfrom animemv3d.registry import PipelineRegistry\nprint('HAS_VH=' + str(PipelineRegistry.has('visual_hull')))"),
    ]
    errors = execute_notebook(nb, tmp_path, timeout=120)
    assert errors == [], f"自检 notebook 不应出错: {errors}"
    text = _all_text_outputs(nb)
    assert f"EXE={sys.executable}" in text, "notebook 的 kernel 应使用当前（主环境）解释器"
    assert "QUICK=1" in text, "环境变量应传递给 kernel"
    assert f"CWD={tmp_path}" in text and "HAS_VH=True" in text
    # 出错的 cell 必须能被检测到
    bad = nbformat.v4.new_notebook()
    bad.cells = [nbformat.v4.new_code_cell("x = 1"), nbformat.v4.new_code_cell("raise ValueError('故意出错')"),
                 nbformat.v4.new_code_cell("print('后面的 cell 仍会执行')")]
    errors = execute_notebook(bad, tmp_path, timeout=120)
    assert len(errors) == 1 and errors[0][0] == 1 and errors[0][1] == "ValueError" and "故意出错" in errors[0][2]
    assert "后面的 cell 仍会执行" in _all_text_outputs(bad)


def test_notebook_file_is_valid_if_present(project_root):
    nb_path = project_root / "notebooks" / "benchmark.ipynb"
    if not nb_path.exists():
        pytest.skip("notebook 尚未生成")
    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 5, "benchmark notebook 应包含若干代码单元"
    src = "\n".join(c.source for c in code_cells)
    assert "ANIMEMV3D_NOTEBOOK_QUICK" in src, "notebook 应支持快速模式（自动化测试用）"
    assert "BenchmarkRunner" in src
    for c in code_cells:
        compile(_strip_magics(c.source), "<notebook cell>", "exec")      # 每个 cell 至少语法正确


def _strip_magics(source: str) -> str:
    return "\n".join("pass" if ln.lstrip().startswith(("%", "!")) else ln for ln in source.splitlines())


# ----------------------------------------------------------------------------
# 完整执行（慢，默认跳过）
# ----------------------------------------------------------------------------
@pytest.mark.slow
def test_benchmark_notebook_executes_without_errors(kernel_env, project_root, tmp_path, monkeypatch):
    nb_path = project_root / "notebooks" / "benchmark.ipynb"
    if not nb_path.exists():
        pytest.skip("notebook 尚未生成")
    out_root = tmp_path / "outputs"
    monkeypatch.setenv("ANIMEMV3D_NOTEBOOK_QUICK", "1")
    monkeypatch.setenv("ANIMEMV3D_OUTPUT_ROOT", str(out_root))        # 绝不写进项目的 outputs/
    monkeypatch.delenv("ANIMEMV3D_CPU_SMOKE", raising=False)
    monkeypatch.setenv("MPLBACKEND", "module://matplotlib_inline.backend_inline")
    nb = nbformat.read(nb_path, as_version=4)
    if "ANIMEMV3D_OUTPUT_ROOT" not in "\n".join(c.source for c in nb.cells if c.cell_type == "code"):
        pytest.skip("notebook 不支持用 ANIMEMV3D_OUTPUT_ROOT 重定向输出目录；为了不写进项目的 outputs/，不执行")
    errors = execute_notebook(nb, nb_path.parent)
    executed = tmp_path / "benchmark_executed.ipynb"
    nbformat.write(nb, executed)                                      # 执行结果存到临时目录，不覆盖原 notebook
    detail = "\n\n".join(f"[cell {i}] {ename}: {evalue}\n--- 源码 ---\n{src}" for i, ename, evalue, src in errors)
    assert not errors, f"notebook 有 {len(errors)} 个 cell 抛错（执行结果见 {executed}）:\n{detail}"
    n_code = sum(1 for c in nb.cells if c.cell_type == "code")
    n_run = sum(1 for c in nb.cells if c.cell_type == "code" and c.get("execution_count"))
    assert n_run == n_code, f"应执行全部 {n_code} 个代码单元，实际 {n_run} 个"
    text = _all_text_outputs(nb)
    assert str(out_root) in text, "notebook 应把输出目录指到 ANIMEMV3D_OUTPUT_ROOT"
    assert out_root.exists() and any(out_root.rglob("result.json")), "快速模式下至少应有一个方法（visual_hull）真正产出了结果"
    vh = list(out_root.glob("*/visual_hull/result.json"))
    assert vh, "visual_hull 的结果应在临时输出目录里"
    import json

    statuses = {p.parent.parent.name: json.loads(p.read_text(encoding="utf-8"))["status"] for p in vh}
    assert all(s == "success" for s in statuses.values()), f"visual_hull 在 notebook 里应成功: {statuses}"
