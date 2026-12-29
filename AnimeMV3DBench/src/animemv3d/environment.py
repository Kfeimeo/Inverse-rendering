# -*- coding: utf-8 -*-
"""系统与各模型环境的检测。

- ``detect_system()``：操作系统、Python、Conda、CUDA、GPU、内存、磁盘、Git、驱动、编译工具链、WSL2；
- ``method_status()`` / ``environment_table()``：每个方法的 环境 / 权重 / CUDA / 可用性 及原因。

注意区分几个层次（报告里分别列出，不能混为一谈）：
环境已安装 ≠ 权重已下载 ≠ 模型能加载 ≠ 实际推理成功。本模块只负责前两项与 CUDA 探测。
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .config import load_yaml
from .paths import CHECKPOINT_DIR, CONFIG_DIR, ENVS_DIR, PROJECT_ROOT, resolve

_PROBE_CACHE: Dict[str, Dict[str, Any]] = {}


def _run(cmd: List[str], timeout: int = 20) -> Tuple[int, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except Exception as e:
        return 1, f"{type(e).__name__}: {e}"


def _first_line(cmd: List[str]) -> Optional[str]:
    if shutil.which(cmd[0]) is None:
        return None
    code, out = _run(cmd)
    return out.splitlines()[0].strip() if code == 0 and out else None


def detect_system() -> Dict[str, Any]:
    """检测硬件与工具链。任何一项检测失败都只返回 None，不抛异常。"""
    info: Dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()}",
        "os_version": platform.version(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
    }
    try:
        if Path("/etc/os-release").exists():
            kv = dict(l.strip().split("=", 1) for l in Path("/etc/os-release").read_text().splitlines() if "=" in l)
            info["distro"] = kv.get("PRETTY_NAME", "").strip('"')
    except Exception:
        pass
    # WSL2
    is_wsl = False
    try:
        is_wsl = "microsoft" in Path("/proc/version").read_text().lower()
    except Exception:
        pass
    info["is_wsl"] = is_wsl
    info["wsl_available"] = bool(shutil.which("wsl") or shutil.which("wsl.exe")) if platform.system() == "Windows" else is_wsl
    # Conda / uv
    info["conda"] = _first_line(["conda", "--version"])
    info["mamba"] = _first_line(["mamba", "--version"]) or _first_line(["micromamba", "--version"])
    info["uv"] = _first_line(["uv", "--version"])
    info["conda_env"] = os.environ.get("CONDA_DEFAULT_ENV")
    # GPU / 驱动 / CUDA
    gpus: List[Dict[str, Any]] = []
    if shutil.which("nvidia-smi"):
        code, out = _run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free,driver_version",
                          "--format=csv,noheader,nounits"])
        if code == 0:
            for line in out.splitlines():
                parts = [x.strip() for x in line.split(",")]
                if len(parts) == 5:
                    gpus.append({"index": int(parts[0]), "name": parts[1], "memory_total_mb": float(parts[2]),
                                 "memory_free_mb": float(parts[3]), "driver_version": parts[4]})
    info["gpus"] = gpus
    info["nvidia_driver"] = gpus[0]["driver_version"] if gpus else None
    nvcc = _first_line(["nvcc", "--version"])
    cuda_ver = None
    if shutil.which("nvcc"):
        code, out = _run(["nvcc", "--version"])
        for ln in out.splitlines():
            if "release" in ln:
                cuda_ver = ln.split("release")[-1].split(",")[0].strip()
    if cuda_ver is None and shutil.which("nvidia-smi"):
        code, out = _run(["nvidia-smi"])
        for ln in out.splitlines():
            if "CUDA Version" in ln:
                cuda_ver = ln.split("CUDA Version:")[-1].strip().split()[0] + "（驱动支持的最高版本，未安装 toolkit）"
    info["cuda_toolkit"] = cuda_ver
    info["cuda_home"] = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    # 内存 / 磁盘 / CPU
    try:
        import psutil

        vm = psutil.virtual_memory()
        info["ram_total_gb"] = round(vm.total / 1024 ** 3, 1)
        info["ram_available_gb"] = round(vm.available / 1024 ** 3, 1)
        info["cpu_count"] = psutil.cpu_count(logical=True)
    except Exception:
        info["cpu_count"] = os.cpu_count()
    try:
        du = shutil.disk_usage(str(PROJECT_ROOT))
        info["disk_free_gb"] = round(du.free / 1024 ** 3, 1)
    except Exception:
        pass
    # Git 与编译工具链
    info["git"] = _first_line(["git", "--version"])
    info["gcc"] = _first_line(["gcc", "--version"])
    info["gxx"] = _first_line(["g++", "--version"])
    info["cmake"] = _first_line(["cmake", "--version"])
    info["ninja"] = _first_line(["ninja", "--version"])
    info["msvc_cl"] = "found" if shutil.which("cl") else None
    info["ffmpeg"] = _first_line(["ffmpeg", "-version"])
    return info


def recommend(info: Dict[str, Any]) -> List[str]:
    """根据硬件给出安装方案与推理参数建议（中文）。"""
    tips: List[str] = []
    gpus = info.get("gpus") or []
    if not gpus:
        tips.append("未检测到 NVIDIA GPU：Pixal3D / Hunyuan3D-2mv / TRELLIS / InstantMesh / LGM 的官方实现依赖 CUDA 扩展，"
                    "本机无法做真实推理；可运行 visual_hull，以及 normal_remesh / generative_refine 的 CPU 后备路径（很慢）。")
    else:
        vram = max(g["memory_total_mb"] for g in gpus) / 1024
        tips.append(f"检测到 GPU：{gpus[0]['name']}，显存约 {vram:.0f} GB。")
        if vram < 12:
            tips.append("显存 < 12 GB：请保持 LOW_VRAM=True；TRELLIS / Hunyuan3D 纹理阶段可能 OOM，建议 geometry-only。")
        elif vram < 24:
            tips.append("显存 12–24 GB：建议 LOW_VRAM=True（各模型启用官方 CPU offload / 分阶段加载）。")
        else:
            tips.append("显存 ≥ 24 GB：可以关闭 LOW_VRAM 以获得更快速度。")
    if platform.system() == "Windows":
        tips.append("当前是 Windows：spconv / kaolin / diff-gaussian-rasterization / nvdiffrast 等 CUDA 扩展在 Linux 下更容易安装，"
                    "建议在 WSL2 (Ubuntu) 中运行 scripts/setup.py，Notebook 仍从同一入口调用。")
    if not info.get("conda") and not info.get("uv"):
        tips.append("未检测到 conda 或 uv：scripts/setup.py 将退回 python -m venv（需要系统已有对应版本的 Python）。")
    if (info.get("disk_free_gb") or 0) < 80:
        tips.append(f"可用磁盘 {info.get('disk_free_gb')} GB：全部模型的环境与权重合计约需 80–120 GB，建议按需安装（--method）。")
    if (info.get("ram_total_gb") or 0) < 32:
        tips.append(f"系统内存 {info.get('ram_total_gb')} GB：低显存模式下模型会在 CPU 与 GPU 间搬运，建议 ≥ 32 GB。")
    return tips


# ----------------------------------------------------------------------------
# 各模型独立环境
# ----------------------------------------------------------------------------
def env_dir(env: str) -> Path:
    return ENVS_DIR / env


def env_python(env: str) -> Optional[Path]:
    """返回某个环境的 Python 解释器路径；环境不存在则 None。``main`` 表示当前解释器。"""
    if env in (None, "", "main"):
        return Path(sys.executable)
    override = os.environ.get(f"ANIMEMV3D_PYTHON_{env.upper()}")   # 允许用户指向已有环境
    if override and Path(override).exists():
        return Path(override)
    d = env_dir(env)
    for cand in (d / "bin" / "python", d / "python.exe", d / "Scripts" / "python.exe"):
        if cand.exists():
            return cand
    return None


_PROBE_CODE = r"""
import json, sys
out = {"python": sys.version.split()[0], "torch": None, "cuda_available": False, "cuda_version": None, "gpu": None, "error": None}
try:
    import torch
    out["torch"] = torch.__version__
    out["cuda_available"] = bool(torch.cuda.is_available())
    out["cuda_version"] = torch.version.cuda
    if out["cuda_available"]:
        out["gpu"] = torch.cuda.get_device_name(0)
except Exception as e:
    out["error"] = type(e).__name__ + ": " + str(e)
print("@@PROBE@@" + json.dumps(out))
"""


def probe_env(env: str, refresh: bool = False) -> Dict[str, Any]:
    """在目标环境里执行一小段代码，探测 torch / CUDA。结果在进程内缓存。"""
    if env in _PROBE_CACHE and not refresh:
        return _PROBE_CACHE[env]
    py = env_python(env)
    res: Dict[str, Any] = {"exists": py is not None, "python_path": str(py) if py else None, "torch": None,
                           "cuda_available": False, "cuda_version": None, "gpu": None, "error": None}
    if py is not None:
        code, out = _run([str(py), "-c", _PROBE_CODE], timeout=120)
        for ln in out.splitlines():
            if ln.startswith("@@PROBE@@"):
                res.update(json.loads(ln[len("@@PROBE@@"):]))
                break
        else:
            res["error"] = out[-300:]
    _PROBE_CACHE[env] = res
    return res


def checkpoint_dir(method: str, mcfg: Optional[Dict[str, Any]] = None) -> Path:
    mcfg = mcfg if mcfg is not None else load_yaml(CONFIG_DIR / f"{method}.yaml")
    return resolve(mcfg.get("checkpoint_dir", f"checkpoints/{method}"))


def _weight_entries(mcfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    w = mcfg.get("weights") or []
    if isinstance(w, dict):
        w = [w]
    return [e for e in w if isinstance(e, dict) and e.get("hf_repo")]


def weights_status(method: str, mcfg: Optional[Dict[str, Any]] = None) -> Tuple[Optional[bool], str]:
    """检查 HuggingFace 权重是否已缓存到 checkpoints/。返回 (是否齐全 | None 表示不需要权重, 说明)。"""
    mcfg = mcfg if mcfg is not None else load_yaml(CONFIG_DIR / f"{method}.yaml")
    entries = _weight_entries(mcfg)
    if not entries:
        return None, "不需要权重"
    hub = checkpoint_dir(method, mcfg) / "hf_home" / "hub"
    missing = []
    for e in entries:
        if e.get("optional"):
            continue
        d = hub / ("models--" + e["hf_repo"].replace("/", "--")) / "snapshots"
        ok = d.exists() and any(any(s.iterdir()) for s in d.iterdir() if s.is_dir())
        if not ok:
            missing.append(e["hf_repo"])
    if missing:
        return False, "未下载: " + ", ".join(missing)
    return True, "已缓存"


def repo_status(mcfg: Dict[str, Any]) -> Tuple[Optional[bool], str]:
    """检查官方仓库是否已克隆到固定 commit。"""
    from .cache import git_commit

    repos = mcfg.get("repos") or ([mcfg["repo"]] if mcfg.get("repo") else [])
    if not repos:
        return None, ""
    problems = []
    for r in repos:
        d = resolve(r.get("dir", ""))
        if not d.exists():
            problems.append(f"{d.name} 未克隆")
            continue
        actual = git_commit(d)
        want = r.get("commit")
        if want and actual and not actual.startswith(want) and not want.startswith(actual):
            problems.append(f"{d.name} commit 不一致（期望 {want[:8]}，实际 {actual[:8]}）")
    return (not problems), "; ".join(problems)


def method_status(method: str, refresh: bool = False, factory=None) -> Dict[str, Any]:
    """单个方法的环境状态。Available 表示“可以尝试运行”，不代表已经跑通。

    factory：可选的 ``method -> pipeline`` 构造函数（BenchmarkRunner 用它带上自己的参数覆盖）。
    """
    from .registry import PipelineRegistry

    row: Dict[str, Any] = {"Method": method, "Installed": False, "Weights": None, "CUDA": None,
                           "Available": False, "Reason": ""}
    if not PipelineRegistry.has(method):
        row["Reason"] = "未注册的 Pipeline"
        return row
    try:
        pipe = factory(method) if factory else PipelineRegistry.create(method)
        st = pipe.status(refresh=refresh) if hasattr(pipe, "status") else None
        if st is not None:
            row.update(st)
        else:
            ok, reason = pipe.check_available()
            row.update({"Installed": True, "Weights": None, "CUDA": None if not pipe.requires_cuda else False,
                        "Available": ok, "Reason": reason})
    except Exception as e:
        row["Reason"] = f"{type(e).__name__}: {e}"
    return row


def environment_table(methods: List[str], refresh: bool = False, factory=None):
    """Notebook 用：返回 ``Method | Installed | Weights | CUDA | Available | Reason`` 的 DataFrame。"""
    import pandas as pd

    rows = [method_status(m, refresh, factory) for m in methods]
    df = pd.DataFrame(rows, columns=["Method", "Installed", "Weights", "CUDA", "Available", "Reason"])

    def fmt(v):
        return "—" if v is None else ("✓" if v is True else ("✗" if v is False else v))

    for c in ("Installed", "Weights", "CUDA", "Available"):
        df[c] = df[c].map(fmt)
    return df


def pip_freeze(env: str) -> Optional[str]:
    """导出某个环境的依赖列表（用于复现记录）。"""
    py = env_python(env)
    if py is None:
        return None
    for cmd in ([str(py), "-m", "pip", "freeze"], ["uv", "pip", "freeze", "--python", str(py)]):
        if cmd[0] == "uv" and shutil.which("uv") is None:
            continue
        code, out = _run(cmd, timeout=120)
        if code == 0 and out:
            return out
    return None
