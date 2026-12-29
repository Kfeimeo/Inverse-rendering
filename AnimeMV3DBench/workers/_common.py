# -*- coding: utf-8 -*-
"""Worker 公共工具（只依赖标准库；torch / numpy 惰性导入）。

所有 `workers/*_worker.py` 运行在各模型自己的独立环境里，因此本文件不能 import
`animemv3d`，也不能在模块顶层 import torch。协议见 docs/WORKER_PROTOCOL.md。
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, Optional

PROTOCOL_VERSION = 1


# ----------------------------------------------------------------------------
# 请求 / 响应
# ----------------------------------------------------------------------------
def parse_args(argv=None) -> argparse.Namespace:
    """统一命令行：python worker.py --input request.json --output response.json"""
    p = argparse.ArgumentParser(description="AnimeMV3DBench worker")
    p.add_argument("--input", required=True, help="request.json 路径")
    p.add_argument("--output", required=True, help="response.json 路径")
    return p.parse_args(argv)


def load_request(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        req = json.load(f)
    req.setdefault("params", {})
    req.setdefault("extra", {})
    req.setdefault("stage", "run")
    req.setdefault("seed", 42)
    req.setdefault("device", "cuda")
    req.setdefault("low_vram", True)
    req.setdefault("generate_texture", True)
    Path(req["output_dir"]).mkdir(parents=True, exist_ok=True)
    return req


def empty_response() -> Dict[str, Any]:
    return {
        "protocol_version": PROTOCOL_VERSION,
        "status": "failed",
        "error_message": None,
        "traceback": None,
        "raw_mesh_path": None,
        "textured_mesh_path": None,
        "gaussian_path": None,
        "extra_files": {},
        "raw_to_canonical": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        "timings": {},
        "peak_vram_allocated_mb": None,
        "peak_vram_reserved_mb": None,
        "gpu_name": None,
        "metadata": {},
    }


def write_response(path: str, resp: Dict[str, Any]) -> None:
    """原子写入 response.json（先写临时文件再重命名，避免主进程读到半截文件）。"""
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(resp, f, ensure_ascii=False, indent=2, default=_json_default)
    os.replace(tmp, path)


def _json_default(o):
    try:
        import numpy as np  # 惰性导入

        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
    except Exception:
        pass
    if isinstance(o, Path):
        return str(o)
    return str(o)


class UnsupportedInput(Exception):
    """输入不满足模型要求（例如视图数量不对）。会被转成 status=unsupported。"""


# ----------------------------------------------------------------------------
# 进度 / 计时 / 显存
# ----------------------------------------------------------------------------
def stage(name: str) -> None:
    """向主进程汇报当前阶段。主进程解析以 [[STAGE]] 开头的行。"""
    print(f"[[STAGE]] {name}", flush=True)


def log(msg: str) -> None:
    print(f"[worker] {msg}", flush=True)


def cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def cuda_sync() -> None:
    """CUDA 是异步执行的，计时前后必须同步。"""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


class Timer:
    """分阶段计时器。

    用法::

        timer = Timer()
        with timer("model_load"):
            ...
        resp["timings"] = timer.as_dict()
    """

    def __init__(self) -> None:
        self._t: Dict[str, float] = {}
        self._start = time.perf_counter()

    @contextlib.contextmanager
    def __call__(self, name: str, announce: bool = True):
        if announce:
            stage(name)
        cuda_sync()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            cuda_sync()
            self._t[name] = self._t.get(name, 0.0) + (time.perf_counter() - t0)

    def as_dict(self) -> Dict[str, float]:
        d = dict(self._t)
        d["total"] = time.perf_counter() - self._start
        return d


def reset_vram_stats() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def vram_stats() -> Dict[str, Any]:
    """返回 PyTorch allocator 口径的峰值显存（MB）与 GPU 型号。"""
    out = {"peak_vram_allocated_mb": None, "peak_vram_reserved_mb": None, "gpu_name": None}
    try:
        import torch

        if torch.cuda.is_available():
            out["peak_vram_allocated_mb"] = torch.cuda.max_memory_allocated() / 1024 ** 2
            out["peak_vram_reserved_mb"] = torch.cuda.max_memory_reserved() / 1024 ** 2
            out["gpu_name"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return out


def release_cuda() -> None:
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def seed_everything(seed: int) -> None:
    import random

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def require_cuda(req: Dict[str, Any], what: str) -> None:
    """模型必须用 CUDA 时调用；不可用则抛出带明确原因的错误。"""
    if req.get("device", "cuda") != "cuda" or not cuda_available():
        raise RuntimeError(
            f"{what} 需要 NVIDIA CUDA GPU，但当前环境不可用 "
            f"(device={req.get('device')}, torch.cuda.is_available()={cuda_available()})"
        )


def setup_hf_cache(req: Dict[str, Any]) -> None:
    """把 HuggingFace 缓存指到项目内 checkpoints/，实现按需下载 + 本地缓存。"""
    ckpt = req.get("checkpoint_dir")
    if ckpt:
        Path(ckpt).mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HOME", str(Path(ckpt) / "hf_home"))
        os.environ.setdefault("HF_HUB_CACHE", str(Path(ckpt) / "hf_home" / "hub"))
        os.environ.setdefault("TORCH_HOME", str(Path(ckpt) / "torch_home"))
        os.environ.setdefault("U2NET_HOME", str(Path(ckpt) / "u2net"))


def add_repo_to_path(req: Dict[str, Any]) -> str:
    repo = req.get("repo_dir")
    if not repo or not Path(repo).exists():
        raise FileNotFoundError(f"官方仓库目录不存在: {repo}（先运行 scripts/setup.py）")
    if repo not in sys.path:
        sys.path.insert(0, repo)
    return repo


def views_by_name(req: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {v["name"]: v for v in req.get("views", [])}


def nearest_view(req: Dict[str, Any], azimuth_deg: float, tol_deg: float = 1.0) -> Optional[Dict[str, Any]]:
    """按方位角找视图（elevation≈0）。找不到返回 None。"""
    best = None
    for v in req.get("views", []):
        d = abs((float(v["azimuth_deg"]) - azimuth_deg + 180.0) % 360.0 - 180.0)
        if d <= tol_deg and abs(float(v.get("elevation_deg", 0.0))) <= tol_deg:
            best = v
    return best


# ----------------------------------------------------------------------------
# 主入口包装
# ----------------------------------------------------------------------------
def run_worker(main: Callable[[Dict[str, Any], Dict[str, Any]], None], argv=None) -> int:
    """包装 worker 主函数：保证任何情况下都写出 response.json。

    ``main(req, resp)`` 就地填充 resp；正常返回视为 success（除非自己设了 status）。
    """
    args = parse_args(argv)
    resp = empty_response()
    t0 = time.perf_counter()
    code = 0
    try:
        req = load_request(args.input)
        setup_hf_cache(req)
        seed_everything(int(req["seed"]))
        reset_vram_stats()
        resp["status"] = "running"
        main(req, resp)
        if resp["status"] == "running":
            resp["status"] = "success"
    except UnsupportedInput as e:
        resp["status"] = "unsupported"
        resp["error_message"] = str(e)
    except BaseException as e:  # noqa: BLE001 —— 包含 OOM / KeyboardInterrupt，都要落盘
        resp["status"] = "failed"
        resp["error_message"] = f"{type(e).__name__}: {e}"
        resp["traceback"] = traceback.format_exc()
        traceback.print_exc()
        code = 1
    finally:
        resp.update({k: v for k, v in vram_stats().items() if resp.get(k) is None})
        resp.setdefault("timings", {})
        resp["timings"].setdefault("total", time.perf_counter() - t0)
        release_cuda()
        write_response(args.output, resp)
        stage(f"done:{resp['status']}")
    return code
