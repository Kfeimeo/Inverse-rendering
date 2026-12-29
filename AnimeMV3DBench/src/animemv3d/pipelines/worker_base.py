# -*- coding: utf-8 -*-
"""子进程型 Pipeline 的公共基类。

主环境只负责：准备 request.json → 用**该模型独立环境**的解释器启动 worker →
实时转存日志 / 解析阶段 / 轮询进程级显存 → 读取 response.json。
模型代码永远不会被 import 进主环境；worker 进程退出后 GPU 显存由操作系统回收。
协议见 docs/WORKER_PROTOCOL.md。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .. import environment as envmod
from ..cache import file_hash, git_commit, write_json
from ..config import to_plain
from ..evaluation.performance import GpuMemoryMonitor, gpu_info
from ..paths import PROJECT_ROOT, WORKER_DIR, resolve
from .base import BasePipeline, RawOutput, RunContext, UnsupportedInputError


class WorkerError(RuntimeError):
    pass


def toolchain_env(py, base: Dict[str, str]) -> Dict[str, str]:
    """给 worker 子进程补上“不激活环境也能用”的工具链变量（与 scripts/setup.py 中的同名函数一致）。

    很多模型的 CUDA 扩展是第一次运行时现场编译的（nvdiffrast 0.3.x、nerfacc、kiui.gridencoder ...），
    需要在 PATH 里找到 ninja / nvcc / g++，并通过 CUDA_HOME 找到头文件。
    """
    env = dict(base)
    bindir = Path(py).parent
    prefix = bindir.parent
    env["PATH"] = f"{bindir}{os.pathsep}{env.get('PATH', '')}"
    if (bindir / "nvcc").exists():
        env["CUDA_HOME"] = env["CUDA_PATH"] = str(prefix)
    gcc, gxx = bindir / "x86_64-conda-linux-gnu-gcc", bindir / "x86_64-conda-linux-gnu-g++"
    if gcc.exists() and gxx.exists():
        env["CC"], env["CXX"] = str(gcc), str(gxx)
        if (bindir / "nvcc").exists():
            env["NVCC_PREPEND_FLAGS"] = f"-ccbin {gcc}"
    return env


class WorkerPipeline(BasePipeline):
    """通过 ``workers/*_worker.py`` 在独立环境中运行的 Pipeline。"""

    requires_cuda = True
    allow_cpu = False               # True：没有 CUDA 时允许以 device=cpu 运行（很慢，仅少数方法支持）

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.env_name: str = self.mcfg.get("env", "main")
        self.worker_path: Path = resolve(self.mcfg.get("worker", f"workers/{self.name}_worker.py"))
        repo = self.mcfg.get("repo") or {}
        self.repo_dir: Optional[Path] = resolve(repo["dir"]) if repo.get("dir") else None
        self.checkpoint_dir: Path = envmod.checkpoint_dir(self.name, self.mcfg)
        if "requires_cuda" in self.mcfg:
            self.requires_cuda = bool(self.mcfg["requires_cuda"])
        if "allow_cpu" in self.mcfg:
            self.allow_cpu = bool(self.mcfg["allow_cpu"])

    # ------------------------------------------------------------------ 状态
    def status(self, refresh: bool = False) -> Dict[str, Any]:
        """环境 / 权重 / CUDA / 可用性。用于 Notebook 的环境检测表。"""
        row: Dict[str, Any] = {"Method": self.name, "Installed": False, "Weights": None, "CUDA": None,
                               "Available": False, "Reason": ""}
        reasons: List[str] = []
        py = envmod.env_python(self.env_name)
        repo_ok, repo_msg = envmod.repo_status(self.mcfg)
        w_ok, w_msg = envmod.weights_status(self.name, self.mcfg)
        row["Weights"] = w_ok
        if py is None:
            reasons.append(f"环境 envs/{self.env_name} 未安装（python scripts/setup.py --method {self.name}）")
        if repo_ok is False:
            reasons.append(f"官方仓库: {repo_msg}（python scripts/setup.py --method {self.name}）")
        if not self.worker_path.exists():
            reasons.append(f"worker 不存在: {self.worker_path}")
        row["Installed"] = py is not None and repo_ok is not False and self.worker_path.exists()
        cuda = False
        if py is not None:
            probe = envmod.probe_env(self.env_name, refresh)
            cuda = bool(probe.get("cuda_available"))
            if probe.get("torch") is None:
                reasons.append(f"环境内无法 import torch: {probe.get('error')}")
                row["Installed"] = False
        row["CUDA"] = cuda if (self.requires_cuda or self.allow_cpu) else None
        if self.requires_cuda and not cuda and not self.allow_cpu:
            reasons.append("需要 NVIDIA CUDA GPU，当前环境 torch.cuda.is_available()=False")
        if w_ok is False:
            reasons.append(f"权重{w_msg}（首次运行时按需下载，或先运行 python scripts/download_weights.py --method {self.name}）")
        blocking = [r for r in reasons if not r.startswith("权重")]
        row["Available"] = bool(row["Installed"]) and not blocking
        if row["Available"] and self.requires_cuda and not cuda and self.allow_cpu:
            reasons.append("无 CUDA：将以 CPU 后备路径运行（很慢）")
        row["Reason"] = "；".join(reasons)
        return row

    def check_available(self) -> Tuple[bool, str]:
        st = self.status()
        return bool(st["Available"]), st["Reason"]

    def device(self) -> str:
        probe = envmod.probe_env(self.env_name)
        return "cuda" if probe.get("cuda_available") else "cpu"

    def cache_payload(self, sample, prepared) -> Dict[str, Any]:
        payload = super().cache_payload(sample, prepared)
        repo = self.mcfg.get("repo") or {}
        payload.update({
            "repo_commit": (git_commit(self.repo_dir) if self.repo_dir else None) or repo.get("commit"),
            "weights": to_plain(self.mcfg.get("weights")),
            "worker_hash": file_hash(self.worker_path),
            "worker_common_hash": file_hash(WORKER_DIR / "_common.py"),
            "device": self.device(),
        })
        return payload

    # ------------------------------------------------------------------ 调用 worker
    def build_request(self, prepared, ctx: RunContext, stage: str = "run", extra: Optional[Dict[str, Any]] = None,
                      params: Optional[Dict[str, Any]] = None, output_dir: Optional[Path] = None) -> Dict[str, Any]:
        return {
            "protocol_version": 1,
            "method": self.name,
            "stage": stage,
            "seed": int(ctx.seed),
            "device": self.device(),
            "low_vram": bool(self.low_vram),
            "generate_texture": bool(self.generate_texture),
            "output_dir": str(output_dir or ctx.raw_dir),
            "repo_dir": str(self.repo_dir) if self.repo_dir else None,
            "checkpoint_dir": str(self.checkpoint_dir),
            "views": prepared.worker_views(ctx.input_dir),
            "params": to_plain(params if params is not None else self.params),
            "extra": to_plain(extra or {}),
        }

    def call_worker(self, prepared, ctx: RunContext, stage: str = "run", extra: Optional[Dict[str, Any]] = None,
                    params: Optional[Dict[str, Any]] = None, output_dir: Optional[Path] = None,
                    tag: Optional[str] = None) -> Dict[str, Any]:
        """执行一次 worker 调用并返回 response 字典。失败抛 WorkerError，输入不支持抛 UnsupportedInputError。"""
        py = envmod.env_python(self.env_name)
        if py is None:
            raise WorkerError(f"环境 {self.env_name} 未安装")
        tag = tag or stage
        out_dir = Path(output_dir or ctx.raw_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        req_path = out_dir / f"request_{tag}.json"
        resp_path = out_dir / f"response_{tag}.json"
        if resp_path.exists():
            resp_path.unlink()          # 只清理本次调用自己的旧响应文件
        write_json(req_path, self.build_request(prepared, ctx, stage, extra, params, out_dir))
        cmd = [str(py), "-u", str(self.worker_path), "--input", str(req_path), "--output", str(resp_path)]
        env = dict(os.environ)
        env.update({"PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8",
                    "HF_HOME": str(self.checkpoint_dir / "hf_home"),
                    "HF_HUB_CACHE": str(self.checkpoint_dir / "hf_home" / "hub"),
                    "TORCH_HOME": str(self.checkpoint_dir / "torch_home"),
                    "ANIMEMV3D_ROOT": str(PROJECT_ROOT)})
        env = toolchain_env(py, env)    # 环境自己的 bin（ninja / nvcc / gcc）优先，供运行时现场编译的扩展使用
        env.pop("PYTHONPATH", None)     # 不把主环境的包路径泄漏给模型环境
        env.pop("PYTHONHOME", None)
        ctx.log(f"启动 worker[{tag}]: {' '.join(cmd)}")
        wcfg = ctx.cfg.get("worker", {})
        timeout = float(self.mcfg.get("timeout_seconds", wcfg.get("timeout_seconds", 7200)))
        t0 = time.perf_counter()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                                cwd=str(PROJECT_ROOT), text=True, encoding="utf-8", errors="replace", bufsize=1)
        monitor = GpuMemoryMonitor(proc.pid, float(wcfg.get("vram_poll_interval", 0.5))).start()
        killed = {"timeout": False}

        def watchdog():
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                killed["timeout"] = True
                proc.kill()

        threading.Thread(target=watchdog, daemon=True).start()
        tail: List[str] = []
        with open(ctx.log_path, "a", encoding="utf-8") as logf:
            for line in proc.stdout:               # 实时转存 worker 输出
                line = line.rstrip("\n")
                logf.write(f"    | {line}\n")
                logf.flush()
                tail.append(line)
                tail = tail[-40:]
                if line.startswith("[[STAGE]]"):
                    st = line[len("[[STAGE]]"):].strip()
                    if not st.startswith("done"):          # "done:<status>" 只是 worker 的结束标记
                        ctx.stage(f"{tag}:{st}")
                ctx.peak_vram_mb = monitor.peak_mb
                ctx.notify()
        code = proc.wait()
        peak_proc = monitor.stop()
        wall = time.perf_counter() - t0
        ctx.log(f"worker[{tag}] 退出码 {code}，用时 {wall:.1f}s，进程级峰值显存 {peak_proc} MB")
        if killed["timeout"]:
            raise WorkerError(f"worker 超时（>{timeout:.0f}s）已被终止。日志: {ctx.log_path}")
        if not resp_path.exists():
            raise WorkerError(f"worker 没有写出 response.json（退出码 {code}）。最后输出:\n" + "\n".join(tail[-12:]))
        resp = json.loads(resp_path.read_text(encoding="utf-8"))
        resp["_wall_seconds"] = wall
        resp["_peak_vram_process_mb"] = peak_proc
        if resp.get("status") == "unsupported":
            raise UnsupportedInputError(resp.get("error_message") or "输入不满足该模型要求")
        if resp.get("status") != "success":
            raise WorkerError(f"{resp.get('error_message')}（完整堆栈见 {ctx.log_path}）")
        return resp

    def response_to_raw(self, resp: Dict[str, Any]) -> RawOutput:
        md = dict(resp.get("metadata") or {})
        t = dict(resp.get("timings") or {})
        if "inference" not in t:
            t["inference"] = sum(v for k, v in t.items() if k in ("preprocess", "geometry", "texture", "postprocess"))
        md.update({
            "peak_vram_allocated_mb": resp.get("peak_vram_allocated_mb"),
            "peak_vram_reserved_mb": resp.get("peak_vram_reserved_mb"),
            "peak_vram_process_mb": resp.get("_peak_vram_process_mb"),
            "gpu_name": resp.get("gpu_name") or (gpu_info()[0]["name"] if gpu_info() else None),
            "worker_wall_seconds": resp.get("_wall_seconds"),
            "device": self.device(),
        })
        r2c = resp.get("raw_to_canonical")
        rm2c = md.get("raw_mesh_to_canonical")
        return RawOutput(
            mesh_path=resp.get("raw_mesh_path"),
            textured_mesh_path=resp.get("textured_mesh_path"),
            gaussian_path=resp.get("gaussian_path"),
            raw_to_canonical=np.asarray(r2c, dtype=np.float64) if r2c is not None else None,
            raw_mesh_to_canonical=np.asarray(rm2c, dtype=np.float64) if rm2c is not None else None,
            extra_files=dict(resp.get("extra_files") or {}),
            timings=t, metadata=md,
        )

    def reconstruct(self, prepared, ctx: RunContext) -> RawOutput:
        resp = self.call_worker(prepared, ctx, "run")
        return self.response_to_raw(resp)
