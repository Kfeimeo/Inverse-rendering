# -*- coding: utf-8 -*-
"""性能指标：分阶段耗时、峰值显存（进程级）、GPU 信息、文件大小。"""
from __future__ import annotations

import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


def nvidia_smi_available() -> bool:
    return shutil.which("nvidia-smi") is not None


def gpu_info() -> List[Dict[str, Any]]:
    """查询 GPU 型号 / 显存 / 驱动。没有 nvidia-smi 时返回空列表。"""
    if not nvidia_smi_available():
        return []
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,driver_version",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15)
        gpus = []
        for line in out.stdout.strip().splitlines():
            idx, name, total, used, drv = [x.strip() for x in line.split(",")]
            gpus.append({"index": int(idx), "name": name, "memory_total_mb": float(total),
                         "memory_used_mb": float(used), "driver_version": drv})
        return gpus
    except Exception:
        return []


class GpuMemoryMonitor:
    """在后台线程里用 nvidia-smi 轮询**指定进程树**的显存占用，记录峰值（MB）。

    这是进程级口径（包含 CUDA 上下文、非 PyTorch 分配器的显存，如 nvdiffrast / spconv），
    与 worker 自己上报的 ``torch.cuda.max_memory_allocated`` 互为补充。
    """

    def __init__(self, pid: int, interval: float = 0.5):
        self.pid = pid
        self.interval = interval
        self.peak_mb: Optional[float] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _pids(self) -> set:
        try:
            import psutil

            p = psutil.Process(self.pid)
            return {self.pid} | {c.pid for c in p.children(recursive=True)}
        except Exception:
            return {self.pid}

    def _poll(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=10)
                pids = self._pids()
                total = 0.0
                for line in out.stdout.strip().splitlines():
                    parts = [x.strip() for x in line.split(",")]
                    if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) in pids:
                        try:
                            total += float(parts[1])
                        except ValueError:
                            pass
                if total > 0:
                    self.peak_mb = max(self.peak_mb or 0.0, total)
            except Exception:
                pass
            self._stop.wait(self.interval)

    def start(self) -> "GpuMemoryMonitor":
        if nvidia_smi_available():
            self._thread = threading.Thread(target=self._poll, daemon=True)
            self._thread.start()
        return self

    def stop(self) -> Optional[float]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        return self.peak_mb


def file_size_mb(path) -> Optional[float]:
    if not path:
        return None
    p = Path(path)
    return p.stat().st_size / 1024 ** 2 if p.exists() else None


def performance_summary(result) -> Dict[str, Any]:
    """从 ReconstructionResult 汇总性能指标（扁平字典）。"""
    t = result.timings or {}
    md = result.metadata or {}
    return {
        "time_model_load_s": t.get("model_load"),
        "time_preprocess_s": t.get("preprocess"),
        "time_geometry_s": t.get("geometry"),
        "time_texture_s": t.get("texture"),
        "time_postprocess_s": t.get("postprocess"),
        "time_inference_s": t.get("inference"),      # 不含模型加载的纯推理时间
        "time_method_s": t.get("method_total"),      # 方法本身总耗时（含模型加载，不含公共后处理）
        "time_total_s": result.runtime_seconds,      # 含公共后处理（标准化 / 投影纹理 / 渲染 / 评测）的端到端耗时
        "peak_vram_torch_allocated_mb": md.get("peak_vram_allocated_mb"),
        "peak_vram_torch_reserved_mb": md.get("peak_vram_reserved_mb"),
        "peak_vram_process_mb": md.get("peak_vram_process_mb"),
        "peak_vram_mb": result.peak_vram_mb,
        "gpu_name": md.get("gpu_name"),
        "vertex_count": result.vertex_count,
        "face_count": result.face_count,
        "file_size_mb": file_size_mb(result.textured_mesh_path or result.mesh_path),
    }
