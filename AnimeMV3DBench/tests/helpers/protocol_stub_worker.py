# -*- coding: utf-8 -*-
"""协议测试桩（protocol test stub）—— **不是任何模型，也不模拟任何模型的效果**。

本文件只用于 ``tests/test_worker_subprocess.py``：验证主进程 ``WorkerPipeline.call_worker`` 与
worker 子进程之间的 request.json / response.json 协议（docs/WORKER_PROTOCOL.md v1）——
成功 / 失败 / 不支持 三条路径、``[[STAGE]]`` 阶段汇报、日志转存、response 字段映射。

它写出的“网格”是一个手写的长方体（纯标准库生成的 OBJ / PLY），与输入图片的内容无关，
绝不能被当作任何重建方法的结果，也不应出现在任何 benchmark 报告里。

行为由 ``request.params.mode`` 决定：

* ``success``      写出长方体并返回 success（附带回显的请求信息，供测试核对）
* ``failed``       抛出 RuntimeError（run_worker 会转成 status=failed，退出码 1）
* ``unsupported``  抛出 UnsupportedInput（status=unsupported，退出码 0）
* ``no_response``  不写 response.json 直接以退出码 3 结束（模拟进程被杀 / 段错误）
* ``sleep``        睡眠 ``params.sleep_seconds`` 秒后成功（用于超时测试）
* ``bad_status``   返回协议之外的 status 字符串
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

# 与真实 worker 一样：只依赖标准库 + workers/_common.py，不 import animemv3d
_ROOT = Path(os.environ.get("ANIMEMV3D_ROOT") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(_ROOT / "workers"))
import _common as C  # noqa: E402

# 长方体：宽(X)=0.6，深(Y)=0.4，高(Z)=2.0 —— 故意用 “+Z 向上” 的坐标，配合 raw_to_canonical 测试标准化
_BOX_EXTENTS = (0.6, 0.4, 2.0)
# 绕 X 轴 −90°：把 +Z 转到 +Y（Z-up → canonical Y-up）
RAW_TO_CANONICAL = [[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]]


def _box():
    hx, hy, hz = (e / 2.0 for e in _BOX_EXTENTS)
    verts = [(sx * hx, sy * hy, sz * hz) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    # 顶点下标 = 4*ix + 2*iy + iz；面的绕向保证法线朝外
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
             (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return verts, faces


def _write_obj(path: Path) -> None:
    verts, faces = _box()
    with open(path, "w", encoding="utf-8") as f:
        f.write("# 协议测试桩写出的长方体，不是任何模型的输出\n")
        for v in verts:
            f.write("v %.6f %.6f %.6f\n" % v)
        for a, b, c in faces:
            f.write(f"f {a + 1} {b + 1} {c + 1}\n")


def _write_colored_ply(path: Path) -> None:
    verts, faces = _box()
    with open(path, "w", encoding="ascii") as f:
        f.write("ply\nformat ascii 1.0\ncomment protocol test stub, not a model output\n")
        f.write(f"element vertex {len(verts)}\nproperty float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write(f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n")
        for i, v in enumerate(verts):
            f.write("%.6f %.6f %.6f %d %d %d\n" % (*v, 40 + 25 * i, 200 - 20 * i, 120))
        for a, b, c in faces:
            f.write(f"3 {a} {b} {c}\n")


def main(req, resp) -> None:
    params = req.get("params") or {}
    mode = params.get("mode", "success")
    out_dir = Path(req["output_dir"])
    timer = C.Timer()

    with timer("stub_load"):
        C.log(f"协议测试桩启动：mode={mode} stage={req.get('stage')} 视图={[v['name'] for v in req.get('views', [])]}")

    if mode == "unsupported":
        raise C.UnsupportedInput(f"协议测试桩：故意返回 unsupported（收到 {len(req.get('views', []))} 个视图）")
    if mode == "no_response":
        print("协议测试桩：不写 response 直接退出", flush=True)
        os._exit(3)

    with timer("stub_geometry"):
        if mode == "failed":
            raise RuntimeError("协议测试桩：故意失败（模拟 CUDA out of memory）")
        if mode == "sleep":
            time.sleep(float(params.get("sleep_seconds", 30)))
        raw = out_dir / "stub_box.obj"
        _write_obj(raw)

    with timer("stub_texture"):
        colored = out_dir / "stub_box_colored.ply"
        if req.get("generate_texture", True):
            _write_colored_ply(colored)
    note = out_dir / "stub_note.txt"
    note.write_text("协议测试桩的附加产物\n", encoding="utf-8")

    if mode == "bad_status":
        resp["status"] = "weird"
        resp["error_message"] = "协议测试桩：协议之外的状态"
        return

    resp["raw_mesh_path"] = str(raw)
    resp["textured_mesh_path"] = str(colored) if colored.exists() else None
    resp["extra_files"] = {"note": str(note)}
    resp["raw_to_canonical"] = RAW_TO_CANONICAL
    t = timer.as_dict()
    resp["timings"] = {"model_load": t["stub_load"], "geometry": t["stub_geometry"], "texture": t["stub_texture"]}
    resp["metadata"] = {
        "camera_model_used": "none (protocol test stub)",
        "view_mapping": {v["name"]: v["name"] for v in req.get("views", [])},
        "official_entry": "tests/helpers/protocol_stub_worker.py（协议测试桩，不是模型）",
        "notes": ["协议测试桩：输出与输入图片无关"],
        "is_protocol_stub": True,
        # —— 以下为回显，供测试核对主进程传过来的内容 ——
        "echo": {
            "protocol_version": req.get("protocol_version"),
            "method": req.get("method"),
            "stage": req.get("stage"),
            "seed": req.get("seed"),
            "device": req.get("device"),
            "low_vram": req.get("low_vram"),
            "generate_texture": req.get("generate_texture"),
            "params": params,
            "extra": req.get("extra"),
            "output_dir": req.get("output_dir"),
            "checkpoint_dir": req.get("checkpoint_dir"),
            "repo_dir": req.get("repo_dir"),
            "views": [{"name": v["name"], "azimuth_deg": v["azimuth_deg"], "image_exists": Path(v["image"]).exists(),
                       "mask_exists": Path(v["mask"]).exists(), "camera_type": v["camera"]["type"],
                       "has_c2w": len(v["camera"]["c2w"]) == 4} for v in req.get("views", [])],
        },
        "env": {
            "cwd": os.getcwd(),
            "argv": sys.argv[1:],
            "executable": sys.executable,
            "PYTHONPATH": os.environ.get("PYTHONPATH"),
            "PYTHONUNBUFFERED": os.environ.get("PYTHONUNBUFFERED"),
            "HF_HOME": os.environ.get("HF_HOME"),
            "TORCH_HOME": os.environ.get("TORCH_HOME"),
            "ANIMEMV3D_ROOT": os.environ.get("ANIMEMV3D_ROOT"),
            "animemv3d_imported": "animemv3d" in sys.modules,
        },
    }


if __name__ == "__main__":
    sys.exit(C.run_worker(main))
