"""CoNR 数据集（https://github.com/P2Oileen/CoNR_Dataset）的 3D 模型部分：下载、解包、读取、筛选。

数据集声明仅供研究使用，每个模型还有各自的 README 条款（署名、禁止商用等），使用时请遵守。
**不要把模型文件或由它们渲染的图片提交到公开仓库。**

只依赖 numpy / pillow / gdown（下载时）。坐标约定与 charrecon 相同：右手系、Y 向上、角色面朝 +Z、
身高归一化为 1、脚底在 y=0。MMD 是左手系且角色面朝 −Z，所以读入时把 z 取反。
"""
from __future__ import annotations

import io
import json
import os
import struct
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# Google Drive 上 3D 模型分卷的文件 id（来自数据集 README 给出的公开文件夹，2026-12 核对）
MODEL_VOLUMES = [
    ("CoNR_Dataset_3Dmodel_only_aa", "1GYjiqUM-2w92Fa3JGr9l91JeN7w4F6TW"),
    ("CoNR_Dataset_3Dmodel_only_ab", "13vKBRoQZtGHKQ01LR0JHlQZGcLnL-RhZ"),
    ("CoNR_Dataset_3Dmodel_only_ac", "1uQEuz3h_eGvMqnmlWW5x__cZXP0Hk5go"),
    ("CoNR_Dataset_3Dmodel_only_ad", "1U2ya1CwyXpNV5Uhc4yifgu-1II1Iyg5b"),
    ("CoNR_Dataset_3Dmodel_only_ae", "1PDnkPslj_S37xRbi2Grw4MDMi3sJYrJl"),
    ("CoNR_Dataset_3Dmodel_only_af", "1V_y8oLpd8OZt69jTAJ8gJwodaM-UnE4_"),
    ("CoNR_Dataset_3Dmodel_only_ag", "1km4ccp5uTB-GHynaZjZbbm4_qWyGFEpS"),
]
MODEL_EXT = (".pmx", ".pmd")


# --------------------------------------------------------------------------------------
# 1. 下载与解包
# --------------------------------------------------------------------------------------
def download_volumes(data_dir, n_volumes: int = 1, log=print) -> list:
    """下载前 n_volumes 个分卷（每卷 1 GiB）。分卷是一个 tar.gz 切开的，只有前几卷也能解出排在前面的模型
    （第 1 卷约 150 个），所以默认只下第 1 卷。已存在且大小 > 0 的文件不重复下载。"""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, fid in MODEL_VOLUMES[:n_volumes]:
        p = data_dir / name
        if not (p.exists() and p.stat().st_size > 0):
            import gdown
            log(f"下载 {name} …")
            try:
                gdown.download(id=fid, output=str(p), quiet=True)
            except Exception as e:                       # Google Drive 限流等
                if p.exists():
                    p.unlink()
                raise RuntimeError(
                    f"下载 {name} 失败: {e}\n请在浏览器里从数据集 README 的 Google Drive 链接手动下载该文件，"
                    f"放到 {data_dir}/ 下（保持文件名），再重新运行。") from e
            if not p.exists() or p.stat().st_size == 0:
                raise RuntimeError(f"下载 {name} 失败（Google Drive 可能限流）。请手动下载后放到 {data_dir}/ 下再运行。")
        paths.append(p)
        log(f"  {name}: {p.stat().st_size / 2 ** 20:.0f} MiB")
    return paths


class _Concat(io.RawIOBase):
    """把几个文件首尾相接当成一个只读流。"""

    def __init__(self, paths):
        self._files = [open(p, "rb") for p in paths]
        self._i = 0

    def readable(self):
        return True

    def readinto(self, b):
        while self._i < len(self._files):
            n = self._files[self._i].readinto(b)
            if n:
                return n
            self._i += 1
        return 0

    def close(self):
        for f in self._files:
            f.close()
        super().close()


def extract_models(volumes, out_dir, log=print) -> dict:
    """从分卷流里只解出 .pmx / .pmd（以及同目录的 .txt 说明），跳过贴图。分卷不全时流会在中途截断，
    截断之前的文件都是完整的。返回 {"models": 数量, "truncated": 是否截断}；完成后写 out_dir/.extracted。"""
    out_dir = Path(out_dir)
    stamp = out_dir / ".extracted"
    key = [Path(p).name for p in volumes]
    if stamp.exists() and json.loads(stamp.read_text()).get("volumes") == key:
        return json.loads(stamp.read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    n, truncated = 0, False
    src = io.BufferedReader(_Concat(volumes), 1 << 20)
    try:
        with tarfile.open(fileobj=src, mode="r|gz") as tf:
            for m in tf:
                low = m.name.lower()
                if not m.isfile() or not low.endswith(MODEL_EXT + (".txt",)):
                    continue
                rel = Path(*[p for p in Path(m.name).parts if p not in ("..", "/", "")])
                dst = out_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                f = tf.extractfile(m)
                data = f.read()
                if len(data) != m.size:                   # 截断在这个文件中间
                    truncated = True
                    break
                dst.write_bytes(data)
                n += low.endswith(MODEL_EXT)
    except (EOFError, tarfile.ReadError, OSError) as e:    # 分卷不全：正常
        truncated = True
        log(f"  归档在分卷末尾截断（{type(e).__name__}）；已解出的文件是完整的")
    finally:
        src.close()
    info = {"volumes": key, "models": int(n), "truncated": truncated}
    stamp.write_text(json.dumps(info))
    log(f"  解出 {n} 个模型文件到 {out_dir}")
    return info


def list_models(root) -> list:
    return sorted(str(p) for p in Path(root).rglob("*") if p.suffix.lower() in MODEL_EXT)


# --------------------------------------------------------------------------------------
# 2. PMX / PMD 读取（只读顶点位置和三角形）
# --------------------------------------------------------------------------------------
def read_pmx(path):
    """PMX 2.0 / 2.1 -> (V float64[n,3], F int64[m,3])，MMD 原始坐标。"""
    b = Path(path).read_bytes()
    if b[:4] != b"PMX ":
        raise ValueError("不是 PMX 文件")
    o = 4
    (ver,) = struct.unpack_from("<f", b, o); o += 4
    ng = b[o]; o += 1
    g = b[o:o + ng]; o += ng
    n_add, vsz, bsz = g[1], g[2], g[5]
    for _ in range(4):                                    # 模型名、英文名、注释、英文注释
        (ln,) = struct.unpack_from("<i", b, o); o += 4 + ln
    (nv,) = struct.unpack_from("<i", b, o); o += 4
    if not 0 < nv < 5_000_000:
        raise ValueError(f"顶点数异常: {nv}")
    V = np.empty((nv, 3), np.float64)
    head = 12 + 12 + 8 + 16 * n_add                       # 位置、法线、UV、附加 UV
    skin = {0: bsz, 1: 2 * bsz + 4, 2: 4 * bsz + 16, 3: 2 * bsz + 4 + 36, 4: 4 * bsz + 16}
    for i in range(nv):
        V[i] = struct.unpack_from("<3f", b, o)
        t = b[o + head]
        if t not in skin:
            raise ValueError(f"未知的蒙皮类型 {t}（顶点 {i}）")
        o += head + 1 + skin[t] + 4                        # +4：描边倍率
    (ni,) = struct.unpack_from("<i", b, o); o += 4
    dt = {1: "<u1", 2: "<u2", 4: "<i4"}[vsz]
    F = np.frombuffer(b, dt, ni, o).astype(np.int64).reshape(-1, 3)
    return V, F


def read_pmd(path):
    """PMD (MMD 旧格式) -> (V, F)，MMD 原始坐标。"""
    b = Path(path).read_bytes()
    if b[:3] != b"Pmd":
        raise ValueError("不是 PMD 文件")
    o = 3 + 4 + 20 + 256
    (nv,) = struct.unpack_from("<I", b, o); o += 4
    rec = np.frombuffer(b, np.dtype([("p", "<f4", 3), ("rest", "V26")]), nv, o)
    V = rec["p"].astype(np.float64)
    o += 38 * nv
    (ni,) = struct.unpack_from("<I", b, o); o += 4
    F = np.frombuffer(b, "<u2", ni, o).astype(np.int64).reshape(-1, 3)
    return V, F


def load_model(path):
    """读取并归一化：z 取反（-> 右手系、面朝 +Z），三角形顶点序随之翻转；身高 = 1，脚底 y = 0，x/z 以包围盒居中。
    返回 (V, F, info)。"""
    V, F = (read_pmx if str(path).lower().endswith(".pmx") else read_pmd)(path)
    if len(F) == 0 or F.max() >= len(V) or F.min() < 0:
        raise ValueError("面索引越界或没有面")
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    used = np.unique(F)
    if not np.isfinite(V[used]).all():
        raise ValueError("顶点坐标含 NaN/Inf")
    lo, hi = V[used].min(0), V[used].max(0)
    h = float(hi[1] - lo[1])
    if h <= 0:
        raise ValueError("高度为 0")
    info = {"mmd_height": h, "mmd_ymin": float(lo[1]), "vertices": int(len(used)), "faces": int(len(F))}
    V = V.copy()
    V[:, 2] *= -1.0
    F = F[:, ::-1].copy()
    c = np.array([(lo[0] + hi[0]) / 2, lo[1], -(lo[2] + hi[2]) / 2])
    V = (V - c) / h
    remap = -np.ones(len(V), np.int64); remap[used] = np.arange(len(used))
    return V[used], remap[F], info


# --------------------------------------------------------------------------------------
# 3. 轮廓光栅化（CPU，独立于两种被比较的渲染器：真值遮罩和所有评估都用它）
# --------------------------------------------------------------------------------------
def raster_mask(V, F, cam, ss: int = 3) -> np.ndarray:
    """把三角形投影后逐个填充，ss 倍超采样再平均。返回 float32[H,W]，0~1。不做背面剔除（MMD 网格的面朝向不可靠）。"""
    uv, _ = cam.project(np.asarray(V, float))
    W, H = cam.width, cam.height
    img = Image.new("L", (W * ss, H * ss), 0)
    d = ImageDraw.Draw(img)
    P = uv[np.asarray(F)] * ss - 0.5                       # PIL 的整数坐标是像素中心
    ok = np.isfinite(P).all((1, 2))
    lo, hi = P.min(1), P.max(1)
    ok &= (hi[:, 0] >= 0) & (hi[:, 1] >= 0) & (lo[:, 0] <= W * ss) & (lo[:, 1] <= H * ss)
    for tri in P[ok].reshape(-1, 6).tolist():
        d.polygon(tri, fill=255, outline=255)
    a = np.asarray(img, np.float32) / 255.0
    return a.reshape(H, ss, W, ss).mean((1, 3))


# --------------------------------------------------------------------------------------
# 4. 筛选"无披风、站姿干净"的角色
# --------------------------------------------------------------------------------------
def candidate_stats(V, F, info, cam_front, cam_side) -> dict:
    """几何筛选用的统计量；reasons 为空表示通过。阈值是经验值，见 DEFAULT_FILTER。"""
    ext = V.max(0) - V.min(0)
    front = raster_mask(V, F, cam_front, 1) > 0.5
    side = raster_mask(V, F, cam_side, 1) > 0.5
    rows = np.nonzero(front.any(1))[0]
    top, bot = rows[0], rows[-1]
    hh = bot - top + 1

    def runs(row):
        r = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
        return int((r == 1).sum())
    # 小腿到大腿（身高的 8%~35%）这一段，正面能看到两条分开的腿的行所占比例
    band = range(int(bot - 0.35 * hh), int(bot - 0.08 * hh))
    legs = float(np.mean([runs(front[y]) >= 2 for y in band])) if len(band) else 0.0
    # 这一段侧面的平均厚度（占身高）：披风、长裙、拖地长发会让它很厚
    side_w = float(np.mean([side[y].sum() for y in band])) / hh if len(band) else 1.0
    return {**info, "width": float(ext[0]), "depth": float(ext[2]), "legs_separated": legs, "side_thickness_low": side_w}


DEFAULT_FILTER = {"min_vertices": 4000, "max_vertices": 400000, "mmd_height": [8.0, 32.0], "max_abs_ymin_frac": 0.06,
                  "width": [0.30, 1.05], "max_depth": 0.42, "min_legs_separated": 0.7, "max_side_thickness_low": 0.20}


def filter_reasons(s: dict, f: dict = None) -> list:
    f = {**DEFAULT_FILTER, **(f or {})}
    r = []
    if not f["min_vertices"] <= s["vertices"] <= f["max_vertices"]:
        r.append(f"vertices={s['vertices']}")
    if not f["mmd_height"][0] <= s["mmd_height"] <= f["mmd_height"][1]:
        r.append(f"mmd_height={s['mmd_height']:.1f}")
    if abs(s["mmd_ymin"]) > f["max_abs_ymin_frac"] * s["mmd_height"]:
        r.append("not standing on the ground")
    if not f["width"][0] <= s["width"] <= f["width"][1]:
        r.append(f"width={s['width']:.2f}")
    if s["depth"] > f["max_depth"]:
        r.append(f"depth={s['depth']:.2f}")
    if s["legs_separated"] < f["min_legs_separated"]:
        r.append(f"legs_separated={s['legs_separated']:.2f}")
    if s["side_thickness_low"] > f["max_side_thickness_low"]:
        r.append(f"side_thickness_low={s['side_thickness_low']:.2f}")
    return r


def safe_name(path, root) -> str:
    rel = Path(path).relative_to(root).with_suffix("")
    parts = [p for p in rel.parts if p not in ("CoNR_Dataset_3Dmodel_only", "model")]
    s = "__".join(parts)
    return "".join(c if (c.isalnum() or c in "-_.") else "_" for c in s)[:80] or "model"
