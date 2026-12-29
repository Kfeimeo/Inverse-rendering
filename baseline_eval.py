"""baseline_eval -- 给外部方法（如 Hunyuan3D-2mv）准备输入，并用同一把尺子评估任意网格。

只依赖 numpy / scipy / pillow / trimesh / matplotlib，不需要 Mitsuba。

* prepare_views()   从设定表拆出人物、按行裁剪，得到每个视图一张透明 PNG。
* evaluate_mesh()   把网格从各视图方向做正交投影，与参考图的轮廓比较 IoU。
                    外部方法的坐标系未知，所以先在 24 种轴向旋转里选轮廓最吻合的一种；
                    每个视图里网格轮廓和参考轮廓都按各自的包围盒归一化（等比缩放到同高、中心对齐）。
                    这对被评估的网格是偏宽松的：它不要求各视图之间的比例一致。
* comparison_figure() 参考图 / 网格轮廓 / 叠加 的对比图。

约定与 charrecon 相同：右手系，Y 向上，+Z 是角色正面；azimuth 0 = 正面，90 = 角色左侧（脸朝画面左），
180 = 背面，270 = 角色右侧。
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

AZIMUTH = {"front": 0.0, "side": 90.0, "left": 90.0, "back": 180.0, "right": 270.0}


# ----------------------------------------------------------------------------- 输入

def prepare_views(sheet_path, views, out_dir, crop_rows=None, bg_tol: int = 18):
    """views: 与设定表上人物一一对应的列表（从左到右、先上后下），元素是视图名或 None。
    视图名用 front / side(=角色左侧) / right / back。返回 {视图名: PNG 路径}。"""
    import charrecon as cr
    out_dir = Path(out_dir)
    sv, ignored, info = cr.split_sheet_auto(sheet_path, out_dir / "split", bg_tol=bg_tol)
    if len(sv) != len(views):
        raise ValueError(f"设定表上拆出了 {len(sv)} 个人物，但 views 有 {len(views)} 项")
    out = {}
    for v, name in zip(sv, views):
        if name is None:
            continue
        if name not in AZIMUTH:
            raise ValueError(f"视图名只能是 {sorted(AZIMUTH)}，收到 {name!r}")
        im = Image.open(v["path"]).convert("RGBA")
        if crop_rows:
            r0, r1 = [float(x) for x in crop_rows]
            if r1 <= 1.0:
                r0, r1 = r0 * im.height, r1 * im.height
            im = im.crop((0, int(round(r0)), im.width, int(round(r1))))
        # 去掉很小的碎块（残留的文字、色标），否则会影响包围盒
        a = np.asarray(im)[..., 3] > 127
        lab, n = ndi.label(a)
        if n > 1:
            area = ndi.sum(a, lab, np.arange(1, n + 1))
            keep = np.isin(lab, np.nonzero(area >= 0.002 * area.max())[0] + 1)
            arr = np.asarray(im).copy(); arr[~keep] = 0; im = Image.fromarray(arr)
        p = out_dir / f"{name}.png"
        im.save(p)
        out[name] = str(p)
    return out


# ----------------------------------------------------------------------------- 投影

def _rotations():
    """24 种把坐标轴映到坐标轴的旋转（行列式 +1）。第一个是单位阵。"""
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            R = np.zeros((3, 3))
            for i, (p, s) in enumerate(zip(perm, signs)):
                R[i, p] = s
            if np.linalg.det(R) > 0:
                out.append(R)
    out.sort(key=lambda R: -np.trace(R))
    return out


def _project(V, azimuth_deg):
    """正交投影到 (u 向右, v 向上)。"""
    t = np.radians(azimuth_deg)
    right = np.array([np.cos(t), 0.0, -np.sin(t)])
    return V @ right, V[:, 1]


def _to_canvas(u, v, size, margin=0.06):
    """按包围盒归一化：高度占满画布（留边），水平居中。返回像素坐标 (x, y)，y 向下。"""
    h = max(v.max() - v.min(), 1e-9)
    s = size * (1 - 2 * margin) / h
    x = (u - (u.max() + u.min()) / 2) * s + size / 2
    y = size * (1 - margin) - (v - v.min()) * s
    return x, y


def silhouette(V, F, azimuth_deg, size=384, fast=False):
    """网格的正交轮廓（bool[size, size]），已按包围盒归一化。fast=True 只撒顶点再闭运算，用于挑选朝向。"""
    u, v = _project(V, azimuth_deg)
    x, y = _to_canvas(u, v, size)
    if fast:
        m = np.zeros((size, size), bool)
        xi, yi = np.clip(x.astype(int), 0, size - 1), np.clip(y.astype(int), 0, size - 1)
        m[yi, xi] = True
        return ndi.binary_fill_holes(ndi.binary_closing(m, np.ones((5, 5))))
    im = Image.new("1", (size, size), 0)
    d = ImageDraw.Draw(im)
    P = np.stack([x, y], 1)
    for tri in P[F]:
        d.polygon([tuple(p) for p in tri], fill=1)
    return np.asarray(im)


def reference_mask(image_path, size=384):
    """参考图的轮廓，按同样的规则归一化到画布上。"""
    a = np.asarray(Image.open(image_path).convert("RGBA"))[..., 3] > 127
    ys, xs = np.nonzero(a)
    crop = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    margin = 0.06
    hh = int(round(size * (1 - 2 * margin)))
    ww = max(1, int(round(crop.shape[1] * hh / crop.shape[0])))
    r = np.asarray(Image.fromarray(crop.astype(np.uint8) * 255).resize((ww, hh), Image.BILINEAR)) > 127
    out = np.zeros((size, size), bool)
    x0 = (size - ww) // 2
    y0 = int(round(size * margin))
    xs0, xs1 = max(0, x0), min(size, x0 + ww)
    out[y0:y0 + hh, xs0:xs1] = r[:, xs0 - x0:xs1 - x0]
    return out


def _iou(a, b):
    return float((a & b).sum() / max(1, (a | b).sum()))


# ----------------------------------------------------------------------------- 评估

def load_mesh(path):
    import trimesh
    m = trimesh.load(path, force="mesh", process=False)
    return np.asarray(m.vertices, float), np.asarray(m.faces, np.int64)


def evaluate_mesh(mesh, view_images: dict, size=384, search_orientation=True, holdout=()):
    """mesh: 路径或 (V, F)。view_images: {视图名: 参考图路径}。holdout: 没有喂给被评估方法的视图名。
    返回 dict：每个视图的 IoU、fit / holdout 平均、选中的朝向矩阵。"""
    V, F = load_mesh(mesh) if isinstance(mesh, (str, Path)) else mesh
    V = V - (V.max(0) + V.min(0)) / 2
    refs = {k: reference_mask(p, size) for k, p in view_images.items()}
    rots = _rotations() if search_orientation else [np.eye(3)]
    scores = []
    for R in rots:
        Vr = V @ R.T
        scores.append(np.mean([_iou(silhouette(Vr, F, AZIMUTH[k], size, fast=True), refs[k]) for k in refs]))
    best = int(np.argmax(scores))
    R = rots[best]
    Vr = V @ R.T
    sil = {k: silhouette(Vr, F, AZIMUTH[k], size) for k in refs}
    per = {k: _iou(sil[k], refs[k]) for k in refs}
    fit = [per[k] for k in per if k not in holdout]
    hold = [per[k] for k in per if k in holdout]
    second = sorted(scores)[-2] if len(scores) > 1 else None
    return {"per_view": per, "fit_mean": float(np.mean(fit)) if fit else None,
            "holdout_mean": float(np.mean(hold)) if hold else None,
            "orientation": R.tolist(), "orientation_is_identity": bool(np.allclose(R, np.eye(3))),
            "orientation_score": float(scores[best]), "orientation_runner_up": None if second is None else float(second),
            "vertices": int(len(V)), "faces": int(len(F)),
            "_sil": sil, "_ref": refs, "_V": Vr, "_F": F}


def comparison_figure(results: dict, out_path, view_order=None):
    """results: {方法名: evaluate_mesh 的返回值}。每个视图一列：参考轮廓，然后每个方法一行叠加图
    （白 = 重合，红 = 只有网格，蓝 = 只有参考）。"""
    import matplotlib
    import matplotlib.pyplot as plt
    names = list(results)
    views = view_order or list(next(iter(results.values()))["per_view"])
    fig, axes = plt.subplots(len(names) + 1, len(views), figsize=(3 * len(views), 3 * (len(names) + 1)), squeeze=False)
    for j, k in enumerate(views):
        ref = next(iter(results.values()))["_ref"][k]
        axes[0, j].imshow(ref, cmap="gray"); axes[0, j].set_title(f"{k}: reference")
        for i, n in enumerate(names, 1):
            r = results[n]; s = r["_sil"][k]
            img = np.zeros(ref.shape + (3,), np.uint8)
            img[s & ref] = 255; img[s & ~ref] = (230, 40, 40); img[~s & ref] = (50, 90, 230)
            axes[i, j].imshow(img); axes[i, j].set_title(f"{n}  IoU {r['per_view'][k]:.3f}", fontsize=9)
    for a in axes.ravel():
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout(); fig.savefig(out_path, dpi=110); plt.close(fig)
    return out_path


def turntable_figure(results: dict, out_path, azimuths=(0, 45, 90, 135, 180, 225, 270, 315), size=256):
    """每个方法一行，转一圈的深度着色渲染（看未观测角度是否合理）。"""
    import matplotlib.pyplot as plt
    names = list(results)
    fig, axes = plt.subplots(len(names), len(azimuths), figsize=(2.2 * len(azimuths), 2.4 * len(names)), squeeze=False)
    for i, n in enumerate(names):
        V, F = results[n]["_V"], results[n]["_F"]
        # 面法线，用于简单的朝向着色
        fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
        fc = V[F].mean(1)
        ext = max(V[:, 1].max() - V[:, 1].min(), 2 * np.linalg.norm(V[:, [0, 2]], axis=1).max(), 1e-9)
        s = size * 0.94 / ext                      # 所有方位角用同一个缩放，宽窄变化才看得出来
        for j, az in enumerate(azimuths):
            t = np.radians(az)
            view = np.array([np.sin(t), 0.0, np.cos(t)])
            u, v = _project(V, az)
            P = np.stack([u * s + size / 2, size / 2 - (v - (V[:, 1].max() + V[:, 1].min()) / 2) * s], 1)
            facing = fn @ view
            vis = np.nonzero(facing > 0)[0]                         # 背面剔除
            vis = vis[np.argsort(fc[vis] @ view)]                   # 由远到近画（画家算法）
            shade = (40 + 200 * np.clip(facing[vis], 0, 1)).astype(int)
            im = Image.new("L", (size, size), 255)
            d = ImageDraw.Draw(im)
            for tri, c in zip(P[F[vis]], shade):
                d.polygon([tuple(q) for q in tri], fill=int(c))
            img = np.asarray(im) / 255.0
            axes[i, j].imshow(img, cmap="gray", vmin=0, vmax=1)
            axes[i, j].set_title(f"{n} az={az}" if j == 0 else f"az={az}", fontsize=8)
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
    fig.tight_layout(); fig.savefig(out_path, dpi=110); plt.close(fig)
    return out_path


def save_report(results: dict, out_path):
    """把数值结果写成 JSON（去掉以下划线开头的大数组）。"""
    clean = {n: {k: v for k, v in r.items() if not k.startswith("_")} for n, r in results.items()}
    Path(out_path).write_text(json.dumps(clean, ensure_ascii=False, indent=1), encoding="utf-8")
    return clean
