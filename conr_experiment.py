"""CoNR 3D 模型上的对比实验：视角数量消融 × 两种可微渲染（Mitsuba 光线追踪 / nvdiffrast 光栅化）。

用法（Notebook 或脚本里）：
    import conr_experiment as ex
    ex.install_dependencies()          # Colab 上装依赖；本地装好了可以跳过
    ex.configure("configs/conr_experiment.json")
    ex.run_all()                       # = preflight -> prepare_data -> run -> summarize -> pack_results

每个 (角色, 视角组, 方法) 的结果单独落盘，中断后重新运行会跳过已完成的。任何一个算例失败都只记录错误、不中断整体。
实验实现全部在本文件和 conr_data.py / raster_fit.py 里；Notebook 只调用上面这些函数。
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path

DEFAULT_CONFIG = {
    "out_dir": "outputs/conr_experiment",
    "data_dir": "data/conr",
    "data": {
        "n_volumes": 1,                  # 下载前几个分卷（每卷 1 GiB；第 1 卷约 150 个模型，足够）
        "characters": "auto",            # "auto" = 按筛选条件自动挑；或写名字列表（见 candidates.json 里的 name）
        "n_characters": 6,
        "seed": 0,
        "one_per_folder": True,          # 同一个顶层文件夹（同一角色的不同服装）只取一个
        "filter": {},                    # 覆盖 conr_data.DEFAULT_FILTER 里的阈值
    },
    "image_h": 400,                      # 遮罩边长（正方形画布）
    "ortho_height": 1.25,                # 画面整高对应的世界长度（角色身高 = 1）
    # 视角组：方位角（度）。0 = 正面，90 = 角色左侧，180 = 背面。
    "groups": {"A": [0, 90], "B": [0, 90, 180], "C": [0, 90, 45], "D": [0, 90, 45, 135],
               "E": [0, 45, 90, 135, 180, 225, 270, 315]},
    # 留出视角 [方位角, 仰角]：任何组都不用它们拟合，只用来评估
    "holdout": [[22.5, 0], [67.5, 0], [112.5, 0], [157.5, 0], [247.5, 0], [30, 30], [210, 30], [120, -20]],
    "methods": ["mitsuba", "nvdiffrast"],
    "hull": {"voxel_size": 0.0125, "tolerance_px": 0.0, "round_cross_sections": True, "smooth_taubin_iters": 4},
    "mitsuba": {
        "mode": "quick",                 # charrecon.default_config 的档位："quick" | "full"
        "overrides": {},                 # 覆盖其中任意项，例如 {"stages": {"refine": {"iters": 200}}}
        "device": {"prefer": "auto"},
        "cpu_groups": ["A", "D"],        # Mitsuba 回退到 CPU 时只跑这些组（否则太慢）；null = 全部
    },
    "nvdiffrast": {},                    # 覆盖 raster_fit.DEFAULT
    "metrics": {"far_threshold": 0.03, "gt_points": 600000, "recon_points": 100000},
    "save_meshes": True,
}

CFG = None
OUT = None
STATE = {"mitsuba": None, "nvdiffrast": None, "env": {}}
METHOD_ORDER = ["hull", "coarse", "mitsuba", "nvdiffrast"]


# --------------------------------------------------------------------------------------
# 0. 环境
# --------------------------------------------------------------------------------------
def install_dependencies(quiet=True):
    """安装依赖（Colab 自带 torch / numpy / scipy / matplotlib）。已装好的包 pip 会跳过。"""
    # nvdiffrast 0.4 起在安装时编译 CUDA 扩展，必须用 --no-build-isolation 才能找到已装好的 PyTorch（官方安装说明）
    pkgs = ["mitsuba==3.9.1", "drjit==1.5.0", "cholespy", "trimesh", "scikit-image", "gdown", "setuptools", "wheel", "ninja",
            "git+https://github.com/NVlabs/nvdiffrast.git --no-build-isolation"]
    for p in pkgs:
        r = subprocess.run([sys.executable, "-m", "pip", "install"] + (["-q"] if quiet else []) + p.split(),
                           capture_output=True, text=True)
        print(("✔ " if r.returncode == 0 else "✘ ") + p)
        if r.returncode != 0:
            print(r.stdout[-3000:], r.stderr[-3000:])
            if "==" in p:                                  # 固定版本装不上（Python 版本不匹配等）：退而装最新版
                r2 = subprocess.run([sys.executable, "-m", "pip", "install", "-q", p.split("==")[0]], capture_output=True, text=True)
                print(("✔ " if r2.returncode == 0 else "✘ ") + p.split("==")[0] + "（未固定版本）")


def _deep_update(a, b, path=""):
    for k, v in b.items():
        if k.startswith("_"):
            continue
        if k not in a and path in ("", "/data", "/hull", "/metrics"):
            raise KeyError(f"配置里有未知的键 {path}/{k}；可用: {sorted(a)}")
        if isinstance(v, dict) and isinstance(a.get(k), dict) and k not in ("groups",):
            _deep_update(a[k], v, f"{path}/{k}")
        else:
            a[k] = v
    return a


def configure(config=None):
    """读取配置（JSON 路径或 dict；None = 默认）。环境变量 CONR_OUT / CONR_DATA 可覆盖两个目录。"""
    global CFG, OUT
    CFG = copy.deepcopy(DEFAULT_CONFIG)
    if isinstance(config, (str, Path)):
        _deep_update(CFG, json.loads(Path(config).read_text(encoding="utf-8")))
    elif isinstance(config, dict):
        _deep_update(CFG, config)
    CFG["out_dir"] = os.environ.get("CONR_OUT", CFG["out_dir"])
    CFG["data_dir"] = os.environ.get("CONR_DATA", CFG["data_dir"])
    OUT = Path(CFG["out_dir"])
    OUT.mkdir(parents=True, exist_ok=True)
    if CFG["image_h"] % 8:                                 # nvdiffrast 的 CUDA 光栅化要求分辨率是 8 的倍数
        CFG["image_h"] = int(-(-CFG["image_h"] // 8) * 8)
    (OUT / "config.json").write_text(json.dumps(CFG, indent=1, ensure_ascii=False), encoding="utf-8")
    log(f"配置已载入；输出目录 {OUT}；方法 {CFG['methods']}；视角组 {list(CFG['groups'])}")
    return CFG


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    if OUT is not None:
        with open(OUT / "log.txt", "a", encoding="utf-8") as f:
            f.write(time.strftime("%H:%M:%S ") + s + "\n")


def _record_error(where, e):
    tb = traceback.format_exc()
    log(f"✘ {where}: {type(e).__name__}: {str(e)[:300]}")
    with open(OUT / "errors.txt", "a", encoding="utf-8") as f:
        f.write(f"==== {where} ====\n{tb}\n")
    return f"{type(e).__name__}: {str(e)[:500]}"


# --------------------------------------------------------------------------------------
# 1. 相机、视图
# --------------------------------------------------------------------------------------
def _camera(az, el):
    import charrecon as cr
    H = int(CFG["image_h"])
    return cr.Camera("orthographic", H, H, float(az), float(el), (0.0, 0.5, 0.0), ortho_height=float(CFG["ortho_height"]))


def _vid(az, el=0):
    return f"az{float(az):g}_el{float(el):g}"


def _make_view(V, F, az, el, use, cache_dir=None):
    import numpy as np
    import charrecon as cr
    import conr_data as cd
    cam = _camera(az, el)
    p = None if cache_dir is None else Path(cache_dir) / f"{_vid(az, el)}_{CFG['image_h']}.npy"
    if p is not None and p.exists():
        m = np.load(p)
    else:
        m = cd.raster_mask(V, F, cam, 3).astype(np.float32)
        if p is not None:
            p.parent.mkdir(parents=True, exist_ok=True)
            np.save(p, m)
    img = np.zeros(m.shape + (4,), np.uint8)
    img[..., :3] = 255
    img[..., 3] = (m * 255).astype(np.uint8)
    return cr.View(_vid(az, el), use, cam, img, m, "explicit")


# --------------------------------------------------------------------------------------
# 2. 自检
# --------------------------------------------------------------------------------------
def preflight():
    """检查 GPU、两个后端能否工作。某个后端不可用时只跳过它；两个都不可用才报错。"""
    import numpy as np
    env = {"python": sys.version.split()[0], "platform": sys.platform}
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=20)
        env["gpu"] = r.stdout.strip() or r.stderr.strip()[:200]
    except Exception as e:
        env["gpu"] = f"nvidia-smi 不可用: {e}"
    log("GPU:", env["gpu"])
    if "mitsuba" in CFG["methods"]:
        try:
            import charrecon as cr
            mc = _mitsuba_cfg()
            variant = cr.select_variant(mc)
            STATE["mitsuba"] = {"variant": variant, "on_gpu": bool(cr.RUNTIME["on_gpu"]), "log": list(cr.RUNTIME["device_log"])}
            env["mitsuba"] = {**STATE["mitsuba"], "versions": cr.versions()}
            log(f"Mitsuba 后端: {variant} | GPU: {cr.RUNTIME['on_gpu']}")
            for line in cr.RUNTIME["device_log"]:
                log("  ·", line)
            if not cr.RUNTIME["on_gpu"] and CFG["mitsuba"]["cpu_groups"]:
                log(f"  ⚠ Mitsuba 跑在 CPU 上，只对视角组 {CFG['mitsuba']['cpu_groups']} 运行（配置 mitsuba.cpu_groups）")
        except Exception as e:
            env["mitsuba"] = {"error": _record_error("preflight/mitsuba", e)}
    if "nvdiffrast" in CFG["methods"]:
        try:
            import torch
            import trimesh
            import conr_data as cd
            import raster_fit as rf
            env["torch"] = {"version": torch.__version__, "cuda": bool(torch.cuda.is_available())}
            rf.context()
            # 不对称的测试物体：三个长方体拼成的 "L + 凸块"
            parts = [trimesh.creation.box((0.3, 0.9, 0.2)), trimesh.creation.box((0.5, 0.2, 0.2)), trimesh.creation.box((0.15, 0.15, 0.3))]
            parts[0].apply_translation((0, 0.5, 0)); parts[1].apply_translation((0.3, 0.2, 0)); parts[2].apply_translation((-0.1, 0.8, 0.2))
            m = trimesh.util.concatenate(parts)
            V, F = np.asarray(m.vertices), np.asarray(m.faces)
            views = [_make_view(V, F, az, el, "fit") for az, el in ((0, 0), (90, 0), (30, 30))]
            STATE["nvdiffrast"] = rf.calibrate(views, V, F, [v.mask for v in views], log=log)
            env["nvdiffrast"] = STATE["nvdiffrast"]
        except Exception as e:
            env["nvdiffrast"] = {"error": _record_error("preflight/nvdiffrast", e)}
    STATE["env"] = env
    (OUT / "env.json").write_text(json.dumps(env, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    ok = [m for m in CFG["methods"] if STATE.get(m)]
    log("可用的方法:", ok or "无")
    if not ok:
        raise RuntimeError("两个后端都不可用，见上面的报错和 errors.txt")
    return env


def _mitsuba_cfg():
    import charrecon as cr
    mc = cr.default_config(CFG["mitsuba"]["mode"])

    def upd(a, b):
        for k, v in b.items():
            if isinstance(v, dict) and isinstance(a.get(k), dict):
                upd(a[k], v)
            else:
                a[k] = v
    upd(mc, {"hull": {k: v for k, v in CFG["hull"].items()}, "device": CFG["mitsuba"].get("device", {})})
    upd(mc, CFG["mitsuba"].get("overrides", {}))
    return mc


# --------------------------------------------------------------------------------------
# 3. 数据
# --------------------------------------------------------------------------------------
def prepare_data():
    """下载 -> 解包 -> 扫描全部模型并筛选 -> 选出角色。结果写 candidates.json / selected.json / candidates.png。"""
    import numpy as np
    import conr_data as cd
    import charrecon as cr
    data_dir = Path(CFG["data_dir"])
    root = data_dir / "extracted"
    vols = cd.download_volumes(data_dir, CFG["data"]["n_volumes"], log=log)
    cd.extract_models(vols, root, log=log)
    models = cd.list_models(root)
    log(f"共 {len(models)} 个模型文件")
    cache = OUT / "candidates.json"
    if cache.exists() and json.loads(cache.read_text(encoding="utf-8")).get("n_models") == len(models):
        cands = json.loads(cache.read_text(encoding="utf-8"))["candidates"]
    else:
        camf = cr.Camera("orthographic", 160, 160, 0, 0, (0, 0.5, 0), ortho_height=1.25)
        cams = cr.Camera("orthographic", 160, 160, 90, 0, (0, 0.5, 0), ortho_height=1.25)
        cands, seen = [], set()
        for i, p in enumerate(models):
            name = cd.safe_name(p, root)
            while name in seen:
                name += "_"
            seen.add(name)
            c = {"name": name, "path": p, "folder": Path(p).relative_to(root).parts[-2] if len(Path(p).relative_to(root).parts) > 1 else ""}
            rel = [x for x in Path(p).relative_to(root).parts if x not in ("CoNR_Dataset_3Dmodel_only", "model")]
            c["folder"] = rel[0] if len(rel) > 1 else name
            try:
                V, F, info = cd.load_model(p)
                c["stats"] = cd.candidate_stats(V, F, info, camf, cams)
                c["reasons"] = cd.filter_reasons(c["stats"], CFG["data"]["filter"])
            except Exception as e:
                c["reasons"] = [f"read error: {type(e).__name__}: {str(e)[:80]}"]
            cands.append(c)
            if (i + 1) % 25 == 0:
                log(f"  扫描 {i + 1}/{len(models)}")
        cache.write_text(json.dumps({"n_models": len(models), "candidates": cands}, indent=1, ensure_ascii=False), encoding="utf-8")
    passed = [c for c in cands if not c["reasons"]]
    log(f"通过筛选 {len(passed)}/{len(cands)}")
    want = CFG["data"]["characters"]
    if want == "auto":
        rng = np.random.default_rng(CFG["data"]["seed"])
        order = [passed[i] for i in rng.permutation(len(passed))]
        sel, folders = [], set()
        for c in order:
            if CFG["data"]["one_per_folder"] and c["folder"] in folders:
                continue
            folders.add(c["folder"])
            sel.append(c)
            if len(sel) >= CFG["data"]["n_characters"]:
                break
    else:
        by = {c["name"]: c for c in cands}
        missing = [n for n in want if n not in by]
        if missing:
            raise KeyError(f"找不到角色 {missing}；可用名字见 {cache}")
        sel = [by[n] for n in want]
    if not sel:
        raise RuntimeError("没有选出任何角色：放宽 data.filter 或增加 data.n_volumes")
    (OUT / "selected.json").write_text(json.dumps(sel, indent=1, ensure_ascii=False), encoding="utf-8")
    log("选中的角色:", [c["name"] for c in sel])
    _candidates_figure(sel, cands)
    return sel


def _candidates_figure(sel, cands):
    import numpy as np
    import matplotlib.pyplot as plt
    import conr_data as cd
    n = len(sel)
    fig, axes = plt.subplots(2, n, figsize=(2.4 * n, 5.6), squeeze=False)
    for j, c in enumerate(sel):
        V, F, _ = cd.load_model(c["path"])
        for i, az in enumerate((0, 90)):
            m = _make_view(V, F, az, 0, "fit", OUT / "gt" / c["name"]).mask
            axes[i, j].imshow(m, cmap="gray_r", vmin=0, vmax=1)
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
        axes[0, j].set_title(f"#{j} front", fontsize=8)
        axes[1, j].set_title("left side", fontsize=8)
    fig.suptitle(f"selected characters ({n}); {sum(1 for c in cands if not c['reasons'])} of {len(cands)} models passed the filter", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "candidates.png", dpi=110)
    plt.show()
    (OUT / "characters_index.txt").write_text("\n".join(f"#{j}\t{c['name']}" for j, c in enumerate(sel)), encoding="utf-8")


# --------------------------------------------------------------------------------------
# 4. 真值点云与指标
# --------------------------------------------------------------------------------------
def gt_exterior_points(V, F, n=600000, res=256, seed=0):
    """真值网格的"外表面"点云。MMD 模型有大量内部面（衣服下的身体等），直接采样会把它们算进去。
    做法：按面积采样 n 个点，从 25 个方向做正交深度缓冲，某个方向上离相机最近（2 个格子以内）的点才算可见，取并集。"""
    import numpy as np
    import trimesh
    mesh = trimesh.Trimesh(V, F, process=False)
    P, _ = trimesh.sample.sample_surface(mesh, n, seed=seed)
    P = np.asarray(P)
    vis = np.zeros(len(P), bool)
    cell = 1.4 / res
    dirs = [(az, el) for el in (0, 40, -40) for az in range(0, 360, 45)] + [(0, 89.0)]
    for az, el in dirs:
        a, e = np.radians(az), np.radians(el)
        d = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
        r = np.cross([0, 1, 0], d); r /= np.linalg.norm(r)
        u = np.cross(d, r)
        Q = P - np.array([0, 0.5, 0])
        ix = np.clip(((Q @ r) / cell + res / 2).astype(np.int64), 0, res - 1)
        iy = np.clip(((Q @ u) / cell + res / 2).astype(np.int64), 0, res - 1)
        z = Q @ d
        idx = iy * res + ix
        zb = np.full(res * res, -np.inf)
        np.maximum.at(zb, idx, z)
        vis |= z >= zb[idx] - 2 * cell
    return P[vis]


def mesh_metrics(V, F, gt_pts, views_fit, views_hold, gt_tree=None):
    """轮廓指标（拟合视角 / 留出视角）+ 三维指标（对真值外表面点云）。长度单位 = 角色身高。"""
    import numpy as np
    import trimesh
    from scipy.spatial import cKDTree
    import charrecon as cr
    import conr_data as cd
    out = {"vertices": int(len(V)), "faces": int(len(F))}
    for tag, vs in (("fit", views_fit), ("holdout", views_hold)):
        ious, cds, per = [], [], {}
        for v in vs:
            pred = cd.raster_mask(V, F, v.camera, 3) > 0.5
            ref = v.mask > 0.5
            i = float(cr.mask_iou(pred, ref)); ious.append(i)
            cds.append(float(cr.contour_distance(pred, ref)))
            per[v.id] = round(i, 4)
        out[f"{tag}_iou"] = float(np.mean(ious)); out[f"{tag}_iou_min"] = float(np.min(ious))
        out[f"{tag}_contour_px"] = float(np.mean(cds)); out[f"{tag}_iou_per_view"] = per
    mesh = trimesh.Trimesh(V, F, process=False)
    out["components"] = int(len(mesh.split(only_watertight=False)))
    R, _ = trimesh.sample.sample_surface(mesh, CFG["metrics"]["recon_points"], seed=0)
    gt_tree = cKDTree(gt_pts) if gt_tree is None else gt_tree
    d_acc = gt_tree.query(np.asarray(R))[0]
    d_comp = cKDTree(np.asarray(R)).query(gt_pts)[0]
    thr = CFG["metrics"]["far_threshold"]
    out.update({"accuracy": float(d_acc.mean()), "completeness": float(d_comp.mean()),
                "chamfer": float((d_acc.mean() + d_comp.mean()) / 2),
                "phantom_frac": float((d_acc > thr).mean()), "missing_frac": float((d_comp > thr).mean())})
    return out


# --------------------------------------------------------------------------------------
# 5. 一个算例：粗模 + 两种拟合
# --------------------------------------------------------------------------------------
def build_coarse(fit_views, bounds):
    """可视外壳 -> (严格外壳网格, 粗模网格, 体素边长, 统计)。粗模 = 外壳 + 圆截面先验（可关）+ Taubin 平滑，是两种拟合共同的起点。"""
    import numpy as np
    import charrecon as cr
    h = CFG["hull"]
    vox = float(h["voxel_size"])
    lo, hi = np.asarray(bounds[0]) - 4 * vox, np.asarray(bounds[1]) + 4 * vox
    grid = cr.make_grid(lo, hi, vox, 6_000_000)
    occ, st = cr.visual_hull(fit_views, grid, h["tolerance_px"], 200_000)
    if not occ.any():
        raise RuntimeError("可视外壳为空")
    Vh, Fh = cr.occupancy_to_mesh(occ, grid, 1)
    occ_r, rst = (cr.round_cross_sections(occ, grid, fit_views) if h["round_cross_sections"] else (occ, {"applied": False}))
    Vc, Fc = cr.occupancy_to_mesh(occ_r, grid, 1)
    Vc = cr.taubin_smooth(Vc, Fc, h["smooth_taubin_iters"])
    Vc, Fc = cr.clean_mesh(Vc, Fc)
    return (Vh, Fh), (Vc, Fc), vox, {"hull_voxels": int(occ.sum()), "round_prior_applied": bool(rst.get("applied", False)),
                                      "grid": list(grid.shape)}


def fit_mitsuba(Vc, Fc, fit_views, vox, workdir, bounds):
    import numpy as np
    import charrecon as cr
    mc = _mitsuba_cfg()
    lines = []
    lo, hi = np.asarray(bounds[0]), np.asarray(bounds[1])
    corners = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float) * (hi - lo) + lo
    cr.setup_ad_cameras(fit_views, corners, mc)
    t0 = time.time()
    fitter = cr.Fitter(mc, fit_views, (Vc, Fc), [], workdir, vox, log=lines.append)
    stages = [fitter.stage_global()]
    fitter.remesh_boundary(mc["stages"]["refine"]["remesh_subdivide"])
    stages.append(fitter.stage_refine())
    (V, F), _ = fitter.current_parts_np()
    hist = [{k: r[k] for k in ("step", "stage", "total") if k in r} for r in fitter.rows]
    info = {"seconds": time.time() - t0, "variant": cr.RUNTIME["variant"], "on_gpu": bool(cr.RUNTIME["on_gpu"]),
            "stages": [{k: s.get(k) for k in ("stage", "status", "iters_run", "eval_train_loss_start", "eval_train_loss_best", "seconds")} for s in stages],
            "skipped_views": fitter.skipped_views, "history": hist, "log_tail": lines[-6:]}
    return np.asarray(V, float), np.asarray(F), info


def fit_nvdiffrast(Vc, Fc, fit_views, vox):
    import raster_fit as rf
    lines = []
    V, info = rf.fit(Vc, Fc, fit_views, vox, CFG["nvdiffrast"], log=lines.append)
    info["history"] = [{k: r[k] for k in ("step", "stage", "total")} for r in info["history"]]
    info["log_tail"] = lines[-4:]
    return V, Fc, info


def _case_path(char, group, method):
    return OUT / "cases" / char / group / f"{method}.json"


def run_case(char, group, gt):
    """一个 (角色, 视角组)：建粗模，跑各方法，逐个评估并落盘。已有结果的方法跳过。"""
    import numpy as np
    import charrecon as cr
    V_gt, F_gt, gt_pts, gt_tree, hold = gt
    methods = ["hull", "coarse"] + [m for m in CFG["methods"] if STATE.get(m)]
    if STATE.get("mitsuba") and not STATE["mitsuba"]["on_gpu"] and CFG["mitsuba"]["cpu_groups"] and group not in CFG["mitsuba"]["cpu_groups"]:
        methods = [m for m in methods if m != "mitsuba"]
    todo = [m for m in methods if not _case_path(char, group, m).exists()]
    if not todo:
        return
    fit_views = [_make_view(V_gt, F_gt, az, 0, "fit", OUT / "gt" / char) for az in CFG["groups"][group]]
    bounds = (V_gt.min(0), V_gt.max(0))
    base = {"character": char, "group": group, "n_views": len(fit_views), "fit_azimuths": list(CFG["groups"][group])}
    try:
        t0 = time.time()
        (Vh, Fh), (Vc, Fc), vox, cst = build_coarse(fit_views, bounds)
        t_coarse = time.time() - t0
    except Exception as e:
        err = _record_error(f"{char}/{group}/coarse", e)
        for m in todo:
            _save_case(char, group, m, {**base, "method": m, "status": "error", "error": err})
        return

    def finish(m, V, F, info):
        res = {**base, "method": m, "status": "ok", **cst, **mesh_metrics(V, F, gt_pts, fit_views, hold, gt_tree),
               "seconds": float(info.get("seconds", 0.0)), "info": info}
        _save_case(char, group, m, res)
        if CFG["save_meshes"]:
            cr.save_ply(_case_path(char, group, m).with_suffix(".ply"), V, F)
        log(f"  {char[:28]:28s} {group} {m:10s} fit IoU {res['fit_iou']:.4f} | holdout IoU {res['holdout_iou']:.4f} | "
            f"chamfer {res['chamfer']:.4f} | phantom {res['phantom_frac']:.3f} | {res['seconds']:.0f}s")

    for m in todo:
        try:
            if m == "hull":
                finish(m, Vh, Fh, {"seconds": t_coarse})
            elif m == "coarse":
                finish(m, Vc, Fc, {"seconds": t_coarse})
            elif m == "mitsuba":
                views = [copy.copy(v) for v in fit_views]
                finish(m, *fit_mitsuba(Vc, Fc, views, vox, OUT / "work" / f"{char}_{group}", bounds))
            elif m == "nvdiffrast":
                finish(m, *fit_nvdiffrast(Vc, Fc, fit_views, vox))
        except Exception as e:
            _save_case(char, group, m, {**base, "method": m, "status": "error", "error": _record_error(f"{char}/{group}/{m}", e)})
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass


def _save_case(char, group, method, res):
    p = _case_path(char, group, method)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    tmp.replace(p)


def _load_gt(c):
    import numpy as np
    from scipy.spatial import cKDTree
    import conr_data as cd
    V, F, _ = cd.load_model(c["path"])
    p = OUT / "gt" / c["name"] / "exterior_points.npy"
    if p.exists():
        pts = np.load(p)
    else:
        pts = gt_exterior_points(V, F, CFG["metrics"]["gt_points"]).astype(np.float32)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.save(p, pts)
    hold = [_make_view(V, F, az, el, "holdout", OUT / "gt" / c["name"]) for az, el in CFG["holdout"]]
    return V, F, pts, cKDTree(pts), hold


def run():
    """跑完所有 (角色 × 视角组 × 方法)。可中断后重跑：已有结果的算例会跳过。"""
    sel = json.loads((OUT / "selected.json").read_text(encoding="utf-8"))
    if not any(STATE.get(m) for m in CFG["methods"]):
        preflight()
    n, t0, done = len(sel) * len(CFG["groups"]), time.time(), 0
    for c in sel:
        try:
            gt = _load_gt(c)
        except Exception as e:
            _record_error(f"{c['name']}/ground truth", e)
            continue
        for g in CFG["groups"]:
            t1 = time.time()
            run_case(c["name"], g, gt)
            done += 1
            if time.time() - t1 > 1:
                el = time.time() - t0
                log(f"[{done}/{n}] 已用 {el / 60:.1f} 分钟，按当前速度还需约 {el / done * (n - done) / 60:.1f} 分钟")
    log("全部算例完成")


# --------------------------------------------------------------------------------------
# 6. 汇总
# --------------------------------------------------------------------------------------
KEYS = ["fit_iou", "holdout_iou", "holdout_iou_min", "holdout_contour_px", "chamfer", "accuracy", "completeness",
        "phantom_frac", "missing_frac", "components", "seconds"]


def collect():
    rows = []
    for p in sorted((OUT / "cases").glob("*/*/*.json")):
        rows.append(json.loads(p.read_text(encoding="utf-8")))
    return rows


def summarize():
    """results.csv、summary.md、summary_bars.png、每个角色的 gallery / slices 图、loss_curves.png。"""
    import csv
    import numpy as np
    rows = collect()
    if not rows:
        log("没有结果可汇总"); return None
    cols = ["character", "group", "n_views", "method", "status"] + KEYS + ["hull_voxels", "vertices", "faces", "error"]
    with open(OUT / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    ok = [r for r in rows if r["status"] == "ok"]
    bad = [r for r in rows if r["status"] != "ok"]
    groups = list(CFG["groups"])
    methods = [m for m in METHOD_ORDER if any(r["method"] == m for r in ok)]
    agg = {}
    for g in groups:
        for m in methods:
            sel = [r for r in ok if r["group"] == g and r["method"] == m]
            if sel:
                agg[(g, m)] = {k: float(np.mean([r[k] for r in sel])) for k in KEYS} | {
                    "n": len(sel), "holdout_iou_worst": float(np.min([r["holdout_iou"] for r in sel])),
                    "phantom_worst": float(np.max([r["phantom_frac"] for r in sel]))}
    L = ["# CoNR experiment summary", "",
         f"characters: {len({r['character'] for r in rows})} | cases ok: {len(ok)} | failed: {len(bad)}",
         f"mitsuba: {json.dumps(STATE.get('mitsuba'), ensure_ascii=False, default=str)[:300]}",
         f"nvdiffrast: {json.dumps(STATE.get('nvdiffrast'), ensure_ascii=False, default=str)[:300]}", "",
         "Lengths are in units of character height. Mean over characters; `worst` = worst character.", "",
         "| group | views | method | n | fit IoU | holdout IoU | worst | contour px | chamfer | phantom | worst | missing | parts | seconds |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for g in groups:
        for m in methods:
            a = agg.get((g, m))
            if a:
                L.append(f"| {g} | {len(CFG['groups'][g])} | {m} | {a['n']} | {a['fit_iou']:.4f} | {a['holdout_iou']:.4f} | {a['holdout_iou_worst']:.4f} | "
                         f"{a['holdout_contour_px']:.2f} | {a['chamfer']:.4f} | {a['phantom_frac']:.3f} | {a['phantom_worst']:.3f} | "
                         f"{a['missing_frac']:.3f} | {a['components']:.1f} | {a['seconds']:.1f} |")
    if bad:
        L += ["", "## failed cases", ""] + [f"- {r['character']} / {r['group']} / {r['method']}: {r.get('error', '')[:200]}" for r in bad]
    (OUT / "summary.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    try:
        _summary_figure(agg, groups, methods)
        _loss_figure(ok)
        order = [c["name"] for c in json.loads((OUT / "selected.json").read_text(encoding="utf-8"))]
        for j, c in enumerate(order):                      # 编号与 candidates.png / characters_index.txt 一致
            if any(r["character"] == c for r in ok):
                _gallery(c, j, groups, methods)
    except Exception as e:
        _record_error("summarize/figures", e)
    return agg


def _summary_figure(agg, groups, methods):
    import numpy as np
    import matplotlib.pyplot as plt
    panels = [("holdout_iou", "holdout IoU (higher is better)"), ("chamfer", "chamfer distance / height (lower is better)"),
              ("phantom_frac", "phantom surface fraction (lower is better)"), ("seconds", "seconds per case")]
    colors = {"hull": "#9aa0a6", "coarse": "#5f6b7a", "mitsuba": "#1f77b4", "nvdiffrast": "#d95f02"}
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.8))
    x = np.arange(len(groups))
    w = 0.8 / max(1, len(methods))
    for ax, (k, title) in zip(axes, panels):
        for i, m in enumerate(methods):
            y = [agg.get((g, m), {}).get(k, np.nan) for g in groups]
            ax.bar(x + (i - (len(methods) - 1) / 2) * w, y, w, label=m, color=colors.get(m))
        ax.set_xticks(x); ax.set_xticklabels([f"{g}\n{len(CFG['groups'][g])} views" for g in groups], fontsize=8)
        ax.set_title(title, fontsize=9); ax.grid(axis="y", alpha=0.3)
        if k == "holdout_iou":
            vals = [agg[a][k] for a in agg]
            ax.set_ylim(max(0.0, min(vals) - 0.05), 1.0)
        if k == "seconds":
            ax.set_yscale("log")
    axes[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "summary_bars.png", dpi=120); plt.show()


def _loss_figure(ok):
    import matplotlib.pyplot as plt
    chars = sorted({r["character"] for r in ok})
    if not chars:
        return
    order = [x["name"] for x in json.loads((OUT / "selected.json").read_text(encoding="utf-8"))]
    c = next((x for x in order if x in chars), chars[0])
    groups = list(CFG["groups"])
    fig, axes = plt.subplots(1, len(groups), figsize=(3.4 * len(groups), 3.2), squeeze=False)
    for ax, g in zip(axes[0], groups):
        for m, col in (("mitsuba", "#1f77b4"), ("nvdiffrast", "#d95f02")):
            r = next((r for r in ok if r["character"] == c and r["group"] == g and r["method"] == m), None)
            h = (r or {}).get("info", {}).get("history") or []
            if h:
                ax.plot([x["step"] for x in h], [x["total"] for x in h], color=col, lw=1, label=m)
        ax.set_title(f"group {g}: training loss", fontsize=9); ax.set_xlabel("step"); ax.set_yscale("log"); ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=8)
    fig.suptitle("character #0", fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "loss_curves.png", dpi=110); plt.show()


def _gallery(char, j, groups, methods):
    """每个角色两张图：留出视角下 重建(红) 与 真值(绿) 的叠加（重合处为黄）；以及水平截面（看有没有多出来的柱子）。"""
    import numpy as np
    import matplotlib.pyplot as plt
    import charrecon as cr
    import conr_data as cd
    sel = {c["name"]: c for c in json.loads((OUT / "selected.json").read_text(encoding="utf-8"))}
    if char not in sel:
        return
    V_gt, F_gt, gt_pts, _, hold = _load_gt(sel[char])
    hv = [hold[0], hold[min(5, len(hold) - 1)]]
    meshes = {}
    for g in groups:
        for m in methods:
            p = _case_path(char, g, m).with_suffix(".ply")
            if p.exists():
                meshes[(g, m)] = cr.load_ply(p)
    if not meshes:
        return
    fig, axes = plt.subplots(len(groups), len(methods) * len(hv), figsize=(2.0 * len(methods) * len(hv), 2.2 * len(groups)), squeeze=False)
    for a in axes.ravel():
        a.set_xticks([]); a.set_yticks([])
    for i, g in enumerate(groups):
        for k, m in enumerate(methods):
            for q, v in enumerate(hv):
                ax = axes[i, k * len(hv) + q]
                if (g, m) not in meshes:
                    continue
                pred = cd.raster_mask(*meshes[(g, m)], v.camera, 2) > 0.5
                ref = v.mask > 0.5
                im = np.ones(ref.shape + (3,))
                im[ref & pred] = (0.85, 0.80, 0.35); im[pred & ~ref] = (0.85, 0.20, 0.15); im[ref & ~pred] = (0.15, 0.60, 0.25)
                ax.imshow(im)
                ax.set_title(f"{g} {m}\n{v.id} IoU {cr.mask_iou(pred, ref):.3f}", fontsize=6)
    fig.suptitle(f"#{j} held-out views: red = reconstruction only, green = ground truth only", fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / f"gallery_{j}.png", dpi=110); plt.close(fig)

    ys = [0.15, 0.30, 0.45, 0.60]
    best = [m for m in ("nvdiffrast", "mitsuba", "coarse", "hull") if any((g, m) in meshes for g in groups)][0]
    import trimesh
    dense = {g: np.asarray(trimesh.sample.sample_surface(trimesh.Trimesh(*meshes[(g, best)], process=False), 400000, seed=0)[0])
             for g in groups if (g, best) in meshes}
    allp = np.concatenate([gt_pts] + list(dense.values()))
    xl = (allp[:, 0].min() - 0.02, allp[:, 0].max() + 0.02); zl = (allp[:, 2].min() - 0.02, allp[:, 2].max() + 0.02)
    fig, axes = plt.subplots(len(ys), len(groups), figsize=(2.6 * len(groups), 1.6 * len(ys)), squeeze=False)
    for i, y in enumerate(ys):
        s = gt_pts[np.abs(gt_pts[:, 1] - y) < 0.004]
        for k, g in enumerate(groups):
            ax = axes[i, k]
            ax.scatter(s[:, 0], s[:, 2], s=0.4, color="#2e9e4f")
            if (g, best) in meshes:
                Vm = dense[g]
                t = Vm[np.abs(Vm[:, 1] - y) < 0.004]
                ax.scatter(t[:, 0], t[:, 2], s=0.4, color="#d62728")
            ax.set_xlim(xl); ax.set_ylim(zl)
            ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"group {g}, y={y}", fontsize=7)
    fig.suptitle(f"#{j} horizontal slices (x right, z = front up): green = ground truth surface, red = {best}", fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / f"slices_{j}.png", dpi=110); plt.close(fig)


def pack_results():
    """把需要回传的结果打成一个 zip：表格、汇总、图、日志、每个算例的 JSON。不含模型文件和网格。"""
    z = OUT / "conr_results.zip"
    keep = [p for p in OUT.rglob("*") if p.is_file() and p != z and p.suffix in (".json", ".csv", ".md", ".png", ".txt")
            and "work" not in p.relative_to(OUT).parts]
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for p in keep:
            f.write(p, p.relative_to(OUT))
    log(f"结果已打包: {z}（{z.stat().st_size / 2 ** 20:.1f} MiB，{len(keep)} 个文件）")
    return str(z)


def run_all(config=None):
    if config is not None or CFG is None:
        configure(config)
    preflight()
    prepare_data()
    run()
    summarize()
    return pack_results()


if __name__ == "__main__":
    run_all(sys.argv[1] if len(sys.argv) > 1 else None)
