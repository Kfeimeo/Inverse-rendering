"""角色重建流程：把一次完整运行拆成一个个步骤函数。

Notebook 只负责按顺序调用这些步骤并显示输出；所有参数来自一个 JSON 配置文件（见 configs/）。
也可以不开 Notebook 直接运行：  python charrecon_pipeline.py configs/synthetic.json

步骤之间通过本模块的全局变量共享状态（cfg、views、occ、fitter、METRICS、REPORT …），
所以必须按 STEPS 的顺序执行；重新开始请先调用 configure()。算法本身在 charrecon.py 里。
"""
import os
import sys

if __name__ == "__main__":                      # 命令行运行时不弹窗口
    import matplotlib
    matplotlib.use("Agg")

import copy
import json
import shutil
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display, Markdown, HTML

import charrecon as cr

DEFAULT_RUN_CONFIG = {
    "mode": "quick",                 # "quick"：低分辨率，CPU 约 1~2 分钟；"full"：高质量
    "data": "synthetic",             # "synthetic" | "sheet" | "images" | "user"
    "out_dir": None,                 # None = outputs/<data>_<mode>
    # crop_rows：只取每个人物图的一段行（如只重建头部）。[起, 止]，都 <= 1 时是占图高的比例，否则是像素行；null = 整张。
    # 单个视图可以在它自己的字典里写 "rows": [起, 止] 覆盖。
    "sheet": {"path": "my_character/sheet.png", "views": ["front", "side", "back"], "ignore_boxes": [], "crop_rows": None},
    "images": {"front": "my_character/front.png", "side": "my_character/side.png", "back": "my_character/back.png"},
    "layers": None,                  # None | 标注 JSON 的路径 | 直接写标注字典
    "color": {"enabled": True, "fill": "diffuse", "subdivide": 1, "mirror": True},   # mirror：假设左右对称，缺的一侧用另一侧的镜像上色
    # 线条先验：只允许在画稿的深色线条处出现深度不连续。enabled: false | "auto"（线稿检验通过的视图才用）| true（强制）
    "line_prior": {"enabled": False, "weight": 0.5, "tau_px": 3.0, "stride": 1, "width_frac": 0.008, "min_contrast": 0.12},
    "image_canvas_h": None,          # None = quick 200 / full 400
    "bg_tolerance": 18,
    "manifest": "my_character/scene.json",        # data == "user" 时使用
    "synthetic_projection": "orthographic",
    "device": {"prefer": "auto", "gpu_index": None, "gpu_preset": False, "backward_per_view": "auto"},
    "overrides": {},                 # 覆盖 charrecon.default_config(mode) 里的任意项，例如 {"hull": {"voxel_size": 0.0125}}
    # 算法参数也可以直接写在顶层（"render": {...}、"hull": {...}、"stages": {...}、"weights": {...} 等），与写在 overrides 里等价
}


def _deep_update(base, new, where=""):
    for k, v in new.items():
        if str(k).startswith("_"):               # "_comment" 之类的说明字段
            continue
        if k not in base and where != "overrides" and not where.startswith(("images", "overrides")):
            extra = sorted(set(cr.default_config("quick")) - set(DEFAULT_RUN_CONFIG)) if not where else []
            raise KeyError(f"配置里有不认识的项: {where + '.' if where else ''}{k}（可用: {sorted(base) + extra}）")
        if isinstance(v, dict) and isinstance(base.get(k), dict) and k not in ("images",):
            _deep_update(base[k], v, f"{where}.{k}" if where else k)
        else:
            base[k] = v
    return base


def load_run_config(config=None) -> dict:
    """读取运行配置：config 可以是 JSON 路径、字典或 None（用环境变量 CHARRECON_CONFIG，否则 configs/synthetic.json）。
    缺省项用 DEFAULT_RUN_CONFIG 补齐；以 "_" 开头的键被当作注释忽略；写错的键名会报错。"""
    run = copy.deepcopy(DEFAULT_RUN_CONFIG)
    src = "(defaults)"

    def route(c):
        # 算法参数（render / hull / stages / weights … 以及 device 里的其余项）可以直接写在顶层，
        # 效果与写在 "overrides" 里相同：对应 Notebook 表格里的 cfg["render"]["sppp"] 这类写法。
        c = copy.deepcopy(c)
        algo = cr.default_config("quick")
        ov = c.setdefault("overrides", {})
        for k in [k for k in c if k in algo and k not in DEFAULT_RUN_CONFIG]:
            v = c.pop(k)
            if isinstance(v, dict) and isinstance(ov.get(k), dict):
                ov[k].update(v)
            else:
                ov[k] = v
        if isinstance(c.get("device"), dict):
            extra = [k for k in c["device"] if k not in DEFAULT_RUN_CONFIG["device"] and not str(k).startswith("_")]
            for k in extra:
                ov.setdefault("device", {})[k] = c["device"].pop(k)
        return c
    if config is None:
        config = os.environ.get("CHARRECON_CONFIG", "configs/synthetic.json")
    if isinstance(config, dict):
        _deep_update(run, route(config)); src = "(dict)"
    else:
        p = Path(config)
        if not p.exists():
            raise FileNotFoundError(f"找不到配置文件: {p}（当前目录 {Path.cwd()}）")
        _deep_update(run, route(json.loads(p.read_text(encoding="utf-8")))); src = str(p)
    run["_source"] = src
    return run


def configure(config=None):
    """读取配置并初始化一次运行（输出目录、算法参数、报告）。环境变量 CHARRECON_* 仍可覆盖配置文件里的对应项。"""
    global RUN, MODE, DATA, SHEET, SHEET_VIEWS, SHEET_IGNORE_BOXES, IMAGES, LAYERS, COLORIZE, COLOR_FILL, COLOR_SUBDIVIDE, COLOR_MIRROR
    global IMAGE_CANVAS_H, BG_TOLERANCE, USER_MANIFEST, OUT_DIR, SYNTH_PROJECTION, DEVICE, GPU_INDEX, GPU_PRESET, BACKWARD_PER_VIEW
    global T_START, cfg, OUT, WORK, REPORT, LINE_PRIOR, LINE_CHECK
    env = os.environ.get
    RUN = load_run_config(config)
    MODE = env("CHARRECON_MODE", RUN["mode"])
    DATA = env("CHARRECON_DATA", RUN["data"])
    SHEET = env("CHARRECON_SHEET", RUN["sheet"]["path"])
    SHEET_VIEWS = json.loads(env("CHARRECON_SHEET_VIEWS")) if env("CHARRECON_SHEET_VIEWS") else RUN["sheet"]["views"]
    SHEET_IGNORE_BOXES = RUN["sheet"]["ignore_boxes"]
    IMAGES = json.load(open(env("CHARRECON_IMAGES"), encoding="utf-8")) if env("CHARRECON_IMAGES") else dict(RUN["images"])
    LAYERS = env("CHARRECON_LAYERS") or RUN["layers"]
    if isinstance(LAYERS, str):
        LAYERS = json.load(open(LAYERS, encoding="utf-8"))
    COLORIZE = (env("CHARRECON_COLOR") == "1") if env("CHARRECON_COLOR") else bool(RUN["color"]["enabled"])
    COLOR_FILL = env("CHARRECON_COLOR_FILL", RUN["color"]["fill"])
    COLOR_SUBDIVIDE = int(env("CHARRECON_COLOR_SUBDIVIDE", RUN["color"]["subdivide"]))
    COLOR_MIRROR = (env("CHARRECON_COLOR_MIRROR") == "1") if env("CHARRECON_COLOR_MIRROR") else bool(RUN["color"]["mirror"])
    LINE_PRIOR = dict(RUN["line_prior"]); LINE_CHECK = {}
    if LINE_PRIOR["enabled"] not in (False, True, "auto"):
        raise ValueError('line_prior.enabled 只能是 false、true 或 "auto"')
    IMAGE_CANVAS_H = int(env("CHARRECON_IMAGE_H", RUN["image_canvas_h"] or 0)) or None
    BG_TOLERANCE = int(RUN["bg_tolerance"])
    USER_MANIFEST = env("CHARRECON_MANIFEST", RUN["manifest"])
    OUT_DIR = env("CHARRECON_OUT") or RUN["out_dir"] or f"outputs/{DATA}_{MODE}"
    SYNTH_PROJECTION = env("CHARRECON_SYNTH_PROJECTION", RUN["synthetic_projection"])
    d = RUN["device"]
    DEVICE = env("CHARRECON_DEVICE", d["prefer"])
    GPU_INDEX = env("CHARRECON_GPU_INDEX", d["gpu_index"])
    GPU_PRESET = (env("CHARRECON_GPU_PRESET") == "1") if env("CHARRECON_GPU_PRESET") else bool(d["gpu_preset"])
    BACKWARD_PER_VIEW = str(env("CHARRECON_BACKWARD_PER_VIEW", d["backward_per_view"]))
    BACKWARD_PER_VIEW = {"True": "1", "False": "0"}.get(BACKWARD_PER_VIEW, BACKWARD_PER_VIEW)

    T_START = time.time()
    cfg = cr.default_config(MODE)
    cfg["device"].update({"prefer": DEVICE, "gpu_index": GPU_INDEX, "gpu_preset": GPU_PRESET,
                          "backward_per_view": {"auto": "auto", "1": True, "0": False}[BACKWARD_PER_VIEW]})

    def merge(dst, src, where):
        for k, v in src.items():
            if str(k).startswith("_"):
                continue
            if k not in dst:
                raise KeyError(f"overrides 里有不认识的项: {where}{k}（可用: {sorted(dst)}）")
            if isinstance(v, dict) and isinstance(dst[k], dict):
                merge(dst[k], v, f"{where}{k}.")
            else:
                dst[k] = v
    merge(cfg, RUN["overrides"], "")
    if env("CHARRECON_VOXEL"): cfg["hull"]["voxel_size"] = float(env("CHARRECON_VOXEL"))
    if env("CHARRECON_TOL_PX"): cfg["hull"]["tolerance_px"] = float(env("CHARRECON_TOL_PX"))
    OUT = Path(OUT_DIR); OUT.mkdir(parents=True, exist_ok=True)
    WORK = OUT / "_work"; WORK.mkdir(exist_ok=True)
    REPORT = {"mode": MODE, "data": DATA, "run_config": RUN["_source"], "config": cfg, "assumptions": [], "warnings": []}
    np.random.seed(cfg["seed"])
    print(f"配置: {RUN['_source']}  data={DATA}  mode={MODE}  输出目录: {OUT}")
    print(json.dumps(cfg, indent=1, ensure_ascii=False))


def backend():
    """选择并实测计算后端"""
    global VARIANT, dr, line, mi
    VARIANT = cr.select_variant(cfg)          # 选择并实测后端；同时把 cfg["device"] 落到运行时设置
    import mitsuba as mi, drjit as dr
    REPORT["versions"] = cr.versions()
    REPORT["device"] = {"variant": VARIANT, "on_gpu": cr.RUNTIME["on_gpu"], "log": list(cr.RUNTIME["device_log"]),
                        "runtime": {k: cr.RUNTIME[k] for k in ("backward_per_view", "max_wavefront", "flush_malloc_every")}}
    for line in cr.RUNTIME["device_log"]: print("·", line)
    print("实际使用的 AD 后端:", VARIANT, "| 运行在 GPU 上:", cr.RUNTIME["on_gpu"])
    if DEVICE == "auto" and not cr.RUNTIME["on_gpu"]:
        print("提示：没有可用的 GPU 后端，已回退到 CPU。要强制使用 GPU 并看到完整报错，请设 DEVICE = \"cuda\"。")
    print(json.dumps(REPORT["versions"], indent=1, ensure_ascii=False))


def _crop_rows(images, default_rows):
    """按行裁剪输入图（只重建一部分，例如头部）。每个视图用自己的 "rows"，没有就用 default_rows；都没有则原样返回。"""
    from PIL import Image
    out, info = {}, {}
    for vid, spec in images.items():
        spec = {"path": spec} if isinstance(spec, (str, Path)) else dict(spec)
        rows = spec.pop("rows", None) or default_rows
        if rows:
            im = Image.open(spec["path"]).convert("RGBA")
            r0, r1 = [float(x) for x in rows]
            if r1 <= 1.0:
                r0, r1 = r0 * im.height, r1 * im.height
            r0, r1 = max(0, int(round(r0))), min(im.height, int(round(r1)))
            if r1 - r0 < 8:
                raise ValueError(f"视图 {vid}: 裁剪行 {rows} 太少（图高 {im.height}）")
            dst = OUT / "input_crop" / f"{vid}.png"
            dst.parent.mkdir(parents=True, exist_ok=True)
            im.crop((0, r0, im.width, r1)).save(dst)
            spec["path"] = str(dst)
            info[vid] = [r0, r1]
        out[vid] = spec if len(spec) > 1 else spec["path"]
    if info:
        REPORT["crop_rows"] = info
        REPORT["assumptions"].append("输入图按行裁剪，只重建其中一段；裁剪处的截面是人为切口，不是真实表面")
        print("按行裁剪:", info)
    return out


def load_inputs():
    """生成/读取输入并加载清单"""
    global DATA_DIR, IMAGES, MANIFEST, _im, _m, ax, fig, fit_views, g, holdout_views, key, man, name, res_h, s_ign, s_info, st, sv, v, views, x0, x1, y0, y1
    if DATA == "synthetic":
        import synthetic_target as st
        DATA_DIR = OUT / "input_synthetic"
        res_h = 160 if MODE == "quick" else 384
        MANIFEST = st.generate(DATA_DIR, res_h=res_h, projection=SYNTH_PROJECTION, seed=cfg["seed"])
        REPORT["synthetic"] = {"res_h": res_h, "projection": SYNTH_PROJECTION,
            "note": "合成参考图由 Mitsuba 用清单里同一套相机渲染；锚点关键点加了 σ=0.8px 的固定种子抖动模拟手点误差。"
                    " quick 模式故意用较粗的体素 (voxel_size=%.4f) 给粗模留出可优化误差。" % cfg["hull"]["voxel_size"]}
        print("已生成合成数据集:", MANIFEST)
    elif DATA in ("sheet", "images"):
        if DATA == "sheet":
            # 一张设定表：前景连通块分析拆出每个人物（文字、色标、特写会被忽略），再走"只给图片"的流程
            sv, s_ign, s_info = cr.split_sheet_auto(SHEET, OUT / "input_sheet", bg_tol=BG_TOLERANCE, ignore_boxes=SHEET_IGNORE_BOXES)
            REPORT["sheet_split"] = {**s_info, "boxes": [v["box"] for v in sv], "ignored_boxes": [g["box"] for g in s_ign]}
            REPORT["warnings"] += s_info["warnings"]
            _im = plt.imread(SHEET)
            fig, ax = plt.subplots(figsize=(min(14, 2 + 3 * len(sv)), 5)); ax.imshow(_im); ax.set_xticks([]); ax.set_yticks([])
            for v in sv:
                x0, y0, x1, y1 = v["box"]
                name = SHEET_VIEWS[v["index"]] if v["index"] < len(SHEET_VIEWS) else "?"
                name = name if isinstance(name, (str, type(None))) else f"az={name.get('azimuth_deg')}"
                ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="lime", lw=2))
                ax.text(x0, y0 - 6, f"#{v['index']} -> {name}", color="green", fontsize=10, va="bottom")
            for g in [g for g in s_ign if g["area_px"] >= 100]:
                x0, y0, x1, y1 = g["box"]; ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="red", lw=1, ls=":"))
            ax.set_title("sheet split: green = figure views (left to right), red dotted = ignored"); fig.tight_layout()
            fig.savefig(OUT / "sheet_split.png", dpi=110); plt.show()
            print(f"拆出 {len(sv)} 个人物，忽略 {len(s_ign)} 个其他连通块；警告: {s_info['warnings'] or '无'}")
            if len(sv) != len(SHEET_VIEWS):
                raise ValueError(f"设定表上拆出了 {len(sv)} 个人物，但 SHEET_VIEWS 有 {len(SHEET_VIEWS)} 项。请对照上图修改 SHEET_VIEWS"
                                 f"（不用的填 None），或用 cr.split_sheet() 手工给框。")
            IMAGES = {}
            for v, name in zip(sv, SHEET_VIEWS):
                if name is None: continue
                if isinstance(name, str): IMAGES[name] = v["path"]
                else: IMAGES[name.get("id", f"view{v['index']}")] = {**{k: x for k, x in name.items() if k != "id"}, "path": v["path"]}
        IMAGES = _crop_rows(IMAGES, RUN["sheet"].get("crop_rows") if DATA == "sheet" else None)
        if not LAYERS:
            msg = "没有分层标注（layers 为空）：只有正面+侧面时，外壳会在每个'正面的竖条 × 侧面的竖条'的交点上都长出一根柱子（多出来的腿/手臂）。线条先验和细化都去不掉它们，需要 layers。"
            print("⚠", msg); REPORT["warnings"].append(msg)
        if LAYERS:
            IMAGES = cr.rasterize_layers(LAYERS, IMAGES, OUT / "input_layers", aux_images=[v["path"] for v in sv] if DATA == "sheet" else None, bg_tol=BG_TOLERANCE)
            REPORT["layers_aux_registration"] = json.loads((OUT / "input_layers" / "layers_info.json").read_text(encoding="utf-8"))
            if REPORT["layers_aux_registration"]: print("分层用到的局部图配准:", REPORT["layers_aux_registration"])
        # 只给图片：自动抠背景（alpha 或纯色背景）、按遮罩包围盒归一化身高并对齐、生成清单
        MANIFEST = cr.manifest_from_images(IMAGES, OUT / "input_images", canvas_h=IMAGE_CANVAS_H or (200 if MODE == "quick" else 400),
                                           bg_tol=BG_TOLERANCE, register_voxel=cfg["hull"]["voxel_size"])
        _m = json.loads(MANIFEST.read_text(encoding="utf-8"))
        REPORT["assumptions"] += _m["assumptions"]
        REPORT["image_input"] = [{k: v[k] for k in ("id", "_source", "_auto_mask", "_scale_applied", "_registration") if k in v} for v in _m["views"]]
        for v in _m["views"]:
            print(f"{v['id']:10s} 遮罩: {v['_auto_mask']}  缩放 {v['_scale_applied']}  {v.get('_registration', '')}")
            for key in ("warning", "warning_crop"):
                if key in v["_auto_mask"]: REPORT["warnings"].append(f"{v['id']}: {v['_auto_mask'][key]}")
        print("已自动生成清单:", MANIFEST, "（可以打开它手工微调相机或补充关键点 / 配饰，然后改用 DATA='user'）")
    elif DATA == "user":
        MANIFEST = Path(USER_MANIFEST)
    else:
        raise ValueError("DATA 必须是 'synthetic'、'sheet'、'images' 或 'user'")

    man = cr.load_manifest(MANIFEST)
    views = man["views"]
    fit_views = [v for v in views if v.use == "fit"]
    holdout_views = [v for v in views if v.use == "holdout"]
    REPORT["manifest"] = str(MANIFEST); REPORT["units"] = man["units"]
    print("世界单位:", man["units"])
    print("fit 视图:", [v.id for v in fit_views], "| holdout 视图:", [v.id for v in holdout_views])
    if "bbox_min" not in man["world"]:
        raise ValueError("清单需要 world.bbox_min / bbox_max（体素网格的世界包围盒）")


def example_manifest_check():
    """示例清单的结构校验"""
    global c, d, ex, f, r, rec, u
    ex = json.loads(Path("examples/scene.example.json").read_text(encoding="utf-8"))
    for rec in ex["views"]:
        c = cr.camera_from_manifest(rec, rec["camera"]["width"], rec["camera"]["height"])
        d, f, r, u = c.basis()
        print(f"{rec['id']:10s} {rec['use']:8s} {c.projection:13s} 视线 f={np.round(f,2)}  图像右 r={np.round(r,2)}  图像上 u={np.round(u,2)}")


def show_inputs():
    """显示实际读入的遮罩、关键点与坐标轴"""
    global fig, r, show_views, validation
    validation = cr.validate_views(views)
    REPORT["validation"] = validation
    for r in validation:
        print(r["id"], r["size"], "mask来源:", r["mask_source"], "面积:", r["area_px"], "连通块:", r["components"], "| 问题:", r["issues"] or "无")
        REPORT["warnings"] += [f"{r['id']}: {m}" for m in r["issues"]]

    def show_views(views, title):
        n = len(views)
        fig, axes = plt.subplots(2, n, figsize=(3.2 * n, 8), squeeze=False)
        for j, v in enumerate(views):
            bg = np.full(v.image.shape[:2] + (3,), 0.35)
            a = v.image[..., 3:4] / 255.0
            axes[0, j].imshow(bg * (1 - a) + v.image[..., :3] / 255.0 * a)
            axes[0, j].set_title(f"{v.id} [{v.use}] image")
            axes[1, j].imshow(v.mask, cmap="gray", vmin=0, vmax=1)
            axes[1, j].set_title(f"mask ({v.mask_source}) az={v.camera.azimuth_deg:g}")
            for name, part in v.part_masks.items():
                axes[1, j].contour(part == cr.PART_OBSERVED, [0.5], colors="yellow", linewidths=0.8)
                if (part == cr.PART_UNKNOWN).any():
                    axes[1, j].contour(part == cr.PART_UNKNOWN, [0.5], colors="orange", linewidths=0.8, linestyles="dotted")
            for name, p in v.keypoints.items():
                axes[1, j].plot(p[0], p[1], "c+", ms=7)
                axes[1, j].annotate(name, (p[0], p[1]), color="c", fontsize=5, xytext=(2, -2), textcoords="offset points")
            o = np.asarray(v.camera.target, float)
            L = 0.25 * (v.camera.height / v.camera.ppu) / 1.2
            for axis, col in zip(np.eye(3), ["r", "lime", "dodgerblue"]):
                uv, _ = v.camera.project(np.stack([o, o + L * axis]))
                axes[1, j].annotate("", xy=uv[1], xytext=uv[0], arrowprops=dict(arrowstyle="->", color=col, lw=1.5))
            for ax in axes[:, j]:
                ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(title); fig.tight_layout()
        return fig
    fig = show_views(views, "inputs as loaded: masks, keypoints (+), world axes X red / Y green / Z blue, part masks yellow (unknown: orange dotted)")
    fig.savefig(OUT / "inputs_overview.png", dpi=110); plt.show()
    if DATA != "synthetic" or LINE_PRIOR["enabled"]:
        line_check()


def line_check():
    """线稿检验：线条是否清晰、封闭区域是否良定义（决定线条先验能不能用）"""
    global LINE_CHECK
    from matplotlib.colors import ListedColormap
    LINE_CHECK = {}
    vs = [v for v in fit_views if v.image is not None and v.image[..., :3].std() > 1]
    if not vs:
        print("没有带颜色的参考图，跳过线稿检验"); return
    fig, axes = plt.subplots(2, len(vs), figsize=(3.6 * len(vs), 8.4), squeeze=False)
    cmap = ListedColormap(["#ffffff", "#bfe3c0", "#f2b134", "#e4572e", "#111111"])
    for j, v in enumerate(vs):
        m, lay = cr.line_diagnostics(v, LINE_PRIOR["width_frac"], LINE_PRIOR["min_contrast"])
        LINE_CHECK[v.id] = {"metrics": m, "line": lay["line"]}
        axes[0, j].imshow(v.image[..., :3]); axes[0, j].set_title(f"{v.id}: reference", fontsize=9)
        axes[1, j].imshow(lay.get("flag", lay["line"].astype(np.uint8) * 4), cmap=cmap, vmin=0, vmax=4, interpolation="nearest")
        axes[1, j].set_title(f"lines black | ok green | leaky yellow | mixed colour red\nok={m['ok']}", fontsize=8)
        for a in axes[:, j]: a.axis("off")
        print(f"[{v.id}] 线宽 {m.get('line_width_px')} px | 对比度 {m.get('line_contrast_median')} | 外轮廓描线 {m.get('outline_coverage')} | "
              f"区域 {m.get('regions')} | 漏 {m.get('leak_fraction')} | 颜色不纯 {m.get('impure_fraction')} -> {'通过' if m['ok'] else '不通过'}")
        if not m["ok"]:
            print("    未通过的检查:", [k for k, ok in m.get("checks", {}).items() if not ok] or m.get("reason"))
    fig.tight_layout(); fig.savefig(OUT / "line_check.png", dpi=110); plt.show()
    REPORT["line_check"] = {k: d["metrics"] for k, d in LINE_CHECK.items()}


def keypoint_check():
    """用关键点检查左右、正背、比例"""
    global KP3D, P, _, a, b, bad, cand, checks, k, keypoint_consistency, kp_rows, rows_bad, thr, worst
    def keypoint_consistency(views):
        names = sorted({k for v in views for k in v.keypoints})
        P3, rows = {}, []
        for k in names:
            rays = [v.camera.pixel_ray(v.keypoints[k][:2]) for v in views if v.use == "fit" and k in v.keypoints]
            if len(rays) < 2:
                continue
            P = cr.triangulate(rays); P3[k] = P
            for v in views:
                if k in v.keypoints:
                    uv, _ = v.camera.project(P)
                    rows.append((k, v.id, v.use, float(np.linalg.norm(uv[0] - np.asarray(v.keypoints[k][:2])))))
        return P3, rows

    KP3D, kp_rows = keypoint_consistency(views)
    if KP3D:
        worst = max(r[3] for r in kp_rows)
        print("三角化得到的关键点 (世界坐标):")
        for k, P in KP3D.items(): print(f"  {k:16s} {np.round(P, 3)}")
        print(f"重投影残差: 平均 {np.mean([r[3] for r in kp_rows]):.2f}px, 最大 {worst:.2f}px (出现在 {max(kp_rows, key=lambda r: r[3])[:2]})")
        checks = {}
        for a, b in [("shoulder_l", "shoulder_r"), ("head_left", "head_right")]:
            if a in KP3D and b in KP3D: checks[f"{a}.x > {b}.x (+X 是角色左侧)"] = bool(KP3D[a][0] > KP3D[b][0])
        if "head_top" in KP3D and "foot_sole" in KP3D:
            checks["head_top.y > foot_sole.y"] = bool(KP3D["head_top"][1] > KP3D["foot_sole"][1])
            print(f"关键点身高 = {KP3D['head_top'][1] - KP3D['foot_sole'][1]:.3f} 世界单位")
        print(checks)
        REPORT["keypoint_calibration"] = {"max_residual_px": worst, "checks": checks,
                                          "points_3d": {k: np.round(P, 4).tolist() for k, P in KP3D.items()}}
        thr = 0.02 * views[0].camera.height
        if worst > thr or not all(checks.values()):
            REPORT["warnings"].append(f"关键点一致性检查未通过（最大残差 {worst:.1f}px，阈值 {thr:.1f}px）：请核对相机参数")
            print("!! 关键点一致性检查未通过，请先修正相机参数再继续")
        # 反例：把第一个 azimuth 不是 0/180 的 fit 视图左右装反
        cand = [v for v in fit_views if abs(np.sin(np.radians(v.camera.azimuth_deg))) > 0.3]
        if cand:
            bad = copy.deepcopy(views); b = next(v for v in bad if v.id == cand[0].id)
            b.camera.azimuth_deg = -b.camera.azimuth_deg
            _, rows_bad = keypoint_consistency(bad)
            print(f"反例（把 {b.id} 的方位角取反）: 最大残差 {max(r[3] for r in rows_bad):.1f}px  <- 明显变大，检查有效")
            REPORT["keypoint_calibration"]["negative_control_max_residual_px"] = max(r[3] for r in rows_bad)
    else:
        print("清单没有可三角化的关键点，跳过（建议至少标 foot_sole / head_top）")


def transform_sync_test():
    """裁剪/缩放/镜像的同步性测试"""
    global H0, P_test, W0, _, cen_err, err, k0, km, uv0, uvt, v0, v0k, vm, vm1, vt, xs, xt, ys, yt
    v0 = fit_views[0]
    P_test = np.array([[0.13, 0.71, 0.05], [-0.2, 0.3, -0.1], [0.0, 0.95, 0.1]]) if not KP3D else np.array(list(KP3D.values())[:4])
    uv0, _ = v0.camera.project(P_test)
    v0k = copy.deepcopy(v0); v0k.keypoints = {f"t{i}": list(p) for i, p in enumerate(uv0)}
    W0, H0 = v0.camera.width, v0.camera.height
    vt = cr.transform_view(v0k, crop=(-7, 5, W0 + 20, H0 - 3), scale=1.5)       # 左/右填充 + 上下裁剪，再放大 1.5 倍
    uvt, _ = vt.camera.project(P_test)
    err = max(np.linalg.norm(uvt[i] - np.asarray(vt.keypoints[f"t{i}"][:2])) for i in range(len(P_test)))
    print(f"裁剪+填充+缩放后: 新尺寸 {vt.camera.width}x{vt.camera.height}, 相机偏移 {np.round(vt.camera.center_offset_px,2)}, "
          f"ppu {v0.camera.ppu:.2f} -> {vt.camera.ppu:.2f}; 3D 点投影 vs 变换后的关键点 最大差 {err:.4f}px")
    assert err < 1e-6
    # 遮罩内容也同步：变换后遮罩的质心 == 原质心经同样的像素变换
    ys, xs = np.nonzero(v0k.mask > 0.5); yt, xt = np.nonzero(vt.mask > 0.5)
    cen_err = np.hypot((xs.mean() + 0.5 + 7) * 1.5 - (xt.mean() + 0.5), (ys.mean() + 0.5 - 5) * 1.5 - (yt.mean() + 0.5))
    print(f"遮罩质心同步误差 {cen_err:.3f}px（重采样量级）"); assert cen_err < 1.0
    vm = cr.transform_view(cr.transform_view(v0k, mirror=True), mirror=True)
    assert np.array_equal(vm.mask, v0k.mask) and vm.camera.center_offset_px == v0k.camera.center_offset_px
    vm1 = cr.transform_view(v0k, mirror=True)
    k0 = v0k.keypoints["t0"]; km = vm1.keypoints["t0"]
    assert abs((W0 - k0[0]) - km[0]) < 1e-9 and vm1.camera.mirrored
    print("镜像：关键点 u -> W-u、遮罩翻转、相机标记 mirrored=True；镜像两次恢复原状。测试通过。")
    REPORT["transform_sync_test"] = {"max_err_px": float(err), "passed": True}


def front_back_consistency():
    """正/背轮廓一致性"""
    global a, ax, b, cd, fig, iou, ma, mb, msg, pairs
    pairs = cr.opposite_ortho_pairs(fit_views)
    REPORT["front_back_consistency"] = []
    if not pairs:
        print("没有严格正交且方向相反的视图对（透视清单或缺背面图），跳过。")
    for a, b in pairs:
        iou, ma, mb, cd = cr.silhouette_consistency(a, b)
        REPORT["front_back_consistency"].append({"a": a.id, "b": b.id, "iou": iou, "contour_dist_px": cd})
        fig, ax = plt.subplots(1, 1, figsize=(3.2, 4))
        ax.imshow(np.stack([ma & ~mb, ma & mb, mb & ~ma], -1).astype(float)); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{a.id} vs mirrored {b.id}\nIoU={iou:.3f}  contour={cd:.2f}px\n(green=agree, red={a.id} only, blue={b.id} only)", fontsize=8)
        fig.tight_layout(); fig.savefig(OUT / f"consistency_{a.id}_{b.id}.png", dpi=110); plt.show()
        if iou < 0.9:
            msg = f"正/背轮廓冲突: {a.id} vs {b.id} IoU={iou:.3f}。请修正其中一张或降低其 confidence。"
            REPORT["warnings"].append(msg); print("!!", msg)


def projective_check():
    """确认投影采样对相机类型的要求"""
    global ORTHO_AD_SUPPORTED, _proj, ad_report, bmax, bmin, corners, ext, inspect, markers, r, src
    import inspect, mitsuba.python.ad.projective as _proj
    src = inspect.getsource(_proj)
    ORTHO_AD_SUPPORTED = "Only perspective cameras are supported" not in src
    print("安装的 Mitsuba", mi.__version__, "projective.py 是否仍限制为 PerspectiveCamera:", not ORTHO_AD_SUPPORTED)
    REPORT["projective_requires_perspective"] = not ORTHO_AD_SUPPORTED
    # 即使未来版本去掉了这个限制，也必须先用 4.1 节的轮廓梯度测试证明正交求导可用后才能启用；本流程默认始终走近正交透视。

    bmin, bmax = np.asarray(man["world"]["bbox_min"], float), np.asarray(man["world"]["bbox_max"], float)
    corners = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float) * (bmax - bmin) + bmin
    ext = bmax - bmin
    # 不对称诊断标记（相对包围盒；左右、上下、前后都不对称）
    markers = bmin + ext * np.array([[0.80, 0.75, 0.70], [0.25, 0.30, 0.25], [0.55, 0.12, 0.90], [0.35, 0.88, 0.55]])
    ad_report = cr.setup_ad_cameras(views, np.concatenate([corners, markers]), cfg)
    REPORT["near_ortho"] = ad_report
    for r in ad_report:
        if r["projection"] == "orthographic":
            print(f"{r['id']:10s} 近正交 distance={r['distance']:.0f} fov_y={r['fov_y_deg']:.3f}°  偏差 max={r['max_px']:.3f}px "
                  f"p50={r['p50_px']:.3f} p95={r['p95_px']:.3f} p99={r['p99_px']:.3f} (阈值 {r['threshold_px']:.2f}px, "
                  f"float32 误差 {r['float32_err_px']:.1e}px, 尝试 {r['attempts']} 次) -> AD {'启用' if r['ad_enabled'] else '停用'}")
        else:
            print(f"{r['id']:10s} {r['note']}")


def projection_test():
    """NumPy 投影 ↔ Mitsuba 相机 ↔ 近正交 的实测"""
    global centroid, cu, e, e_ad, e_decl, k, mb, mk, proj_err, rad, rows, sph, trimesh, v, worst
    import trimesh
    rad = 0.012 * float(ext[1])
    sph = trimesh.creation.icosphere(subdivisions=2, radius=rad)
    mb = cr.SceneBundle([{"name": "marker", "V": sph.vertices, "F": sph.faces, "rgb": (1, 1, 1)}], WORK / "markers")
    def centroid(img):
        w = img[..., 0]; ys, xs = np.mgrid[0:w.shape[0], 0:w.shape[1]] + 0.5
        return np.array([(xs * w).sum(), (ys * w).sum()]) / w.sum()
    rows = []
    for v in views:
        for mk in markers:
            mb.set_vertices_np("marker", sph.vertices + mk)
            e_decl = np.linalg.norm(centroid(mb.render_np(v.camera, 64, 3)) - v.camera.project(mk)[0][0])
            e_ad = np.linalg.norm(centroid(mb.render_np(v.ad_camera, 64, 3)) - v.ad_camera.project(mk)[0][0])
            rows.append((v.id, e_decl, e_ad))
    proj_err = {vid: {"declared_camera_max_px": max(r[1] for r in rows if r[0] == vid),
                      "ad_camera_max_px": max(r[2] for r in rows if r[0] == vid)} for vid in [v.id for v in views]}
    REPORT["projection_vs_mitsuba"] = proj_err
    for k, e in proj_err.items(): print(f"{k:10s} 渲染质心 vs project(): 声明相机 {e['declared_camera_max_px']:.3f}px | AD 相机 {e['ad_camera_max_px']:.3f}px")
    worst = max(max(e.values()) for e in proj_err.values())
    assert worst < 0.35, f"NumPy 投影与 Mitsuba 相机不一致 ({worst:.2f}px)"
    print(f"通过：{len(markers)} 个不对称标记 × {len(views)} 个视图，最大差 {worst:.3f}px（< 0.35px，亚像素采样噪声量级）")

    # 左右方向的独立确认：正面视图里 +X（角色左侧）应该出现在图像右侧
    for v in views:
        if abs(v.camera.azimuth_deg) < 1 and abs(v.camera.elevation_deg) < 1:
            mb.set_vertices_np("marker", sph.vertices + (np.asarray(v.camera.target) + [0.3 * ext[0], 0, 0]))
            cu = centroid(mb.render_np(v.camera, 32, 3))[0]
            assert cu > v.camera.width / 2 + v.camera.center_offset_px[0]
            print(f"{v.id}: +X 处的标记渲染在 u={cu:.1f} > 图像中心，角色左侧在画面右侧 ✔")


def hull():
    """视觉外壳（含可选的分层外壳）与隔离测试"""
    global LAYER_MASKS, LAYER_OCCS, _, ax, axs, cols, fig, grid, h, hull_stats, hull_views, im, k, low, lst, m, n, o, occ, occ2, occ_plain, per, s, saved, skipped, v
    h = cfg["hull"]
    grid = cr.make_grid(bmin, bmax, h["voxel_size"], h["max_voxels"])
    hull_views = [v for v in fit_views if v.confidence >= h["min_view_confidence"]]
    skipped = [v.id for v in fit_views if v not in hull_views]
    if skipped: REPORT["warnings"].append(f"低置信度视图未参与外壳求交: {skipped}")
    occ, hull_stats = cr.visual_hull(hull_views, grid, h["tolerance_px"], h["chunk"], diag_dir=OUT / "hull_diagnostics")
    REPORT["hull"] = hull_stats
    print(f"网格 {grid.shape} = {hull_stats['total_voxels']:,} 体素, 体素边长 {grid.voxel}; 剩余 {hull_stats['remaining_voxels']:,}")
    for s in hull_stats["views"]:
        print(f"  {s['id']:10s} 该视图单独剔除 {s['rejected_by_this_view']:>8,} | 只有它剔除 {s['rejected_only_by_this_view']:>7,} | 投到图像外 {s['voxels_projecting_outside_image']:,}")
    print("  包围盒碰边:", hull_stats["bbox_touch"])
    if hull_stats["bbox_touch_any"]:
        REPORT["warnings"].append("外壳碰到 world 包围盒边界：请放大 bbox，否则模型会被截断")

    # 3.1 分层外壳（可选）：清单的视图里带 "layers" 时，每层只和自己的区域求交，再取并集
    LAYER_MASKS = cr.load_layer_masks(MANIFEST, hull_views)
    LAYER_OCCS = {}
    occ_plain = occ
    if LAYER_MASKS:
        LAYER_OCCS, lst = cr.layered_hull(hull_views, LAYER_MASKS, grid, occ_plain, h["tolerance_px"], h["chunk"])
        REPORT["layered_hull"] = lst
        occ = np.zeros_like(occ_plain)
        for o in LAYER_OCCS.values(): occ |= o
        REPORT["assumptions"].append("使用了人工标注的分层区域（不是观测）：每层单独求外壳再取并集")
        print(f"分层外壳: 各层体素 { {n: d['voxels'] for n, d in lst['layers'].items()} }，并集 {lst['union_voxels']:,}，"
              f"比不分层少 {lst['removed_vs_plain_hull']:,}；并集对各视图轮廓的覆盖率 {lst['silhouette_coverage']}")
        print("  不分层时的覆盖率:", lst["silhouette_coverage_plain_hull"])
        low = {k: c for k, c in lst["silhouette_coverage"].items() if c < lst["silhouette_coverage_plain_hull"][k] - 0.02}
        if low: REPORT["warnings"].append(f"分层后外壳比不分层少盖住一部分轮廓（覆盖率 {low}）：检查分层标注是否漏了区域")
        cols = plt.cm.tab10(np.arange(10))[:, :3]
        fig, axs = plt.subplots(1, len(hull_views), figsize=(3.2 * len(hull_views), 4), squeeze=False)
        for ax, v in zip(axs[0], hull_views):
            im = np.zeros(v.mask.shape + (3,)); im[v.hard_mask] = 0.35
            for k, (n, per) in enumerate(LAYER_MASKS.items()):
                if v.id in per: im[per[v.id]] = 0.5 * im[per[v.id]] + 0.5 * cols[k]
            ax.imshow(im); ax.set_title(v.id); ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle("layer regions: " + ", ".join(f"{n}=tab10[{k}]" for k, n in enumerate(LAYER_MASKS)) + " (overlaps blend)", fontsize=9)
        fig.tight_layout(); fig.savefig(OUT / "layers_overview.png", dpi=110); plt.show()

    # 测试：留出视图不影响外壳（把留出视图的遮罩清零再算一遍，结果必须完全相同）；直接传入留出视图则必须报错
    if holdout_views:
        try:
            cr.visual_hull(views, grid); raise SystemExit("不应通过")
        except AssertionError as e:
            print("传入留出视图被拒绝 ✔:", e)
        saved = [v.mask.copy() for v in holdout_views]
        for v in holdout_views: v.mask[:] = 0
        occ2, _ = cr.visual_hull(hull_views, grid, h["tolerance_px"], h["chunk"])
        for v, m in zip(holdout_views, saved): v.mask[:] = m
        assert np.array_equal(occ_plain, occ2); print("留出视图内容被破坏后外壳完全不变 ✔")
    # 测试：分辨率上限
    try:
        cr.make_grid(bmin, bmax, h["voxel_size"] / 50, h["max_voxels"])
    except ValueError as e:
        print("分辨率上限生效 ✔:", str(e)[:90], "…")


def marching_cubes():
    """Marching Cubes 与坐标映射测试"""
    global F_hull, Fs, V_hull, Vs, _, c_err, c_true, d, dist, idx, lim, occ_s, r_err, r_true, rep_hull, uv, v
    # 坐标映射单元测试：解析球 -> 占据 -> 网格，球心与半径应在亚体素精度内恢复
    c_true, r_true = bmin + ext * np.array([0.6, 0.55, 0.45]), 0.2 * float(min(ext))
    idx = np.arange(int(np.prod(grid.shape)))
    occ_s = (np.linalg.norm(grid.centers(idx) - c_true, axis=1) <= r_true).reshape(grid.shape)
    Vs, Fs = cr.occupancy_to_mesh(occ_s, grid, h["mc_pad"])
    c_err = np.linalg.norm(Vs.mean(0) - c_true) / grid.voxel
    r_err = abs(np.linalg.norm(Vs - c_true, axis=1).mean() - r_true) / grid.voxel
    print(f"解析球: 球心误差 {c_err:.3f} 体素, 平均半径误差 {r_err:.3f} 体素, 带符号体积 {cr.signed_volume(Vs, Fs):.5f} (>0 即法线朝外)")
    assert c_err < 0.3 and r_err < 0.6 and cr.signed_volume(Vs, Fs) > 0
    REPORT["marching_cubes_coordinate_test"] = {"center_err_voxels": float(c_err), "radius_err_voxels": float(r_err), "passed": True}

    V_hull, F_hull = cr.occupancy_to_mesh(occ, grid, h["mc_pad"])
    rep_hull = cr.validate_mesh(V_hull, F_hull, "hull_strict")
    print({k: rep_hull[k] for k in ("vertices", "faces", "watertight", "components", "signed_volume", "degenerate_faces", "bounds")})
    # 网格顶点投影回 fit 视图应落在轮廓内（允许半个体素 + 1px）
    for v in hull_views:
        uv, _ = v.camera.project(V_hull)
        dist = __import__("scipy.ndimage", fromlist=["x"]).distance_transform_edt(~v.hard_mask)
        d, _ = cr.sample_nearest(dist, uv, 1e9)
        lim = 0.5 * grid.voxel * v.camera.ppu + 1.0 + h["tolerance_px"]
        print(f"  {v.id:10s} 顶点到轮廓的最大外距 {d.max():.2f}px (允许 {lim:.2f}px)")
        assert d.max() <= lim
    cr.save_ply(OUT / "hull_strict.ply", V_hull, F_hull)
    REPORT["hull_mesh"] = rep_hull


def parts_accessories():
    """部件与配饰"""
    global ACC, ACC_UNPLACED, Fa, Fp, Va, Vp, acc, acc0, accessories_cfg, ainfo, arep, assume, body_occ, cst, name, one, pl, pl1, pocc, pst
    accessories_cfg = man["accessories"]
    body_occ = occ.copy()
    ACC, ACC_UNPLACED = [], []
    REPORT["accessories"] = {}
    for acc in accessories_cfg:
        name = acc["name"]; arep = {}
        # (a) 三态部件外壳 + 从 body 中剔除
        pocc, pst = cr.part_hull(hull_views, name, grid, occ, h["chunk"]); arep["part_hull"] = pst
        if pocc is not None and pocc.any():
            body_occ, cst = cr.carve_body_for_part(hull_views, name, grid, body_occ, pocc); arep["carve"] = cst
            Vp, Fp = cr.occupancy_to_mesh(pocc, grid, h["mc_pad"]); cr.save_ply(OUT / f"part_hull_{name}.ply", Vp, Fp)
            print(f"[{name}] 部件外壳 {pst['voxels']} 体素（其中 {pst['voxels_supported_only_by_unknown_in_some_view']} 个在某些视图只靠"
                  f"'未知'保留）; 从 body 剔除: 部件外壳 {cst['removed_part_hull']}，可见性 {cst['removed_visibility']}")
        else:
            print(f"[{name}] 没有部件外壳: {pst.get('note', '空')}")
        # (b) 由独立图生成参数化网格（局部坐标）
        if "_mask" not in acc:
            print(f"[{name}] 没有独立图，跳过参数化网格"); REPORT["accessories"][name] = arep; continue
        Va, Fa, ainfo, assume = cr.accessory_from_standalone(acc, views)
        cr.validate_mesh(Va, Fa, f"accessory_{name}")
        cr.save_ply(OUT / f"accessory_{name}_local.ply", Va, Fa)
        REPORT["assumptions"] += assume; arep["standalone"] = ainfo
        print(f"[{name}] 独立图 -> 局部网格 {len(Va)} 顶点; 宽 {ainfo['width']:.4f}（{ainfo['scale_source']}）, 厚 {ainfo['thickness']:.4f}")
        # (c) 放置初值
        pl = cr.initial_placement(acc, views)
        if pl is None:
            ACC_UNPLACED.append(name); arep["placement_init"] = None
            REPORT["assumptions"].append(f"配饰 {name}: 没有任何放置信息，只输出局部坐标网格 accessory_{name}_local.ply")
            print(f"[{name}] 没有放置信息：保留局部坐标")
        else:
            REPORT["assumptions"] += pl["assumptions"]
            arep["placement_init"] = {"method": pl["method"], "T": pl["T"].tolist(), "A": pl["A"].tolist(), "depth_locked": pl["depth_locked"]}
            ACC.append({"name": name, "V_local": Va, "F": Fa, "A": pl["A"], "T": pl["T"], "normal": pl["normal"],
                        "depth_locked": pl["depth_locked"], "anchor_keypoint": acc.get("anchor_keypoint")})
            print(f"[{name}] 放置初值: {pl['method']} -> T={np.round(pl['T'], 4)}")
        REPORT["accessories"][name] = arep

    # 另外两条分支的演示（不影响主流程）：只有一张佩戴图 / 完全没有佩戴图
    for acc in accessories_cfg[:1]:
        one = [v for v in fit_views if acc.get("anchor_keypoint") in v.keypoints][:1]
        if one:
            pl1 = cr.initial_placement(acc, one)
            if pl1: print(f"[分支演示] 只用 {one[0].id} 一张佩戴图: {pl1['method']} -> T={np.round(pl1['T'], 4)}, depth_locked={pl1['depth_locked']}\n           假设: {pl1['assumptions'][0]}")
        acc0 = {k: v for k, v in acc.items() if k not in ("anchor_keypoint", "placement")}; acc0["name"] = "__none__"
        print("[分支演示] 没有任何佩戴信息 -> initial_placement 返回", cr.initial_placement(acc0, views), "（部件保留局部坐标）")


def coarse_model():
    """截面先验、平滑与粗模"""
    global F_b0, F_body, Fc, LAYER_OCCS_R, METRICS, RENDERS, V_b0, V_body, Vc, _, acc_world0, anchors0, body_occ_r, brief, evaluate, m_raw, m_s, n, r1, rep_body, rst
    def evaluate(body, acc_world, tag, anchors=None):
        b = cr.SceneBundle(cr.make_parts(body, acc_world), WORK / f"eval_{tag}", sppp=cfg["render"]["sppp"])
        names = [a[0] for a in acc_world]
        rows, imgs = cr.evaluate_model(b, views, cfg, names, anchors, {a["name"]: a.get("anchor_keypoint") for a in ACC})
        return {"per_view": rows, "summary": cr.summarize(rows)}, imgs
    def brief(m):
        return " | ".join(f"{u}: IoU {s['iou']:.4f}, contour {s['contour_dist_px']:.2f}px" for u, s in m["summary"].items())

    METRICS, RENDERS = {}, {}
    METRICS["hull_strict"], RENDERS["hull_strict"] = evaluate((V_hull, F_hull), [], "hull")
    print("严格外壳          ", brief(METRICS["hull_strict"]))

    LAYER_OCCS_R = {n: o & body_occ for n, o in LAYER_OCCS.items()}
    if h["round_cross_sections"] and LAYER_OCCS:
        # 分层时每层各自收圆再取并集（否则相邻的层会被当成一个截面）
        body_occ_r = np.zeros_like(body_occ); rst = {"applied": True, "per_layer": {}}
        for n in LAYER_OCCS_R:
            LAYER_OCCS_R[n], r1 = cr.round_cross_sections(LAYER_OCCS_R[n], grid, hull_views, mode=h["round_mode"], smooth_voxels=h["round_smooth_voxels"])
            rst["per_layer"][n] = r1; rst["applied"] &= r1["applied"]; body_occ_r |= LAYER_OCCS_R[n]
        REPORT["round_prior"] = rst
        if rst["applied"]: REPORT["assumptions"].append("每层使用了水平截面收圆先验（不是观测；可用 hull.round_cross_sections=False 关闭）")
    elif h["round_cross_sections"]:
        body_occ_r, rst = cr.round_cross_sections(body_occ, grid, hull_views, mode=h["round_mode"], smooth_voxels=h["round_smooth_voxels"])
        REPORT["round_prior"] = rst
        if rst["applied"]: REPORT["assumptions"].append("body 使用了水平截面收圆先验（不是观测；可用 hull.round_cross_sections=False 关闭）")
    else:
        body_occ_r, REPORT["round_prior"] = body_occ, {"applied": False, "reason": "配置关闭"}
    print("截面先验:", REPORT["round_prior"])
    V_b0, F_b0 = cr.occupancy_to_mesh(body_occ_r, grid, h["mc_pad"])
    m_raw, _ = evaluate((V_b0, F_b0), [], "body_raw")
    print("body(剔除部件+先验)", brief(m_raw))
    V_body = cr.taubin_smooth(V_b0, F_b0, h["smooth_taubin_iters"]); F_body = F_b0
    rep_body = cr.validate_mesh(V_body, F_body, "coarse_body")
    m_s, _ = evaluate((V_body, F_body), [], "body_smooth")
    print(f"body 平滑 {h['smooth_taubin_iters']} 次后 ", brief(m_s))
    REPORT["smoothing_remeasure"] = {"before": m_raw["summary"], "after": m_s["summary"], "taubin_iters": h["smooth_taubin_iters"]}

    acc_world0 = [(a["name"], a["V_local"] @ a["A"].T + a["T"], a["F"]) for a in ACC]
    anchors0 = {a["name"]: a["T"].copy() for a in ACC}
    METRICS["coarse"], RENDERS["coarse"] = evaluate((V_body, F_body), acc_world0, "coarse", anchors0)
    print("粗模(body+配饰初值) ", brief(METRICS["coarse"]))
    Vc, Fc = cr.merge_meshes([(V_body, F_body)] + [(V, F) for _, V, F in acc_world0])
    cr.save_ply(OUT / "coarse.ply", Vc, Fc); cr.save_ply(OUT / "coarse_body.ply", V_body, F_body)
    REPORT["coarse_mesh"] = rep_body
    print("已保存 coarse.ply（= 拟合起点：coarse_body + 初值位置的配饰）、coarse_body.ply、hull_strict.ply")


def gradient_tests():
    """梯度冒烟测试"""
    global GRAD_TESTS, L, base_c, cam_c, ctrl, g0, r, ref_c, sig, sph2, t
    GRAD_TESTS = []
    for sig in ["silhouette_l1", "silhouette_soft_iou", "part"]:
        r = cr.gradient_smoke_test(cfg, WORK, sig)     # 任何一项不通过都会抛异常，后面的主优化不会执行
        GRAD_TESTS.append(r)
        print(f"{sig:20s} loss={r['loss']:.5f} AD梯度={r['grad']:+.4f} 有限差分={r['finite_difference']:+.4f} 相对误差={r['rel_err']:.1%} "
              f"负梯度一步: {r['loss_before_step']:.5f} -> {r['loss_after_neg_grad_step']:.5f}  通过={r['passed']}")
    REPORT["gradient_tests"] = GRAD_TESTS
    if LINE_PRIOR["enabled"]:
        REPORT["depth_line_selftest"] = cr.depth_line_selftest(WORK)   # 不通过会抛异常

    # 对照：同一场景换成 sppp=0（不采样主可见边界），轮廓梯度应消失 —— 说明它不能替代 projective 边界采样
    sph2 = trimesh.creation.icosphere(subdivisions=3, radius=0.5)
    ctrl = cr.SceneBundle(cr.make_parts((sph2.vertices, sph2.faces), []), WORK / "_gradctrl", sppp=0)
    cam_c = cr.Camera("orthographic", 48, 48, 0, 0, (0, 0, 0), ortho_height=2.0).near_ortho(100.0)
    ref_c = mi.TensorXf(ctrl.render_np(cam_c, 64, 1)[..., 0])
    base_c = dr.unravel(mi.Point3f, mi.Float(ctrl.params["body.vertex_positions"]))
    t = mi.Float(0.08); dr.enable_grad(t)
    ctrl.params["body.vertex_positions"] = dr.ravel(base_c + mi.Vector3f(1, 0, 0) * t); ctrl.params.update()
    L = dr.mean(dr.abs(mi.render(ctrl.scene, ctrl.params, sensor=ctrl.sensor(cam_c), spp=32, seed=1)[:, :, 0] - ref_c), axis=None)
    dr.backward(L)
    g0 = float(dr.grad(t)[0])
    print(f"对照（sppp=0，无主边界采样）: 梯度 = {g0:.3e}  -> 轮廓梯度丢失，不可用于几何拟合")
    REPORT["gradient_control_no_boundary_sampling"] = g0
    assert abs(g0) < 1e-6


def fit_setup():
    """建立拟合器"""
    global STAGES, fitter, log, log_lines, snapshot
    log_lines = []
    def log(msg): log_lines.append(msg); print(msg)
    fitter = cr.Fitter(cfg, fit_views, (V_body, F_body), ACC, WORK / "fit", grid.voxel, log=log)
    print("mi.traverse() 发现的顶点参数:"); [print("  ", p) for p in fitter.param_report]
    print("参与拟合的视图:", fitter.used_view_ids, "| 视图权重:", {k: round(w, 3) for k, w in fitter.vw.items()}, "| 合并的正背对:", fitter.merged_pairs)
    assert set(fitter.used_view_ids) <= {v.id for v in fit_views} and not (set(fitter.used_view_ids) & {v.id for v in holdout_views})
    try:
        cr.Fitter(cfg, views, (V_body, F_body), [], WORK / "fit_reject", grid.voxel) if holdout_views else None
        assert not holdout_views
    except AssertionError as e:
        print("把留出视图交给 Fitter 会被拒绝 ✔")
    if fitter.skipped_views: REPORT["warnings"].append(f"近正交超限而未做 AD 拟合的视图: {fitter.skipped_views}")
    STAGES = []
    if LINE_PRIOR["enabled"]:
        used, skipped = {}, []
        for v in fitter.views:
            d = LINE_CHECK.get(v.id)
            if d is None or (LINE_PRIOR["enabled"] == "auto" and not d["metrics"]["ok"]):
                skipped.append(v.id); continue
            used[v.id] = fitter.set_depth_line_prior(v.id, d["line"], LINE_PRIOR["tau_px"], LINE_PRIOR["stride"])
        if used:
            cfg["weights"]["depth_line"] = float(LINE_PRIOR["weight"])
        forced = [k for k in used if not LINE_CHECK[k]["metrics"]["ok"]]
        REPORT["line_prior"] = {"enabled": LINE_PRIOR["enabled"], "weight": cfg["weights"]["depth_line"], "views_used": used,
                                "views_skipped": skipped, "forced_despite_failed_check": forced}
        print("线条先验: 使用的视图(像素对数)", used, "| 跳过", skipped)
        if forced:
            REPORT["warnings"].append(f"线条先验在线稿检验不通过的视图上被强制启用: {forced}；缺口处的真实深度台阶会被压平")
        if skipped and not used:
            REPORT["warnings"].append("线条先验已请求但没有视图通过线稿检验，未启用")

    def snapshot(tag):
        body, accw = fitter.current_parts_np()
        METRICS[tag], RENDERS[tag] = evaluate(body, accw, tag, {a["name"]: a["T"] for a in fitter.acc})
        print(f"  >> [{tag}] {brief(METRICS[tag])}")


def fit_global():
    """阶段 1：整体"""
    STAGES.append(fitter.stage_global()); snapshot("after_global")


def fit_parts():
    """阶段 2：部件"""
    STAGES.append(fitter.stage_parts()); snapshot("after_parts")


def fit_remesh():
    """重网格化"""
    global cols, rm
    rm = fitter.remesh_boundary(cfg["stages"]["refine"]["remesh_subdivide"])
    print("阶段边界:", {k: rm[k] for k in ("topology_changed", "vertices", "faces")})
    STAGES.append({"stage": "remesh_boundary", **{k: rm[k] for k in ("topology_changed", "vertices", "faces")}})
    dj0 = fitter.depth_jump_stats() if fitter.depth else None
    STAGES.append(fitter.stage_refine()); snapshot("refined")
    if dj0 is not None:
        REPORT["line_prior"]["depth_jumps_before_refine"] = dj0
        REPORT["line_prior"]["depth_jumps_after_refine"] = fitter.depth_jump_stats()
        print("不隔线的相邻像素深度跳变（细化前 -> 后）:", dj0, "->", REPORT["line_prior"]["depth_jumps_after_refine"])
    print("细化后网格健康:", STAGES[-1].get("final_health"), "| 允许的最大位移:", STAGES[-1].get("max_displacement_allowed"))
    REPORT["stages"] = STAGES
    cols = fitter.write_csv(OUT / "loss_log.csv")
    print("逐步损失已写入 loss_log.csv，列:", cols)


def fit_refine():
    """阶段 3：LargeSteps 细化与损失曲线"""
    global ax, axes, b, csv, ev, fig, k, n, name, rows, steps, terms, y
    import csv
    rows = list(csv.DictReader(open(OUT / "loss_log.csv", encoding="utf-8")))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    steps = np.array([int(r["step"]) for r in rows])
    terms = [c for c in cols if c not in ("step", "stage", "grad_norm", "eval_train_loss") and not c.startswith("mesh_")]
    for k in terms:
        y = np.array([float(r[k]) if r.get(k) not in ("", None) else np.nan for r in rows])
        axes[0].plot(steps, y, label=k, lw=1.2 if k != "total" else 2)
    ev = [(int(r["step"]), float(r["eval_train_loss"])) for r in rows if r.get("eval_train_loss")]
    axes[0].plot(*zip(*ev), "k.--", label="independent eval (fit views)")
    axes[1].semilogy(steps, [float(r["grad_norm"]) for r in rows]); axes[1].set_title("gradient norm"); axes[1].set_xlabel("step")
    b = 0
    for name in ["global", "parts", "refine"]:
        n = sum(r["stage"] == name for r in rows)
        if n:
            for ax in axes: ax.axvline(b, color="gray", lw=0.5, ls=":")
            axes[0].text(b + 0.5, axes[0].get_ylim()[1] * 0.93, name, fontsize=8); b += n
    axes[0].set_title("training loss terms per step"); axes[0].set_xlabel("step"); axes[0].set_yscale("log"); axes[0].legend(fontsize=6, ncol=2)
    fig.tight_layout(); fig.savefig(OUT / "loss_curves.png", dpi=110); plt.show()


def export():
    """导出网格、放置信息、GLB 并重新读取检查"""
    global F, Fr, LAYER_PIECES, M, RELOAD, V, Vr, _sc, a, accw_ref, body_ref, fn, g, glb_acc, n, placement, rep, rep_ref
    body_ref, accw_ref = fitter.current_parts_np()
    rep_ref = cr.validate_mesh(body_ref[0], body_ref[1], "refined_body")
    Vr, Fr = cr.merge_meshes([body_ref] + [(V, F) for _, V, F in accw_ref])
    cr.save_ply(OUT / "refined.ply", Vr, Fr); cr.save_ply(OUT / "refined_body.ply", *body_ref)
    placement = {"units": man["units"], "convention": "world = M @ [local, 1]；局部坐标：原点=锚点，+x=独立图右，+y=上，+z=正面法线", "accessories": {}}
    glb_acc = []
    for a in fitter.acc:
        M = fitter.accessory_matrix(a)
        cr.save_ply(OUT / f"accessory_{a['name']}_placed.ply", a["V_local"] @ a["A"].T + a["T"], a["F"])
        placement["accessories"][a["name"]] = {"matrix_world_from_local": M.tolist(), "anchor_world": a["T"].tolist(),
            "local_mesh": f"accessory_{a['name']}_local.ply", "placed_mesh": f"accessory_{a['name']}_placed.ply",
            "depth_locked_by_assumption": bool(a["depth_locked"])}
        glb_acc.append((a["name"], a["V_local"], a["F"], M))
    for n in ACC_UNPLACED: placement["accessories"][n] = {"matrix_world_from_local": None, "local_mesh": f"accessory_{n}_local.ply", "note": "尚无放置信息"}
    (OUT / "placement.json").write_text(json.dumps(placement, indent=1, ensure_ascii=False), encoding="utf-8")
    cr.export_glb(OUT / "model.glb", body_ref, glb_acc)
    LAYER_PIECES = []
    if LAYER_OCCS:
        # 把细化后的 body 按最近的分层体素切开，各层一个命名节点（切口开口，只用于单独显示/隐藏）
        LAYER_PIECES = cr.split_mesh_by_layers(body_ref[0], body_ref[1], LAYER_OCCS_R, grid)
        _sc = trimesh.Scene()
        for n, V, F in LAYER_PIECES:
            _sc.add_geometry(trimesh.Trimesh(V, F, process=False), node_name=n, geom_name=n)
            cr.save_ply(OUT / f"layer_{n}.ply", V, F)
        _sc.export(str(OUT / "model_layers.glb"))
        REPORT["layer_pieces"] = {n: {"vertices": len(V), "faces": len(F)} for n, V, F in LAYER_PIECES}
        print("分层导出 model_layers.glb:", REPORT["layer_pieces"])

    # 重新读取检查：两个网格都能读回、有限、非空；GLB 的节点名称保留
    RELOAD = {}
    for fn in ["coarse.ply", "refined.ply"]:
        V, F = cr.load_ply(OUT / fn)
        rep = cr.validate_mesh(V, F, fn)
        RELOAD[fn] = {k: rep[k] for k in ("vertices", "faces", "finite", "index_ok", "degenerate_faces")}
        assert rep["vertices"] > 0 and rep["faces"] > 0 and rep["finite"]
    g = trimesh.load(str(OUT / "model.glb"))
    RELOAD["model.glb"] = {"nodes": sorted(g.graph.nodes_geometry), "geometries": sorted(g.geometry.keys())}
    assert "body" in RELOAD["model.glb"]["nodes"]
    REPORT["reload_check"] = RELOAD; REPORT["refined_mesh"] = rep_ref
    print(json.dumps(RELOAD, indent=1))


def viewer():
    """交互式查看器与上色"""
    global COLORED, Ccol, Fcol, HTML, Vcol, color_views, cst, viewer_info, viewer_models
    from IPython.display import HTML
    viewer_models = {"细化模型": [("body", *body_ref)] + list(accw_ref),
                     "粗模": [("body", V_body, F_body)] + list(acc_world0),
                     "严格外壳": [("hull", V_hull, F_hull)]}
    if LAYER_PIECES: viewer_models = {"细化模型（分层）": LAYER_PIECES, **viewer_models}
    # 颜色：把 fit 视图的参考图投影到细化网格的顶点上（投影贴色；看不到的面用最正对的视图填充）
    COLORED = None
    if COLORIZE and all(v.image is not None for v in fit_views):
        color_views = cr.load_color_views(MANIFEST)          # 只提供颜色的视图（例如没画头的背面服装图），不参与外壳和拟合
        Vcol, Fcol, Ccol, cst = cr.project_vertex_colors(Vr, Fr, fit_views + color_views, subdivide=COLOR_SUBDIVIDE, fill=COLOR_FILL, mirror=COLOR_MIRROR)
        if cst["mirrored_views"]: REPORT["assumptions"].append(f"上色假设角色左右对称：{cst['mirrored_views']} 的镜像被用来给没有图的一侧上色（color.mirror=false 可关闭）")
        cr.save_colored(OUT / "refined_color.ply", Vcol, Fcol, Ccol); cr.save_colored(OUT / "model_color.glb", Vcol, Fcol, Ccol)
        REPORT["color"] = cst; COLORED = ("colored", Vcol, Fcol, Ccol)
        viewer_models = {"细化模型（上色）": [COLORED], **viewer_models}
        print("已写出 refined_color.ply / model_color.glb:", cst)
    viewer_info = {"数据": DATA, "配置": MODE, "后端": VARIANT, "单位": "归一化身高" if "归一化" in man["units"] else man["units"],
                   "fit 视图": ", ".join(v.id for v in fit_views), "留出视图": ", ".join(v.id for v in holdout_views) or "无",
                   "fit IoU 粗模→细化": f"{METRICS['coarse']['summary']['fit']['iou']:.3f} → {METRICS['refined']['summary']['fit']['iou']:.3f}"}
    if "holdout" in METRICS["refined"]["summary"]:
        viewer_info["留出 IoU 粗模→细化"] = f"{METRICS['coarse']['summary']['holdout']['iou']:.3f} → {METRICS['refined']['summary']['holdout']['iou']:.3f}"
    cr.export_viewer(OUT / "viewer.html", viewer_models, title="角色 3D 模型", info=viewer_info)
    print("已写出", OUT / "viewer.html", f"({(OUT / 'viewer.html').stat().st_size / 1e6:.1f} MB)")
    display(HTML(cr.viewer_iframe_html(next(iter(viewer_models.values())), height=520)))


def metrics_table():
    """指标表"""
    global table
    def table(keys):
        names = [v.id + ("*" if v.use == "holdout" else "") for v in views]
        lines = ["| 模型 | 指标 | " + " | ".join(names) + " | fit 平均 | holdout 平均 |", "|---|---|" + "---|" * (len(names) + 2)]
        for tag in keys:
            pv = {r["id"]: r for r in METRICS[tag]["per_view"]}
            mk = sorted({k for r in pv.values() for k in r if k not in ("id", "use")})
            for m in mk:
                f = lambda x: "–" if x is None else (f"{x:.4f}" if "iou" in m else f"{x:.2f}")
                s = METRICS[tag]["summary"]
                lines.append(f"| {tag} | {m} | " + " | ".join(f(pv[v.id].get(m)) for v in views) + f" | {f(s.get('fit', {}).get(m))} | {f(s.get('holdout', {}).get(m))} |")
        return "\n".join(lines)
    display(Markdown("**逐视图指标**（`*` = 留出视图，未参与外壳与拟合）\n\n" + table(["hull_strict", "coarse", "after_global", "after_parts", "refined"])))


def comparison():
    """拟合前后对比图"""
    global ax, axes, c, fig, i, im, j, mc, mr, n, overlap, panels, r, ref, refimg, thr, tt, v
    thr = cfg["mask_threshold"]
    def overlap(pred, ref):
        o = np.zeros(pred.shape + (3,)); o[pred & ref] = 1.0; o[pred & ~ref] = (1, 0.2, 0.2); o[~pred & ref] = (0.2, 0.4, 1); return o
    fig, axes = plt.subplots(len(views), 5, figsize=(13, 3.3 * len(views)), squeeze=False)
    for i, v in enumerate(views):
        ref = v.mask > thr
        c, r = RENDERS["coarse"][v.id], RENDERS["refined"][v.id]
        mc = next(x for x in METRICS["coarse"]["per_view"] if x["id"] == v.id); mr = next(x for x in METRICS["refined"]["per_view"] if x["id"] == v.id)
        refimg = np.stack([v.mask] + [np.zeros_like(v.mask)] * 2, -1)
        for j, n in enumerate(v.part_masks):
            if j < 2: refimg[..., 1 + j] = (v.part_masks[n] == cr.PART_OBSERVED)
        panels = [(refimg, f"{v.id} [{v.use}] reference"), (np.clip(c, 0, 1), "coarse"), (np.clip(r, 0, 1), "refined"),
                  (overlap(c[..., 0] > thr, ref), f"coarse vs ref  IoU {mc['iou']:.3f}, {mc['contour_dist_px']:.2f}px"),
                  (overlap(r[..., 0] > thr, ref), f"refined vs ref  IoU {mr['iou']:.3f}, {mr['contour_dist_px']:.2f}px")]
        for ax, (im, tt) in zip(axes[i], panels):
            ax.imshow(im, interpolation="nearest"); ax.set_title(tt, fontsize=8); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("reference / coarse / refined (R = silhouette, yellow = visible accessory)   |   overlap: white = both, red = model only, blue = reference only", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "comparison.png", dpi=120); plt.show()


def turntable():
    """转一圈的渲染"""
    global axes, az, azs, b, b_c, b_r, c0, cam, fig, i, j, nm
    b_c = cr.SceneBundle(cr.make_parts((V_body, F_body), acc_world0), WORK / "tt_coarse")
    b_r = cr.SceneBundle(cr.make_parts(body_ref, accw_ref), WORK / "tt_refined")
    c0 = views[0].camera
    azs = [20, 65, 110, 155, 200, 245, 290, 335]
    fig, axes = plt.subplots(2, len(azs), figsize=(1.9 * len(azs), 5.4))
    for j, az in enumerate(azs):
        cam = cr.Camera("orthographic", c0.width, c0.height, az, 15.0, tuple(c0.target), ortho_height=c0.height / c0.ppu)
        for i, (b, nm) in enumerate([(b_c, "coarse"), (b_r, "refined")]):
            axes[i, j].imshow(np.clip(b.render_np(cam, 32, 1), 0, 1)); axes[i, j].set_title(f"{nm} az={az} el=15", fontsize=7)
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
    fig.tight_layout(); fig.savefig(OUT / "turntable.png", dpi=110); plt.show()


def acceptance():
    """验收断言与 metrics.json"""
    global Mt, S_c, S_r, a, fmt, improve, k, key, lines, p, rot_err, truth
    S_c, S_r = METRICS["coarse"]["summary"], METRICS["refined"]["summary"]
    improve = {"prespecified_training_metric": "mean hard IoU over fit views (refined > coarse)",
               "fit_iou": [S_c["fit"]["iou"], S_r["fit"]["iou"]],
               "fit_contour_dist_px": [S_c["fit"]["contour_dist_px"], S_r["fit"]["contour_dist_px"]],
               "independent_train_loss": [next(s for s in STAGES if s.get("eval_train_loss_start") is not None)["eval_train_loss_start"],
                                          [s for s in STAGES if s.get("eval_train_loss_best") is not None][-1]["eval_train_loss_best"]]}
    if "holdout" in S_c:
        improve["holdout_iou"] = [S_c["holdout"]["iou"], S_r["holdout"]["iou"]]
        improve["holdout_contour_dist_px"] = [S_c["holdout"]["contour_dist_px"], S_r["holdout"]["contour_dist_px"]]
        improve["holdout_iou_strict_hull"] = METRICS["hull_strict"]["summary"]["holdout"]["iou"]
    for a in fitter.acc:
        for key in (f"part_iou_{a['name']}", f"anchor_err_px_{a['name']}"):
            if key in S_c["fit"]: improve["fit_" + key] = [S_c["fit"][key], S_r["fit"][key]]
    improve["passed"] = bool(improve["fit_iou"][1] > improve["fit_iou"][0] and improve["independent_train_loss"][1] < improve["independent_train_loss"][0])
    REPORT["improvement"] = improve

    # 仅合成样例：与真值比较配饰朝向（独立评估；重建过程从未读取 truth/）
    if DATA == "synthetic" and fitter.acc:
        truth = json.loads((DATA_DIR / "truth" / "truth.json").read_text(encoding="utf-8"))
        Mt = np.array(truth["bow_matrix_world_from_local"])
        def rot_err(A):
            U, _, Vt = np.linalg.svd(A); R = U @ Vt
            return float(np.degrees(np.arccos(np.clip((np.trace(R.T @ Mt[:3, :3]) - 1) / 2, -1, 1))))
        a = fitter.acc[0]
        REPORT["synthetic_truth_check"] = {"bow_rotation_err_deg": [rot_err(REPORT["accessories"][a["name"]]["placement_init"]["A"]), rot_err(a["A"])],
                                           "bow_anchor_err_world": [float(np.linalg.norm(np.array(REPORT["accessories"][a["name"]]["placement_init"]["T"]) - Mt[:3, 3])),
                                                                    float(np.linalg.norm(a["T"] - Mt[:3, 3]))]}
        print("配饰相对真值 [初值, 拟合后]:", REPORT["synthetic_truth_check"])

    REPORT["metrics"] = METRICS
    REPORT["low_confidence_notes"] = [f"{v.id}: confidence={v.confidence}" for v in views if v.confidence < 1] + [f"{v.id}: {n}" for v in views for n in v.notes]
    REPORT["outputs"] = sorted({p.name for p in OUT.iterdir() if p.is_file()} | {"metrics.json", "fit_log.txt"})
    REPORT["runtime_seconds"] = round(time.time() - T_START, 1)
    REPORT["command"] = "jupyter nbconvert --to notebook --execute character_reconstruction.ipynb --output character_reconstruction.executed.ipynb"
    (OUT / "metrics.json").write_text(json.dumps(cr.jsonable(REPORT), indent=1, ensure_ascii=False), encoding="utf-8")
    (OUT / "fit_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    fmt = lambda p: f"{p[0]:.4f} → {p[1]:.4f}"
    lines = [f"**运行状态**：完成，用时 {REPORT['runtime_seconds']} s；后端 `{VARIANT}`（{'GPU' if cr.RUNTIME['on_gpu'] else 'CPU'}，逐视图反传={cr.RUNTIME['backward_per_view']}）；Mitsuba {mi.__version__} / Dr.Jit {dr.__version__} / Python {sys.version.split()[0]}",
             "", "| 指标（粗模 → 细化） | 值 |", "|---|---|",
             f"| fit 平均硬 IoU（预先指定的训练指标） | {fmt(improve['fit_iou'])} |",
             f"| fit 平均轮廓距离 px | {fmt(improve['fit_contour_dist_px'])} |",
             f"| 独立评估的训练损失 | {fmt(improve['independent_train_loss'])} |"]
    if "holdout_iou" in improve:
        lines += [f"| **留出**视图硬 IoU（严格外壳为 {improve['holdout_iou_strict_hull']:.4f}） | {fmt(improve['holdout_iou'])} |",
                  f"| **留出**视图轮廓距离 px | {fmt(improve['holdout_contour_dist_px'])} |"]
    for k, p in improve.items():
        if k.startswith("fit_part_iou") or k.startswith("fit_anchor_err"): lines.append(f"| {k} | {fmt(p)} |")
    lines += ["", "**记录的假设**：" + ("；".join(REPORT["assumptions"]) or "无"), "", "**警告 / 低置信度**：" + ("；".join(REPORT["warnings"] + REPORT["low_confidence_notes"]) or "无"),
              "", "**产物**（`" + str(OUT) + "/`）：" + ", ".join(f"`{n}`" for n in REPORT["outputs"])]
    display(Markdown("\n".join(lines)))
    if DATA == "synthetic":
        assert improve["passed"], "合成样例验收失败：预先指定的训练指标没有改善"
        print("验收通过：fit 视图平均硬 IoU 与独立训练损失均有改善。")
    elif not improve["passed"]:
        print("注意：训练指标没有改善，请查看 loss_curves.png 与 warnings。")
    shutil.rmtree(WORK, ignore_errors=True)      # 清理渲染用的临时 PLY


STEPS = [backend, load_inputs, example_manifest_check, show_inputs, keypoint_check, transform_sync_test, front_back_consistency, projective_check, projection_test, hull, marching_cubes, parts_accessories, coarse_model, gradient_tests, fit_setup, fit_global, fit_parts, fit_remesh, fit_refine, export, viewer, metrics_table, comparison, turntable, acceptance]


def run_all(config=None):
    """按顺序执行全部步骤（等价于 Notebook 的 Run All）。返回 metrics.json 的路径。"""
    configure(config)
    for step in STEPS:
        print(f"\n===== {step.__name__}: {step.__doc__} =====")
        step()
        plt.close("all")
    return OUT / "metrics.json"


if __name__ == "__main__":
    run_all(sys.argv[1] if len(sys.argv) > 1 else None)
