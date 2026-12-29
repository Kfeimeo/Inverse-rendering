# -*- coding: utf-8 -*-
"""生成 notebooks/benchmark.ipynb（开发期工具；Notebook 本身才是交付物）。"""
import sys
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md(r"""
# AnimeMV3DBench：多视图二次元角色三维重建 Benchmark

**任务**：Sparse-view 3D Anime Character Reconstruction from Character Design Sheets
——输入同一角色的正面 / 背面 / 左侧 / 右侧四张设定图，用多种开源三维重建算法恢复带纹理的三维模型，并在统一的相机、渲染和指标下比较。

本 Notebook 只负责**调度与展示**：所有实现都在 `src/animemv3d/` 里；每个模型在自己的独立环境中通过子进程 worker 运行（`workers/*_worker.py`），不会被 import 进当前内核。

> 任何方法都可能因为环境、权重或输入不满足要求而处于 `unavailable / unsupported / failed` 状态。
> 这不会中断 Notebook：状态和原因会如实显示在各个表格与对比图里。
""")

md(r"""
## 1. 项目介绍

### 输入
`data/inputs/<角色名>/{front,back,left,right}.png`（可选 `cameras.json` 给出相机参数）。
默认把设定图当作**正交视图**；也支持透视相机与自定义内外参。

### Baseline 一览

| Pipeline ID | 方法 | 类型 | 说明 |
|---|---|---|---|
| `pixal3d_mv` | Pixal3D-MV | 原生多视图生成 | 官方 `inference_mv.py` 流程与多视图权重 |
| `hunyuan3d_2mv` | Hunyuan3D-2mv | 原生多视图生成 | 几何为多视图条件；官方纹理阶段默认只参考正面图 |
| `trellis` | TRELLIS | 多图条件生成 | 官方 `run_multi_image`（不含相机） |
| `instantmesh` | **InstantMesh-Adapted** | 稀疏视图重建（改造） | 跳过 Zero123++，真实视图直接送入官方重建网络 |
| `lgm` | **LGM-Adapted** | 稀疏视图 Gaussian（改造） | 跳过 ImageDream/MVDream；固定 4 视图，不足时 `unsupported` |
| `visual_hull` | Visual Hull | 传统方法 | 轮廓空间雕刻，不需要预训练模型 |
| `normal_remesh` | Normal-Remesh (exp.) | 实验性基线 | StableNormal + Continuous Remeshing，**非任何论文的官方实现** |
| `generative_refine` | Generative-Refine (exp.) | 实验性基线 | 生成式初始网格 + 法线 / 轮廓引导细化 |
| `nova3d` | NOVA-3D | — | **blocked**：没有公开的预训练权重与许可证（见 `IMPLEMENTATION_STATUS.md`） |

### 坐标系约定（canonical）
右手系，`+Y` 向上，角色正面朝 `+Z`（角色自己的左手在 `+X`）。方位角绕 `+Y`：`0°` 相机在 `+Z`（正面），`90°` 在 `+X`，`180°` 在 `-Z`，`270°` 在 `-X`。
默认 `left` / `right` 指**相机位置**（`left` 相机在 `-X`）；设定图若按角色自身左右命名，在 `configs/cameras.yaml` 里改 `left_right_convention: character`。

### 输出目录
`outputs/<角色名>/<方法>/`：`input/`（预处理后的输入）、`raw/`（模型原始输出）、`geometry/`（标准化几何）、`textured/`（官方纹理与统一投影纹理）、`renders/`（统一渲染）、`normals/`、`turntable.mp4`、`preview.png`、`metrics.json`、`config.yaml`、`result.json`、`run.log`。
""")

md("## 2. 环境检测")
code(r"""
import os, sys, json, warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=DeprecationWarning)

# 定位项目根目录（Notebook 可以从 notebooks/ 或项目根目录启动）
ROOT = Path.cwd()
if not (ROOT / "configs" / "default.yaml").exists():
    ROOT = ROOT.parent
assert (ROOT / "configs" / "default.yaml").exists(), "请在 AnimeMV3DBench 项目目录内运行本 Notebook"
os.chdir(ROOT)
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from IPython.display import display, HTML, Image as IPImage, Markdown

import animemv3d
from animemv3d import ReconstructionInput, PipelineRegistry, BenchmarkRunner
from animemv3d.environment import detect_system, recommend, environment_table
from animemv3d.rendering.visualization import setup_matplotlib_fonts

setup_matplotlib_fonts()
pd.set_option("display.max_colwidth", 160)
print("animemv3d", animemv3d.__version__, "| 项目根目录:", ROOT)

info = detect_system()
keys = ["os", "distro", "machine", "python", "conda", "uv", "gpus", "nvidia_driver", "cuda_toolkit", "cpu_count",
        "ram_total_gb", "disk_free_gb", "git", "gcc", "cmake", "ninja", "ffmpeg", "is_wsl"]
display(pd.DataFrame([(k, json.dumps(info[k], ensure_ascii=False) if isinstance(info.get(k), (list, dict)) else info.get(k))
                      for k in keys if k in info], columns=["项目", "检测结果"]))
for line in recommend(info):
    print("•", line)
""")
md(r"""
下表逐个方法检查：独立环境是否已安装（`Installed`）、权重是否已缓存（`Weights`）、该环境内 CUDA 是否可用（`CUDA`）、当前能否尝试运行（`Available`）以及原因。

`Available` 只表示“条件满足、可以尝试运行”，**不代表模型已经跑通**；真实运行状态见 `IMPLEMENTATION_STATUS.md`。
安装与下载命令：`python scripts/setup.py --method <名称>`、`python scripts/download_weights.py --method <名称>`。
""")
code(r"""
ALL_METHODS = ["pixal3d_mv", "hunyuan3d_2mv", "trellis", "instantmesh", "lgm",
               "visual_hull", "normal_remesh", "generative_refine"]
env_table = environment_table(ALL_METHODS, refresh=True)
display(env_table.style.set_properties(subset=["Reason"], **{"text-align": "left", "white-space": "pre-wrap"}))
""")

md("## 3. 配置")
code(r"""
# ---------------------------------------------------------------- 实验配置（按需修改）
INPUT_DIR = "data/inputs/character_001"

METHODS = [
    "pixal3d_mv",
    "hunyuan3d_2mv",
    "trellis",
    "instantmesh",
    "lgm",
    "visual_hull",
    "normal_remesh",
    "generative_refine",
]

SEED = 42
CAMERA_TYPE = "orthographic"     # orthographic | perspective
RESOLUTION = 512                 # 统一渲染 / 评测分辨率
LOW_VRAM = True
GENERATE_TEXTURE = True
USE_CACHE = True
FORCE_RERUN = False

OUTPUT_ROOT = os.environ.get("ANIMEMV3D_OUTPUT_ROOT", "outputs")
DATASET_DIR = "data/inputs"      # 第 15 节批量评估使用的目录（每个子目录一个角色）
DATASET_METHODS = None           # None = 与 METHODS 相同
DEEP_METRICS = True              # LPIPS / CLIP / DINOv2（需要主环境的 torch 等可选依赖）
OURS_MESH = None                 # 可选：自己算法导出的网格路径，会作为 "ours" 加入所有对比

# 每个方法的参数覆盖（与 configs/<method>.yaml 的结构相同），例如：
# METHOD_CONFIGS = {"visual_hull": {"method_config": {"params": {"resolution": 512}}}}
METHOD_CONFIGS = {}

# 快速模式（自动化测试用）：只真正运行轻量方法，降低分辨率
QUICK = os.environ.get("ANIMEMV3D_NOTEBOOK_QUICK", "0") == "1"
if QUICK:
    RESOLUTION = 256
    DEEP_METRICS = False
    METHODS = ["pixal3d_mv", "hunyuan3d_2mv", "trellis", "instantmesh", "lgm", "visual_hull"]
    DATASET_METHODS = ["visual_hull"]
    METHOD_CONFIGS = {"visual_hull": {"method_config": {"params": {"resolution": 128}}}}

# CPU 冒烟模式（仅用于在没有 NVIDIA GPU 的机器上验证适配器；默认关闭）：
#   InstantMesh：官方重建网络 + 官方权重，但 FlexiCubes 网格分辨率由 128 降到 96，只输出顶点色；
#   LGM：官方 U-Net + 官方权重得到 Gaussian，网格用**非官方**的密度 marching cubes 提取（官方 convert.py 必须 CUDA）。
# 这两项都是非官方设置，结果只用于验证流程，不能作为论文对比数据；结果的 metadata 里有完整标注。
CPU_SMOKE = os.environ.get("ANIMEMV3D_CPU_SMOKE", "0") == "1"
if CPU_SMOKE and not QUICK:
    METHOD_CONFIGS.setdefault("instantmesh", {"method_config": {
        "allow_cpu": True, "params": {"texture_mode": "vertex_color", "grid_res": 96}}})
    METHOD_CONFIGS.setdefault("lgm", {"method_config": {
        "allow_cpu": True, "params": {"mesh_extraction": "compat_density_mc", "gaussian_render": False}}})
    # Generative-Refine 用上面的 InstantMesh 结果作为生成式初始网格（默认配置里是 visual_hull）
    METHOD_CONFIGS.setdefault("generative_refine", {"method_config": {"params": {"init_method": "instantmesh"}}})

runner = BenchmarkRunner(
    methods=METHODS, seed=SEED, use_cache=USE_CACHE, force_rerun=FORCE_RERUN, continue_on_error=True,
    low_vram=LOW_VRAM, generate_texture=GENERATE_TEXTURE, camera_type=CAMERA_TYPE, resolution=RESOLUTION,
    output_root=OUTPUT_ROOT, method_configs=METHOD_CONFIGS,
    config={"render": {"turntable_frames": 12}} if QUICK else None,
)
results = {}
print("方法:", METHODS)
print("输出目录:", runner.output_root)
if METHOD_CONFIGS:
    print("参数覆盖:", json.dumps(METHOD_CONFIGS, ensure_ascii=False))
    # 按“本次实际使用的配置”重新检查可用性（上一节的表格用的是 configs/ 里的默认配置）
    display(runner.environment_table(METHODS))
""")

md(r"""
## 4. 载入并显示输入图像

图像尺寸不一致、人物没有居中时，下一节的预处理会统一对齐。
仓库自带的 `character_001 / character_002` 是**程序化生成的非对称测试角色**（左右、前后特征都不同），只用于验证相机约定和跑通流程；请把它替换成自己的设定图。
""")
code(r"""
from animemv3d.rendering.visualization import show_inputs, show_preprocessing, plot_cameras, projection_test_figure

sample = ReconstructionInput.from_directory(INPUT_DIR, camera_type=CAMERA_TYPE, seed=SEED)
runner.last_sample = sample
print("角色:", sample.name, "| 视图:", sample.available_views, "| 相机类型:", sample.camera_type,
      "| Ground Truth:", sample.ground_truth_dir or "无（相关指标将显示 N/A）")
show_inputs(sample);
""")

md(r"""
## 5. 预处理与对齐可视化

所有方法共用同一份预处理结果（公平性）：提取 alpha → 前景包围盒 → **各向同性**缩放统一人物高度 → 居中 → 统一画布。
不会裁掉头发 / 鞋子，不会独立缩放某个视图的宽度；可以用 `preprocess.enabled: false` 整体关闭。
""")
code(r"""
prepared = runner.prepare(sample)
show_preprocessing(prepared);
rows = []
for name, v in prepared.views.items():
    rows.append({"view": name, "原图尺寸": f"{v.original.shape[1]}×{v.original.shape[0]}",
                 "前景包围盒 (x0,y0,x1,y1)": v.bbox_original, "缩放比例": round(float(v.transform[0, 0]), 4),
                 "处理后尺寸": f"{v.image.shape[1]}×{v.image.shape[0]}"})
display(pd.DataFrame(rows))
""")

md(r"""
## 6. 相机与坐标系可视化

左图：世界坐标轴、角色朝向、每个输入相机的位置 / 视锥 / 观察方向。
右侧表格：每个视图的方位角与相机位置。最后一行图是**投影测试**：把一个由输入轮廓雕刻出的粗网格的顶点投影回各视图，绿点应当与人物重合——用来肉眼确认相机约定没有左右或前后颠倒。
""")
code(r"""
from animemv3d.geometry.visual_hull import visual_hull

# 粗 Visual Hull 只用于相机示意与投影测试（几秒钟）
_hull, _ = visual_hull({n: v.mask for n, v in prepared.views.items()}, prepared.cameras, resolution=96) \
    if len(prepared.views) >= 2 else (None, None)
plot_cameras(prepared.cameras, mesh=_hull, title=f"{sample.name}: cameras ({prepared.camera_type})");
display(pd.DataFrame([{"view": n, "azimuth°": c.azimuth_deg, "elevation°": c.elevation_deg, "type": c.type,
                       "position (x,y,z)": np.round(c.position, 3).tolist(),
                       "forward": np.round(c.forward, 3).tolist(),
                       "ortho_scale / fov_y°": c.ortho_scale if c.is_orthographic else c.fov_y_deg}
                      for n, c in prepared.cameras.items()]))
if _hull is not None:
    projection_test_figure(prepared, _hull);
""")

md(r"""
## 7. 逐个运行每个 Baseline

每个方法一个单元：调用 `runner.run_one(...)`（带结果缓存，重复执行不会重复推理），然后显示预览图
（依次为：带纹理正面 / 左前 45° / 背面、白模、法线）。方法不可用时只会打印状态和原因。
""")


def method_cell(mid, title, note):
    md(f"### {title}\n\n{note}")
    code(f'''
if "{mid}" in METHODS:
    results["{mid}"] = runner.run_one("{mid}", sample)
    print(results["{mid}"].summary())
    results["{mid}"].show();
else:
    print("{mid} 不在 METHODS 中，跳过")
''')


method_cell("pixal3d_mv", "7.1 Pixal3D-MV（`pixal3d_mv`）",
            "官方 `inference_mv.py` 多视图流程与多视图 checkpoint；适配器根据输入视图自动生成 `transforms.json`。"
            "官方相机只有透视模型，正交设定图用长焦近似并在 `metadata.camera_model_used` 中如实记录。需要 CUDA。")
method_cell("hunyuan3d_2mv", "7.2 Hunyuan3D-2mv（`hunyuan3d_2mv`）",
            "官方多视图几何模型（front/left/back/right 槽位）+ Hunyuan3D-Paint。`GENERATE_TEXTURE=False` 即 geometry-only 模式。\n\n"
            "**注意**：官方纹理阶段默认只以正面图为参考，由模型重新生成各视角贴图，**不是多视图纹理融合**；"
            "真实使用的视图见 `result.metadata['texture_conditioning_views']`。同时保存未贴图的原始几何（`geometry/mesh_raw.ply`）。")
method_cell("trellis", "7.3 TRELLIS（`trellis`）",
            "官方 `TrellisImageTo3DPipeline.run_multi_image`；多图条件不含相机。采样模式（`stochastic` / `multidiffusion`）、"
            "`simplify`、`texture_size` 在 `configs/trellis.yaml` 中设置并记录到结果里；同时保存 Gaussian 与网格的原始输出。")
method_cell("instantmesh", "7.4 InstantMesh-Adapted（`instantmesh`）",
            "**改造版**：跳过 Zero123++，把真实输入视图和按官方格式构造的相机直接送入官方稀疏视图重建网络（`forward_planes` → FlexiCubes）。"
            "输入相机分布与官方训练 / 推理不同，因此所有图表中标注为 **InstantMesh-Adapted**。")
method_cell("lgm", "7.5 LGM-Adapted（`lgm`）",
            "**改造版**：跳过 ImageDream / MVDream，四张真实视图 + 官方 Plücker ray embedding 送入官方 LGM 网络，"
            "保存 Gaussian PLY 并用官方 `convert.py` 提取网格。网络结构固定 4 个输入视图："
            "不足 4 个时返回 `unsupported`，**不会复制图片冒充缺失视角**。")
method_cell("visual_hull", "7.6 Visual Hull（`visual_hull`）",
            "传统轮廓雕刻基线，不需要任何预训练模型，也用来验证相机约定。"
            "只有四个正交视图时，斜向视角出现“十字形”多余体积是 Visual Hull 的固有局限。")
method_cell("normal_remesh", "7.7 Normal-Remesh（`normal_remesh`，实验性）",
            "StableNormal 预测各视图法线 → Visual Hull 初始网格 → 官方 continuous-remeshing `MeshOptimizer` + 可微渲染优化 → 统一纹理投影。\n\n"
            "损失：`L = λ_normal·L_normal + λ_mask·L_silhouette + λ_lap·L_laplacian + λ_edge·L_edge`（权重见 `configs/normal_remesh.yaml`）。"
            "**这是本项目组合的实验性基线，不是任何论文的官方实现。** 没有 CUDA 时走 CPU 后备路径（很慢）。")
code(r"""
# 法线图、损失曲线与优化前后对比（仅当 normal_remesh 成功时）
def show_refine(res):
    if res is None or not res.ok:
        print("没有可显示的结果" if res is None else f"{res.method_name}: {res.status} — {res.error_message}")
        return
    from PIL import Image
    normals = [p for p in res.normal_paths if "normal_vis" not in Path(p).name][:4]
    if normals:
        display(Markdown("**StableNormal 预测的法线图（相机空间）**"))
        display(Image.fromarray(np.concatenate([np.asarray(Image.open(p).convert("RGB").resize((256, 256))) for p in normals], axis=1)))
    ref = res.metadata.get("refine") or {}
    for key, title in (("loss_curve", "损失曲线"), ("before_after_image", "优化前 / 后对比（最后一行：顶点位移热力图）")):
        if ref.get(key) and Path(ref[key]).exists():
            display(Markdown(f"**{title}**"))
            display(IPImage(filename=ref[key]))
    if ref:
        display(pd.DataFrame([{"阶段": "优化前", **ref.get("before", {})}, {"阶段": "优化后", **ref.get("after", {})}]))

show_refine(results.get("normal_remesh"))
""")
method_cell("generative_refine", "7.8 Generative-Refine（`generative_refine`，实验性）",
            "生成式初始网格（`configs/generative_refine.yaml` 的 `init_method`："
            "`pixal3d_mv` / `hunyuan3d_2mv` / `trellis` / `instantmesh` / `lgm` / `visual_hull` / 用户网格）→ StableNormal + 轮廓约束细化 → 统一纹理投影。"
            "初始化方法的结果走同一套缓存，不会重复推理；优化前后的网格都会保存。")
code(r"""
show_refine(results.get("generative_refine"))
""")

md(r"""
## 8. 一键运行全部 Baseline

串行执行 `METHODS` 中的所有方法（前面已经运行过的会直接命中缓存）。进度条显示当前方法、阶段、已用时间、显存与日志位置。
某个方法失败不会影响其它方法。
""")
code(r"""
results.update(runner.run(sample, METHODS))

if OURS_MESH:      # 可选：把自己算法的网格加入对比
    results["ours"] = runner.import_mesh(method_name="ours", mesh_path=OURS_MESH, sample=sample, display_name="Ours")

status = pd.DataFrame([{
    "method": r.display_name or n, "status": r.status, "from_cache": r.from_cache,
    "V": r.vertex_count, "F": r.face_count,
    "method_time_s": round(r.timings.get("method_total", float("nan")), 2) if r.timings else None,
    "peak_vram_mb": r.peak_vram_mb, "log": r.log_path, "reason": (r.error_message or "")[:200],
} for n, r in results.items()])
display(status.style.set_properties(subset=["reason", "log"], **{"text-align": "left", "white-space": "pre-wrap"}))
""")

md(r"""
## 9. 交互式三维查看

基于 three.js 的查看器（带真实纹理）：旋转 / 缩放 / 平移、切换方法、线框、纯色白模、无光照纹理、正 / 背 / 左 / 右预设视角、
自动旋转，以及**双模型同步对比**。同时会写出独立的 `outputs/_reports/<角色>/viewer.html`，Notebook 前端不支持内嵌时可直接用浏览器打开。
""")
code(r"""
_v = runner.viewer(results, sample)
print("独立 HTML:", runner.reports_dir(sample) / "viewer.html")
""")

md(r"""
## 10. 多方法多视角对比

每行一个方法，每列一个固定视角（所有方法使用同一套相机、灯光、背景和分辨率）。
第一行是输入图；最后一行 **Ours (TBD)** 为尚未接入的自研算法预留——用 `runner.import_mesh("ours", ...)` 或注册自定义 Pipeline 后会自动填上。
""")
code(r"""
runner.compare(results, mode="textured", sample=sample);
""")

md("## 11. 纯几何比较\n\n去掉纹理的影响，只看几何：Clay / Normal / Depth / Silhouette / Wireframe。")
code(r"""
_geo = runner.compare_geometry(results, sample=sample)
""")

md(r"""
## 12. 纹理比较

每个方法两行：`native` 是模型自己生成的纹理，`projected` 是本框架统一的多视图投影纹理（所有方法使用同一实现，便于只比较几何）。
两类纹理在表格和图中始终分开标注，互不覆盖。
""")
code(r"""
runner.compare_textures(results, sample=sample);
""")

md("## 13. Turntable 视频\n\n所有方法同步旋转的合并视频；单个方法的视频在 `outputs/<角色>/<方法>/turntable.mp4`。")
code(r"""
_video = runner.combined_turntable(results, sample=sample, size=256 if QUICK else 320)
print("合并视频:", _video)
""")

md(r"""
## 14. 定量评估

- `in_*`：与**输入视角**的图像一致性（PSNR / SSIM / LPIPS / Mask IoU / CLIP / DINOv2）；`nv_*`：与 **Ground Truth 新视角**渲染的一致性——两者分开报告。
- `proj_*`：统一投影纹理的结果，与模型原生纹理分开。
- `geo_*`：与 GT 网格比较（Chamfer、F-score、Normal Consistency、Volumetric IoU、Silhouette IoU）；`icp_` 前缀为刚体 ICP 对齐后的结果。
- 没有 Ground Truth 的指标显示 **N/A**，不会编造数值；失败的方法保留失败原因。
- 绿色加粗 = 最佳，浅绿 = 次佳。可用 `sort_by="列名"` 排序。
""")
code(r"""
table = runner.evaluate(results, sample, deep=DEEP_METRICS, styled=True)
display(table)
df = runner.evaluate(results, sample, deep=False)
unavail = {n: r.metadata.get("deep_metrics_unavailable") for n, r in results.items() if r.ok and r.metadata.get("deep_metrics_unavailable")}
if unavail:
    print("以下深度指标不可用（显示为 N/A）：", json.dumps(unavail, ensure_ascii=False))
""")

md("## 15. 性能对比\n\n模型加载时间、推理时间、总时间、峰值显存、顶点 / 面数、文件大小，以及质量–时间散点图。")
code(r"""
perf_cols = [c for c in ["method", "status", "time_model_load_s", "time_inference_s", "time_geometry_s", "time_texture_s",
                         "time_method_s", "time_total_s", "peak_vram_mb", "vertex_count", "face_count",
                         "file_size_mb", "gpu_name"] if c in df.columns]
display(df[perf_cols])
_figs = runner.performance(results, sample)
""")

md(r"""
## 16. 数据集批量评估

对 `DATASET_DIR` 下的每个角色目录运行所有方法，并统计每个方法各指标的 **Mean / Std**、**Success Rate** 与 **Failure Count**。
（同样使用结果缓存；上面已经跑过的角色不会重复推理。）
""")
code(r"""
dataset_results = runner.run_dataset(DATASET_DIR, DATASET_METHODS or METHODS)
summary, per_character = runner.dataset_summary(dataset_results)
_out = runner.output_root / "_reports" / "dataset"
_out.mkdir(parents=True, exist_ok=True)
summary.to_csv(_out / "dataset_summary.csv", index=False)
per_character.to_csv(_out / "dataset_per_character.csv", index=False)

# 每个方法：成功率 / 失败数 + 主要指标的 Mean ± Std（只统计成功的样本；没有 GT 的指标为 N/A）
_main = [c for c in ["geo_chamfer_l1", "geo_fscore@0.02", "geo_normal_consistency", "in_psnr_fg", "nv_psnr_fg",
                     "nv_mask_iou", "time_method_s"] if f"{c}_mean" in summary.columns]
_show = summary[["method", "n_characters", "success_count", "failure_count", "success_rate"]].copy()
for c in _main:
    _show[c] = [("N/A" if pd.isna(m) else f"{m:.4g} ± {sd:.2g}") for m, sd in zip(summary[f"{c}_mean"], summary[f"{c}_std"])]
display(_show)
display(per_character[["character", "method", "status"] + [c for c in _main if c in per_character.columns]])
runner.last_sample = sample     # 恢复为当前角色，供后续导出使用
""")

md(r"""
## 17. 导出实验报告

导出到 `outputs/_reports/<角色>/`：`results.csv / results.json / results.xlsx`、`comparison.png`、`geometry_comparison.png`、
`texture_comparison.png`、`comparison.mp4`、`report.html`，以及可直接粘贴到论文里的 LaTeX 表格 `results.tex`。
""")
code(r"""
files = runner.export_report(results, sample)
display(pd.DataFrame(sorted(files.items()), columns=["文件", "路径"]))
_tex = files.get("results.tex")
if _tex and Path(_tex).exists():
    print(Path(_tex).read_text(encoding="utf-8"))
""")

md(r"""
## 附：接入自己的算法

**方式一：直接导入已有网格**（最快，不需要写 Pipeline）：

```python
runner.import_mesh(method_name="ours", mesh_path="path/to/mesh.glb")
```

网格需为 canonical 朝向（`+Y` 向上、正面朝 `+Z`）；否则用 `raw_to_canonical=` 传入 4×4 旋转矩阵。导入后它会参与上面所有的渲染、对比与评测。
也可以直接把上面配置单元里的 `OURS_MESH` 设成网格路径。

**方式二：注册自定义 Pipeline**（模板见 `src/animemv3d/pipelines/custom.py`）：

```python
from animemv3d import BasePipeline, RawOutput, register_pipeline

@register_pipeline("ours")
class OursPipeline(BasePipeline):
    display_name = "Ours"

    def reconstruct(self, prepared, ctx):
        # prepared.views[name].image  : 预处理后的 RGBA 图 (H,W,4) uint8
        # prepared.cameras[name]      : 对应相机（c2w、内参、azimuth 等）
        mesh_path = my_algorithm(prepared, seed=ctx.seed, out_dir=ctx.raw_dir)
        return RawOutput(mesh_path=str(mesh_path))      # 带纹理时用 textured_mesh_path=

results["ours"] = runner.run_one("ours", sample)
```

注册后 `"ours"` 可以直接写进 `METHODS`，自动获得缓存、标准化、统一渲染、纹理投影、评测与报告导出。
""")

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
out = Path(sys.argv[1])
out.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, str(out))
print("written", out, len(cells), "cells")
