# AnimeMV3DBench

**多视图二次元角色三维重建 Benchmark 框架**
（Sparse-view 3D Anime Character Reconstruction from Character Design Sheets）

输入同一角色的正面 / 背面 / 左侧 / 右侧设定图，用多种开源三维重建算法恢复带纹理的三维模型，
并在**统一的预处理、相机、渲染、纹理投影和评价指标**下进行公平对比。全部流程可以在一个 Jupyter Notebook 里运行、可视化、评估和导出报告，
也可以用命令行批量运行。框架为科研使用设计，后续接入自己的算法只需要几行代码。

> **当前验证状态请先看 [`IMPLEMENTATION_STATUS.md`](IMPLEMENTATION_STATUS.md)。**
> 开发机**没有 NVIDIA GPU**，所以各方法的验证程度不同：
> - 已真实跑通（CPU）：框架本身、Visual Hull、StableNormal + 法线引导优化（Normal-Remesh / Generative-Refine 的 CPU 后备路径）；
> - 已用官方网络 + 官方权重在 CPU 上做过冒烟运行（带非官方降级设置，仅验证适配器）：InstantMesh-Adapted、LGM-Adapted；
> - **尚未做过任何真实推理**（必须 CUDA）：Pixal3D-MV、Hunyuan3D-2mv、TRELLIS——适配器已按官方源码逐项核对并写好，
>   在带 GPU 的机器上首次运行时可能需要小幅修正；所有 GPU 路径（含 nvdiffrast 优化后端、官方纹理烘焙）都属于未验证。

---

## 1. Baseline 一览

| Pipeline ID | 方法 | 说明 | 运行条件 |
|---|---|---|---|
| `pixal3d_mv` | Pixal3D-MV | 官方 `inference_mv.py` 多视图流程与多视图权重；自动生成 `transforms.json` | CUDA |
| `hunyuan3d_2mv` | Hunyuan3D-2mv | 官方多视图几何 + Hunyuan3D-Paint；支持 geometry-only | CUDA |
| `trellis` | TRELLIS | 官方 `run_multi_image`（stochastic / multidiffusion） | CUDA |
| `instantmesh` | **InstantMesh-Adapted** | 跳过 Zero123++，真实视图直接送入官方重建网络 | CUDA |
| `lgm` | **LGM-Adapted** | 跳过 ImageDream / MVDream；固定 4 视图，不足时 `unsupported` | CUDA |
| `visual_hull` | Visual Hull | 传统轮廓雕刻，不需要预训练模型 | CPU |
| `normal_remesh` | Normal-Remesh（实验性） | StableNormal + Continuous Remeshing；**非论文官方实现** | CUDA（有 CPU 后备） |
| `generative_refine` | Generative-Refine（实验性） | 生成式初始网格 + 法线 / 轮廓细化 | CUDA（有 CPU 后备） |
| — | NOVA-3D | **blocked**：无公开权重、无许可证 | — |

原则：优先使用官方实现和官方权重；不重新实现已有网络；不使用商业 API；
**不用模拟输出、随机几何体或其它模型冒充目标算法**——跑不了的方法只会如实显示 `unavailable / unsupported / failed` 和原因。

---

## 2. 快速开始

```bash
# 1) 主环境（Notebook / 渲染 / 评测 / Visual Hull）。装在项目内的 envs/main，不会改动你已有的 Python / Conda 环境
python scripts/setup.py --method main

# 2) 检查环境：系统、GPU、工具链，以及每个方法的 Installed / Weights / CUDA / Available
envs/main/bin/python scripts/check_environment.py

# 3) 不需要 GPU 就能跑的基线
envs/main/bin/python scripts/run_pipeline.py --method visual_hull --input data/inputs/character_001

# 4) 打开 Notebook
envs/main/bin/python -m jupyter notebook notebooks/benchmark.ipynb
```

### 2.1 在带 NVIDIA GPU 的机器上运行（推荐流程）

前提：Linux 或 WSL2、NVIDIA 驱动正常（`nvidia-smi` 可用）、git、**Miniconda 或 Mamba**（强烈建议，见下）。

```bash
# 一键：安装全部环境 → 下载权重 → 检查 → 运行 benchmark → 导出报告
bash scripts/quickstart_gpu.sh data/inputs/character_001

# 只要其中几个方法（显存 / 磁盘有限时）
METHODS="visual_hull trellis instantmesh lgm" bash scripts/quickstart_gpu.sh data/inputs/character_001
```

或者分步执行（每一步都可以单独重跑；某个方法失败不影响其它方法）：

```bash
python scripts/setup.py --method trellis              # ① 克隆官方仓库（固定 commit）+ 创建 envs/trellis + 编译 CUDA 扩展
python scripts/download_weights.py --method trellis   # ② 下载官方权重到 checkpoints/（可省略，首次运行时会按需下载）
python scripts/check_environment.py                   # ③ 看 Installed / Weights / CUDA / Available 四列是否都是 yes
envs/main/bin/python -m pytest tests/test_gpu_smoke.py --run-gpu -k trellis   # ④ 该方法的真实推理冒烟测试
python scripts/run_pipeline.py --method trellis --input data/inputs/character_001          # ⑤ 跑单个方法
python scripts/run_benchmark.py --input data/inputs/character_001 \
    --methods visual_hull,pixal3d_mv,hunyuan3d_2mv,trellis,instantmesh,lgm,normal_remesh,generative_refine   # ⑥ 全部方法 + 报告
python scripts/setup.py --method all                  # 一次装完全部方法
```

`scripts/` 下的脚本可以直接用系统的 `python` 启动：缺依赖时它们会自动改用 `envs/main` 的解释器。

各环境的要求（写在 `environments/<env>.yaml`，安装时自动处理）：

| 方法 | 环境 | PyTorch / CUDA | 需要的 CUDA Toolkit | 权重体积 |
|---|---|---|---|---|
| `pixal3d_mv` | `envs/pixal3d` | 2.6.0 / cu124 | 12.4 | 约 23.5 GB |
| `hunyuan3d_2mv` | `envs/hunyuan` | 2.5.1 / cu121 | 12.1 | 约 18.2 GB |
| `trellis` | `envs/trellis` | 2.4.0 / cu118 | 11.8（GCC ≤ 11） | 约 4 GB |
| `instantmesh` | `envs/instantmesh` | 2.1.0 / cu121 | 12.1 | 约 1.8 GB |
| `lgm` | `envs/lgm` | 2.1.0 / cu118 | 11.8（GCC ≤ 11） | 约 0.8 GB |
| `normal_remesh` / `generative_refine` | `envs/normal` | 2.2.0 / cu121 | 12.1 | 约 3.1 GB |

- **CUDA Toolkit 是自动安装的**：这些模型的 CUDA 扩展需要 `nvcc` 现场编译，而且各自要求的版本不同。
  机器上有 conda / mamba 时，`setup.py` 会把匹配版本的 `cuda-toolkit`（以及需要时的 GCC 11）装进**该方法自己的环境**，
  不改动系统的 CUDA；worker 运行时也会自动使用环境内的 `nvcc / gcc / ninja`。
  没有 conda 时退回 uv / venv，此时需要系统上已有版本匹配的 CUDA Toolkit（`nvcc` 在 PATH 中或设置 `CUDA_HOME`），
  或加 `--cuda-toolkit skip` 明确使用系统的。
- NVIDIA 驱动需要足够新以支持上表中最高的 CUDA 版本（12.4 → 驱动 ≥ 550）。
- 显存：默认开启低显存模式（`LOW_VRAM = True` / 不加 `--no-low-vram`）。各模型的官方显存需求见其仓库说明；
  显存不足导致的 OOM 会被记录为该方法 `failed`（日志 `outputs/<角色>/<方法>/run.log`），不影响其它方法。
- `nvidia-smi` 不可见但确实有 GPU（部分容器）时加 `--gpu` 强制安装 GPU 变体；`--dry-run` 只打印将要执行的命令。
- 想复用已有环境：设置 `ANIMEMV3D_PYTHON_<ENV>=/path/to/python`（例如 `ANIMEMV3D_PYTHON_TRELLIS`）。
- **诚实提示**：GPU 安装与推理路径在开发时没有 GPU 可验证（见 `IMPLEMENTATION_STATUS.md`）。首次运行如果某一步失败，
  先看 `logs/setup_<env>.log` 或 `run.log` 的最后几十行；`docs/adapters/<方法>.md` 的“待 GPU 验证”一节列出了最可能需要调整的地方。

### 2.2 没有 NVIDIA GPU 时

**没有 NVIDIA GPU 时能做什么**（都已在开发机上实测）：

```bash
# Visual Hull：纯 CPU
# Normal-Remesh / Generative-Refine：StableNormal 在 CPU 上推理 + 软件光栅化的优化后备路径（慢：单个角色约 10–15 分钟）
python scripts/setup.py --method normal_remesh --cpu
envs/main/bin/python scripts/run_pipeline.py --method normal_remesh --input data/inputs/character_001

# InstantMesh / LGM 的 CPU 冒烟路径：官方网络 + 官方权重，但带有**非官方的降级设置**，只用于验证适配器，不能当作论文数据
python scripts/setup.py --method instantmesh --cpu && python scripts/setup.py --method lgm --cpu
envs/main/bin/python scripts/run_pipeline.py --method instantmesh --input data/inputs/character_001 \
    --set method_config.allow_cpu=true --set params.texture_mode=vertex_color --set params.grid_res=96
envs/main/bin/python scripts/run_pipeline.py --method lgm --input data/inputs/character_001 \
    --set method_config.allow_cpu=true --set params.mesh_extraction=compat_density_mc --set params.gaussian_render=false
```

Notebook 里对应的开关是环境变量 `ANIMEMV3D_CPU_SMOKE=1`（见第 3 节配置单元）。
Pixal3D-MV、Hunyuan3D-2mv、TRELLIS 没有 CPU 路径（依赖 CUDA 专用的稀疏卷积 / 光栅化扩展）。

### 2.3 其它说明

- 有 conda / mamba 时用它创建环境，否则用 [uv](https://github.com/astral-sh/uv)，最后退回 `python -m venv`。
- 每个环境的依赖写在 `environments/<env>.yaml`，安装日志在 `logs/setup_<env>.log`，装好后的精确版本在 `logs/pip_freeze_<env>.txt`。
- 磁盘：全部模型的环境 + 权重合计约 80–120 GB，建议按需安装。

---

## 3. 准备输入

```
data/inputs/character_001/
├── front.png      # 正面
├── back.png       # 背面
├── left.png       # 左侧
├── right.png      # 右侧
└── cameras.json   # 可选：相机类型 / 内外参；没有时按标准正交四视图处理
```

- 推荐带 alpha 的 RGBA PNG；纯色背景会自动扣除（也可选 `rembg`），在 `configs/default.yaml` 的 `preprocess` 中设置。
- 四张图尺寸、人物大小不一致没关系：预处理会**各向同性**缩放统一人物高度并居中，不裁剪头发 / 鞋子，也不会独立拉伸某个视图。
- 一张横排设定图可以用 `ReconstructionInput.from_sheet(...)` 切分；**不会用生成模型补全缺失视角**。
- 视图不足时每个方法按官方能力处理：例如 LGM 少于 4 个视图直接返回 `unsupported`，绝不复制图片冒充。
- **left / right 的含义**：默认指**相机位置**（`left.png` 由位于世界 `-X` 一侧的相机拍摄，画面中角色面朝图像右方；`right.png` 相反）。
  如果你的设定图按“角色自己的左 / 右”命名，把 `configs/cameras.yaml` 的 `left_right_convention` 改为 `character`。
  Notebook 第 6 节的投影测试图可以一眼看出有没有弄反。
- Ground Truth（可选）：`data/ground_truth/<角色名>/` 下放 GT 网格（`ground_truth.glb` 等）与 / 或 `novel_views/*.png + cameras.json`；没有时相关指标显示 N/A。

仓库自带的 `character_001 / character_002` 是**程序化生成的非对称测试角色**（`src/animemv3d/utils/synthetic.py`），
只用于验证相机约定与跑通流程——它们是无光照的纯色渲染，不代表真实设定图的难度。

---

## 4. 统一 API

```python
from animemv3d import ReconstructionInput, PipelineRegistry, BenchmarkRunner

sample = ReconstructionInput.from_directory("data/inputs/character_001", seed=42)
# 或：ReconstructionInput(front="front.png", back="back.png", left="left.png", right="right.png",
#                        camera_type="orthographic", seed=42)

# 单个方法
pipeline = PipelineRegistry.create("visual_hull")
result = pipeline.run(sample, output_dir="outputs/character_001/visual_hull")
result.show(); result.show_mesh(); result.show_turntable()

# 多个方法
runner = BenchmarkRunner(methods=["pixal3d_mv", "hunyuan3d_2mv", "trellis", "visual_hull"],
                         seed=42, use_cache=True, continue_on_error=True)
results = runner.run(sample)
runner.compare(results)                 # 多方法 × 8 视角对比矩阵
df = runner.evaluate(results)           # 定量评估（pandas DataFrame）
runner.export_report(results)           # csv / json / xlsx / png / mp4 / html / LaTeX
```

`ReconstructionResult` 的字段：`method_name, status, mesh_path, textured_mesh_path, projected_mesh_path, raw_mesh_path,
gaussian_path, texture_paths, normal_paths, render_paths, runtime_seconds, timings, peak_vram_mb, vertex_count, face_count,
seed, config, error_message, log_path, metrics, metadata`；`status ∈ {success, failed, unsupported, unavailable}`。

命令行：

```bash
python scripts/run_pipeline.py  --method trellis --input data/inputs/character_001 --set params.multi_image_mode=multidiffusion
python scripts/run_benchmark.py --input data/inputs/character_001 --methods visual_hull,trellis,lgm
python scripts/run_benchmark.py --dataset data/inputs                 # 多角色：Mean / Std / Success Rate / Failure Count
python scripts/evaluate.py      --input data/inputs/character_001 --deep --report   # 只评测已有结果
```

---

## 5. 接入自己的算法

**最快：导入已有网格**（canonical 朝向：`+Y` 向上、正面朝 `+Z`；否则传 `raw_to_canonical=` 4×4 矩阵）

```python
runner.import_mesh(method_name="ours", mesh_path="path/to/mesh.glb")
```

**完整接入：注册 Pipeline**（模板与说明见 `src/animemv3d/pipelines/custom.py`）

```python
from animemv3d import BasePipeline, RawOutput, register_pipeline

@register_pipeline("ours")
class OursPipeline(BasePipeline):
    display_name = "Ours"

    def reconstruct(self, prepared, ctx):
        # prepared.views[name].image：预处理后的 RGBA (H,W,4)；prepared.cameras[name]：相机（c2w / 内参 / 方位角）
        mesh_path = my_algorithm(prepared, seed=ctx.seed, out_dir=ctx.raw_dir)
        return RawOutput(mesh_path=str(mesh_path))     # 带纹理：textured_mesh_path=...
```

之后把 `"ours"` 写进 `METHODS` 即可，自动获得缓存、标准化、统一渲染、统一纹理投影、评测和报告。
需要独立环境的算法可以继承 `WorkerPipeline`，按 [`docs/WORKER_PROTOCOL.md`](docs/WORKER_PROTOCOL.md) 写一个 worker。
对比图里预留的 **Ours (TBD)** 行会被自动填上。

---

## 6. 设计要点

### 6.1 多环境隔离
不同模型依赖互相冲突的 PyTorch / CUDA / 扩展版本，因此每个模型有独立环境 `envs/<name>/`。
Notebook 只在主环境里运行，通过子进程调用 `workers/<model>_worker.py --input request.json --output response.json`；
模型代码不会被 import 进主环境，进程退出后显存自动释放。

### 6.2 坐标系与相机
- canonical 世界系：右手、`+Y` 向上、角色正面朝 `+Z`；方位角绕 `+Y`（0° 正面，90° 相机在 `+X`，180° 背面，270° 相机在 `-X`）。
- 相机 `c2w` 用 OpenGL 约定（相机看向 `-Z`）；像素 `u` 向右、`v` 向下。
- 默认正交；支持透视、自定义 `c2w / w2c / 内参 / 方位角 / 俯仰角 / FOV / ortho scale`（`cameras.json`）。
- 每个适配器负责把统一相机转换成该模型自己的约定。模型只支持透视时用长焦近似，
  并在 `result.metadata["camera_model_used"]` 里如实记录（不会写成“严格正交”）。
- 没有相机输入的模型（TRELLIS、Hunyuan3D-2mv 的几何模型）输出朝向可能与 canonical 相差 90° / 180°：
  标准化时会用输入轮廓检查四个偏航角并在日志里告警（`standardize.auto_orient: warn | apply | off`）。

### 6.3 标准化输出
保留模型原始输出（`raw/`），另外生成标准化模型：Y-up、统一高度（1.0）与中心、保存变换矩阵（`standardization.json`）。
**默认不简化网格、不删除小连通块**（蝴蝶结、饰品等细小部件不会被当成噪声清掉）。

### 6.4 统一渲染
所有方法用同一个渲染器（CPU 软件光栅化，确定性输出）、同一套相机、灯光、背景与分辨率：
`textured / unlit / clay / normal / depth / silhouette / wireframe` 七种模式；四个输入视角 + 八个固定视角（含 45° 斜向）+ 俯 / 仰视；36 帧转台 MP4。

### 6.5 统一纹理投影
xatlas 展 UV → 把输入视图投影到表面，z-buffer 可见性判断、按法线夹角加权、多视图融合、接缝外扩、不可见区域单独标记并统计覆盖率。
它是一个**公共后处理**：模型原生纹理（`native`）与统一投影纹理（`projected`）始终分开保存、分开评测，互不覆盖。

### 6.6 指标
- 几何（需要 GT 网格）：Chamfer-L1 / L2²、F-score@{0.01, 0.02, 0.05}、Precision、Recall、Normal Consistency、Volumetric IoU、Silhouette IoU；另报告刚体 ICP 对齐后的版本（`icp_` 前缀）。
- 图像：PSNR、SSIM、LPIPS、CLIP 相似度、DINOv2 相似度、Mask IoU；**输入视角（`in_`）与新视角（`nv_`，需要 GT 渲染）分开报告**；区域包括整图 / 前景，可在配置里指定面部框。
- 性能：模型加载、推理、几何、纹理、方法总时间、端到端时间；峰值显存同时记录 PyTorch allocator 口径与进程级（nvidia-smi）口径并注明；顶点 / 面数、文件大小。
- **没有 Ground Truth 的指标一律显示 N/A，不会编造数值。**

### 6.7 缓存与可复现
缓存键 = 方法名 + 适配器版本 + 输入图像内容哈希 + seed + 相机 + 预处理设置 + 全部参数 + 官方仓库 commit + 权重 revision + worker 文件哈希 + 设备。
命中时直接读取结果；参数变化或 `FORCE_RERUN` 时旧结果被**移动**到 `outputs/<角色>/_archive/`，不会被删除。
官方仓库与权重都固定到具体 commit / revision；随机种子固定。

---

## 7. 目录结构

```
AnimeMV3DBench/
├── README.md  IMPLEMENTATION_STATUS.md  LICENSES.md  requirements.txt  pyproject.toml
├── configs/          default.yaml  cameras.yaml  <method>.yaml（每个方法的仓库 commit / 权重 revision / 参数）
├── environments/     <env>.yaml（每个独立环境的 Python / torch / pip 依赖）
├── notebooks/        benchmark.ipynb  benchmark_executed.ipynb（开发机上真实执行后的副本）
├── data/             inputs/<角色>/  ground_truth/<角色>/
├── src/animemv3d/    registry / runner / types / cache / environment / config
│   ├── pipelines/    base  worker_base  standardize  各方法的 Pipeline  custom（接入模板）
│   ├── preprocessing/  geometry/  texture/  rendering/  evaluation/  utils/
├── workers/          <model>_worker.py（在各自环境里运行）  _common.py  normal_optimize.py
├── scripts/          check_environment / setup / download_weights / run_pipeline / run_benchmark / evaluate
├── docs/             WORKER_PROTOCOL.md  adapters/<method>.md（官方接口核对记录、坐标推导、许可证）
├── tests/            单元测试 + GPU 冒烟测试（默认跳过）
├── tools/            build_notebook.py（Notebook 由它生成；改 Notebook 结构时改这个脚本再重新生成）
├── third_party/      官方仓库克隆（不入库）    checkpoints/  权重缓存（不入库）    envs/  各环境（不入库）
├── outputs/          运行结果与报告            logs/  安装 / 测试 / 运行日志
```

---

## 8. 测试

```bash
envs/main/bin/python -m pytest tests -q              # 框架单元测试（CPU，几分钟）
envs/main/bin/python -m pytest tests -q --run-slow   # 另含 Notebook 端到端执行等慢测试
envs/main/bin/python -m pytest tests -q --run-gpu    # 各模型的 GPU 冒烟测试（需已安装环境与权重）
```

测试使用程序化生成的非对称测试角色验证相机约定、投影、预处理、Visual Hull、标准化、纹理投影、指标、缓存、注册表、
worker 子进程协议和缺视图处理。测试网格只用于测试框架代码，不会被当作任何模型的输出。

---

## 9. 公平性说明（写论文前请读）

- **InstantMesh-Adapted / LGM-Adapted** 跳过了官方流程里的多视图扩散模型，输入相机分布与官方训练 / 推理不同，
  结果不能等同于官方完整流程，图表中必须保留 “-Adapted” 标注。
- **Hunyuan3D-2mv** 的官方纹理阶段默认只参考正面图并由模型重新生成各视角贴图，不是多视图纹理融合。
- **TRELLIS** 的多图条件不含相机；**Pixal3D-MV / InstantMesh / LGM** 只支持透视相机，正交设定图是近似输入。
- **Normal-Remesh / Generative-Refine** 是本项目组合官方组件得到的实验性基线，不是任何论文的官方实现；
  其 CPU 后备路径与 GPU 路径的轮廓损失形式不同，结果不保证一致。
- 比较几何时建议同时看 `projected` 纹理下的图像指标与纯几何指标，避免把“纹理生成能力”和“几何质量”混在一起。
- 各模型的许可限制（尤其 Hunyuan3D-2mv 的地域与输出使用限制、多个依赖的非商业限制）见 [`LICENSES.md`](LICENSES.md)。

## 10. 许可证

本项目自身代码以 MIT 许可发布。第三方模型、权重与依赖的来源和许可见 [`LICENSES.md`](LICENSES.md)。
