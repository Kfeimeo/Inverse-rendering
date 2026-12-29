# 实现状态（IMPLEMENTATION_STATUS）

最后更新：2026-12-29。**本文件只记录真实发生过的运行结果**；没有运行过的项目一律写“未验证”。

## 1. 开发 / 验证机器

| 项目 | 检测结果 |
|---|---|
| 操作系统 | Ubuntu 24.04（x86_64，非 WSL） |
| GPU / CUDA / NVIDIA 驱动 | **无**（`nvidia-smi` 不存在，`torch.cuda.is_available() = False`） |
| CPU / 内存 / 磁盘 | 4 核 / 15 GB / 约 50 GB 可用 |
| Python / Conda | 系统 Python 3.13；无 conda（环境用 uv 创建在 `envs/` 下，未改动系统 Python） |
| 工具链 | git、gcc 13.3、cmake、ninja、ffmpeg 可用；无 nvcc |

结论：这台机器**不能运行任何依赖 CUDA 的模型**。下面的状态因此分成“真实跑通”“CPU 冒烟”“未验证”三类。

## 2. 验证级别的含义

| 记号 | 含义 |
|---|---|
| 单元测试通过 | 框架代码（不含任何深度模型）的 pytest 通过 |
| 环境已安装 | `scripts/setup.py` 真实执行成功，`logs/pip_freeze_<env>.txt` 为证 |
| 权重已下载 | `scripts/download_weights.py` 真实下载到 `checkpoints/` |
| 模型已加载 | worker 子进程真实加载了官方网络与官方权重 |
| 推理成功 | 官方网络真实完成前向推理并返回结果 |
| 网格已导出 | 得到了标准化网格 `geometry/mesh.obj` 并通过统一渲染 / 评测 |
| Notebook 跑通 | 该方法在 `notebooks/benchmark_executed.ipynb` 的那次端到端执行中成功 |
| 静态核对 | 只做了“对照官方源码写适配器 + `py_compile` + 协议层测试”，**没有运行过模型** |

## 3. 状态总表

| Method | Code | Environment | Weights | Inference | Mesh | Notebook |
|---|---|---|---|---|---|---|
| `pixal3d_mv` | 已写，静态核对 | **未验证**（需 CUDA 12.x；本机未安装） | 未下载（dry-run 确认仓库与 revision 可解析，22.4 GB + DINOv3） | **未验证** | **未验证** | 显示 `unavailable`（符合预期） |
| `hunyuan3d_2mv` | 已写，静态核对 | **未验证**（本机未安装） | 未下载（dry-run 可解析，4.6 GB + 13.6 GB） | **未验证** | **未验证** | 显示 `unavailable` |
| `trellis` | 已写，静态核对 | **未验证**（本机未安装） | 未下载（dry-run 可解析，2.8 GB） | **未验证** | **未验证** | 显示 `unavailable` |
| `instantmesh` | 已写；CPU 冒烟路径实测 | CPU 变体已安装（`logs/setup_instantmesh.log`）；**CUDA 变体未验证** | 已下载（1.8 GB） | **CPU 冒烟成功**：官方 `forward_planes` + FlexiCubes，`grid_res=96`（非官方降级）；官方 128 分辨率与 nvdiffrast 贴图**未验证** | 成功（顶点色网格；官方 UV 贴图分支未验证） | 成功（`ANIMEMV3D_CPU_SMOKE=1`） |
| `lgm` | 已写；CPU 冒烟路径实测 | CPU 变体已安装（`logs/setup_lgm.log`）；**CUDA 变体未验证** | 已下载（0.8 GB） | **CPU 冒烟成功**：官方 U-Net 前向 + Gaussian PLY；Gaussian 渲染**未验证** | 成功，但网格来自**非官方**的密度 marching cubes；官方 `convert.py` 网格提取**未验证** | 成功（`ANIMEMV3D_CPU_SMOKE=1`） |
| `visual_hull` | 已写，单元测试覆盖 | 主环境已安装 | 不需要 | 成功 | 成功 | 成功 |
| `normal_remesh` | 已写 | CPU 变体已安装（`logs/setup_normal.log`）；**CUDA 变体未验证** | 已下载（3.1 GB，turbo） | 成功（CPU）：官方 StableNormal + 官方 `MeshOptimizer`；nvdiffrast 后端**未验证** | 成功 | 成功 |
| `generative_refine` | 已写 | 同上 | 同上 | 成功（CPU）：初始网格用过 `instantmesh`（CPU 冒烟）；其它生成模型作初始网格**未验证** | 成功 | 成功 |
| NOVA-3D | 未写适配器 | 未创建 | 官方未发布 | **blocked** | 无 | 无 |

没有任何一项结果来自模拟输出、随机几何体或其它模型的替代。

## 4. 各方法详情

### 4.1 Pixal3D-MV / Hunyuan3D-2mv / TRELLIS —— 未验证

- 做了什么：克隆官方仓库到固定 commit，逐行阅读官方推理入口后编写 worker（`workers/{pixal3d,hunyuan,trellis}_worker.py`）、
  环境描述（`environments/*.yaml`）与配置；接口依据（文件:行号）、坐标变换推导和待确认事项记录在 `docs/adapters/<method>.md`。
- 验证到哪一步：`py_compile` 通过；协议层测试（缺视图 → `unsupported`、无 CUDA → 明确报错、不伪造输出）通过；
  权重仓库与 revision 用 `scripts/download_weights.py --dry-run` 确认存在。
- **没有做过**：创建环境、编译 CUDA 扩展、加载模型、推理、导出网格。这三个模型没有 CPU 路径。
- 在 GPU 机器上首次运行：`python scripts/setup.py --method <名称> && python scripts/download_weights.py --method <名称>`，然后
  `python -m pytest tests/test_gpu_smoke.py --run-gpu -k <名称>`。失败时日志在 `outputs/<角色>/<方法>/run.log`。
- 首跑时最可能需要调整的地方（各文档“待 GPU 验证”一节有完整清单）：
  1. 扩展库的编译 / wheel 版本与本机 CUDA、GCC 的匹配（spconv、nvdiffrast、diff-gaussian-rasterization、custom_rasterizer 等）；
  2. `raw_to_canonical` 朝向矩阵——TRELLIS 与 Hunyuan3D-2mv 的几何模型不接收相机，输出朝向只能按官方约定推导，
     框架会用输入轮廓检查 0/90/180/270° 并告警（`standardize.auto_orient`）；
  3. 低显存模式下的阶段式加载 / 卸载顺序。

### 4.2 InstantMesh-Adapted —— CPU 冒烟成功，GPU 官方设置未验证

- 真实运行：`logs/run_instantmesh_cpu_smoke.log`；Notebook 中的结果在 `outputs/character_001/instantmesh/`。
- 用的是官方 `InstantMesh` 重建网络与官方 `instant_mesh_large.ckpt`（严格加载），四张真实视图直接送入 `forward_planes`，跳过 Zero123++。
- 与官方设置的差异（都写在结果的 `metadata.notes` 里）：FlexiCubes 网格分辨率 128 → 96（官方分辨率在 CPU 上需要一次性分配约 15 GiB）；
  只输出顶点色（UV 贴图分支需要 nvdiffrast CUDA 上下文）；输入是正交图，按长焦透视近似。
- 这次运行证实了：相机约定、视图顺序、`raw_to_canonical` 朝向矩阵是对的（输出朝向与输入一致，非对称特征在正确一侧）。
- 安装时发现并修正：torch 2.1.0 的 `torch.utils.cpp_extension` 需要 `pkg_resources`，环境里必须固定 `setuptools==69.5.1`。

### 4.3 LGM-Adapted —— CPU 冒烟成功，官方网格提取未验证

- 真实运行：`logs/run_lgm_cpu_smoke.log`；结果在 `outputs/character_001/lgm/`。
- 用的是官方 LGM U-Net 与官方 `model_fp16_fixrot.safetensors`，四张真实视图 + 官方 Plücker 射线嵌入，跳过 ImageDream / MVDream；
  输出原始 Gaussian PLY（`raw/gaussians.ply`）。
- **网格不是官方方法提取的**：官方 `convert.py`（Gaussian → NeRF → mesh）必须 CUDA，这里用了 worker 里的
  `compat_density_mc`（对 Gaussian 密度场做 marching cubes），结果 `metadata.mesh_extraction` 标注为“非官方”。
  因此 LGM 行的几何 / 纹理数值**不能代表官方 LGM 的网格质量**，只说明适配器的输入、相机和坐标处理是通的。
- 少于 4 个视图：返回 `unsupported`，不复制图片（真实 worker 已测，`tests/test_missing_views.py`）。

### 4.4 Visual Hull —— 成功

- 128³ / 256³ / 512³、分块处理、正交 + 透视、严格 / 容错模式、marching cubes、Taubin 平滑、统一纹理投影，全部有单元测试。

### 4.5 Normal-Remesh / Generative-Refine（实验性）—— CPU 成功，GPU 后端未验证

- 真实运行：`logs/run_normal_remesh_character_001.log`，结果在 `outputs/character_001/{normal_remesh,generative_refine}/`
  （法线图在 `normals/`，优化前后对比、中间网格、损失曲线在 `refine/`）。
- 用的是官方 StableNormal（`yoso-normal-v0-3`，CPU float32，4 个视图约 2 分钟）与官方 Continuous Remeshing 的 `MeshOptimizer`。
- CPU 后备路径用项目自带的软件光栅化器求可见性、SDF 形式的轮廓损失（定义见 `docs/adapters/normal_remesh.md` 第 6 节）；
  **nvdiffrast 后端（GPU 上的默认路径）没有运行过**，两种后端的结果不保证一致。
- 法线方向约定已验证：把 GT 网格的带明暗渲染图送入 StableNormal，预测法线与 GT 法线的平均余弦为 0.96（逐轴相关 0.98 / 0.85 / 0.78）。
- 优化器本身已验证：用 GT 渲染的法线图作目标时，Visual Hull 初始网格的 Chamfer-L1 从 0.043 降到 0.031–0.033、F@0.02 从 0.60 升到 0.71–0.75。
- **实测到的局限（重要）**：见第 6 节。在纯色平涂、没有任何明暗的输入上，StableNormal 给出的法线近似平坦，
  法线引导细化会把几何“压平”，结果比初始网格更差。这是方法本身在该类输入上的表现，不是运行错误。

### 4.6 NOVA-3D —— blocked

官方仓库（`skyiron/NOVA-3D-anime` @ `6a11f102`）没有公开任何预训练权重，没有 LICENSE 文件，推理脚本依赖多份未发布的辅助文件；
唯一途径是从头训练，不在本项目范围内。完整的缺失资源清单见 `docs/adapters/nova3d.md`。
本项目不提供 `nova3d` pipeline，也不会用其它模型冒充它；`scripts/setup.py --method nova3d` 只会报告 blocked。

## 5. 框架组件

| 组件 | 状态 |
|---|---|
| 环境检测（`scripts/check_environment.py`） | 已运行 |
| 安装脚本（`scripts/setup.py`） | `main`、`normal_remesh --cpu`、`instantmesh --cpu`、`lgm --cpu` 真实执行成功；GPU 变体（含自动安装 CUDA Toolkit 的 conda 步骤、`scripts/quickstart_gpu.sh`）只做过 `--dry-run`，**未验证** |
| 权重下载（`scripts/download_weights.py`） | `--dry-run` 对全部方法通过；真实下载了 StableNormal、InstantMesh、LGM |
| 预处理 / 相机 / 坐标 / Visual Hull / 标准化 / 纹理投影 / 渲染 / 指标 / 缓存 / 注册表 / worker 协议 | 单元测试通过 |
| 交互式三维查看器（three.js，离线内嵌） | 已生成 `viewer.html` 并在 Notebook 中嵌入；**没有在真实浏览器里人工检查过交互** |
| 报告导出（csv / json / xlsx / png / mp4 / html / LaTeX） | 已真实生成，见 `outputs/_reports/character_001/` |
| 深度指标（LPIPS / CLIP / DINOv2） | 见第 6 节说明 |
| 命令行（`run_pipeline.py` / `run_benchmark.py` / `evaluate.py`） | `run_pipeline.py` 多次真实运行；另外两个经测试套件与 Notebook 间接覆盖 |

### 测试

`envs/main/bin/python -m pytest tests -q` 的完整输出在 `logs/pytest_main.log`。
GPU 冒烟测试（`tests/test_gpu_smoke.py`，`--run-gpu`）在本机全部按原因跳过，属于**未验证**。

最近一次完整运行（修复两个由测试发现的 bug 之后）：**297 passed, 9 skipped**（4 分 43 秒，4 核 CPU）。
跳过的 9 个：7 个 GPU 冒烟测试（需 `--run-gpu`）、2 个慢测试（512³ Visual Hull、Notebook 端到端执行，需 `--run-slow`；
这两个慢测试此前单独运行通过）。之后只改动了安装脚本 / worker 启动环境变量 / 文档，并重跑了 `test_worker_subprocess.py` 与
`test_pipeline_registry.py`（75 passed）。

| 测试文件 | 内容 |
|---|---|
| `test_camera_convention.py` / `test_camera_projection.py` | 坐标系、方位角、left/right 约定、正交 / 透视投影，用非对称测试角色检查前后左右不混淆 |
| `test_image_preprocessing.py` | 抠图、统一高度、居中、不裁剪、不独立拉伸、关闭预处理 |
| `test_visual_hull.py` / `test_mesh_normalization.py` / `test_texture_projection.py` | 雕刻、网格提取、标准化及其逆变换、纹理投影与覆盖率 |
| `test_metrics_identity.py` | 同一网格 / 同一图像自比较时各指标取到理论最优值；无 GT 时为 N/A |
| `test_cache.py` / `test_pipeline_registry.py` | 实验哈希、命中 / 失效、归档不删除；注册表与自定义 Pipeline |
| `test_worker_subprocess.py` / `test_missing_views.py` | worker 协议、异常与超时处理；缺视图时返回 `unsupported` 且不伪造输出（含真实 worker） |
| `test_notebook_execution.py` | Notebook 结构检查 + 快速模式端到端执行（慢测试） |
| `test_gpu_smoke.py` | 各模型的真实推理冒烟（需要 GPU、环境与权重；本机全部跳过） |

## 6. 实测结果

以下数值全部来自本机 CPU 上的真实运行（`outputs/<角色>/<方法>/metrics.json`），输入是程序化生成的合成测试角色，GT 网格已知。
**它们只用来说明流程和指标计算是通的，不能当作各方法质量的结论**：InstantMesh / LGM 用的是带非官方降级设置的 CPU 冒烟路径，
三个主力模型（Pixal3D-MV、Hunyuan3D-2mv、TRELLIS）没有结果。图像指标使用统一投影纹理。

**`character_001`（合成测试角色，纯色平涂（无明暗））**

| 方法 | Chamfer-L1 ↓ | F@0.02 ↑ | 法线一致性 ↑ | 输入视角 Mask IoU ↑ | 新视角 Mask IoU ↑ | 新视角 PSNR(fg) ↑ | 面数 | 方法耗时 (s) |
|---|---|---|---|---|---|---|---|---|
| Visual Hull | 0.042 | 0.610 | 0.766 | 0.993 | 0.725 | 9.53 | 212836 | 2.5 |
| InstantMesh-Adapted（CPU 冒烟，grid 96） | 0.022 | 0.851 | 0.839 | 0.906 | 0.869 | 13.04 | 19568 | 60.1 |
| LGM-Adapted（CPU 冒烟，非官方网格提取） | 0.025 | 0.794 | 0.739 | 0.788 | 0.775 | 10.37 | 32276 | 44.7 |
| Normal-Remesh（CPU） | 0.042 | 0.624 | 0.629 | 0.979 | 0.753 | 9.98 | 83854 | 692.5 |
| Generative-Refine（CPU，初始网格 = InstantMesh） | 0.028 | 0.760 | 0.643 | 0.979 | 0.844 | 11.67 | 63306 | 226.4 |

**`character_002`（合成测试角色，带固定灯光的明暗）**

| 方法 | Chamfer-L1 ↓ | F@0.02 ↑ | 法线一致性 ↑ | 输入视角 Mask IoU ↑ | 新视角 Mask IoU ↑ | 新视角 PSNR(fg) ↑ | 面数 | 方法耗时 (s) |
|---|---|---|---|---|---|---|---|---|
| Visual Hull | 0.043 | 0.597 | 0.775 | 0.991 | 0.718 | 8.80 | 208948 | 3.8 |
| InstantMesh-Adapted（CPU 冒烟，grid 96） | 0.019 | 0.893 | 0.870 | 0.941 | 0.895 | 12.68 | 18944 | 128.3 |
| LGM-Adapted（CPU 冒烟，非官方网格提取） | 0.029 | 0.734 | 0.756 | 0.771 | 0.733 | 9.23 | 35904 | 89.7 |
| Normal-Remesh（CPU） | 0.032 | 0.736 | 0.706 | 0.957 | 0.807 | 10.37 | 75606 | 721.6 |
| Generative-Refine（CPU，初始网格 = InstantMesh） | 0.018 | 0.868 | 0.791 | 0.985 | 0.897 | 12.05 | 61138 | 150.3 |

（“方法耗时”是 4 核 CPU 上的时间，`character_002` 运行时还有其它任务并行，仅供参考，不代表 GPU 上的速度。）

从这两组结果能读出的事实：

- **平涂输入（character_001）上法线引导细化是负收益**：Generative-Refine 把 InstantMesh 初始网格的 F@0.02 从 0.851 降到 0.760；
  Normal-Remesh 相对 Visual Hull 只有 0.610 → 0.624，法线一致性反而从 0.766 降到 0.629。
  原因是 StableNormal 在没有任何明暗线索的纯色图上给出近似平坦的法线（与 GT 法线平均余弦只有约 0.70）。
- **有明暗的输入（character_002）上结果好转但不稳定**：Normal-Remesh 相对 Visual Hull 的 F@0.02 从 0.597 升到 0.736、Chamfer 从 0.043 降到 0.032；
  Generative-Refine 相对 InstantMesh 初始网格 Chamfer 0.019 → 0.018、F@0.02 0.893 → 0.868（基本持平，略降）。
- 因此这两个实验性基线的默认权重（`lambda_normal / lambda_mask / lambda_lap / lambda_edge`）**没有在真实设定图上调过**，
  真实的二次元设定图通常是平涂 + 线稿，请先在 Notebook 第 7.7 节查看 `normals/` 里的法线图是否合理，再决定是否使用。
- Visual Hull 的“输入视角 PSNR / Mask IoU”天然很高（它就是由输入轮廓雕刻出来的），新视角指标才反映它的真实质量。

**关于已执行的 Notebook**：`notebooks/benchmark_executed.ipynb` 是 `ANIMEMV3D_CPU_SMOKE=1` 下的一次完整执行（26 个代码单元全部执行，无报错），
提交前用 `tools/slim_notebook.py` 移除了交互式查看器约 20 MB 的内嵌输出。那次执行时 LPIPS 因 lpips 权重在新版 PyTorch 下加载失败而显示 N/A；
该问题随后已修复（`src/animemv3d/evaluation/image_metrics.py`），`outputs/` 里 `character_001` 的 LPIPS 已补算，`character_002` 的深度指标未计算。

## 7. 开发阶段

| 阶段 | 内容 | 状态 |
|---|---|---|
| 1 | 环境检测、项目结构、统一数据类型、Pipeline Registry、Visual Hull、Renderer、Notebook 最小闭环 | 完成 |
| 2 | Pixal3D-MV 与 TRELLIS 适配器 | 代码完成；**GPU 上未验证** |
| 3 | Hunyuan3D-2mv 适配器（几何 / 纹理分阶段） | 代码完成；**GPU 上未验证** |
| 4 | 统一坐标系、相机、渲染和纹理投影 | 完成 |
| 5 | InstantMesh-Adapted 与 LGM-Adapted | 代码完成；CPU 冒烟成功；官方 GPU 设置未验证 |
| 6 | StableNormal + Continuous Remeshing 实验性基线 | 完成（CPU 实测）；nvdiffrast 后端未验证 |
| 7 | 评价指标、缓存、报告和批量测试 | 完成 |
| 8 | 接口整理、README、自定义算法接入模板 | 完成 |

## 8. 已知问题与限制

1. 所有 CUDA 路径都没有运行过（见第 3、4 节）。首次在 GPU 上运行出现问题是预期之内的，请以 `run.log` 为准逐项修正。
2. 自带样例是程序化生成的测试角色，不是真实设定图；本文件中的所有数值只说明流程可用，**不是对各方法质量的评价**。
3. 标准化按包围盒把高度归一到 1.0：如果某个方法漏掉了脚或头顶的饰品，它的整体缩放会偏，输入视角指标随之下降
   （例如本次 LGM 的腿部缺失）。几何指标另外报告了 ICP 对齐后的版本（`icp_` 前缀）。
4. 纯色背景抠图默认只移除与图像边框连通的背景，被手臂 / 头发围住的背景空洞会保留为前景；
   可用 `preprocess.background_hole_min_area` 打开封闭空洞移除（有误删白色衣服的风险），或直接提供带 alpha 的 PNG。
5. 统一纹理投影的可见性判断在遮挡边缘约 1 像素范围内可能有轻微串色。
6. 法线引导类方法在 CPU 上很慢（单个角色 5–15 分钟），GPU 上的速度未测。
7. 本机 GPU 显存 / 进程级显存统计路径没有被执行过（`peak_vram_mb` 在所有 CPU 运行中为空）。
