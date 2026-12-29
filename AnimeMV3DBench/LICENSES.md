# 第三方代码、权重与许可证

本项目（`src/`、`workers/`、`scripts/`、`configs/`、`notebooks/`、`tests/`）自身的代码以 MIT 许可发布。
**本仓库不包含、也不再分发任何第三方模型代码或权重**：官方仓库由 `scripts/setup.py` 按固定 commit 克隆到 `third_party/`，
权重由 `scripts/download_weights.py`（或首次运行时）从 HuggingFace 下载到 `checkpoints/`，两者都被 `.gitignore` 排除。

下表是开发时核对到的许可信息摘要（核对日期 2026-12-29），**不构成法律意见**；每一项的详细依据（文件、条款）见
`docs/adapters/<方法>.md` 的“许可证”一节。使用前请阅读各上游仓库的原文。

## 模型

| 方法 | 官方仓库（固定 commit） | 代码许可 | 权重（HuggingFace，固定 revision） | 权重许可 | 需要特别注意 |
|---|---|---|---|---|---|
| Pixal3D-MV | [TencentARC/Pixal3D](https://github.com/TencentARC/Pixal3D) @ `f7cf3842` | MIT | `TencentARC/Pixal3D` @ `b0cb2e1b` | MIT | 运行时加载 DINOv3 权重（Meta DINOv3 License，自定义许可）；`NOTICE` 含 Responsible Use 指引；HF 模型卡带 `extra_gated_eu_disallowed` 标记 |
| Hunyuan3D-2mv | [Tencent-Hunyuan/Hunyuan3D-2](https://github.com/Tencent-Hunyuan/Hunyuan3D-2) @ `f8db6309` | Tencent Hunyuan 3D 2.0 Community License | `tencent/Hunyuan3D-2mv` @ `3a761b53`、`tencent/Hunyuan3D-2` @ `9cd649ba` | 同左 | **不适用于欧盟、英国、韩国**；**输出不得用于改进其它 AI 模型**（不能当训练数据 / 伪真值 / 蒸馏目标）；月活超过 100 万的商用需另行授权；非 OSI 开源许可 |
| TRELLIS | [microsoft/TRELLIS](https://github.com/microsoft/TRELLIS) @ `193e0502` | MIT | `microsoft/TRELLIS-image-large` @ `25e0d31f` | MIT | 带纹理 GLB 的生成依赖 nvdiffrast 与 diff-gaussian-rasterization（均仅限非商业研究 / 评估）；另有 GPL 系依赖（pymeshfix、igraph、plyfile） |
| InstantMesh | [TencentARC/InstantMesh](https://github.com/TencentARC/InstantMesh) @ `08822c52` | Apache-2.0（仓库顶层） | `TencentARC/InstantMesh` @ `b785b4ec`、`facebook/dino-vitb16` @ `f205d5d8` | Apache-2.0 | 仓库内几何 / 渲染相关文件带 NVIDIA 专有版权头；依赖 nvdiffrast（非商业） |
| LGM | [3DTopia/LGM](https://github.com/3DTopia/LGM) @ `fe8d12cf` | MIT | `ashawkey/LGM` @ `bc0097d2` | MIT | 必需的 diff-gaussian-rasterization 为 Gaussian-Splatting License（非商业）；官方网格提取依赖 nvdiffrast（非商业）与 pymeshlab（GPL-3.0） |
| StableNormal | [Stable-X/StableNormal](https://github.com/Stable-X/StableNormal) @ `594b9346` | Apache-2.0 | `Stable-X/yoso-normal-v0-3` @ `2202fcb6`（可选 `Stable-X/stable-normal-v0-1` @ `4362d11c`） | 模型卡标注 Apache-2.0 | 权重基于 Stable Diffusion 2.x 微调，上游为 CreativeML Open RAIL++-M；模型卡未说明二者关系 |
| Continuous Remeshing | [Profactor/continuous-remeshing](https://github.com/Profactor/continuous-remeshing) @ `2e556421` | MIT | — | — | — |
| nvdiffrast | [NVlabs/nvdiffrast](https://github.com/NVlabs/nvdiffrast) @ `253ac4fc`（v0.4.0；TRELLIS / InstantMesh / LGM 环境使用 v0.3.3） | NVIDIA Source Code License (1-Way Commercial) | — | — | **仅限非商业的研究或评估用途** |
| NOVA-3D | [skyiron/NOVA-3D-anime](https://github.com/skyiron/NOVA-3D-anime) @ `6a11f102` | **仓库没有 LICENSE 文件** | 未公开 | — | 状态 `blocked`：没有公开预训练权重、没有许可证，本项目只保留只读克隆用于核查，不运行、不复制其代码 |

## 本项目直接依赖的开源库（主环境）

| 库 | 许可 | 用途 |
|---|---|---|
| three.js r170（含 OrbitControls、GLTFLoader；打包后的文件位于 `src/animemv3d/rendering/assets/three_bundle.min.js`） | MIT（许可全文见同目录 `THREE_LICENSE.txt`） | Notebook / HTML 交互式三维查看器 |
| NumPy、SciPy、scikit-image、pandas、Matplotlib | BSD 系 | 数值计算、marching cubes、表格与图表 |
| Numba | BSD-2-Clause | 软件光栅化器 |
| trimesh、xatlas（Python 绑定）、tqdm、PyYAML、Jinja2 | MIT | 网格读写、UV 展开等 |
| Pillow | HPND | 图像读写 |
| imageio、imageio-ffmpeg | BSD-2-Clause | 转台视频（imageio-ffmpeg 自带的 FFmpeg 二进制为 LGPL / GPL 构建） |
| PyTorch、torchvision | BSD-3-Clause | 仅用于可选的深度指标 |
| lpips | BSD-2-Clause | LPIPS 指标（AlexNet 权重按需下载） |
| transformers、huggingface_hub | Apache-2.0 | CLIP / DINOv2 相似度、权重下载 |
| 指标模型权重 `openai/clip-vit-base-patch32`、`facebook/dinov2-small` | MIT / Apache-2.0 | 仅在计算深度指标时按需下载 |

## 使用上的结论

- 本项目定位为**非商业科研对比**。多个模型的关键依赖（nvdiffrast、diff-gaussian-rasterization）只允许非商业研究 / 评估用途，
  商业化使用前必须逐项重新核实。
- **Hunyuan3D-2mv 的输出只能作为对比基线**，不要把它的结果当作训练数据或伪真值去训练 / 改进你自己的模型；
  在欧盟、英国、韩国境内按其许可证没有使用授权。
- 发表论文时请按各上游项目的要求引用，并如实标注改造版基线（InstantMesh-Adapted、LGM-Adapted）
  与实验性基线（Normal-Remesh、Generative-Refine 不是任何论文的官方实现）。
