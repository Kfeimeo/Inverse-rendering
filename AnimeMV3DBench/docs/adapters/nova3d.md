# NOVA-3D 可复现性检查

- 论文：NOVA-3D: Non-overlapped Views for 3D Anime Character Reconstruction（arXiv:2405.12505，v1，2024-05-21）
- 官方仓库：<https://github.com/skyiron/NOVA-3D-anime>，本地 `third_party/NOVA-3D-anime`，
  commit `6a11f10226f78c4d371343501a71a8ba9e5b865c`（2024-03-14，“Add files via upload”，整个仓库只有这 1 个 commit）
- 检查日期：2026-12-29。检查方式：阅读仓库源码 + 用 curl 检查链接状态与公开文件列表。**没有下载任何大文件，没有运行任何推理。**

下文 `文件:行号` 均相对 `third_party/NOVA-3D-anime/`。

---

## 结论：`blocked`（未实现 Adapter，未产生任何推理结果）

**原因一句话**：官方没有公开任何预训练权重，仓库没有许可证，推理脚本又依赖一批未发布的辅助文件；
唯一的出路是用 NOVA-Human 数据集从头训练（官方配置为 4 GPU、25000 kimg），不属于本 Benchmark “不重新训练已有模型”的范围。

因此本项目**不提供** `nova3d` pipeline，也不会用其他模型或模拟输出代替它。状态表应填写：

| Method | Code | Environment | Weights | Inference | Mesh | Notebook |
|---|---|---|---|---|---|---|
| NOVA-3D | 仅官方仓库（未写 Adapter） | 未创建 | **官方未发布** | 未运行（blocked） | 无 | 无 |

---

## 缺失资源清单

| # | 缺失项 | 推理时是否必需 | 证据 |
|---|---|---|---|
| 1 | **预训练生成器权重** `./_train/eg3dc/runs/<name>/<version>/network-snapshot-<epoch>.pkl`（README 中的 `human_mv_panic3d_mask_encoder_attention-00001-000920`、`multi_panic3d-00000-002040`） | 必需 | 加载路径写死在 `_train/eg3dc/util/eg3dc_v1.py:40`；仓库内 `_train/eg3dc/runs/` 目录不存在，且 `.gitignore:12,56,63` 排除了 `*.pkl` 与 `**/runs`；全仓库没有任何 `.pkl/.ckpt/.pt/.pth/.safetensors`；README 全文（104 行）没有权重下载链接 |
| 2 | ResNet 特征提取器权重 `./_train/danbooru_tagger/runs/waning_kate_vulcan0001/checkpoints/epoch=0022-val_f2=0.4461-val_loss=0.0766.ckpt` | 必需 | `_train/danbooru_tagger/helpers/katebackbone.py:13-14`；该目录不在仓库中 |
| 3 | PCA 参数 `./_data/lustrous/preprocessed/minna_resnet_feats_ortho/pca.pkl` | 必需 | `_scripts/eval/human_generate.py:101-104`；`_data/` 不在仓库中（`.gitignore:60,62`） |
| 4 | 数据划分文件 `./_data/lustrous/subsets/human_rutileEB_test.csv` 等 | 官方推理脚本必需 | `_scripts/eval/human_generate.py:67`；在公开的数据集分享目录里也没有看到（见“数据集”一节） |
| 5 | 许可证 | 使用/再分发的前提 | 仓库内没有任何 LICENSE 文件（`find -iname "*license*"` 无结果）；`https://raw.githubusercontent.com/skyiron/NOVA-3D-anime/<commit>/LICENSE` 返回 **404**；README 与 arXiv 摘要页均未声明许可 |
| 6 | README 提到的 `environment.yaml` | 环境搭建 | `README.md:27`；仓库根目录没有该文件（raw 链接 **404**），只有 `requirements.txt`（不含 torch）和继承自 EG3D 的 `_train/eg3dc/src/environment.yml`（pytorch 1.11.0 / cudatoolkit 11.1） |
| 7 | README 提到的训练脚本路径 `./_train/eg3dc/runs/.../*.sh` | 仅训练 | `README.md:36,40`；实际脚本在 `_configs/nova_human/`、`_configs/nova_head/` 下 |
| 8 | 训练初始化用的判别器 `./_data/eg3d/networks/ffhq512-128.pkl` | 仅训练 | `_configs/nova_human/human_multi_view_panic3d_mask_encoder_attention_train_4gpu.sh:33` |
| 9 | 项目主页 | 获取权重/补充说明的唯一可能渠道 | 见下表 |

第 2、3 项沿用了 PAniC-3D 的命名（见下文“代码来源”），其中第 2 项**可能**包含在 PAniC-3D 官方发布包里，
但本次没有核实；即使能拿到，第 1 项缺失仍然使推理无法进行。

---

## 链接检查结果

| 链接 | 来源 | 结果 |
|---|---|---|
| `http://124.70.164.141:8083/`（Project Page） | `README.md:6` | 从本环境**无法连接**（curl 返回 000）。本环境的出站请求经过代理，无法区分“服务器已下线”与“代理不放行该 IP/端口”，请在本地浏览器再确认一次 |
| `https://wanghongsheng01.github.io/NOVA-3D/` | arXiv 摘要页给出的项目地址 | **HTTP 404** |
| `https://www.alipan.com/s/FqiHyraNCZd`（Dataset） | `README.md:6,63` | 页面 HTTP 200；匿名接口显示分享 “NOVA-Human” 有效、无提取码、无过期时间 |
| `https://arxiv.org/abs/2405.12505` | 论文 | 可访问；摘要页未提及权重或许可证 |
| GitHub 仓库 `LICENSE`、`environment.yaml`（固定 commit 的 raw 链接） | — | 均 **HTTP 404**；`README.md` 为 200 |
| HuggingFace 模型搜索 `NOVA-3D` | `https://huggingface.co/api/models?search=NOVA-3D` | 返回的 14 个结果全部是名字相近的无关 SDXL 模型（“Nova 3DCG XL”等），**没有 NOVA-3D 的重建权重** |

没有检查的渠道：GitHub Releases / Issues（本会话对该仓库的 GitHub API 访问未开通）、百度网盘等其他中文网盘、作者主页。
如果作者在这些地方另外发布过权重，本结论需要更新。

---

## 数据集（NOVA-Human）的可得性

阿里云盘分享的顶层目录（匿名列目录接口，未下载）：`Sample dataset/`、`ortho/`、`ortho_katepca_chonk/`、`ortho_mask/`、
`ortho_xyza/`、`rgb/`、`rgb_mask/`、`xyza/`，以及 `human_rutileE_meta.json`（161.9 MB），与 `README.md:66-74` 的结构一致。

- 数据以多个数 GB 的**自解压 `.exe` 压缩包**形式存放（例如 `ortho/data0.exe` 约 2.37 GB）；下载需要登录阿里云盘账号。
- 分享目录里**没有**任何 checkpoint / `.pkl` 权重文件，也没有看到 `subsets/*.csv` 划分文件和 `pca.pkl`。
- HuggingFace 上有第三方镜像 `ljsabc/NOVA-Human-Mirror-Purged`（数据集，`license: unknown`，1436 个文件、约 40.1 GB，
  目录结构相同，同样不含任何权重文件）。它不是官方发布，数据许可不明。

数据集可得只意味着“理论上可以重新训练”，不改变 blocked 的结论。

---

## 即使拿到权重，接入本 Benchmark 还需要解决的问题

1. **官方推理是数据集驱动的，没有“任意图片”入口**。`_scripts/eval/human_generate.py`：
   - `:32` 只接受 `dataset ∈ {human, ecrutileE, multi}`；`:37` 通过 `DatabackendMinna` 按数据集内部 ID 读图；
   - `:65-73` 输入来自 `human_rutileE/ortho/.../front` 与 `.../back`；
   - `:19` 把 `CUDA_VISIBLE_DEVICES` 写死为 `'1'`（单卡机器上会找不到 GPU）。
2. **只使用正面 + 背面两张正交图**（`:119-135`：`image_ortho_front`、`image_ortho_back` 及各自的 ResNet 特征）。
   这与论文题目“Non-overlapped Views”一致。本项目的 left / right 视图无法被该模型利用，
   所以它在本 Benchmark 里只能作为“2 视图”方法参与比较，必须在表格中注明。
3. **输入域要求**：512×512、白底、与 NOVA-Human 渲染一致的正交取景与人物占比（`:121-122,131-132`）；
   还需要用第 2、3 项的 tagger + PCA 提取特征。真实设定图与该分布的差异未知。
4. **输出不是带纹理的网格**：脚本保存的是 marching cubes 结果的 pickle（顶点、面、法线、密度值以及逐顶点颜色，
   `:142-149`，实现见 `_util/eg3d_metrics3d.py`）和若干视角的渲染图。要进入统一评测需要自己把它转成带顶点色的 GLB；
   没有 UV 纹理。
5. **环境老旧**：EG3D 系代码（PyTorch 1.11 / CUDA 11.1，自定义 CUDA 算子需在运行时编译），在新显卡/新驱动上需要额外适配。

---

## 代码来源与许可证风险

- 仓库基于 **PAniC-3D**（<https://github.com/ShuhongChen/panic3d-anime-reconstruction>）修改：
  `_env/project_config.bashrc:4,6-7` 仍写着 `PROJECT_NAME=panic3d-anime-reconstruction`；
  `_configs/Experiments.md:7` 保留了 PAniC-3D README 的句子，但下载链接为空（`[drive folder]()`）。
- PAniC-3D 又基于 NVIDIA **EG3D**：`_train/eg3dc/src/` 下有 107 个文件带 NVIDIA 版权头
  （如 `legacy.py` 的 `SPDX-License-Identifier: LicenseRef-NvidiaProprietary`）。
- NOVA-3D 仓库本身**没有 LICENSE 文件**。在没有许可证的情况下，默认不授予复制、修改、再分发的权利；
  上游 EG3D 的源码许可为 NVIDIA 的非商业许可。本项目因此只在 `third_party/` 保留官方仓库的只读克隆用于核查，
  不复制、不修改其代码。

---

## 如果以后要解除 blocked

需要同时满足：

1. 作者公开 `network-snapshot-*.pkl`（至少是 NOVA-Human 全身模型），并说明许可；
2. 拿到 tagger checkpoint 与 `pca.pkl`（或作者提供等价的特征提取脚本与参数）；
3. 写一个绕开 `DatabackendMinna` 的单样本入口：读入 front/back 两张 RGBA 图 → 按官方预处理生成
   `image_ortho_front/back` 与 `resnet_chonk_*` → 调用 `ueg3d.load_eg3dc_model`（`_train/eg3dc/util/eg3dc_v1.py`）
   与官方的 marching cubes → 导出带顶点色的网格；
4. 在独立环境（PyTorch 1.11 系）里做 GPU 冒烟测试后，才能在状态表中把 Inference / Mesh 标为成功。

可行的替代做法（需要用户自己决定，不在本次范围内）：联系论文作者索取权重；
或者用 NOVA-Human 自行训练（官方配置 `--gpus=4 --batch=16 --kimg=25000`，
`_configs/nova_human/human_multi_view_panic3d_mask_encoder_attention_train_4gpu.sh:28-30`），
但那样得到的不是官方权重，论文对比中必须注明为“自行复现训练”。
