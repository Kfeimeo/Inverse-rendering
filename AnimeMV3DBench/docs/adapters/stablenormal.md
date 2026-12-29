# StableNormal 适配说明（stage = `normals`）

- 官方仓库：<https://github.com/Stable-X/StableNormal>，本项目固定 commit `594b934630ab3bc71f35c77d14ec7feb98480cd0`（`third_party/StableNormal`）
- Worker：`workers/normal_worker.py`；环境：`environments/normal.yaml`
- 论文：StableNormal: Reducing Diffusion Variance for Stable and Sharp Normal（SIGGRAPH Asia 2024，arXiv:2406.16864）

> **验证状态（如实说明）**：本文在**没有 GPU、没有安装 torch** 的机器上完成。
> 已做：通读源码、核对 import 路径/函数签名/参数名、查询 HuggingFace 文件列表、`py_compile`、
> 用“假 torch”桩验证 worker 的文件读写与坐标翻转逻辑。
> **未做**：依赖安装、权重下载、模型加载、真实推理。凡标注“未验证”的结论都需要 GPU 冒烟测试确认。

下文的 `文件:行号` 均相对 `third_party/StableNormal/`。

---

## 1. 官方入口与真实签名

官方推荐用法是 `torch.hub`（`README.md:58`、`README.md:72`、`README.md:78`）：

```python
predictor = torch.hub.load("Stable-X/StableNormal", "StableNormal_turbo", trust_repo=True)
normal_image = predictor(input_image)
```

`hubconf.py` 中的真实定义：

| 对象 | 位置 | 签名 |
|---|---|---|
| 完整版入口 | `hubconf.py:249-250` | `StableNormal(local_cache_dir=None, device="cuda:0", yoso_version='yoso-normal-v0-3', diffusion_version='stable-normal-v0-1') -> Predictor` |
| Turbo 入口 | `hubconf.py:298-299` | `StableNormal_turbo(local_cache_dir=None, device="cuda:0", yoso_version='yoso-normal-v0-3') -> Predictor` |
| 推理 | `hubconf.py:152-159` | `Predictor.__call__(img, resolution=1024, match_input_resolution=True, data_type=DataType.INDOOR, num_inference_steps=None) -> PIL.Image` |
| 迁移设备 | `hubconf.py:111-114` | `Predictor.to(device="cuda", dtype=torch.float16)`（只对 `self.model` 调 `.to`） |
| 数据类型 | `hubconf.py:14-17` | `DataType.INDOOR / OBJECT / OUTDOOR`，也接受小写字符串（`:173-174`） |

两个入口的区别：

- **turbo**（`hubconf.py:298-323`）：只加载 `YOSONormalsPipeline`，并传 `t_start=0`；单步预测
  （`stablenormal/pipeline_yoso_normal.py:515-533` 只调用一次 ControlNet + 一次 UNet）。
- **full**（`hubconf.py:249-296`）：`YOSONormalsPipeline` 作为 `x_start_pipeline`，再加载 `StableNormalPipeline`
  （带 DINOv2 语义引导的 ControlNet，默认 10 步，`stablenormal/pipeline_stablenormal.py:245,618-651`），
  调度器为 `HEURI_DDIMScheduler(prediction_type='sample', beta_start=0.00085, beta_end=0.0120, beta_schedule="scaled_linear")`。

版本分支（`hubconf.py:239-247,253-264`）：`yoso_version` 解析出的版本号 `< 1.5` 走 `stablenormal/` 包，
`>= 1.5` 走 `nirne/` 包（无文本编码器、无随机噪声输入，`nirne/pipeline_yoso_normal.py:445,554-556`）。

### 1.1 用本地源码加载（不联网更新仓库）

`torch.hub.load(<本地目录>, <入口名>, source="local", ...)` 可行：入口函数内部的
`from stablenormal.pipeline_yoso_normal import ...`（`hubconf.py:256-258,305`）依赖仓库根目录在 `sys.path` 中，
`torch.hub` 的本地模式会在调用入口期间临时加入；worker 另外用 `_common.add_repo_to_path` 显式加入，双保险。

```python
# workers/normal_worker.py 中的实际调用
predictor = torch.hub.load(repo_dir, "StableNormal_turbo", source="local", trust_repo=True,
                           local_cache_dir=None, device="cuda:0", yoso_version="yoso-normal-v0-3")
normal_png = predictor(rgba_pil, resolution=1024, match_input_resolution=True,
                       data_type="object", num_inference_steps=None)
```

`hubconf.py` 顶层 import（`:8-12`）需要：`torch`、`numpy`、`PIL`、`torchvision.transforms`、
`transformers` 的 `AutoImageProcessor / Mask2FormerForUniversalSegmentation / AutoModelForImageSegmentation`。
注意 `torchvision` **没有**写在 `requirements.txt` 里，环境文件已补上。

---

## 2. 权重

### 2.1 repo id 与本地目录规则

`hubconf.py:266-267,309`：

```python
yoso_weight_path      = os.path.join(local_cache_dir if local_cache_dir else "Stable-X", yoso_version)
diffusion_weight_path = os.path.join(local_cache_dir if local_cache_dir else "Stable-X", diffusion_version)
```

- 不给 `local_cache_dir`：得到 HF repo id `Stable-X/<version>`，经 HF 缓存按需下载
  （worker 通过 `_common.setup_hf_cache` 把 `HF_HOME` 指到 `checkpoints/<method>/hf_home`）。
- 给 `local_cache_dir`：从 `<local_cache_dir>/<version>/` 读取本地目录（`README.md:75-79`）。
- 加载参数固定为 `variant="fp16", torch_dtype=torch.float16, trust_remote_code=True`（`hubconf.py:269-273,311-316`）。
  `trust_remote_code` 是必须的：ControlNet 是权重仓库里自带的自定义类
  （`model_index.json` 中 `"controlnet": ["controlnetvae", "ControlNetVAEModel"]`，代码在 `controlnet/controlnetvae.py`）。
- 入口**不接受 revision 参数**。要固定权重版本，请由下载脚本用
  `huggingface_hub.snapshot_download(repo_id, revision=<sha>, local_dir=checkpoints/<method>/Stable-X/<version>)`
  预先下载；worker 会自动发现 `<checkpoint_dir>/Stable-X/<version>/model_index.json` 并把
  `<checkpoint_dir>/Stable-X` 作为 `local_cache_dir`（也可用 `params.local_cache_dir` 显式指定）。
  （风险提示：官方 issue #27 有用户报告本地目录加载 `yoso-normal-v0-3/vae` 时报
  “no file named diffusion_pytorch_model.fp16.bin”，无官方答复、原因不明——可能是本地目录缺少
  `*.fp16.safetensors`；若遇到，先核对文件是否下载完整，或退回 HF repo id + HF 缓存的方式。）

### 2.2 文件列表与大小（2026-12-29 通过 `https://huggingface.co/api/models/<repo>?blobs=true` 查询，未下载权重）

| HF 仓库 | 用途 | revision（查询时的 sha） | 需要的文件 | 大小 |
|---|---|---|---|---|
| `Stable-X/yoso-normal-v0-3` | turbo 默认；full 的 x_start | `2202fcb69960d94b437e06c19c556a12ceeb57c0` | 全部（controlnet 728.5 MB、text_encoder 680.8 MB、unet 1731.9 MB、vae 167.3 MB，均为 `*.fp16.safetensors`） | 约 3.31 GB |
| `Stable-X/stable-normal-v0-1` | full | `4362d11c636ef42ed117dd76984c7f2d83e6abd9` | 只需 `*.fp16.safetensors`（controlnet 728.5、dino_controlnet 749.7、text_encoder 680.8、unet 1731.9、vae 167.3 MB）+ json/txt/py | 约 4.06 GB（整个仓库含 `.bin` 共 12.2 GB，`.bin` 不需要） |
| `Stable-X/yoso-normal-v1-5` | 可选 turbo（走 `nirne/`） | `6f85465b17f4fb82a11f8dad487ddea19da87874` | 全部 | 约 2.63 GB |
| `Stable-X/yoso-normal-v1-8-1` | 可选 turbo（走 `nirne/`，面向物体） | `4dd7d000d76febb68254ebe27251c2cb79dc1c2a` | 全部 | 约 2.63 GB |

建议的 `allow_patterns`（full 的 `stable-normal-v0-1`）：`["*.json", "*.txt", "*.py", "*.fp16.safetensors"]`。

### 2.3 额外模型

| 模型 | 何时需要 | 依据 | 本项目是否使用 |
|---|---|---|---|
| DINOv2 ViT-L/14（`torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14')`，约 1.1 GB，缓存在 `TORCH_HOME`） | **仅 full**，构造 pipeline 时就会加载 | `stablenormal/pipeline_stablenormal.py:119,275` | full 时需要（首次需访问 GitHub 与 dl.fbaipublicfiles.com） |
| BiRefNet（`zhengpeng7/BiRefNet`） | `data_type="object"` **且输入不是 RGBA** | `hubconf.py:37-44,98-100,197-200` | **不使用**（见第 4 节） |
| Mask2Former（`facebook/mask2former-swin-large-cityscapes-semantic`） | `data_type="outdoor"` 且输入不是 RGBA | `hubconf.py:26-35,101-103` | 不使用 |

基座：UNet/ControlNet 的 `cross_attention_dim=1024`（`unet/config.json`、`controlnet/config.json`），即 Stable Diffusion 2.x 架构。

---

## 3. 输出法线图的坐标系与编码（重点）

### 结论

| | 约定 |
|---|---|
| 官方原始 PNG | `RGB = (n + 1) / 2`；相机（屏幕）空间 **+X 向左、+Y 向上、+Z 朝向观察者**（左手系，与 DSINE 相同）；背景像素被置为 `n=(1,1,1)`（纯白） |
| worker 另存的 `<view>_normal_cam.npy` | **OpenGL 相机空间**：+X 向右、+Y 向上、+Z 朝向相机；`n_saved = n_raw * (-1, 1, 1)`；float32 单位向量，背景/无效像素为 0 |

`n_saved` 的轴与协议中 `c2w`（OpenGL 相机约定）一致，所以 `n_world = c2w[:3,:3] @ n_saved`。

### 证据

1. **编码 `(n+1)/2`，官方不做任何轴翻转**
   - `hubconf.py:218-219`：`normal_map = (prediction.clip(-1, 1) + 1) / 2`，再乘 255 转 uint8。
   - 官方 demo `app.py:112-113` 与 `scripts/inference_object.py:106` 用
     `pipe.image_processor.visualize_normals(pipe_out.prediction)`，默认 `flip_x=flip_y=flip_z=False`，
     实现就是 `(img + 1.0) * 0.5 * 255`（diffusers v0.28.0 `pipelines/marigold/marigold_image_processing.py:493-499`）。
   - 预测值本身是 VAE 解码后逐像素归一化的 3 维向量（`stablenormal/pipeline_yoso_normal.py:602-622`）。

2. **轴方向：官方协作者在 issue #18 的明确答复**
   <https://github.com/Stable-X/StableNormal/issues/18>（“Normal orientation convention.”，2024-09-27，
   回答者 `lingtengqiu`，仓库 Collaborator；`README.md:3-5` 的作者列表中 Lingteng Qiu 标注为 Equal contribution）。原文给出坐标示意图：

   ```
                y
                ^
                |
                |
    x<-----
                /
               /
              z
   ```

   并写道：“Normal oriented is as the same way as DSINE, which is not the right-handed coordinate system but left-handed”。
   即 x 指向左、y 指向上、z 指向纸面外（朝向观察者）；x(左) × y(上) 指向纸面内，与 z 相反，所以是左手系，与原话一致。

3. **用官方 teaser 图逐像素核对**（`doc/StableNormal-Teaser.png`；仓库里是 Git LFS 指针，
   按指针从 `media.githubusercontent.com` 取回原图，sha256 与指针的 oid `c6816a2d…2844` 一致）。
   取左下角浴室场景的法线图，5×5 邻域平均后按 `n = rgb/255*2-1` 解码：

   | 采样位置（teaser 像素坐标） | RGB | 解码 n | 物理朝向 | 说明 |
   |---|---|---|---|---|
   | 地板 (400,765) | (126,255,128) | (−0.01, **+1.00**, +0.01) | 朝上 | → +Y 向上 |
   | 天花板 (430,395) | (128,1,144) | (0.00, **−0.99**, +0.13) | 朝下 | → +Y 向上 |
   | 画面左侧的墙 (345,560) | (43,126,222) | (**−0.66**, −0.01, +0.74) | 朝右、朝向相机 | 朝右的面 x 为负 → **+X 向左**；z 为正 → +Z 朝向观察者 |
   | 画面右侧的墙 (560,600) | (204,123,210) | (**+0.60**, −0.03, +0.65) | 朝左、朝向相机 | 朝左的面 x 为正 → +X 向左 |

   三条证据互相吻合。任务说明里“OpenGL 式编码下朝右的面偏红”的判断方法在这里得到的是**相反**结果
   （朝右的面偏蓝/青、朝左的面偏粉红），所以官方输出不是 OpenGL 式，需要翻转 X。

4. **不要被 diffusers 的注释误导**：StableNormal 复用了 Marigold 的 `MarigoldImageProcessor`，其
   `visualize_normals` 文档写的是“X 默认向右”（Marigold 模型的约定）。StableNormal 的训练数据约定不同，
   以上面第 2、3 条为准。

### 仍不确定的点（需 GPU 冒烟测试确认）

- issue #18 的答复时间（2024-09-27）早于 `nirne/` 分支对应的权重（`yoso-normal-v1-8-1` 的 HF 仓库创建于 2025-01-20；
  `v1-5` 的创建时间本次未查到）。这两个权重是否沿用同一轴约定，**没有找到直接证据**；默认的 `yoso-normal-v0-3`
  （HF 仓库创建于 2024-07-17）在该答复之前发布，适用该答复。
- 建议的自检：对程序生成的测试网格（`tests` 里的 ground-truth mesh）渲染正面图，跑 `stage=normals`，
  把 `front_normal_cam.npy` 与我们自己渲染的 OpenGL 相机空间法线比较平均角误差；
  同时比较“不翻转 X”的版本。正确约定的误差应明显更小。该检查应纳入真实模型的 GPU smoke test。

---

## 4. RGBA 输入与背景处理

官方 `Predictor.__call__` 对 RGBA 的处理（`hubconf.py:188-200`）：

1. `img.mode == 'RGBA'` 时走 `_process_rgba_image`（`:126-149`）：按 alpha 合成到**白色背景**，
   并以 `alpha > 128` 作为前景 mask；
2. **不调用任何分割模型**（`segmentation_handler.get_mask` 只在非 RGBA 分支里调用，`:197-200`）；
3. 推理后 `_apply_mask` 把背景处的预测置为 1（`:116-124`），因此原始 PNG 的背景是纯白。

本项目的预处理图片本来就是 RGBA，所以直接把 RGBA 的 PIL 图交给官方 Predictor 即可，
**不会下载/运行 BiRefNet**。若某视图图片没有 alpha，worker 用协议里的 `mask` 文件补 alpha；两者都没有则报错
（不隐式触发分割模型）。

`data_type`：RGBA 输入下它不影响 mask，只影响一个告警——`yoso_version > 1.5` 且 `data_type != OBJECT` 时
官方会提示“该版本未针对场景优化”（`hubconf.py:176-186`）。worker 默认传 `"object"`
（`yoso-normal-v1-5 / v1-8-1` 的模型卡也是这样调用的）。

---

## 5. 分辨率参数的真实含义

- `resolution`（Predictor 参数，默认 1024）：`resize_image` 把最长边缩放到 `resolution` 并取 64 的倍数（`hubconf.py:325-350`）。
- **网络实际处理分辨率**并不是 `resolution`：Predictor 调 pipeline 时只传 `match_input_resolution` 和可选的
  `num_inference_steps`（`hubconf.py:203-211`），pipeline 内部再把图缩放到
  `default_processing_resolution = 768`（`stablenormal/pipeline_yoso_normal.py:157,179,426-427,487-490`；
  HF 上的 `model_index.json` 没有覆盖该值），输出再双线性放回（`:545-547`）。
- 因此 worker 另外提供 `params.processing_resolution`：通过设置 pipeline 的公开属性
  `predictor.model.default_processing_resolution` 生效（不改官方代码）；默认 `null` = 官方的 768；
  必须是 8 的倍数，`0` 表示按 resize 后的原生分辨率处理（官方 `check_inputs` 的规则，`:216-226`）。
- `match_input_resolution`：worker 固定为 `True`。原因：为 `False` 时 pipeline 输出的最长边是 768，而官方 mask 是
  `resolution` 尺寸，`_apply_mask` 会因形状不一致出错（除非 `resolution == 768`）；并且下游需要与输入逐像素对齐的法线。
- `match_input_resolution=True` 时官方最后用 LANCZOS 把 8-bit 法线图缩放回原尺寸（`hubconf.py:223-227`）。
  若输入尺寸本身不是“最长边 = resolution 且为 64 的倍数”，前景边界像素会混入背景白色；
  worker 在这种情况下默认把 npy 的有效区域向内腐蚀 1 像素（`params.erode_px` 可覆盖）。
  协议默认的 1024×1024 输入 + `resolution=1024` 不会发生回缩放。
- `num_inference_steps`：full 默认 10（`pipeline_stablenormal.py:245`）；turbo 是单步，参数只经过 `check_inputs`
  校验，不改变采样（`pipeline_yoso_normal.py:424-425,515-533`）。

---

## 6. 能否在 CPU 上运行

| 变体 | CPU | 依据 |
|---|---|---|
| turbo | **理论上可以（未验证）** | 入口有 `device` 参数（`hubconf.py:298,321`）；pipeline 内部没有硬编码 cuda；`SegmentationHandler(device="cuda")` 只是保存字符串且懒加载（`:19-24`），RGBA 输入下不会被用到 |
| full | **不可以（不修改官方代码的前提下）** | `DINOv2_Encoder.__init__` 的 `device="cuda"` 默认值在 pipeline 构造时被直接使用：`self.model.eval().to(device)`（`stablenormal/pipeline_stablenormal.py:114,120,275`）；`encoder` 里 `x.to(self.device, ...)`（`:142`），而 `to()` 方法不更新 `self.device`（`:172-182`） |

半精度问题：两个入口都硬编码 `torch_dtype=torch.float16`（`hubconf.py:271,314`）。CPU 上 float16 卷积不可靠，
worker 在 `device=cpu` 时调用官方 `Predictor.to("cpu", torch.float32)`（`hubconf.py:111-114`）转成 float32。
权重仓库只有 fp16 文件，所以仍以 fp16 读入再转换。

CPU 资源估算（**估算，未实测**）：turbo 权重 fp16 约 3.3 GB，转 float32 后约 6.6 GB，
加上 768×768 下 UNet/ControlNet/VAE 的激活，峰值内存预计 10 GB 左右；每视图一次 ControlNet + 一次 UNet + VAE 编解码，
预计几十秒到数分钟。GPU 上 fp16 显存预计 5–8 GB（turbo）、8–12 GB（full），同样未实测。

官方没有提供低显存模式；worker 也没有自行添加（`request.low_vram` 对本 stage 无效）。

Windows 原生环境的坑：`os.path.join("Stable-X", yoso_version)` 会产生反斜杠，HF 报
`HFValidationError`（官方 issue #20）。请在 WSL2/Linux 运行，或使用 `local_cache_dir`。

---

## 7. 随机性与可复现

- `yoso-normal-v0-x`：初始 latent 由 `randn_tensor(generator=None)` 从**全局 RNG** 采样
  （`stablenormal/pipeline_yoso_normal.py:591-598`），Predictor 不暴露 `generator`。
  worker 在**每个视图推理前**调用 `_common.seed_everything(seed)`，使结果与视图顺序/数量无关。
- `yoso-normal-v1-5+`（`nirne/`）：`pred_latent = image_latent`（`nirne/pipeline_yoso_normal.py:554-556`），单步且不依赖噪声。
- GPU 上 fp16 卷积仍可能有非确定性的微小差异（未实测）。

---

## 8. Worker 输入输出

请求：`stage="normals"`，`views[*].image` 为 RGBA PNG，`device` 为 `cuda` 或 `cpu`。

`params`（全部进入缓存哈希）：

| 键 | 默认 | 说明 |
|---|---|---|
| `variant` | `"turbo"` | `"turbo"` / `"full"`（full 需要 CUDA） |
| `yoso_version` | `"yoso-normal-v0-3"` | 官方入口默认值；可换 `yoso-normal-v1-5`、`yoso-normal-v1-8-1` |
| `diffusion_version` | `"stable-normal-v0-1"` | 仅 full |
| `resolution` | `1024` | Predictor 的 `resolution` |
| `processing_resolution` | `null` | `null` = 官方 768 |
| `num_inference_steps` | `null` | `null` = 官方默认 |
| `data_type` | `"object"` | `indoor` / `object` / `outdoor` |
| `local_cache_dir` | `null` | 离线权重目录 |
| `erode_px` | `null` | `null` = 自动（发生回缩放时为 1，否则 0） |

输出（都在 `output_dir/normals/` 下）：

| 文件 | `extra_files` 键 | 内容 |
|---|---|---|
| `<view>_normal.png` | `normal_png_<view>` | 官方 Predictor 的原始输出，未做任何修改（原始约定，背景白色） |
| `<view>_normal_cam.npy` | `normal_cam_npy_<view>` | H×W×3 float32，OpenGL 相机空间单位法线，背景/无效像素为 0 |
| `<view>_normal_cam_vis.png` | `normal_vis_png_<view>` | RGBA 可视化：RGB = `(n_saved+1)/2`，alpha = 有效区域 |
| `normals_index.json` | `normals_index_json` | 与 `response.metadata` 相同的索引（各视图路径、约定、参数） |

`response.metadata` 关键字段：`normal_convention_raw`、`normal_convention_saved`、`raw_to_saved_flip=[-1,1,1]`、
`official_entry`、`variant`、`yoso_version`、`weights`、`device`、`dtype`、`resolution`、
`processing_resolution_effective`、`views`（每视图的有效像素数等）、`notes`。

npy 的“有效像素” = 官方前景（`alpha > 128`）∧ 解码向量模长在 (0.5, 1.5) 内（与官方
`stablenormal/metrics/compute_metric.py:131-132` 的前景判据相同）∧ 可选腐蚀。
npy 由官方 8-bit PNG 解码后重新归一化得到，量化引入的角度误差在 0.5° 以内；这样做是为了完全经过官方
`Predictor.__call__`，不绕到 pipeline 内部取浮点结果。

`stage="optimize"`：worker 只做分发，`from normal_optimize import run_optimize; run_optimize(req, resp)`
（`workers/normal_optimize.py` 与 worker 同目录）。

建议的 `configs/stablenormal.yaml` 片段（供参考，非本次交付文件）：

```yaml
method: stablenormal
env: normal
worker: workers/normal_worker.py
requires_cuda: false            # turbo 可 CPU（未验证）；full 必须 CUDA
repo:
  url: https://github.com/Stable-X/StableNormal
  commit: 594b934630ab3bc71f35c77d14ec7feb98480cd0
  dir: third_party/StableNormal
weights:
  - hf_repo: Stable-X/yoso-normal-v0-3
    revision: 2202fcb69960d94b437e06c19c556a12ceeb57c0
    allow_patterns: null
params:
  variant: turbo
  yoso_version: yoso-normal-v0-3
  resolution: 1024
  processing_resolution: null
  num_inference_steps: null
  data_type: object
```

---

## 9. 使用上的注意事项（科研公平性相关）

- 法线是**逐视图独立的单目估计**，定义在各视图自己的相机空间里，四个视图之间没有一致性约束。
- 模型在透视照片/渲染上训练；本项目的设定图是（近似）正交视图，属于分布外输入。
  官方 issue #41（“Anime content training”）也在讨论动漫内容的域差异。法线只应作为“法线引导细化”实验的输入，
  不应被当作真值。
- 默认权重 `yoso-normal-v0-3` 是官方入口默认值；`yoso-normal-v1-8-1` 是官方后来发布的面向物体的版本
  （查询时 HF 显示的下载量为 5109，高于 v0-3 的 1546）。两者效果差异未在本项目中评测，切换时请在实验配置里明确记录 `yoso_version`。

---

## 10. 许可证

| 对象 | 许可证 | 依据 |
|---|---|---|
| StableNormal 代码 | Apache-2.0 | `LICENSE.txt`；各源码文件头保留 Marigold / HuggingFace 的 Apache-2.0 版权声明 |
| 权重 `Stable-X/stable-normal-v0-1`、`yoso-normal-v0-3`、`yoso-normal-v1-5`、`yoso-normal-v1-8-1` | 模型卡标注 `license: apache-2.0` | 各仓库 `README.md` 的 YAML 头、HF API 的 `license:apache-2.0` 标签 |
| DINOv2（仅 full） | Apache-2.0 | facebookresearch/dinov2 仓库（未在本地核对文件，使用前请确认） |

提示：权重基于 Stable Diffusion 2.x 架构微调，而 SD 2.x 原始权重采用 CreativeML Open RAIL++-M 许可。
模型卡只写了 apache-2.0，没有说明与上游许可的关系；用于论文实验一般没有问题，若有再分发或商用需求请自行确认。
