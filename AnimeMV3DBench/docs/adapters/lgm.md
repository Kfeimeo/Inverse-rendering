# LGM 适配说明（Pipeline ID：`lgm`，显示名 LGM-Adapted）

- 官方仓库：<https://github.com/3DTopia/LGM>，本项目固定 commit `fe8d12cff8c827df7bb77a3c8e8b37408cb6fe4c`（`third_party/LGM`，未做任何修改）
- 权重：<https://huggingface.co/ashawkey/LGM>，固定 revision `bc0097d24ffc5efc2e6a216edd579128f85f53ab`，默认文件 `model_fp16_fixrot.safetensors`
- Worker：`workers/lgm_worker.py`；配置：`configs/lgm.yaml`；环境：`environments/lgm.yaml`
- 论文：LGM: Large Multi-View Gaussian Model for High-Resolution 3D Content Creation（ECCV 2024，arXiv:2402.05054）

下文的 `文件:行号` 均相对 `third_party/LGM/`；`kiui/...` 指 PyPI 上 `kiui==0.2.7` 的 wheel 内容。

---

## 0. 验证状态（请先读）

本适配器在**没有 GPU、没有安装 torch** 的机器上完成。

| 项目 | 状态 |
|------|------|
| 通读官方源码，逐项核对 import 路径 / 类名 / 函数签名 / 参数名 | 已做 |
| 下载并阅读 `kiui` 0.2.3 / 0.2.7 / 0.4.1、`tyro` 0.7.3 的 wheel 源码（只读，不安装） | 已做 |
| `python3 -m py_compile workers/lgm_worker.py` | 通过 |
| 相机与坐标推导的纯 numpy 数值自检（第 4.4 节） | 通过 |
| 干跑 worker 中 `import torch` 之前的全部分支（3 视图 → unsupported、缺方位 → unsupported、相机一致性检查、`require_cuda`、response 写出） | 通过 |
| 查询 HuggingFace 文件列表 / revision / 许可证字段 | 已做 |
| 依赖安装（含三个需要编译的 CUDA 扩展） | **未做** |
| 权重下载 | **未做** |
| 模型加载 | **未做** |
| 真实推理、Gaussian 渲染、官方 `convert.py`、兼容网格提取 | **未做** |

worker 里 `import torch` 之后的所有代码都只经过了“对照源码的静态核对”，没有执行过一次。

---

## 1. 这个适配器做了什么、没做什么

官方 LGM 的图生 3D 流程是两段式：

1. **ImageDream / MVDream**（`mvdream/`）从单张图或文本生成 4 个正交方位的视图；
2. **LGM U-Net**（`core/models.py::LGM`）从 4 张图 + 每像素射线编码回归出 3D Gaussians；
3. （可选）`convert.py` 把 Gaussians 转成带纹理的网格。

本适配器**跳过第 1 段**，把用户的 4 张角色设定图直接送进第 2 段的官方预训练网络：

- U-Net、权重、`prepare_default_rays`、`forward_gaussians`、`save_ply`、Gaussian 渲染、`convert.py` 全部是官方代码；
- 适配器自己做的只有：把设定图整理成官方输入张量、选定视图槽位、把结果存成 benchmark 约定的文件；
- 没有重新实现任何网络，也没有改动官方仓库。

因此报告里必须写成 **LGM-Adapted**。

---

## 2. 官方入口与调用链

对应的官方脚本是 `infer.py`（Gaussians）和 `convert.py`（网格）。

| 步骤 | 官方代码 | worker 的做法 |
|------|----------|---------------|
| 配置 | `infer.py:26` `opt = tyro.cli(AllConfigs)`；`core/options.py:92-102` 的 `config_defaults['big']` | `copy.deepcopy(config_defaults[config_name])`，不走命令行 |
| 构造模型 | `infer.py:29` `LGM(opt)`（`core/models.py:15-49`） | 相同；但先把 `opt.lambda_lpips` 置 0（见第 7 节） |
| 加载权重 | `infer.py:33-37` `safetensors.torch.load_file(opt.resume, device='cpu')` → `model.load_state_dict(ckpt, strict=False)` | 相同的调用；之后额外检查 missing / unexpected keys，除 `lpips_loss.*` 以外有任何不匹配都报错 |
| 半精度 | `infer.py:44` `model = model.half().to(device)` | CUDA 且 `use_fp16=true` 时相同 |
| 射线编码 | `infer.py:47` `model.prepare_default_rays(device)`（`core/models.py:61-85`） | `ray_mode=official_default` 时相同 |
| 官方预处理 | `infer.py:78-82`：rembg 抠图 → `kiui.op.recenter(carved_image, mask, border_ratio=0.2)` | 抠图由主环境完成；尺度按 `object_frame_ratio=0.8` 对齐（第 3 节） |
| 多视图生成 | `infer.py:91-92`：ImageDream 生成 4 视图，重排为 `[1,2,3,0]` | **跳过**，直接用设定图 |
| 输入张量 | `infer.py:95-99`：`F.interpolate(..., size=(256,256), mode='bilinear')` → `TF.normalize(mean, std)` → `cat([rgb, rays], dim=1).unsqueeze(0)` | 相同的三行 |
| 前向 | `infer.py:102-104`：`torch.autocast(device_type='cuda', dtype=torch.float16)` 下 `model.forward_gaussians(input_image)`（`core/models.py:88-117`） | 相同 |
| 保存 Gaussians | `infer.py:107` `model.gs.save_ply(gaussians, path)`（`core/gs.py:101-152`） | 相同 → `gaussians.ply` |
| Gaussian 渲染 | `infer.py:109-148`：`orbit_camera(elevation, azi, radius=opt.cam_radius)` 绕一圈，`model.gs.render(...)`，`imageio.mimwrite` | 非 fancy 分支的相同逻辑 → `gaussian_renders/orbit.mp4` 与四个槽位方向的 PNG |
| 网格 | readme：`python convert.py big --test_path workspace_test/saved.ply`；`convert.py:453-462` | 原样执行整个脚本（第 6 节） |

---

## 3. 输入张量格式

`forward_gaussians(images)`（`core/models.py:88-96`）：

| 张量 | 形状 | 内容 |
|------|------|------|
| `images` | `[B=1, 4, 9, 256, 256]` | 每个视图 9 通道：前 3 通道 = 白底 RGB（`[0,1]`）经 ImageNet mean/std 归一化；后 6 通道 = Plücker 射线 `cat([cross(rays_o, rays_d), rays_d])` |

- mean `(0.485, 0.456, 0.406)`、std `(0.229, 0.224, 0.225)`（`infer.py:23-24`）；
- 射线来自 `core/utils.py:10-37` 的 `get_rays(pose, 256, 256, fovy=49.1, opengl=True)`；
- 分辨率 `opt.input_size = 256`（`core/options.py:10`）；`big` 配置输出 4 × 128 × 128 = 65536 个高斯，每个 14 维
  （位置 3 + 不透明度 1 + 尺度 3 + 旋转 4 + RGB 3，`core/models.py:109-115`），位置被 `clamp(-1, 1)`（`:40`）。

worker 生成的图像：request 中的 RGBA → 四个视图用**同一个缩放比例**绕图像中心缩放，使前景最长边占画面的
`object_frame_ratio`（默认 0.8）→ 合成白底 → 256×256。0.8 来自官方的 `recenter(border_ratio=0.2)`
（`infer.py:82`；`app.py:95,104` 对 LGM 的输入图也这么做；`kiui/op.py` 的 `recenter` 把前景包围盒最长边缩放到 `1 - border_ratio`）。
与官方的差别：官方对每张图**分别**居中缩放，worker 用统一比例且不改变位置，以保持设定图各视图间的对应关系。
实际送入网络的图片保存在 `output_dir/model_inputs/slot{i}_{view}.png`。

---

## 4. 视图槽位、相机与坐标约定

### 4.1 视图数量写死为 4

- `core/models.py:98`：`x = x.reshape(B, 4, 14, self.opt.splat_size, self.opt.splat_size)`
- `core/unet.py:24`：`num_frames: int = 4, # WARN: hardcoded!`（跨视图自注意力按 4 帧分组，`:38-45`）
- `core/options.py:34`：`num_input_views: int = 4`

worker 的规则：

| 情况 | 行为 |
|------|------|
| 少于 4 个视图 | `unsupported` |
| `official_default` 模式下，0/90/180/270° 任一方位缺失（容差 `azimuth_tolerance_deg`，且俯仰 ≈ 0） | `unsupported` |
| 多于 4 个视图（`official_default`） | 只取最接近四个方位的 4 张，其余写入 `metadata.ignored_views` |
| `request_cameras` 模式 | 必须恰好 4 个视图 |

**任何情况下都不会复制图片充当缺失视角**。

### 4.2 槽位 ↔ 方位角（证据）

`core/models.py:66-71`：

```
cam_poses = np.stack([
    orbit_camera(elevation, 0,   radius=self.opt.cam_radius),
    orbit_camera(elevation, 90,  radius=self.opt.cam_radius),
    orbit_camera(elevation, 180, radius=self.opt.cam_radius),
    orbit_camera(elevation, 270, radius=self.opt.cam_radius),
], axis=0)
```

`kiui/cam.py:59-114` 的 `orbit_camera(elevation, azimuth, radius, is_degree=True, target=None, opengl=True)`：

```
x = radius * cos(elevation) * sin(azimuth)
y = - radius * sin(elevation)
z = radius * cos(elevation) * cos(azimuth)
```

再用 OpenGL 约定的 `look_at` 得到 c2w。也就是：**Y 轴朝上、方位角 0 的相机在 +Z、方位角 90 的相机在 +X** ——
与 benchmark 的 canonical 约定逐项相同（唯一差别是俯仰符号：kiui 的正俯仰表示相机在下方）。

| LGM 槽位 | `orbit_camera` 方位角 | 相机位置 | benchmark 视图 |
|----------|----------------------|----------|----------------|
| 0 | 0° | +Z | front |
| 1 | 90° | +X | right（canonical 方位角 90°，相机在角色左手侧） |
| 2 | 180° | −Z | back |
| 3 | 270° | −X | left |

即 **槽位 i ↔ canonical 方位角 90°·i**，不需要任何重排或镜像。

旁证：

- 训练数据管线 `core/provider_objaverse.py:127` 把第一个输入相机变换到 `[I | (0, 0, cam_radius)]`，
  即“第一视图 = 相机在 +Z 看向原点、无旋转”，与 `orbit_camera(0, 0, 1.5)` 一致；其余相机保持与它的相对位姿。
- `infer.py:92` 的重排 `[1,2,3,0]` 是 MVDream 输出顺序的**循环移位**；MVDream 的相机同样由 `orbit_camera` 生成
  （`mvdream/mv_unet.py:20-39`，方位角按 `azimuth_span / num_frames` 递增）。循环移位只改变整体朝向（LGM 的世界朝向由第一视图定义，
  本来就是任意的），不改变绕行方向 —— 与“槽位顺序 = 方位角递增方向”一致。

### 4.3 `raw_to_canonical`

- `ray_mode=official_default`：**单位阵**。Gaussians（`gaussians.ply`）与官方网格（`gaussians.glb`）都在同一个世界坐标系里：
  右手、Y-up、正面朝 +Z。`convert.py` 从 PLY 读回 Gaussians，用同一个 `orbit_camera` 渲染监督，
  导出用 `kiui.mesh.Mesh.write_glb`，顶点坐标原样写出，没有轴变换。
- `ray_mode=request_cameras`：射线按训练管线的“第一相机归一化”构造，模型世界系 = 第一视图的相机系平移；
  `raw_to_canonical` 的旋转部分等于第一视图 canonical c2w 的旋转（第一视图是正面平视时仍为单位阵）。

`raw_to_canonical` 只负责**朝向**。尺度：相机在过原点的平面上覆盖 `2·1.5·tan(24.55°) = 1.3703` 个模型单位，
所以 1 个 canonical 单位 ≈ `1.3703 · 缩放比例 / ortho_scale`（默认设置下约 1.10，写入 `metadata.canonical_to_model_scale_approx`）。
尺度与平移由主环境的网格归一化处理。

### 4.4 数值自检（已执行，纯 numpy）

用 numpy 按 `kiui/cam.py` 的公式复刻 `orbit_camera`，与 canonical look-at 比较，全部通过：

- `orbit_camera(-el, az)` 与 canonical `(az, el)` 的 c2w 逐元素相等；四个槽位的相机位置为 `+Z / +X / −Z / −X`；
- 方位角 0 时旋转为单位阵；kiui 正俯仰 → 相机 y 为负；
- 槽位 1 的相机轴：right = `(0,0,−1)`、up = `(0,1,0)`、back = `(1,0,0)`（与协议一致：画面里角色面朝左）；
- `request_cameras` 的归一化是纯旋转，满足 `X_world = R0 · X_normalized`；
- 视图选择：四个槽位按 front/right/back/left 排列，多余视图被忽略；3 视图、缺方位、正面俯仰 10° 均得到 `UnsupportedInput`；
- 图像预处理：输出 `(4,256,256,3)` float32，前景占比从 0.8496 调到 0.8008，四角为白色。

worker 运行时还有一次自检：用**真实的** `kiui.cam.orbit_camera` 与这套 numpy 推导比较，不一致直接报错 ——
这一步需要安装 kiui，**尚未实际执行过**。

worker 默认（`strict_camera_check: true`）还要求 request 里每个视图的 `camera.c2w` 与
`(azimuth_deg, elevation_deg)` 的 canonical look-at 朝向相差不超过 1°。

---

## 5. 输出文件

| 文件 | response 字段 | 说明 |
|------|---------------|------|
| `gaussians.ply` | `gaussian_path` | 官方 `save_ply`：按不透明度 ≥ 0.005 剪枝（`core/gs.py:116`），并把不透明度/尺度/颜色换回原版 3DGS 的预激活格式（`:124-127`） |
| `gaussian_renders/orbit.mp4`、`slot{i}_az{000,090,180,270}.png` | `extra_files.gaussian_render_video`、`gaussian_renders_dir` | 官方 Gaussian 渲染器的结果（仅 CUDA） |
| `gaussians.glb` | `textured_mesh_path`、`extra_files.official_convert_glb` | 官方 `convert.py` 的输出（`test_path.replace('.ply', '.glb')`，`convert.py:462`）：UV 贴图网格 |
| `mesh_geometry.ply` | `raw_mesh_path` | 从上面的 GLB 里只取顶点与面另存的纯几何（未贴纹理的原始几何） |
| `mesh_compat_density_mc.ply` | `raw_mesh_path` / `textured_mesh_path` | **仅当使用了非官方兼容提取时**才有（第 6.2 节），顶点色 |
| `convert.log` | `extra_files.convert_log` | `convert_mode=subprocess` 时官方脚本的完整输出 |
| `model_inputs/` | `extra_files.model_input_images_dir` | 实际送入网络的 4 张图 |

`metadata.mesh_extraction` 明确写出实际使用的方式：`official_convert.py` / `compat_density_marching_cubes(非官方)` / `none`；
`metadata.mesh_extraction_requested` 是请求的方式，`metadata.official_convert_error` 保留官方脚本失败时的错误信息。

---

## 6. 网格提取

### 6.1 官方 `convert.py`（默认，`mesh_extraction: official_convert`）

`convert.py` 不是可导入的模块：`opt = tyro.cli(AllConfigs)` 以及整个流程都写在模块顶层（`:453-462`），
所以只能**整脚本原样运行**。worker 提供两种方式（都不修改脚本）：

- `convert_mode: inprocess`：`runpy.run_path(".../convert.py", run_name="__main__")`，临时替换 `sys.argv` 与工作目录；
- `convert_mode: subprocess`：用同一个 Python 解释器另起进程执行同样的 `runpy` 调用，日志写到 `convert.log`。

命令行等价于 readme 的 `python convert.py big --test_path <output_dir>/gaussians.ply`，
另加官方开关 `--force_cuda_rast`（`core/options.py:70`；默认的 `dr.RasterizeGLContext()` 需要 OpenGL/EGL，`convert.py:82-85`）。

流程（`convert.py:458-462`）：`fit_nerf()`（`:186`，512 步 @128，用 Gaussian 渲染监督一个 nerfacc + hash grid 的小 NeRF）
→ `fit_mesh()`（`:263`，256³ marching cubes，密度阈值 10 → `clean_mesh` / `decimate_mesh` 到 5 万面 → 2048 步可微渲染细化）
→ `fit_mesh_uv()`（`:364`，xatlas 展 UV，1024² 贴图，512 步）→ `export_mesh()`（`:446`）。
这些迭代步数、简化目标面数与纹理分辨率**写死在函数默认参数里，不能从命令行配置**；worker 把它们原样记录到 `metadata.convert_hardcoded`。

注意：

- `convert.py` **自己不设随机种子**，而相机位姿用 `np.random` 采样（`:201-203`、`:314-316`、`:423-425`）。
  worker 在运行前按 request 的 `seed` 固定 python / numpy / torch 的种子，但 CUDA 上的光栅化与 hash grid 训练并不保证逐位可复现。
- 官方脚本运行前，worker 会记录已存在的 `gaussians.glb` 的修改时间，运行后确认文件确实被重新写出，
  避免把上一次的产物当成本次结果（不会主动删除旧文件）。
- 默认模式下官方脚本失败 = 本次运行 `failed`（`gaussian_path` 仍会保留在 response 里），**不会**悄悄换成别的算法。

### 6.2 兼容提取（非官方，默认不启用）

`mesh_extraction: compat_density_mc` 或 `official_then_compat` 时可用。做法：按每个高斯自身的协方差把不透明度累加成
`[-1,1]³` 上 `compat_resolution³` 的密度网格 → marching cubes（PyMCubes，缺失时用 scikit-image）→ 顶点色取最近 8 个高斯的加权平均。
这是 worker 里的简化实现，**不是 LGM 官方算法**，质量低于官方流程，仅用于官方依赖无法安装时让该方法仍能参与几何评测；
使用时 `metadata.mesh_extraction` 会标为 `compat_density_marching_cubes(非官方)`，报告中必须同样注明。
阈值等参数没有经过任何实测调校。

---

## 7. 哪些部分能在 CPU 上运行

| 部分 | CPU | 依据 |
|------|-----|------|
| `core.models` 的导入 | 需要 `diff_gaussian_rasterization` 可导入 | `core/gs.py:7` 在模块顶层 import 它（只有 CUDA 实现，CPU 机器上通常装不上） |
| `LGM(opt)` 构造 | **不行** | `core/models.py:37` 创建 `GaussianRenderer`，`core/gs.py:20` `torch.tensor([1,1,1], ..., device="cuda")` 写死 |
| U-Net 前向 `forward_gaussians` | 可以（慢） | 纯 PyTorch；注意力在 xformers 不可用时回退到普通实现（`core/attention.py:16-27`，环境变量 `XFORMERS_DISABLED`） |
| `prepare_default_rays` | 可以 | numpy + `get_rays` |
| `save_ply` | 可以 | `core/gs.py:101-152` 不使用 `self` 的任何状态 |
| Gaussian 渲染 `model.gs.render` | **不行** | diff-gaussian-rasterization 只有 CUDA 光栅化器 |
| `convert.py` | **不行** | `convert.py:66` 设备写死 `cuda`；`kiui.gridencoder` 在 import 时断言 CUDA 可用并现场编译；nerfacc、nvdiffrast 同样只有 CUDA 路径 |

worker 的 CPU 冒烟路径（`device=cpu`）：

- `diff_gaussian_rasterization` 无法导入时放一个占位模块（`cpu_stub_cuda_extensions=true`），只为让 `core.gs` 的顶层 import 通过；
- 用 `build_forward_only_lgm`：继承官方 `LGM`，只重写 `__init__`（与 `core/models.py:23-44` 相同的 U-Net / 1×1 卷积 / 激活函数，不创建渲染器），
  `forward_gaussians`、`prepare_default_rays` 仍是官方实现；权重键名不变，照常加载；
- `save_ply` 以 `GaussianRenderer.save_ply(None, gaussians, path)` 的方式调用官方函数；
- 不做 Gaussian 渲染；`mesh_extraction` 必须是 `compat_density_mc` / `official_then_compat` / `none`，否则 `require_cuda` 直接报错；
- fp32 运行（fp16 权重加载到 fp32 模型）。

这些都会写进 `metadata.notes` 与 `metadata.cpu_stubbed_modules`。CPU 路径只是验证接线的手段，**没有被执行过**。

关于 `lambda_lpips`：`core/models.py:47-49` 在 `lambda_lpips > 0`（默认 1.0）时构造 `kiui.lpips.LPIPS(net='vgg')`，
会下载 VGG16 权重；它只用于训练损失，官方权重文件里也不含 `lpips_loss.*`（`state_dict` 被重写以剔除它，`:52-58`；
所以官方才用 `strict=False`）。worker 把 `opt.lambda_lpips` 置 0，推理结果不受影响。

---

## 8. 环境

见 `environments/lgm.yaml`（含逐项对照官方 `requirements.txt` 的表格）。要点：

- readme：`torch==2.1.0 torchvision==0.16.0`（cu118）、xformers、ashawkey 的 `diff-gaussian-rasterization`（带深度与 alpha 输出的改版，
  `core/gs.py:76` 依赖它返回 4 个值）、nvdiffrast、`pip install -r requirements.txt`；
- **kiui 必须固定旧版**：requirements.txt 写的是 `kiui >= 0.2.3`，但 0.4.x 已删除 `kiui.lpips` / `kiui.nn` / `kiui.gridencoder` / `kiui.mesh_utils`；
  环境固定 `kiui==0.2.7`（官方 commit 日期前的最后一个版本）；
- `convert.py` 需要但 requirements.txt **没有列出**的包：PyMCubes、nerfacc、pymeshlab（经由 `kiui.mesh_utils`），以及 ninja + nvcc（现场编译）；
- 整个环境**未实际安装验证**。

---

## 9. 训练分布 / 官方推理分布 与 设定图输入的差异

| 维度 | 训练（`core/provider_objaverse.py`） | 官方推理（`infer.py` / `app.py`） | 本适配器 |
|------|------|------|------|
| 图像来源 | Objaverse 渲染 | ImageDream / MVDream 生成图 | 手绘/赛璐璐风格设定图 |
| 投影 | 透视，fovy 49.1°，相机距离 1.5（`core/options.py:26,36`） | 同左（扩散模型按该设置训练） | **正交**图像，配透视射线编码 |
| 视图数 | 4 | 4 | 4（强制） |
| 输入视角 | 从固定范围的渲染视角中随机取 4 个（`:73` 附近），以第一视图归一化 | 方位角 0/90/180/270°，俯仰 0° | 0/90/180/270°，俯仰 0°（与官方推理一致） |
| 数据增强 | 50% 概率对后三个视图做网格扭曲、相机抖动（`:134-140`），模拟生成图的不一致 | — | — |
| 物体大小 | 数据集归一化 | `recenter(border_ratio=0.2)`：最长边占 80% | `object_frame_ratio=0.8`（统一比例） |
| 背景 | 白色 | 白色 | 白色 |

最主要的差异是**强透视 vs 正交**：fovy 49.1°、相机距离仅 1.5，而物体半径约 0.55。
离相机近 0.5 个单位的部位放大率是原点处的 1.5/1.0 = 1.5 倍，远 0.5 个单位的是 1.5/2.0 = 0.75 倍；
同时相机平视高度 0，头顶与脚底在真实透视下会有明显的仰/俯视变形。正交设定图完全没有这些效应，
而 LGM 是逐像素沿射线预测高斯位置的，射线编码仍是透视的 —— 预计会出现前后被压扁/拉伸、四个视图的高斯层不完全对齐等现象。
这是适配本身的固有误差。`ray_mode=request_cameras` 只能改变位姿，不能改变内参；正交射线编码不在训练分布内，没有提供。

视角方面，LGM 的输入视角恰好就是四个正交方位，这一点比 InstantMesh 更贴近设定图。

---

## 10. 许可证

| 对象 | 许可证 | 依据 |
|------|--------|------|
| LGM 仓库 | MIT（Copyright (c) 2024 3D Topia） | `LICENSE` |
| `core/attention.py` | Apache-2.0（Meta，源自 DINOv2） | 文件头 |
| 权重 `ashawkey/LGM` | mit | HuggingFace 模型卡的 license 字段（API 查询） |
| kiui 0.2.7 | Apache-2.0 | wheel 内的 `LICENSE` |
| diff-gaussian-rasterization（ashawkey fork） | Gaussian-Splatting License（Inria / MPII）：仅限非商业的研究与评估 | 该仓库 `LICENSE.md`（commit `8829d14f`） |
| nvdiffrast | NVIDIA Source Code License：仅限非商业的研究/评估 | `third_party/nvdiffrast/LICENSE.txt` |
| pymeshlab | GPL-3.0 | PyPI 元数据 |
| PyMCubes | BSD-3-Clause | PyPI 元数据 |
| xatlas（Python 绑定）、tyro | MIT | PyPI 元数据 |
| nerfacc | 未在本次核对中确认（PyPI 元数据的 license 字段为空） | — |
| 训练数据 | Objaverse 子集（各资产许可证不一） | 论文 / readme |

结论：LGM 本身是 MIT，但**运行它必需的 Gaussian 光栅化器是非商业许可**，官方网格提取还依赖非商业的 nvdiffrast 和 GPL 的 pymeshlab。
用于非商业科研对比没有障碍；任何商业用途都需要另行核实。本项目没有复制或修改这些代码，只在独立环境里调用。

---

## 11. 参数说明

完整列表与默认值见 `configs/lgm.yaml`。会改变结果、应进入缓存哈希的主要参数：

| 参数 | 默认 | 说明 |
|------|------|------|
| `config_name` | `big` | 官方发布的权重对应 `big` |
| `checkpoint_filename` | `model_fp16_fixrot.safetensors` | readme「Pretrained Weights」给出的文件 |
| `use_fp16` | `true` | 官方 `infer.py` 的做法 |
| `ray_mode` | `official_default` | 见第 4 节 |
| `object_frame_ratio` | 0.8 | 见第 3 节；`null` 表示不缩放 |
| `mesh_extraction` | `official_convert` | 见第 6 节 |
| `convert_mode` / `convert_force_cuda_rast` | `inprocess` / `true` | 见第 6.1 节 |
| `compat_*` | — | 仅兼容提取使用 |

随机性：U-Net 前向是确定性的；`convert.py` 含随机相机采样与优化（第 6.1 节）。

---

## 12. 未能确认 / 有风险的点

按影响从大到小：

1. **正交输入配透视射线**（第 9 节）：固有的分布差异，重建质量可能明显低于官方端到端流程；
   `object_frame_ratio` 的默认值来自官方预处理的类比，没有实测依据，建议在 GPU 上消融 0.6 / 0.7 / 0.8。
2. **官方 `convert.py` 的依赖栈**：kiui 0.2.7 的 `gridencoder` 现场编译、nerfacc 0.5.3 的现场编译、pymeshlab、nvdiffrast，
   四者在 torch 2.1.0 + cu118 上的组合没有安装过；以 `runpy` 方式在 worker 进程内执行脚本也没有实测。
   另外该脚本不可逐位复现、参数写死。
3. **槽位 ↔ 方位角的对应只经过源码阅读与 numpy 复刻验证**，没有用真实权重确认（例如渲染结果里角色是否左右颠倒）。
   首次 GPU 运行时应对比 `gaussian_renders/slot*_az*.png` 与输入图。
4. **兼容网格提取**完全未经实测（阈值、分辨率、内存占用）。
5. **权重选择**：仓库中有 `fixrot` 与非 `fixrot` 两套权重，readme 的下载命令用 `model_fp16_fixrot.safetensors`，
   运行示例却写 `model_fp16.safetensors`（readme:45 与 :58）。本适配器取下载命令里的 `fixrot` 版本；两者的差异未实测。
6. **`load_state_dict` 的严格检查**：worker 在官方的 `strict=False` 之后要求“除 `lpips_loss.*` 外无不匹配”，
   这是比官方更严的检查；如果官方权重确有其他多余/缺失的键，会在这里报错（届时需要核实而不是放宽）。
7. **显存**：readme 称完整流程（含 ImageDream、MVDream）约需 10 GB；只跑 LGM U-Net 与 `convert.py` 的峰值未知。
8. **设定图多视图不一致**：LGM 训练时用网格扭曲/相机抖动增强过对不一致输入的鲁棒性，但对手绘设定图的效果未知。

## 13. 首次在 GPU 机器上运行时最可能出错的位置

1. 安装阶段：`diff-gaussian-rasterization` 编译（nvcc 与 GCC 版本、`--no-build-isolation`、glm 子模块）。
2. `import core.models`：kiui 版本不对时 `from kiui.lpips import LPIPS`（`core/models.py:7`）直接 ImportError。
3. `mesh_extraction` 阶段、`convert.py` 的导入：`from kiui.gridencoder import GridEncoder`（现场编译）、`import nerfacc`、`import mcubes`、pymeshlab 的系统库。
4. `convert.py` 运行中：nerfacc CUDA 后端首次调用时编译；未加 `--force_cuda_rast` 时 `dr.RasterizeGLContext()` 在无显示器的服务器上失败。
5. worker 对 missing / unexpected keys 的严格检查（上面第 6 点）。
6. 在 worker 进程内以 `runpy` 运行 `convert.py` 后的显存释放与全局状态（若出问题，改用 `convert_mode: subprocess`）。
