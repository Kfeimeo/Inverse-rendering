# InstantMesh 适配说明（Pipeline ID：`instantmesh`，显示名 InstantMesh-Adapted）

- 官方仓库：<https://github.com/TencentARC/InstantMesh>，本项目固定 commit `08822c52fdc399b93ea00e4fa9e596344ed52ccc`（`third_party/InstantMesh`，未做任何修改）
- 权重：<https://huggingface.co/TencentARC/InstantMesh>，固定 revision `b785b4ecfb6636ef34a08c748f96f6a5686244d0`
- Worker：`workers/instantmesh_worker.py`；配置：`configs/instantmesh.yaml`；环境：`environments/instantmesh.yaml`
- 论文：InstantMesh: Efficient 3D Mesh Generation from a Single Image with Sparse-view Large Reconstruction Models（arXiv:2404.07191）

下文的 `文件:行号` 均相对 `third_party/InstantMesh/`。

---

## 0. 验证状态（请先读）

本适配器在**没有 GPU、没有安装 torch** 的机器上完成。

| 项目 | 状态 |
|------|------|
| 通读官方源码，逐项核对 import 路径 / 类名 / 函数签名 / 参数名 | 已做 |
| `python3 -m py_compile workers/instantmesh_worker.py` | 通过 |
| 相机与坐标推导的纯 numpy 数值自检（第 4.5 节） | 通过 |
| 干跑 worker 中 `import torch` 之前的全部分支（视图数检查、相机一致性检查、`require_cuda`、response 写出） | 通过 |
| 查询 HuggingFace 文件列表 / revision / 许可证字段 | 已做 |
| 依赖安装 | **未做** |
| 权重下载 | **未做** |
| 模型加载 | **未做** |
| 真实推理 / 网格导出 | **未做** |

也就是说：worker 里 `import torch` 之后的所有代码都只经过了“对照源码的静态核对”，没有执行过一次。
凡标注“未验证”“静态估算”的结论，都需要 GPU 冒烟测试确认。

---

## 1. 这个适配器做了什么、没做什么

官方 InstantMesh 是两段式：

1. **Zero123++**（`zero123plus/`，白底微调 UNet）从单张图生成 6 个固定视角的图；
2. **稀疏视图 LRM**（`src/models/lrm_mesh.py::InstantMesh`）从这 6 张图 + 相机重建 triplane，再用 FlexiCubes 提取网格。

本适配器**跳过第 1 段**，把用户的角色设定图直接送进第 2 段的官方预训练网络：

- 网络结构、权重、`forward_planes`、FlexiCubes 提取、纹理查询、OBJ 导出全部调用官方代码；
- 适配器自己做的只有：把设定图整理成官方输入张量、按真实视角构造 16 维相机、把结果存成 benchmark 约定的文件；
- 没有重新实现任何网络，也没有改动官方仓库。

因此报告里必须写成 **InstantMesh-Adapted**：它衡量的是“官方重建网络在设定图输入上的表现”，
不是官方端到端（单图 → 3D）流程的表现。

---

## 2. 官方入口与调用链

官方推理脚本是 `run.py`，其中“Stage 2: Reconstruction”是本适配器对应的部分。

| 步骤 | 官方代码 | worker 的做法 |
|------|----------|---------------|
| 读配置 | `run.py:88-91` `OmegaConf.load(args.config)`，取 `model_config` / `infer_config` | 相同（`configs/<config_name>.yaml`） |
| 构造模型 | `run.py:121` `instantiate_from_config(model_config)` → `src.models.lrm_mesh.InstantMesh`（`src/utils/train_util.py`） | 相同 |
| 下载权重 | `run.py:125` `hf_hub_download("TencentARC/InstantMesh", f"{config_name.replace('-', '_')}.ckpt", repo_type="model")` | 相同，额外固定 `revision` |
| 加载权重 | `run.py:126-128`：`torch.load(...)['state_dict']`，只保留 `lrm_generator.` 前缀并去掉前 14 个字符，`load_state_dict(strict=True)` | 相同（仍是 `strict=True`） |
| 初始化 FlexiCubes | `run.py:132` `model.init_flexicubes_geometry(device, fovy=30.0)`（`lrm_mesh.py:77-86`） | CUDA 上相同；CPU 冒烟路径见第 7 节 |
| 输入相机 | `run.py:194` `get_zero123plus_input_cameras(batch_size=1, radius=4.0*args.scale)`（`camera_util.py:95-111`） | 用**同一组官方函数** `spherical_camera_pose` + `FOV_to_intrinsics`，方位角/俯仰角换成 request 的真实值 |
| 输入图像 | `run.py:183` 把 Zero123++ 的 3×2 拼图拆成 `[6,3,320,320]`；`run.py:202` `v2.functional.resize(images, 320, interpolation=3, antialias=True).clamp(0, 1)` | 读入用户图片 → 白底 → 同一个 resize 调用 |
| 视图子集 | `run.py:204-205` `--view 4` 时取下标 `[0, 2, 4, 5]` | 不取子集；视图数量由输入决定（第 5 节） |
| triplane | `run.py:211` `model.forward_planes(images, input_cameras)`（`lrm_mesh.py:88-100`） | 相同 |
| 网格提取 | `run.py:216-220` `model.extract_mesh(planes, use_texture_map=args.export_texmap, **infer_config)`（`lrm_mesh.py:340-382`） | 相同；顶点色与 UV 贴图各调用一次（`texture_mode`） |
| 导出 | `run.py:223-231` `save_obj_with_mtl`（贴图）；`run.py:232-233` `save_obj`（顶点色） | 贴图用官方 `save_obj_with_mtl`；顶点色网格见第 6 节 |
| 环绕视频（可选） | `run.py:236-262`，`get_render_cameras`（`run.py:25-39`）+ `render_frames`（`run.py:41-63`） | `save_video=true` 时按相同逻辑调用 `forward_geometry` |

`forward_planes` 内部（确认输入格式用）：

- `lrm_mesh.py:94` `self.encoder(images, cameras)` → `DinoWrapper.forward`（`src/models/encoder/dino_wrapper.py:37-58`）：
  把 `[B,V,C,H,W]` 摊平成 `[(B·V),C,H,W]`，经 `ViTImageProcessor(do_rescale=False, do_resize=False)` 做 ImageNet 归一化，
  相机经 `camera_embedder`（`Linear(16→D)`，`dino_wrapper.py:29`）得到 AdaLN 调制向量，`interpolate_pos_encoding=True`；
- `lrm_mesh.py:95` 把各视图 token 拼接成 `[B, V·L, D]`；
- `lrm_mesh.py:98` `TriplaneTransformer`（`src/models/decoder/transformer.py:102-111`）以这些 token 为 cross-attention 条件解码 triplane。

---

## 3. 输入张量格式

`forward_planes(images, cameras)`（`lrm_mesh.py:88-91` 的注释 + 上面的调用链）：

| 张量 | 形状 | 内容 |
|------|------|------|
| `images` | `[B=1, V, 3, 320, 320]`，float32 | RGB，取值 `[0,1]`，**白色背景**；归一化由 `DinoWrapper` 内部完成，不要预先减均值 |
| `cameras` | `[B=1, V, 16]`，float32 | 前 12 维 = c2w 的前三行按行展平；后 4 维 = `[fx, fy, cx, cy]`（按图像边长归一化） |

16 维的来源（`camera_util.py:102-111`，训练侧一致：`src/model_mesh.py:99-106`）：

```
c2ws = spherical_camera_pose(azimuths, elevations, radius)      # [V,4,4]
extrinsics = c2ws.flatten(-2)[:, :12]
Ks = FOV_to_intrinsics(fov)                                     # fx = fy = 0.5 / tan(fov/2), cx = cy = 0.5
intrinsics = stack([K[0,0], K[1,1], K[0,2], K[1,2]])
cameras = cat([extrinsics, intrinsics], dim=-1)                 # [V,16]
```

fov 30° 时 `fx = fy = 1.8660`；fov 50° 时 `1.0723`。

worker 生成的图像来自 request 中已经预处理好的 RGBA（基准主环境负责抠图、居中、统一画布）：
按 alpha 合成到白底 →（可选）`content_scale` 绕图像中心统一缩放 → 官方同款 resize 到 320。
实际送入网络的图片与 16 维相机保存在 `output_dir/model_inputs/`（`<view>.png`、`cameras_16d.json`），便于复查。

---

## 4. 相机与坐标约定

### 4.1 InstantMesh 的世界坐标系（证据）

`src/utils/camera_util.py:16-59`：

- `spherical_camera_pose`：相机位置 `r·(cos el·cos az, cos el·sin az, sin el)`，即 **Z 轴朝上**，方位角从 +X 起绕 +Z 逆时针；
- `center_looking_at_camera_pose`：`up_world = (0,0,1)`，`z = 相机位置方向（指向相机后方）`，`x = up × z`，`y = z × x`，
  输出 `[x | y | z | t]` —— 这是 **OpenGL 约定的 c2w**（相机看向 −Z，+Y 朝上，+X 朝右），右手系。

官方 6 个输入视角（`camera_util.py:99-100`）：方位角 `30/90/150/210/270/330°`，俯仰 `+20/−10°` 交替。
Zero123++ 的这些角度是**相对输入图**的，所以输入图（物体正面）对应方位角 0，即相机在 **+X**：
InstantMesh 内部坐标里物体**正面朝 +X，头顶朝 +Z**。

旁证：`app.py:171` 在导出 GLB 前做 `vertices = vertices[:, [1, 2, 0]]`，把内部 `(x,y,z)` 换成 `(y,z,x)`，
也就是把 Z-up、正面 +X 换成 glTF 的 Y-up、正面 +Z。

### 4.2 与 benchmark canonical 坐标系的关系

canonical：右手，+Y 朝上，正面朝 +Z，方位角从 +Z 起朝 +X（`docs/WORKER_PROTOCOL.md`）。两者只差一个坐标轴轮换：

```
canonical (x, y, z)  =  InstantMesh (y, z, x)
InstantMesh (X, Y, Z) =  canonical (z, x, y)
```

- 这是行列式为 +1 的纯旋转，**方位角与俯仰角的数值在两个坐标系里完全相同**：
  canonical 方位角 `a` 的相机在 InstantMesh 里就是 `spherical_camera_pose(a, el, r)`。
- 因此 worker 直接把 request 的 `azimuth_deg` / `elevation_deg` 传给官方 `spherical_camera_pose`，不需要任何角度换算。

| 视图 | canonical 方位角 | canonical 相机位置 | InstantMesh 相机位置 |
|------|------------------|--------------------|----------------------|
| front | 0° | +Z | +X |
| right（相机在角色左手侧） | 90° | +X | +Y |
| back | 180° | −Z | −X |
| left | 270° | −X | −Y |

### 4.3 `raw_to_canonical`

```
raw_to_canonical = [[0,1,0,0],
                    [0,0,1,0],
                    [1,0,0,0],
                    [0,0,0,1]]
```

作用于列向量：`p_canonical = M · p_raw`，与官方 `app.py:171` 的 `vertices[:, [1,2,0]]` 是同一个变换。
它只负责**朝向**；尺度与平移由主环境的网格归一化处理（模型内部单位与 canonical 单位的近似比例见 4.4）。

### 4.4 相机模型：透视近似正交

设定图是正交视图，而官方 16 维相机只能表达透视（`fx, fy` 由 fov 决定，没有正交分支）。
worker 用官方推理值 **fov 30°、半径 4.0** 的透视相机去近似，`metadata.camera_model_used = "perspective_approx"`。

- 该相机在过原点的平面上覆盖 `2·4·tan(15°) = 2.1436` 个模型单位；
- 基准画布的正交宽度是 `ortho_scale ≈ 1.1765` 个 canonical 单位（人物高度占 85%，即 1.0 个单位）；
- 所以 1 个 canonical 单位 ≈ `2.1436 / 1.1765 · content_scale ≈ 1.822 · content_scale` 个模型单位
  （写入 `metadata.canonical_to_model_scale_approx`）。`content_scale = 1.0` 时人物约 1.82 个单位高，
  而 triplane 的有效范围是 `[-1,1]`（`synthesizer_mesh.py:104-109`），FlexiCubes 网格是 `±1.05`（`grid_scale: 2.1`）：
  能放下，但几乎顶满。官方流程中物体大小由 Zero123++ 决定，没有可直接对照的数值（见第 9 节）。

### 4.5 数值自检（已执行，纯 numpy）

在无 torch 环境下，用 numpy 复刻 `spherical_camera_pose` 的公式并与 canonical look-at 比较，全部通过：

- 多组 (方位角, 俯仰角) 下 `IM_c2w == P · canonical_c2w`（`P` 为 4.2 的轮换）；旋转矩阵正交且行列式 +1；
- `RAW_TO_CANONICAL` 是 `P` 的逆，且等价于 `v[:, [1,2,0]]`；
- 方位角 0/90/180/270 → InstantMesh `+X/+Y/−X/−Y` → canonical `+Z/+X/−Z/−X`；俯仰为正 → canonical +Y；
- `fx(30°)=1.8660`、`fx(50°)=1.0723`、覆盖宽度 2.1436、比例 1.8220。

worker 运行时还有一次自检：把官方 `spherical_camera_pose` 的输出与这套 numpy 推导逐元素比较，
不一致（> 1e-4）直接报错 —— 这一步需要 torch，**尚未实际执行过**。

另外，worker 默认（`strict_camera_check: true`）要求 request 里每个视图的 `camera.c2w` 与
`(azimuth_deg, elevation_deg)` 的 canonical look-at 朝向相差不超过 1°，否则报错：`raw_to_canonical` 的正确性依赖这一点。

---

## 5. 视图数量

- **结构上没有限制**：每个视图独立经过 DINO 编码（相机通过 AdaLN 注入），token 拼接后做 cross-attention，
  代码里没有任何写死的视图数（`lrm_mesh.py:88-100`、`dino_wrapper.py:37-58`）。
- **训练**固定 6 个输入视图（`configs/instant-mesh-large-train.yaml:38`、`src/data/objaverse.py:80,129-130`）。
- **官方推理**只用过 6 个或 4 个（`run.py --view 4/6`）。
- 所以 4 张设定图“能跑”，但视图数和视角分布都不在官方用过的范围内。

worker 的策略：

| 输入视图数 | 行为 |
|-----------|------|
| 在 `allowed_view_counts`（默认 `[2,3,4,5,6]`）内 | 运行；`metadata.view_count_status` 写明是否等于训练数 6 / 官方推理用过的 4 |
| 1 个，或多于 6 个 | 返回 `unsupported`（没有多视图意义 / 没有任何官方先例） |
| 有两个视图方位角与俯仰角都相同 | 返回 `unsupported` |
| `|elevation| > max_abs_elevation_deg`（默认 80°） | 返回 `unsupported`（官方 look-at 以 +Z 为 up，接近正上/正下时退化） |

worker **不会**复制图片或合成缺失视角来凑数。视图按方位角升序送入网络（网络对视图顺序没有位置编码，顺序只影响可复现性）。

---

## 6. 输出文件与导出时的坐标陷阱

| 文件 | response 字段 | 说明 |
|------|---------------|------|
| `mesh_raw.ply` | `raw_mesh_path` | FlexiCubes 输出的顶点/面/顶点色，**原样保存在 InstantMesh 内部坐标系**（trimesh 导出，不做任何轴变换） |
| `textured/mesh.obj` + `mesh.mtl` + `mesh.png` | `textured_mesh_path`、`extra_files.texture_mtl/texture_png` | 官方 `save_obj_with_mtl`（`mesh_util.py:43-89`），不做轴变换，与 `mesh_raw.ply` 同一坐标系 |
| `official_run_py/mesh_vertex_color.obj` | `extra_files.official_obj_vertex_color_mirrored` | 按 `run.py:233` 原样调用官方 `save_obj`，仅作存档 |
| `model_inputs/` | `extra_files.model_input_images_dir`、`model_input_cameras` | 实际送入网络的图片与相机 |
| `official_render.mp4`（可选） | `extra_files.official_render_video` | `save_video=true` 时的官方环绕渲染 |

`texture_mode=vertex_color` 或 `stage=geometry` 时不做 UV 贴图，`textured_mesh_path` 指向 `mesh_raw.ply`（顶点色）。

**官方 `save_obj` 是镜像变换**（`mesh_util.py:18-28`）：

```
pointnp_px3 = pointnp_px3 @ np.array([[1, 0, 0], [0, 1, 0], [0, 0, -1]])   # z 取反
facenp_fx3 = facenp_fx3[:, [2, 1, 0]]                                     # 翻转绕序
```

单轴取反的行列式是 −1，即便翻转了绕序，得到的也是**左右镜像**的模型（对非对称角色是错的形状）。
而同一文件里的 `save_glb`（`:31-40`）用的是 `diag(-1, 1, -1)`（绕 Y 转 180°，行列式 +1），`save_obj_with_mtl` 不做变换，三者并不一致。
所以 benchmark 的评测对象是 worker 自己保存的 `mesh_raw.ply`（内部坐标 + `raw_to_canonical`），
官方 `save_obj` 的输出只作为“官方脚本原样输出”存档，文件名带 `mirrored` 以免误用。

**面片绕序未确认**：训练的法线损失对相似度取了绝对值（`src/model_mesh.py:262` `.abs()`），
不约束法线朝内还是朝外；官方两个导出函数一个翻绕序一个不翻，也无法据此判断。需要 GPU 实测后在主环境的归一化里统一。

---

## 7. 哪些部分能在 CPU 上运行

| 部分 | CPU | 依据 |
|------|-----|------|
| 构造模型、加载权重 | 可以 | 纯 PyTorch |
| `forward_planes`（DINO 编码 + triplane transformer） | 可以（慢） | 纯 PyTorch；`torch.nn.MultiheadAttention`，不依赖 xformers |
| `model.init_flexicubes_geometry` | **不行** | `lrm_mesh.py:79` 创建 `NeuralRender`，其 `__init__` 直接 `dr.RasterizeCudaContext(device=device)`（`neural_render.py:73`） |
| FlexiCubes 提取 + 顶点色查询（`extract_mesh(use_texture_map=False)`） | 可以，前提是绕开上一行 | `get_geometry_prediction` / `get_texture_prediction` 只做 triplane 采样与 MLP；`FlexiCubesGeometry` 本身不需要渲染器 |
| UV 贴图（`extract_mesh(use_texture_map=True)`） | **不行** | `lrm_mesh.py:370` `dr.RasterizeCudaContext`，`xatlas_uvmap` 用光栅化把网格展到 UV 空间 |
| 环绕视频（`forward_geometry`） | **不行** | `render_mesh` 用 nvdiffrast 光栅化 |

worker 的 CPU 冒烟路径（`device=cpu`）：

- 不调用 `init_flexicubes_geometry`，改为用与 `lrm_mesh.py:80-86` 相同的参数直接构造
  `FlexiCubesGeometry(grid_res, scale, renderer=None, render_type='neural_render', device='cpu')`；
- `texture_mode` 必须是 `vertex_color`，否则 `require_cuda` 直接报错（不会悄悄降级）；
- `nvdiffrast` 在 CPU 机器上若无法 import（0.4.x 没有编译产物时会失败），`cpu_stub_cuda_extensions=true` 会放一个占位模块，
  仅用于让官方模块的顶层 `import nvdiffrast.torch as dr` 通过；占位模块的任何属性被调用都会抛错；
- 这些都会写进 `metadata.notes` 与 `metadata.cpu_stubbed_modules`。

CPU 路径是“为了验证接线”的冒烟手段，不是官方流程；它**没有被执行过**。
128³ 网格在 CPU 上需要约 15 GiB 以上内存（见下），冒烟时建议 `grid_res: 32` 或 `64`。

**显存 / 内存估算（静态，未实测）**：`synthesizer_mesh.py:76`

```
grid_features = torch.index_select(input=sampled_features, index=flexicubes_indices.reshape(-1), dim=1)
```

对 128³ 个立方体的 8 个角各取一份 `3 平面 × 80 = 240` 维特征：`128³ × 8 × 240 × 4 字节 ≈ 15 GiB`（约 16.1 GB）。
加上模型本身与中间量，24 GB 显卡是否够用不确定。`grid_res` 参数可以降低这一项
（96 → 约 6.3 GiB，64 → 约 1.9 GiB；`instant-mesh-base` 的 `triplane_dim` 是 40，同一项减半），体素网格没有可学习参数所以权重仍能严格加载，
但这是**非官方设置**：几何分辨率下降，且 FlexiCubes 的顶点形变幅度按网格尺寸缩放。worker 会在 `metadata.notes` 里注明。

---

## 8. 环境

见 `environments/instantmesh.yaml`（含逐项对照官方 `requirements.txt` 的表格）。要点：

- 官方 README：Python ≥ 3.10、`torch==2.1.0 torchvision==0.16.0`（cu121）、`xformers==0.0.22.post7`、`pip install -r requirements.txt`；
- 重建阶段真正需要的只是 torch / torchvision / transformers==4.34.1 / einops / omegaconf / huggingface-hub / xatlas / trimesh / opencv / nvdiffrast；
  扩散、训练、Web demo 相关的包（diffusers、pytorch-lightning、gradio、rembg、xformers …）没有装；
- `transformers==4.34.1` 是官方固定的版本，`src/models/encoder/dino.py` 是基于该版本 ViT 实现改写的；
  它经由 `tokenizers 0.14.1` 约束 `huggingface_hub < 0.18`，所以环境里固定 `huggingface-hub==0.17.3`；
- 整个环境**未实际安装验证**。

---

## 9. 训练分布 / 官方推理分布 与 设定图输入的差异

| 维度 | 训练（`src/data/objaverse.py`、`configs/instant-mesh-large-train.yaml`） | 官方推理（`run.py`） | 本适配器（4 张设定图） |
|------|------|------|------|
| 图像来源 | Objaverse 的 Blender 渲染 | Zero123++ 生成图（白底） | 手绘/赛璐璐风格设定图，抠图后合成白底 |
| 投影 | 透视，fov **50°**（`train.yaml:41`、`objaverse.py:83`） | 透视，fov **30°**（`camera_util.py:95`） | **正交**图像，按 fov 30° 透视相机描述 |
| 视图数 | 6（`train.yaml:38`） | 6 或 4 | 通常 4 |
| 方位角 | 32 个随机视角中随机取 6 个（`objaverse.py:129`），整体再绕 Z 随机旋转（`:193-202`） | 30/90/150/210/270/330° | 0/90/180/270° |
| 俯仰角 | 随机 | +20°/−10° 交替 | 0° |
| 相机距离 | 数据集相机距离，50% 概率再乘 0.7–1.1 的随机缩放（`objaverse.py:212-216`） | 4.0 × `--scale` | 4.0（可配） |
| 相机噪声 | 16 维相机整体加 ±0.02 均匀噪声（`src/model_mesh.py:109`） | 无 | 无 |
| 物体姿态 | 任意 Objaverse 物体 | 取决于输入图 | A-pose / T-pose 站立角色 |
| 多视图一致性 | 严格一致（同一物体渲染） | 扩散模型生成，近似一致 | 画师手绘，可能存在细节不一致 |

需要特别说明的几点：

1. **官方推理本身就不在训练的 fov 上**：训练 fov 50°，推理 fov 30°、半径 4.0。本适配器沿用官方推理值；
   `fov_deg` / `radius` 做成了参数，可以消融（例如更长焦 + 更远的相机更接近正交，但离官方设置更远）。
2. **正交 vs 透视**：fov 30°、距离 4 时，物体上离相机近/远 0.5 个单位的部位，放大率分别是原点处的 4/3.5 ≈ 1.14 倍和 4/4.5 ≈ 0.89 倍；
   正交设定图没有这种近大远小，网络可能把它解释成略微变形的几何。这是适配本身的固有误差，无法通过参数消除。
3. **0° 俯仰**：四个视图都是平视，头顶和脚底没有任何观测；官方视角有 +20°/−10° 的交替俯仰。
4. **物体大小**：官方流程里物体在画面中的占比由 Zero123++ 决定，没有对应到设定图的“正确”数值。
   `content_scale` 默认 1.0（人物高度约占画面 85%，对应模型空间约 1.82 个单位）。建议 GPU 实测时消融 0.7 / 0.8 / 1.0。
5. **输入分辨率**：与官方一致，320×320。

`metadata` 中记录了 `input_cameras`、`official_input_cameras`、`training_camera_distribution`、
`matches_official_input_poses`、`view_count_status`，报告里可以直接引用。

---

## 10. 许可证

| 对象 | 许可证 | 依据 |
|------|--------|------|
| InstantMesh 仓库 | Apache-2.0 | `LICENSE` |
| 仓库内的 `src/models/geometry/**`（FlexiCubes / DMTet / 渲染 / 相机）、`src/utils/mesh_util.py` | 文件头为 NVIDIA 版权声明：“…without an express license agreement from NVIDIA CORPORATION & AFFILIATES is strictly prohibited” | 各文件开头；这些文件并不自动适用仓库的 Apache-2.0 |
| 仓库内的 `src/models/renderer/**`（triplane 合成/采样，来自 EG3D） | 文件头 `SPDX-License-Identifier: LicenseRef-NvidiaProprietary` | 各文件开头 |
| `src/models/lrm_mesh.py`、`decoder/transformer.py`、`encoder/dino_wrapper.py`、`encoder/dino.py` | Apache-2.0（源自 OpenLRM / HuggingFace transformers） | 各文件开头 |
| 权重 `TencentARC/InstantMesh` | apache-2.0 | HuggingFace 模型卡的 license 字段（API 查询） |
| `facebook/dino-vitb16` | apache-2.0 | 同上 |
| nvdiffrast | NVIDIA Source Code License（仅限非商业的研究/评估用途） | `third_party/nvdiffrast/LICENSE.txt` |
| xatlas（Python 绑定） | MIT | PyPI 元数据 |
| 训练数据 | Objaverse（各资产许可证不一） | 论文 / README |

结论：用于**非商业科研对比**没有障碍；但“Apache-2.0”只是仓库顶层的声明，
几何提取与渲染所依赖的 NVIDIA 来源文件和 nvdiffrast 都有非商业限制，任何商业用途都需要另行核实。
本项目没有复制或修改这些文件，只在独立环境里调用它们。

---

## 11. 参数说明

完整列表与默认值见 `configs/instantmesh.yaml`。会改变结果、应进入缓存哈希的主要参数：

| 参数 | 默认 | 说明 |
|------|------|------|
| `config_name` | `instant-mesh-large` | 只接受 `instant-mesh-*`（FlexiCubes）；`instant-nerf-*` 走 marching cubes，不符合“官方 FlexiCubes 提取”的要求，返回 `unsupported` |
| `fov_deg` / `radius` | 30.0 / 4.0 | 官方推理值 |
| `content_scale` | 1.0 | 前景缩放（所有视图同一比例） |
| `input_size` | 320 | 官方值 |
| `grid_res` | `null`（官方 128） | 改小属于非官方设置 |
| `texture_mode` | `both` | `vertex_color` / `texture_map` / `both` |
| `texture_resolution` | 1024 | 官方 `infer_config.texture_resolution` |
| `allowed_view_counts` | `[2,3,4,5,6]` | 不在其中的视图数返回 `unsupported` |

随机性：`forward_planes` 与 FlexiCubes 提取是确定性前向，没有采样；worker 仍按 request 的 `seed` 调用 `seed_everything`。
不同 GPU / cuDNN 版本之间的浮点差异未评估。

---

## 12. 未能确认 / 有风险的点

按影响从大到小：

1. **物体尺度与正交近似**（第 4.4、9 节）：`content_scale`、`fov_deg`、`radius` 的默认值是“沿用官方推理值”的选择，
   没有实测依据；它们直接决定重建质量，需要在 GPU 上消融。
2. **视角分布外推**：0° 俯仰、90° 间隔、4 视图的组合官方从未使用；训练 fov 50° 而推理 fov 30° 的差异也继承自官方。
   重建质量可能明显低于官方端到端流程，这属于本 baseline 的预期特性，应在报告里说明而不是视为 bug。
3. **显存**：128³ FlexiCubes 的约 15 GiB 单次分配是静态估算，没有实测；总峰值、24 GB 显卡是否足够均未知。
4. **面片绕序 / 法线朝向**未确认（第 6 节）。
5. **`ViTImageProcessor` 对 CUDA 张量的处理**：官方 `DinoWrapper.forward` 把 GPU 上的 `[N,3,H,W]` 张量直接交给
   `self.processor(images=...)`（`dino_wrapper.py:44-49`）。这依赖 `transformers==4.34.1` 的行为，换版本可能出错或变慢；
   worker 与官方调用方式完全相同，没有绕开。
6. **环境组合未安装验证**：尤其是 `huggingface-hub==0.17.3` 与 worker 用到的 `snapshot_download(allow_patterns=...)`、
   `hf_hub_download(revision=...)`（这些参数在 0.17 中存在，但未实际运行）。
7. **nvdiffrast 版本**：官方不固定版本；本项目固定 v0.3.3，其与 torch 2.1.0 + CUDA 12.1 的现场编译未验证。
8. **包名冲突**：官方顶层包名 `src` 与本项目根目录的 `src/` 同名；worker 有显式检查，但依赖主环境启动 worker 时不把项目根目录放进 `PYTHONPATH`。
9. **设定图多视图不一致**：手绘设定图的前后左右视图往往不是严格一致的投影，LRM 对此的鲁棒性未知。

## 13. 首次在 GPU 机器上运行时最可能出错的位置

1. `model_load` 阶段的 `init_flexicubes_geometry`：nvdiffrast 第一次创建 `RasterizeCudaContext` 时现场编译插件（缺 `nvcc`、GCC 版本不匹配）。
2. `geometry` 阶段的 `extract_mesh`：`synthesizer_mesh.py:76` 处 CUDA OOM → 换更大显存或设置 `grid_res`。
3. `model_load` 阶段的权重/骨架下载：`facebook/dino-vitb16`、`instant_mesh_large.ckpt` 需要联网；离线时用 `checkpoint_path` 并预先放好 HF 缓存。
4. `import src` 解析到本项目的 `src/` 而不是官方仓库（worker 会给出明确报错）。
5. `transformers` 版本不是 4.34.1 时，`src/models/encoder/dino.py` 的导入或 `ViTImageProcessor` 调用失败。
