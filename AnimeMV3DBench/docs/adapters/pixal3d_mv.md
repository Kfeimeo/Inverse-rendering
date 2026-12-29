# Pixal3D 多视图适配器（`pixal3d_mv`）

| 项目 | 内容 |
|------|------|
| Pipeline ID | `pixal3d_mv` |
| 官方仓库 | https://github.com/TencentARC/Pixal3D ，`third_party/Pixal3D` @ `f7cf38429b0bd264f1995f0f8743a88b1c728b94`（2026-09-01，"feat: support multi-view image input"） |
| 官方权重 | https://huggingface.co/TencentARC/Pixal3D @ `b0cb2e1b794cab9aa0ac38a95d794a4d9337437f` |
| 交付文件 | `workers/pixal3d_worker.py`、`configs/pixal3d_mv.yaml`、`environments/pixal3d.yaml`、本文档 |

## 0. 验证状态

本适配器是在**没有 GPU** 的机器上写的，各层级的状态如下：

| 层级 | 状态 |
|------|------|
| 源码核对（import 路径、类名、函数签名、参数名） | 已逐行对照 `third_party/Pixal3D` 的源码 |
| `python3 -m py_compile workers/pixal3d_worker.py` | 通过 |
| 无 GPU 干跑（生成 `transforms.json` 后在 `require_cuda` 处报错） | 通过，`response.json` 的 `status=failed`，错误信息明确指出缺 CUDA |
| 相机约定数值核对（官方投影公式的 numpy 移植，见 4.7） | 通过 |
| 依赖安装 | **未验证** |
| 权重下载 | **未验证**（只下载并阅读了 HF 上的 JSON 配置，没有下载任何权重） |
| 模型加载 / 实际推理 / 导出三维模型 | **未验证** |

## 1. 官方入口与调用链

官方多视图入口是 `inference_mv.py`。它的 `run_inference`（`inference_mv.py:269-348`）把全部步骤写在一个函数里，
不返回网格，GLB 导出参数也写死。为了拿到后处理前的原始几何和分阶段计时，worker **import 官方模块里的函数**，
并按 `run_inference` 的原顺序调用其余步骤：

| 步骤 | 官方代码 | worker 的做法 |
|------|----------|---------------|
| 环境变量 | `inference_mv.py:36-40` | 模块顶层设置 `OPENCV_IO_ENABLE_OPENEXR`、`PYTORCH_CUDA_ALLOC_CONF`；`ATTN_BACKEND` 来自 `params.attn_backend` |
| 加载 pipeline | `inference_mv.py:292` → `init_pipeline`（`:104-138`） | 直接调用 `inference_mv.init_pipeline(model_path, config_file, device="cuda", low_vram=...)` |
| ├ 读配置与权重 | `Pixal3DMVImageTo3DPipeline.from_pretrained`（继承自 `pixal3d/pipelines/pixal3d_image_to_3d.py:94-135` → `pixal3d/pipelines/base.py:21-49` → `pixal3d/models/__init__.py:38-65`） | 传入本地快照目录，官方代码走 `is_local` 分支 |
| ├ 4 个多视图条件编码器 | `build_image_cond_model`（`:95-101`）→ `DinoV3ProjMultiViewFeatureExtractor`（`pixal3d/trainers/flow_matching/mixins/image_conditioned_proj.py:707-846`），配置在 `IMAGE_COND_CONFIGS`（`:58-89`，`multiview_fusion="average"`） | 官方函数内部完成 |
| 读视图 | `inference_mv.py:295` → `load_views`（`:188-243`）、`load_rgba`（`:161-174`）、`to_cond_tensor`（`:177-185`） | 直接调用 `inference_mv.load_views(views_dir, None, rembg=inference_mv.make_rembg(pipeline))` |
| 主视图检查 | `inference_mv.py:296` → `check_main_view`（`:246-263`） | 直接调用 |
| 随机种子 | `inference_mv.py:299` | `torch.manual_seed(seed)` |
| 采样器覆盖参数 | `inference_mv.py:301-312` | 同样的三个字典，取值来自 `params` |
| 级联类型 | `inference_mv.py:314` | `f"{resolution if resolution > 0 else (1024 if low_vram else 1536)}_cascade"` |
| 多视图推理 | `inference_mv.py:316-325` → `Pixal3DMVImageTo3DPipeline.run_mv`（`pixal3d/pipelines/pixal3d_mv_image_to_3d.py:152-178`）→ 继承的 `run`（`pixal3d_image_to_3d.py:609-783`） | `pipeline.run_mv(views, seed=..., ..., return_latent=True, pipeline_type=..., max_num_tokens=...)` |
| GLB 后处理 | `inference_mv.py:330-336` → `o_voxel.postprocess.to_glb` | 同样的关键字参数，取值来自 `params` |
| 官方旋转 | `inference_mv.py:338-344` | 同一个 4×4 矩阵（`OFFICIAL_ROT`） |
| 导出 | `inference_mv.py:346-347` | `glb.export(path, extension_webp=True)` |

`run()` 内部的五个阶段（`pixal3d_image_to_3d.py:673-783`）：稀疏结构（32³）→ 形状 512 → 上采样到 1024/1536 的 token 网格 →
形状 HR → 纹理 → 解码（`decode_latent`，`:575-606`，含 `fill_holes`）。多视图类只重写了两个条件构造函数
（`pixal3d_mv_image_to_3d.py:71-149`），其余完全继承。

**与官方脚本不同的地方（都不改变推理结果）：**

1. **权重路径**：官方默认传 HF 仓库名 `TencentARC/Pixal3D`，由 `hf_hub_download` 取最新版。worker 先用
   `snapshot_download(revision=..., allow_patterns=...)` 得到固定 revision 的本地目录，再把目录传给官方函数。
   这样既固定了版本，又只下载多视图文件。
2. **DINOv3 固定版本**：`params.dinov3_revision` 非空时，把 `inference_mv.IMAGE_COND_CONFIGS[*]["model_name"]`
   从仓库名换成同一仓库固定 revision 的本地快照路径（`_pin_dinov3`）。设为 `null` 即恢复官方行为。
3. **抠图模型占位**：见 3.2。
4. **flex_gemm 调优缓存位置**：官方放在仓库目录（`inference_mv.py:39`），worker 改放到
   `<checkpoint_dir>/flex_gemm_autotune_cache.json`（flex_gemm 在 import 时读取该环境变量，worker 抢先 import）。
5. **计时壳**：给 `pipeline` 实例的 `get_proj_cond_shape` / `sample_tex_slat` / `decode_tex_slat` 套了只计时的包装（`_TextureClock`），
   原方法照常执行。

**防止单图模型冒充**：worker 在加载前检查 `pipeline_mv.json` 的 `name == "Pixal3DMVImageTo3DPipeline"` 且四个去噪网络的
权重名都以 `_mv` 结尾（`_assert_multiview_config`）；加载后再检查 pipeline 类名和四个条件编码器的类名
（必须是 `DinoV3ProjMultiViewFeatureExtractor`）。任何一项不满足都直接报错。

## 2. 多视图 checkpoint

HF 仓库 `TencentARC/Pixal3D` 的文件列表（2026-12-29 通过 HF API 查询）里，单图与多视图权重并排放在 `ckpts/` 下，
由根目录的配置文件选择：

| 配置文件 | `name` 字段 | 去噪网络 |
|----------|-------------|----------|
| `pipeline.json`（单图） | `Trellis2ImageTo3DPipeline` | `ckpts/ss_flow_img_dit_1_3B_64_bf16` 等，不带 `_mv` |
| `pipeline_mv.json`（多视图，**本适配器使用**） | `Pixal3DMVImageTo3DPipeline` | 见下表 |

| `pipeline_mv.json` 的键 | 文件（`.json` + `.safetensors`） | 大小 |
|--------------------------|-----------------------------------|------|
| `sparse_structure_flow_model` | `ckpts/ss_flow_img_dit_1_3B_64_bf16_mv` | 5.36 GB |
| `shape_slat_flow_model_512` | `ckpts/slat_flow_img2shape_dit_1_3B_512_bf16_mv` | 5.55 GB |
| `shape_slat_flow_model_1024` | `ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16_mv` | 5.55 GB |
| `tex_slat_flow_model_1024` | `ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16_mv` | 5.55 GB |
| `sparse_structure_decoder` | `ckpts/ss_dec_conv3d_16l8_fp16`（与单图共用） | 0.15 GB |
| `shape_slat_decoder` | `ckpts/shape_dec_next_dc_f16c32_fp16`（与单图共用） | 0.95 GB |
| `tex_slat_decoder` | `ckpts/tex_dec_next_dc_f16c32_fp16`（与单图共用） | 0.95 GB |

合计约 24.0 GB。`pipeline_mv.json` 里的采样器默认值与 `run_inference` 的默认参数一致
（步数 12；稀疏结构 cfg 7.5 / rescale 0.7 / rescale_t 5.0；形状 cfg 7.5 / rescale 0.5 / rescale_t 3.0；
纹理 cfg 1.0 / rescale 0.0 / rescale_t 3.0；guidance_interval 分别为 [0.6,1.0]、[0.6,1.0]、[0.6,0.9]）。

运行时还会加载的外部模型：

| 模型 | 来源 | 说明 |
|------|------|------|
| DINOv3 ViT-L/16 | HF `camenduru/dinov3-vitl16-pretrain-lvd1689m`（`inference_mv.py:60` 写死；是 `facebook/dinov3-vitl16-pretrain-lvd1689m` 的非 gated 镜像） | 4 个条件编码器各加载一份（`image_conditioned_proj.py:481`） |
| NAF 上采样器 | `torch.hub.load("valeoai/NAF", "naf", pretrained=True)`（`image_conditioned_proj.py:511-520`） | 从 GitHub 下载代码与 `naf_release.pth`；依赖 `natten`；官方调用没有固定版本 |
| RMBG-2.0 | HF `briaai/RMBG-2.0`（gated） | 只在视图没有 alpha 时需要，见 3.2 |

## 3. 输入格式

### 3.1 官方格式

`load_views`（`inference_mv.py:188-243`）读取一个目录：

```
<views_dir>/
├── transforms.json
├── view00_xxx.png      # frame 0 = 主视图
├── view01_xxx.png
└── ...
```

`transforms.json` 中官方实际读取的字段：

| 字段 | 位置 | 含义 | 源码 |
|------|------|------|------|
| `frames` | 顶层 | 视图列表，**第 0 个是主视图** | `:198` |
| `file_path` | 每帧 | 相对 `views_dir` 的图片路径 | `:218` |
| `transform_matrix` | 每帧 | 4×4 相机到世界矩阵（c2w） | `:210` |
| `camera_angle_x` | 每帧，或顶层 | **水平**视场角，弧度；每帧的值优先 | `:204-208` |
| `name` | 每帧，可选 | 只用于打印 | `:230` |
| `mesh_scale` | 顶层，可选，默认 1.0 | 体素网格与世界坐标的比例，见第 5 节 | `:231` |

相机距离不读任何字段，由 `transform_matrix` 的平移范数算出（`:214-216`）。训练渲染的 `transforms.json`
里还有 `radius`、`scale`、`offset`、`aabb` 等字段，推理时都不读。

图片要求（`load_rgba` `:161-174`、`to_cond_tensor` `:177-185`）：

- 任意格式、任意尺寸，但会被直接 `resize((S, S))`（S = 512 和 1024，LANCZOS），投影也只有一个焦距，
  所以**必须是正方形**，且主点在画面中心。
- RGBA 且 alpha 不全为 255 时，alpha 作为前景 mask；否则调用 pipeline 的抠图模型。
- 颜色会乘以 alpha（背景变黑），与训练读图方式一致（`pixal3d/datasets/components.py:247-253`）。
- 图片**不会被裁剪或重新取景**（官方 README.md:137：视图不会被裁剪或缩放，取景必须与相机描述一致）。

### 3.2 worker 生成的输入

worker 把 `request.json` 的视图整理成 `<output_dir>/pixal3d_input/`：

- `transforms.json`：按第 4 节的规则由每个视图的 `camera`（优先 `camera.c2w`；没有时由 `azimuth_deg`/`elevation_deg`
  按协议第 1 节构造）生成。同时写顶层和每帧的 `camera_angle_x`。另有一个官方不读取的 `animemv3d` 字段用于追溯。
- `viewNN_<name>.png`：把输入图片无损重存为 RGBA PNG。图片没有有效 alpha 但提供了 `mask` 时，用 mask 作为 alpha。
- 主视图（frame 0）：`params.main_view=auto` 时选相机后向轴与 canonical +Z 夹角最小的视图（即最接近正面的视图）；
  其余视图保持 request 中的顺序（多视图融合是取平均，与顺序无关）。

这个目录可以直接交给官方命令行复现：
`python inference_mv.py --views_dir <output_dir>/pixal3d_input --output out.glb [--low_vram]`。

**抠图模型**：`from_pretrained` 会无条件实例化 `pipeline_mv.json` 里的 `rembg_model`
（`BiRefNet("briaai/RMBG-2.0")`，`pixal3d_image_to_3d.py:123`），而这个模型在 HF 上是 gated 的。
但 `load_rgba` 只在视图没有有效 alpha 时才调用它。因此当所有视图都带 alpha 且
`params.skip_rembg_load_if_alpha=true`（默认）时，worker 在加载前把 `pixal3d.pipelines.rembg.BiRefNet`
换成一个占位类，跳过下载和加载；占位类被调用时会直接报错，不会产生任何结果。

### 3.3 视图数量与缺失视图

官方代码不限制视图数量，也不要求固定方位角：每个视图各自投影到同一个三维网格，再对特征取平均
（`image_conditioned_proj.py:810-841`）。1 个视图时退化为单图路径（`pixal3d_mv_image_to_3d.py:18-21`）。
官方命令行的 `--num_views N`（只用前 N 个视图）在 worker 里没有对应参数：缺视图实验由主环境在 request 里去掉视图来实现，
worker 不会复制或伪造视图。

## 4. 相机与坐标约定

### 4.1 官方只支持透视相机

投影函数 `project_points_to_image_batch`（`image_conditioned_proj.py:27-108`）是纯针孔透视，没有正交分支：

```python
focal_length = 16.0 / torch.tan(camera_angle_x / 2.0)            # :85  传感器宽 32 mm
focal_length_pixels = focal_length * resolution / sensor_width   # :86
x_ndc = focal_length_pixels * x_cam / (-z_cam + 1e-8)            # :92  相机看向 −Z
y_pixel = -y_ndc + resolution / 2.0                              # :97  图像 y 向下
```

即 `f_px = (resolution / 2) / tan(camera_angle_x / 2)`，水平和垂直共用一个焦距，主点在画面中心。
训练渲染用的也是 Blender 透视相机（`data_toolkit/blender_script/render_cond.py:84-96`、`:467`）。

**正交输入的处理**：基准的设定图是正交相机，worker 用长焦透视近似：

- 视场角 `fov = params.ortho_approx_fov_deg`（默认 10°）；
- 距离 `distance = (ortho_scale / 2) / tan(fov / 2)`，使过世界原点、垂直光轴的平面上成像大小与正交一致；
- 旋转沿用输入的 `c2w`；相机位置 = 光轴上离原点最近的点 + `distance` × 相机后向轴（相机看向原点时就是沿原方向后退到 `distance`）。

`response.metadata.camera_model_used` 此时为 `"perspective_approx"`；输入本身是透视相机时为 `"perspective"`
（直接使用 `fov_y_deg`/`K` 和 `c2w`，要求正方形画面、方形像素、主点居中）。

近似误差：不在原点平面上的点，投影位置会偏移约 `|横向偏移| · |深度偏移| / distance`（世界单位）。
用 4.7 的数值核对实测（1024 分辨率，`ortho_scale = 1/0.85`，点取在 `[-0.45, 0.45]³` 内）：10° 时最坏 27.6 px。
同一公式估算：20° 约 55 px，5° 约 14 px。对典型的站姿角色（横向 ±0.25、厚度 ±0.15），10° 时约 5 px。
默认取 10° 是因为它是训练渲染视场角范围 10°~70° 的下限（`data_toolkit/render_cond.py:47`）；
更小的视场角误差更小，但超出了训练范围，是否更好需要在 GPU 上做消融。

### 4.2 `transforms.json` 的世界坐标系与相机约定

证据：

1. 官方文档字符串（`inference_mv.py:14-20`）和 README.md:155-159：`transform_matrix` 是 Blender/NeRF 约定的 c2w，
   世界 **+Z 向上**，相机看向自身 −Z、自身 +Y 为上；主视图应是相机在 `(0, −d, 0)` 的正面视图。
2. 官方示例 `assets/mv_images/example/transforms.json`：

   | 帧 | 相机位置（平移列） | `transform_matrix` 的旋转部分（行） |
   |----|--------------------|--------------------------------------|
   | `azim000` | `(0, −d, 0)` | `[1,0,0] [0,0,−1] [0,1,0]` |
   | `azim090` | `(+d, 0, 0)` | `[0,0,1] [1,0,0] [0,1,0]` |
   | `azim180` | `(0, +d, 0)` | `[−1,0,0] [0,0,1] [0,1,0]` |
   | `azim270` | `(−d, 0, 0)` | `[0,0,−1] [−1,0,0] [0,1,0]` |

   其中 `d = 3.1192`、`camera_angle_x = 0.34907`（20°）、`mesh_scale = 1.0`。
3. 固定正面矩阵 `front_view_transform_matrix`（`image_conditioned_proj.py:172-178`）=
   `[[1,0,0,0],[0,0,−1,−2],[0,1,0,0],[0,0,0,1]]`，与示例的 `azim000` 相同（距离另设）。

所以官方世界里：+Z 向上，物体正面朝 **−Y**，正面相机的画面右方是 +X。

**canonical → 官方世界**：canonical 是 +Y 向上、正面朝 +Z。两者相差一个纯旋转

```
M = [[1, 0,  0],
     [0, 0, −1],
     [0, 1,  0]]        p_blender = M · p_canonical，即 (x, y, z) → (x, −z, y)
```

相机坐标系两边相同（OpenGL 与 Blender 都是 +X 右、+Y 上、看向 −Z），因此

```
transform_matrix_i = M₄ · c2w_canonical_i
```

核对：canonical 正面相机 `c2w = [I | (0,0,d)]`，`M₄ · c2w = [[1,0,0,0],[0,0,−1,−d],[0,1,0,0],[0,0,0,1]]`，
与官方 `azim000` 逐元素相同。干跑时用透视相机（20°、d = 3.1192、az = 0/90/180/270°）生成的四个矩阵
与官方示例的四帧逐元素一致，说明**基准的方位角定义（az=90° 相机在 +X）与官方示例的 `azim090` 一致**。
基准默认的 `left`（相机在 −X，az=270°）对应官方示例的 `azim270`。

### 4.3 主视图与模型内部坐标系

多视图特征提取器把所有视图变到“主视图被对齐到固定正面位姿 F”的坐标系里
（`compute_relative_calc_mat`，`image_conditioned_proj.py:392-433`）：

```
calc_mat_i = F · inv(C_0) · C_i        F = front_view_transform_matrix，其平移取 −|t_0|
```

即模型只看到各视图**相对主视图**的位姿。如果 `C_0` 本身就是正面位姿，则 `calc_mat_i = C_i`；
否则整个结果会落在主视图的坐标系里（`check_main_view` 会打印警告，`inference_mv.py:246-263`）。

体素网格（也就是解码器输出网格的坐标 `g ∈ [−0.5, 0.5]³`）在 F 坐标系中的位置（`ProjGrid`，`:157-169`、`:370`）：

```
p_F = R_grid · g / mesh_scale        R_grid = [[1,0,0],[0,0,−1],[0,1,0]]（与上面的 M 相同）
```

所以在解码器坐标里：**+Y 向上，主相机在 +Z 一侧（物体朝主相机的一面朝 +Z），主视图画面右方是 +X**。
官方自己的注释也这么写：`pixal3d/datasets/structured_latent_shape.py:118-119`
（“ProjGrid camera is at (0, −distance, 0) in Blender coords (Z-up). After inverse rotation to mesh space, camera is at (0, 0, distance)”）
和 `pixal3d/utils/render_utils.py:131`（“extrinsics_look_at from (0, 0, +distance) with up=Y”）。

把 `p_F = F · inv(C_0) · p_blender`、`C_0 = M₄ · C_0^c`、`F = M₄ · T(0,0,d0)` 代入，得到解码器坐标到 canonical 的关系：

```
p_canonical = C_0^c · T(0, 0, −d0) · (g / mesh_scale)
            = (1 / mesh_scale) · R_0 · g + (t_0 − d0 · R_0 · e_z)
```

其中 `R_0`、`t_0` 是主视图 canonical c2w 的旋转和平移，`d0 = |t_0|`。主视图看向原点时括号里的平移为 0。
主视图是 canonical 正面时 `R_0 = I`，解码器坐标与 canonical 只差一个缩放。

### 4.4 导出时的坐标变换

`inference_mv.py:330-347` 的导出分两步：

1. `o_voxel.postprocess.to_glb` 在返回前做 `(x, y, z) → (x, z, −y)`
   （`vertices_np[:, 1], vertices_np[:, 2] = vertices_np[:, 2], -vertices_np[:, 1]`）。
   记作 `S = [[1,0,0],[0,0,1],[0,−1,0]]`。`o_voxel` 不在 Pixal3D 仓库里，这一条是按
   `microsoft/TRELLIS.2@75fbf01` 的 `o-voxel/o_voxel/postprocess.py` 核对的（见第 11 节的风险 2）。
2. 官方旋转 `rot = [[−1,0,0],[0,0,−1],[0,−1,0]]`，即 `(x, y, z) → (−x, −z, −y)`（`inference_mv.py:338-343`）。

合起来 `T_glb = rot · S = diag(−1, 1, −1)`：**官方 GLB = 解码器坐标绕 Y 轴转 180°**。
也就是说官方 GLB 里 +Y 向上，但物体朝主相机的一面朝 **−Z**。旁证：官方演示页的 model-viewer 设置为
`camera-orbit="-180deg 90deg auto"`（`index.html:809`、`:1240`），即把观察相机放到 −Z 一侧去看正面。

### 4.5 `raw_to_canonical`

worker 把原始几何 `mesh_raw.glb` 也转到官方 GLB 的坐标系（顶点乘 `T_glb`，行列式 +1，不改变面朝向），
这样一个矩阵同时适用于 `raw_mesh_path` 和 `textured_mesh_path`：

```
raw_to_canonical = R_0 · inv(T_glb) = R_0 · diag(−1, 1, −1)
```

主视图是 canonical 正面（默认情况）时：

```
raw_to_canonical = [[−1, 0,  0, 0],
                    [ 0, 1,  0, 0],
                    [ 0, 0, −1, 0],
                    [ 0, 0,  0, 1]]      （绕 Y 轴 180°）
```

主视图不是正面时（例如只给了 back + left），`R_0` 是主视图的 canonical 旋转，worker 会算出对应的矩阵。
例：主视图为 `left`（az=270°）时 `raw_to_canonical[:3,:3] = [[0,0,1],[0,1,0],[−1,0,0]]`。

`response.metadata` 里另外给出：

- `frames.decoder_to_official_glb`（= `T_glb`）、`frames.decoder_to_canonical_rotation`（= `R_0`）；
- `exact_alignment`：`p_canonical = scale · raw_to_canonical[:3,:3] · p_mesh + translation`，其中 `scale = 1 / mesh_scale`。
  Pixal3D 是像素对齐的模型，用这个精确关系可以不依赖包围盒重新归一化；主环境是否使用由主环境决定。
- `frame_check`：导出时比较 `S · (解码器顶点)` 与 `to_glb` 输出的包围盒，用来发现所安装 `o_voxel` 的轴变换与上面假设不一致的情况；
  不通过时在 `notes` 里给出警告。这个检查对近似对称的形状不敏感，不能代替 GPU 上的渲染核对（第 12 节）。

### 4.6 像素约定的细节

官方把像素坐标归一化为 `(x_pixel + 0.5) / resolution * 2 − 1` 后用 `grid_sample(align_corners=False)` 采样
（`image_conditioned_proj.py:382`、`:130-133`），相当于主点在 `resolution/2 + 0.5` 像素处，
比画面几何中心偏半个像素（512 分辨率下 0.1%）。worker 没有补偿这个偏移。

### 4.7 数值核对

用 numpy 逐行移植了 `project_points_to_image_batch`、`ProjGrid` 的网格变换和 `compute_relative_calc_mat`，
然后检查：canonical 空间里的随机点，经 `exact_alignment` 的逆变换得到解码器坐标，再按 worker 写出的
`transforms.json` 走官方投影，是否落在输入图片里正确的像素上（1024 分辨率，四个视图取最大误差）：

| 场景 | 原点平面上的点 | `[-0.45, 0.45]³` 内任意点 |
|------|----------------|---------------------------|
| 透视输入（20°，四视图，主视图 = front） | 0.0000 px | 0.0000 px |
| 正交输入（`ortho_scale = 1/0.85`，10° 近似，主视图 = front） | 0.0000 px | 27.6 px（即透视近似的误差） |
| 正交输入，只有 back + left（主视图 = left） | 0.0000 px | 27.6 px |

这验证了 `M`、主视图选择、`raw_to_canonical` 中的 `R_0` 和 `mesh_scale` 的用法。它**没有**验证 `T_glb`
（依赖 `to_glb` 的真实行为），也没有验证网络本身。核对脚本没有放进仓库。

## 5. `mesh_scale`

体素网格覆盖世界坐标的 `[−0.5, 0.5]³ / mesh_scale`。训练时每个视图的潜变量都是“视图对齐”的：
先把物体转到该视图的坐标系，再整体缩放到最大绝对坐标为 0.49999，缩放系数存成 `total_scale`，训练读取为 `mesh_scale`
（`data_toolkit/dual_grid_view.py:111-125`、`pixal3d/datasets/components.py:279-287`）。
也就是说训练分布里物体总是贴着网格边界，官方示例的 `mesh_scale = 1.0` 对应“物体恰好占满单位立方体”。

`params.mesh_scale`：

- `auto`（默认）：`0.49999 / max_i(视图 i 的前景轮廓相对画面中心的最大偏移，换算成世界长度)`。
  角色高度归一化为 1、宽度和厚度都不超过高度时约等于 1.0；角色比高度更宽（武器、翅膀等）时会小于 1，
  避免超出网格的部分被截掉。视图是 0°/90°/180°/270° 时这个估计是准确的；其它视图布局下是启发式估计。
- 正数：直接使用。

## 6. 低显存模式与分辨率

| 开关 | 官方参数 | 行为 | 源码 |
|------|----------|------|------|
| `request.low_vram` | `--low_vram` → `init_pipeline(low_vram=True)` | 所有模型留在 CPU，每个阶段把当前模型搬到 GPU、用完搬回（`pipeline.low_vram = True`） | `inference_mv.py:116-125`；`pixal3d_image_to_3d.py` 各处的 `if self.low_vram` |
| `params.resolution` | `--resolution`（1024 或 1536） | 级联最终分辨率；`-1` 时低显存用 1024、否则 1536 | `inference_mv.py:314`、`:364-365` |
| `params.max_num_tokens` | `run_inference(max_num_tokens=49152)` | 1536 级联的 token 上限，超过时每次降 128，最低 1024；实际分辨率写在 `metadata.actual_resolution` | `pixal3d_image_to_3d.py:713-723` |
| `params.attn_backend` | 环境变量 `ATTN_BACKEND` | `flash_attn`（默认）/ `sdpa` 等 | `inference_mv.py:38`；`pixal3d/modules/attention/config.py:12-16`、`pixal3d/modules/sparse/config.py:18-25` |

显存数字只有单图入口的官方说明（`inference.py:296-298`）：约 18 GB，低显存模式约 10~12 GB 且更慢。
多视图没有官方数字，本机也没有实测。低显存模式下模型常驻系统内存（估计 32 GB 以上）。

## 7. 输出文件

全部写在 `request.output_dir` 下：

| 文件 | response 字段 | 内容 |
|------|---------------|------|
| `mesh_raw.glb` | `raw_mesh_path` | 解码器直接输出的几何（`decode_latent` 的结果，只做过官方的 `fill_holes`）：未重拓扑、未简化、无 UV、无贴图。顶点已转到官方 GLB 坐标系。面数可能有数百万以上 |
| `textured.glb` | `textured_mesh_path` | 官方最终结果：`to_glb`（补洞 → 窄带 DC 重拓扑 → 简化到 `decimation_target` → 展 UV → 从体素烘焙贴图）+ 官方旋转。PBR 材质：baseColor（RGBA）与 metallicRoughness 两张贴图，默认 4096² WebP |
| `textured_png.glb` | `extra_files.textured_glb_png` | 与上面同一网格同一贴图，贴图编码为 PNG，供不支持 `EXT_texture_webp` 的加载器使用 |
| `pixal3d_input/` | `extra_files.official_views_dir`、`transforms_json` | 官方格式的输入目录 |
| `pixal3d_effective_params.json` | `extra_files.effective_params` | 本次运行实际生效的参数 |

- 模型不输出 Gaussian，`gaussian_path` 为 `null`。
- `generate_texture=false` 时跳过 `to_glb`，只有 `mesh_raw.glb`。官方 `run()` 无法跳过纹理潜变量的采样，所以耗时并不会少多少。
- **纹理是模型生成的，不是把输入图投影到网格上**：纹理去噪网络（`*_imgshape2tex_*_mv`）以所有视图的平均投影特征为条件，
  生成体素上的 PBR 属性，再由 `to_glb` 烘焙成贴图。它使用了全部视图，但不能称为“多视图纹理投影融合”。
- 计时：`model_load`、`preprocess`、`geometry`、`texture`、`postprocess`、`total`。
  `texture` = 纹理条件提取 + `sample_tex_slat` + `decode_tex_slat`；`geometry` = `run_mv` 总耗时 − `texture`；
  `postprocess` 包含原始网格导出和 `to_glb`（其中有贴图烘焙）。

## 8. 环境

见 `environments/pixal3d.yaml`。来源：Pixal3D README.md:57-81（先按 TRELLIS.2 安装，再 `requirements.txt`、natten、utils3d）
和 TRELLIS.2 的 `setup.sh`（python 3.10、torch 2.6.0 + cu124、flash-attn 2.7.3、nvdiffrast v0.4.0、CuMesh、FlexGEMM、o-voxel）。
五个 CUDA 扩展（nvdiffrast、cumesh、flex_gemm、o_voxel、natten）都要用 nvcc 编译，只支持 Linux（Windows 用 WSL2）。

## 9. 许可证

| 对象 | 许可 | 依据 |
|------|------|------|
| Pixal3D 代码 | MIT（Copyright (c) 2026 Tencent） | `third_party/Pixal3D/LICENSE` |
| Pixal3D 权重 | MIT | HF 模型卡 `license: mit`、`license_link: LICENSE`，HF 仓库的 `LICENSE` 与代码仓库相同；`NOTICE` 写明 Pixal3D “refers solely to code, parameters, weights, and associated documentation made publicly available by Tencent in accordance with the MIT License” |
| 使用约束（非许可条款） | `NOTICE` 的 “Responsible Use”：不支持用于未经同意的色情内容、对真实人物的性化描绘、涉及未成年人的内容、骚扰、冒充、侵犯隐私；并说明该指引不改变许可条款 | `third_party/Pixal3D/NOTICE` |
| HF 模型卡的其它标记 | 元数据含 `extra_gated_eu_disallowed: true`；API 返回 `gated: false` | HF API（2026-12-29） |
| `NOTICE` 列出的第三方 | dinov2（Apache-2.0）；TRELLIS.2、Direct3D-S2、MoGe（MIT） | `third_party/Pixal3D/NOTICE` |

运行时实际用到、且许可与 MIT 不同的依赖（需要单独遵守）：

| 依赖 | 许可 | 说明 |
|------|------|------|
| DINOv3 权重（`camenduru/dinov3-vitl16-pretrain-lvd1689m`） | DINOv3 License（Meta 的自定义许可，HF 标记为 `license: other`） | 仓库内 `LICENSE.md`。其中要求：发表使用了 DINO Materials 的研究成果时须声明使用；并有出口管制与用途限制条款。注意 `NOTICE` 写的是 dinov2 / Apache-2.0，而代码实际加载的是 DINOv3 |
| nvdiffrast | Nvidia Source Code License (1-Way Commercial) | `third_party/nvdiffrast/LICENSE.txt`；`to_glb` 烘焙贴图时使用 |
| RMBG-2.0（默认不使用） | CC BY-NC 4.0，仅限非商业用途，gated | HF 模型卡；本基准输入带 alpha，默认不下载 |
| NAF | Apache-2.0 | `valeoai/NAF` 的 `LICENSE` |
| o-voxel（TRELLIS.2）、CuMesh、FlexGEMM | MIT | 各仓库 `LICENSE` |
| natten、flash-attn | 未核对 | — |

## 10. 训练相机分布与设定图输入的差异

训练条件图的生成方式（`data_toolkit/render_cond.py:39-56`、`data_toolkit/blender_script/render_cond.py`）：

| 项目 | 训练渲染 | 本基准的设定图输入 |
|------|----------|--------------------|
| 相机模型 | 透视，视场角 10°~70°（对 `1/r²` 均匀采样得到半径 r，再反推视场角） | 正交；用 10° 透视近似 |
| 相机距离 | `r = (√3/2) / sin(fov/2)`，再按 ×1.1 / ×0.9 调整（最多 10 次），直到前景到画面边缘的最小距离在 (0, 130] px（1024 分辨率） | `(ortho_scale/2) / tan(fov/2)`；默认 `ortho_scale ≈ 1.1765` 时边距约 77 px，在范围内。超出时 worker 会在 `notes` 里提示 |
| 视角分布 | 整个球面上的 Hammersley 序列加随机偏移，偏航 0~360°，俯仰覆盖 ±90° | 仰角 0° 的 4 个方位角，是训练分布支撑集内的特例 |
| 每个物体的视图数 | 默认 2 个条件视图（`--num_cond_views` 默认 2） | 1~4 个 |
| 物体归一化 | 场景缩放到最大边长为 1 的包围盒并居中（`blender_script/render_cond.py:315-350`） | 高度归一化为 1、包围盒居中；通过 `mesh_scale=auto` 对齐 |
| 图像内容 | Blender Cycles 渲染的 PBR 资产，随机点光源，透明背景，1024² | 手绘赛璐璐风格设定图，无真实光照；各视图之间可能有手绘不一致 |
| 数据集 | ObjaverseXL、ABO、HSSD、TexVerse 等通用三维资产（`data_toolkit/README.md`） | 二次元角色 |

影响：

1. 模型按像素把特征反投影到三维网格，隐含假设各视图严格满足透视几何且互相一致。
   正交图 + 透视近似会让远离原点平面的部位在不同视图间错开几个到二十几个像素（见 4.1）；
   手绘设定图本身的视图间不一致也会以同样的方式表现出来。
2. 仓库里公开的训练配置（`configs/gen/*.json`）全部使用单视图的 `DinoV3ProjFeatureExtractor`，
   **没有多视图权重的训练配置**。多视图权重训练时用了几个视图、视角如何分布，源码里查不到（见下一节的风险 1）。

## 11. 未能确认的点与风险

1. **多视图权重的训练设置未知。** 仓库只有多视图推理代码，没有对应的训练配置。四个正交方位视图
   是否在其训练分布内无法从源码确认；官方只提供了一个 0°/90°/180°/270°、仰角 0°、20° 视场角的示例。
2. **`to_glb` 的轴变换是按 TRELLIS.2 main 分支（`75fbf01`）的源码核对的**，没有核对实际安装的 `o_voxel`
   （`environments/pixal3d.yaml` 固定了同一个 commit）。“官方 GLB 中正面朝 −Z”这一结论有 model-viewer
   的 `camera-orbit` 作旁证，但**没有通过真实推理验证**。`raw_to_canonical` 如果错了，最可能的形式是差一个绕 Y 轴 180°。
3. **正交 → 透视近似的视场角取值**（默认 10°）是依据训练范围下限选的，没有实验支持。
4. **`mesh_scale=auto`** 是对训练归一化的复现，但它改变了物体在网格里的占比；与官方示例固定用 1.0 相比哪个更好没有验证。
5. **资源占用**没有多视图的官方数字，本机未实测。
6. **natten 的编译参数**：官方 README 只给了 `NATTEN_CUDA_ARCH="xx"` 占位符，环境文件里自动取 compute capability 的写法未验证。
7. **外部依赖没有被官方固定版本**：NAF（torch.hub 取默认分支）、DINOv3 镜像仓库（worker 默认固定了 revision，
   但该镜像是第三方账号上传的，可能被删除；`facebook/dinov3-vitl16-pretrain-lvd1689m` 是 gated 的原始仓库）。
8. **WebP 贴图**：主环境的 GLB 加载器是否支持 `EXT_texture_webp` 未确认，所以默认额外导出 PNG 版本。
9. **`mesh_raw.glb` 的体积**：1536 级联下解码器网格可能非常大（官方演示在渲染预览前先 `mesh.simplify(16777216)`，`app.py:465`），
   导出和后续评测可能很慢。
10. **确定性**：官方脚本只调用 `torch.manual_seed`；flex_gemm 的自动调优、flash_attn 与 sdpa 之间、不同 GPU 之间不保证逐位一致。
11. **HF revision**：`b0cb2e1b…` 是 2026-12-29 的 `main`。该 revision 的 README 还没有提到多视图，
    但 `pipeline_mv.json` 和 `*_mv` 权重已经在其中（已按该 revision 下载并阅读 `pipeline_mv.json` 和四个 `*_mv.json`）。

## 12. 首次在 GPU 机器上运行时的检查清单

1. 建环境：重点看 natten、flex_gemm、cumesh、o_voxel、nvdiffrast 五个扩展能否编译，`flash_attn` 装不上就把 `attn_backend` 设为 `sdpa`。
2. 首次运行需要联网：HF（Pixal3D 约 24 GB、DINOv3 约 1.2 GB）和 GitHub（NAF）。
3. 先用官方示例验证环境本身：
   `python inference_mv.py --views_dir assets/mv_images/example --output /tmp/out.glb --low_vram`
   （注意这条命令会无条件加载 gated 的 RMBG-2.0，需要 HF 账号已获授权；通过 worker 运行则不需要）。
4. 用 worker 跑合成测试角色（透视或正交都可以），然后核对坐标：把 `textured.glb` 乘上 `raw_to_canonical`，
   从 canonical 的 +Z 方向渲染，应与输入的 front 图一致；从 +X 方向渲染应与 az=90° 的输入图一致。
   如果看到的是背面，说明第 11 节的风险 2 成立，需要修正 `S_TO_GLB`。
5. 查看 `response.metadata`：`frame_check.passed`、`actual_resolution`、`notes`、`weights.checkpoints`（四个去噪网络应都带 `_mv`）。
6. 记录 `peak_vram_allocated_mb` 和各阶段耗时，补到本文档第 6 节。
