# Hunyuan3D-2mv 适配说明（Pipeline ID：`hunyuan3d_2mv`）

| 项目 | 内容 |
|---|---|
| 官方仓库 | https://github.com/Tencent-Hunyuan/Hunyuan3D-2 ，固定 commit `f8db63096c8282cb27354314d896feba5ba6ff8a`（2025-10-28） |
| 本地路径 | `third_party/Hunyuan3D-2`（不修改任何被跟踪的文件） |
| 几何权重 | `tencent/Hunyuan3D-2mv` @ `3a761b539b29fe4ff64714813aa9560fd66f5de0` |
| 纹理权重 | `tencent/Hunyuan3D-2` @ `9cd649ba6913f7a852e3286bad86bfa9a2d83dcf`（`hunyuan3d-delight-v2-0` + `hunyuan3d-paint-v2-0[-turbo]`） |
| Worker | `workers/hunyuan_worker.py`（`stage`: `run` / `geometry` / `texture`） |
| 配置 / 环境 | `configs/hunyuan3d_2mv.yaml`、`environments/hunyuan.yaml` |

本文所有 `文件:行号` 都相对 `third_party/Hunyuan3D-2/`，对应上面的固定 commit。

## 0. 验证状态（请先读）

编写本适配器的机器**没有 GPU**，也没有安装 torch。各层级的真实状态：

| 层级 | 状态 |
|---|---|
| 源码阅读、接口核对 | ✅ 已完成。用 `ast` 逐项核对了 worker 调用的类、方法、关键字参数在固定 commit 中真实存在 |
| `python3 -m py_compile workers/hunyuan_worker.py` | ✅ 通过 |
| 纯 Python 逻辑（参数合并、方位角映射、缺失视角判定、权重目录链接、无 torch 时仍写出 response.json） | ✅ 用临时脚本跑过（不属于项目测试套件） |
| HF 文件列表、revision、PyPI/torch wheel 是否存在 | ✅ 通过 HF API / PyPI 查询核对；**没有下载任何权重** |
| 环境安装、两个扩展的编译 | ❌ 未验证 |
| 权重下载、模型加载 | ❌ 未验证 |
| 几何推理、纹理推理、GLB 导出 | ❌ 未验证 |

因此本文中凡是标注“静态分析”的结论，都是读源码得出的，没有运行时证据。

## 1. 官方入口与调用链

适配器复现的是官方示例 `examples/textured_shape_gen_multiview.py`（全文 43 行），并补上官方 API 服务器里的后处理。

### 1.1 几何

| 步骤 | 位置 | 说明 |
|---|---|---|
| 官方示例 | `examples/shape_gen_multiview.py:22-36`、`examples/textured_shape_gen_multiview.py:23-39` | `from_pretrained('tencent/Hunyuan3D-2mv', subfolder='hunyuan3d-dit-v2-mv', variant='fp16')`，`pipeline(image=dict, num_inference_steps=50, octree_resolution=380, num_chunks=20000, generator=torch.manual_seed(12345), output_type='trimesh')[0]` |
| `from_pretrained` | `hy3dgen/shapegen/pipelines.py:200-232` | 默认 `device='cuda'`、`dtype=torch.float16`、`use_safetensors=True`、`variant='fp16'`；并把这些参数存进 `self.kwargs['from_pretrained_kwargs']`（`enable_flashvdm` 要用） |
| 权重定位 | `hy3dgen/shapegen/utils.py:89-126` | 先找 `$HY3DGEN_MODELS/<repo>/<subfolder>`（默认 `~/.cache/hy3dgen`），没有才 `snapshot_download(allow_patterns=[subfolder/*])`；文件名是 `model.<variant>.safetensors` + `config.yaml` |
| 组装模型 | `hy3dgen/shapegen/pipelines.py:141-198` | 按权重目录里的 `config.yaml` 实例化 `model`(Hunyuan3DDiT) / `vae`(ShapeVAE) / `conditioner` / `image_processor` / `scheduler` |
| 多视图图像处理器 | `hy3dgen/shapegen/preprocessors.py:120-159` | `MVImageProcessorV2`：`view2idx = {front:0, left:1, back:2, right:3}`，输出 `image`(1,V,3,512,512)、`mask`、`view_idxs`（按编号排序） |
| 条件编码 | `hy3dgen/shapegen/pipelines.py:490-510`（`prepare_image`）、`:423-454`（`encode_cond`）、`hy3dgen/shapegen/models/conditioner.py:134-200`（`DinoImageEncoderMV`） | 每张图过 DINOv2-giant，再加上按 view index 取的 1D sin-cos 视图嵌入（`conditioner.py:147-152, 173-185`），各视图 token 拼接 |
| 采样 | `hy3dgen/shapegen/pipelines.py:683-770` | `Hunyuan3DDiTFlowMatchingPipeline.__call__`；默认 `guidance_scale=5.0`、`box_v=1.01`、`mc_level=0.0`、`octree_resolution=384`、`num_chunks=8000` |
| 解码与提取 | `hy3dgen/shapegen/pipelines.py:648-677`、`models/autoencoders/model.py:171-176`、`surface_extractors.py:67-76` | VAE 体素查询 → `skimage.measure.marching_cubes`；提取失败时该样本返回 `None`（`surface_extractors.py:50-62`），worker 会把它转成明确的错误 |
| 转 trimesh | `hy3dgen/shapegen/pipelines.py:94-109` | `export_to_trimesh` 把面的顶点顺序反转（`:102`） |

HF 上三个多视图子目录的 `config.yaml`（已下载核对，各约 1.6 KB）：

| `shape_subfolder` | scheduler | `guidance_embed` | 官方示例步数 |
|---|---|---|---|
| `hunyuan3d-dit-v2-mv` | `FlowMatchEulerDiscreteScheduler` | 无（做 CFG） | 50（`examples/shape_gen_multiview.py:31`；HF 模型卡写 30） |
| `hunyuan3d-dit-v2-mv-turbo` | `ConsistencyFlowMatchEulerDiscreteScheduler(pcm_timesteps=100)` | true | 5，且 `enable_flashvdm()`（`examples/fast_shape_gen_multiview.py:27-31`） |
| `hunyuan3d-dit-v2-mv-fast` | `FlowMatchEulerDiscreteScheduler` | true | 官方没有示例 |

三者的 `image_processor` 都是 `hy3dgen.shapegen.preprocessors.MVImageProcessorV2(size=512, border_ratio=0.15)`，
`conditioner` 都是 `DinoImageEncoderMV`。每个子目录只有 `model.fp16.ckpt` 和 `model.fp16.safetensors`（各约 4.93 GB），
所以 `variant` 必须是 `fp16`；`use_safetensors` 取官方默认 `True`。

worker 在加载后会检查 `pipeline.image_processor.view2idx` 是否等于上表的映射；如果加载到的是单图模型
（没有 `view2idx`）会直接报错，避免用单图模型冒充多视图模型。

### 1.2 后处理

| 步骤 | 位置 | 说明 |
|---|---|---|
| 官方顺序 | `api_server.py:215-219` | 仅在需要纹理时：`FloaterRemover()` → `DegenerateFaceRemover()` → `FaceReducer()(mesh, max_facenum=face_count 默认 40000)` → `pipeline_tex(mesh, image)` |
| `FloaterRemover` | `hy3dgen/shapegen/postprocessors.py:131-140`、`:54-59` | pymeshlab：删除面数占比 < 0.5% 的孤立连通块 |
| `DegenerateFaceRemover` | `hy3dgen/shapegen/postprocessors.py:143-157` | 经 pymeshlab 写出再读入一次 PLY |
| `FaceReducer` | `hy3dgen/shapegen/postprocessors.py:118-128`、`:37-51` | pymeshlab quadric edge collapse，默认 `max_facenum=40000` |

官方三个入口的后处理并不一致，这里如实列出：

- `examples/textured_shape_gen_multiview.py`：**不做任何后处理**，原始网格直接进纹理。
- `gradio_app.py:275-282`：只做 `FaceReducer`（另外两步被注释掉）。
- `api_server.py:215-219`：三步都做。

本适配器默认采用 `api_server.py` 的三步流程（`params.postprocess` 可逐项关闭），并且**同时保存**：
`mesh_raw.glb`（pipeline 原始输出，未后处理、未贴图）和 `mesh_postprocessed.glb`（后处理后）。
纹理阶段默认用后处理后的网格（`params.texture_input_mesh`）。

注意 `postprocessors.py:91-101` 的 `export_mesh` 对 `Latent2MeshOutput` 输入有明显的 bug（对新建的空对象调用
`current_mesh()`），所以 worker 只传 `trimesh.Trimesh`（`output_type='trimesh'`），这也是官方示例的用法。

### 1.3 纹理

| 步骤 | 位置 | 说明 |
|---|---|---|
| 官方示例 | `examples/textured_shape_gen_multiview.py:28, 42` | `Hunyuan3DPaintPipeline.from_pretrained('tencent/Hunyuan3D-2')`；`pipeline_texgen(mesh, image=images["front"])` |
| `from_pretrained` | `hy3dgen/texgen/pipelines.py:54-87` | **默认 `subfolder='hunyuan3d-paint-v2-0-turbo'`**（`:55`）；去光照模型目录写死为 `hunyuan3d-delight-v2-0`（`:62`）；同样优先读 `$HY3DGEN_MODELS` |
| 配置 | `hy3dgen/texgen/pipelines.py:33-50` | 写死：`device='cuda'`，6 个视角 `azims=[0,90,180,270,0,180]`、`elevs=[0,0,0,0,90,-90]`、权重 `[1,0.1,0.5,0.1,0.05,0.05]`，`render_size=texture_size=2048`，`bake_exp=4` |
| 构造 | `hy3dgen/texgen/pipelines.py:89-104` | 创建 `MeshRender`（`import custom_rasterizer`，`differentiable_renderer/mesh_render.py:145`），加载去光照与多视图扩散两个 diffusers pipeline 到 cuda |
| `__call__(mesh, image)` | `hy3dgen/texgen/pipelines.py:189-240` | 见下 |

`__call__` 内部（`hy3dgen/texgen/pipelines.py`）：

1. `:192-203` `image` 可以是单张或 list；每张图 `recenter_image`（`:155-187`，按 alpha 裁剪并留 20% 边）。
2. `:205` 每张图过去光照模型 `Light_Shadow_Remover`（`utils/dehighlight_utils.py:68-110`：缩到 512，InstructPix2Pix 50 步，`torch.manual_seed(42)`）。
3. `:207` `mesh_uv_wrap`（`utils/uv_warp_utils.py:19-32`，xatlas 展 UV）。
4. `:209-217` 渲染 6 个视角的法线图与位置图。
5. `:219-222` 多视图扩散 `Multiview_Diffusion_Net`（`utils/multiview_utils.py:56-87`：512 分辨率、`num_inference_steps=30`、
   `seed_everything(0)` + `generator.manual_seed(0)`），以去光照后的参考图 + 法线/位置图为条件，**生成 6 张新图**。
6. `:224-231` 把 6 张图放大到 2048，按视角反投影并按 `权重 × cos^4` 融合（`mesh_render.py:653-757, 783-798`）。
7. `:233-235` UV 补洞（`mesh_render.py:800-823`：`meshVerticeInpaint` + `cv2.inpaint`）。
8. `:237-238` 把贴图写回网格（`differentiable_renderer/mesh_utils.py:30-34`，`SimpleMaterial`）。

## 2. Worker 的三个 stage

| `stage` | 行为 | 主要输出 |
|---|---|---|
| `geometry` | 加载几何模型 → 采样 → 导出原始网格 → **释放几何模型** → 官方后处理 | `raw_mesh_path=mesh_raw.glb`；`extra_files.mesh_postprocessed=mesh_postprocessed.glb` |
| `texture` | 从 `request.extra.mesh_path` 读几何 → 加载纹理模型 → 官方贴图 → 释放 | `textured_mesh_path=textured.glb`；`extra_files.texture_image=texture.png`、`extra_files.texture_input_mesh` |
| `run` | 先 `geometry`，几何模型 `del` + `gc` + `empty_cache` 之后再 `texture`；`generate_texture=false` 时只做几何 | 以上全部 |

- `run` 的纹理阶段也是从磁盘上的 GLB 读回网格，因此 `run` 与 `geometry`→`texture` 两次调用走的是同一条路径。
- 纹理阶段失败时，已完成的几何结果（`raw_mesh_path` 等）、计时和分阶段显存仍保留在 response 里，`status=failed`。
- 计时键：`weights_download`、`preprocess`、`model_load_geometry`、`geometry`、`postprocess`、`model_load_texture`、
  `texture`、`export`、`model_load`（= 两个加载之和）、`total`。权重下载不计入 `model_load`。
- 显存：`metadata.stage_vram_mb.{geometry,texture}` 分阶段统计（每阶段结束后清零计数器），顶层 `peak_vram_*` 取各阶段最大值。
  `stage_vram_mb.tail` 是最后一次清零之后的残余（中途失败时就是失败阶段的峰值）。
- 纹理阶段可以对任何“+Y 向上、正面朝 +Z”的网格使用（渲染器会自动居中缩放，`mesh_render.py:254-261`），
  输出网格的顶点坐标与输入一致（只因展 UV 而重排/拆分顶点）。

## 3. 视图槽位 ↔ 方位角（关键）

**结论**

| 官方槽位 | view index | canonical `azimuth_deg` | 相机位置 | 画面内容 |
|---|---|---|---|---|
| `front` | 0 | 0° | +Z | 角色正面 |
| `left` | 1 | **90°** | **+X（角色自身左侧）** | 角色左半身，**面朝画面左** |
| `back` | 2 | 180° | −Z | 角色背面 |
| `right` | 3 | **270°** | **−X（角色自身右侧）** | 角色右半身，面朝画面右 |

也就是说官方的 left/right 是**物体自身的左右**。而本项目协议默认的 left/right 是**相机位置**
（`left` 相机在 −X、az=270°），两者正好相反：在默认命名下，基准的 `right` 视图进入官方 `left` 槽位，
基准的 `left` 视图进入官方 `right` 槽位。worker 完全按 `azimuth_deg` 映射（`map_views`），
实际映射写在 `response.metadata.view_mapping`（基准视图名 → 官方槽位）。

**证据**

1. **官方示例图**：`assets/example_mv_images/1..14/left.png` 共 14 组，逐张查看，物体全部**面朝画面左侧**。
   以第 1 组为例：`front.png` 中角色右手叉腰（在画面左侧）、左臂自然下垂；`left.png` 中看到的是那条下垂的手臂，
   即角色的左半身。相机在角色自身左侧（+X）朝 −X 看时，画面右方向 = −Z，角色正面（+Z）在画面左——与图一致。
2. **官方样例网格**：`assets/1.glb`（40000 面，trimesh 导出，`examples/fast_texture_gen_multiview.py:29` 把它和第 1 组图片配对使用）。
   解析该 GLB 并做正交深度渲染：相机在 +Z、上方向 +Y 时看到的是脸，且叉腰的手在画面左侧（与 `front.png` 一致，没有镜像）；
   相机在 +X 时角色面朝画面左（与 `left.png` 一致）。
3. **纹理渲染器的方位角约定与此一致**（数值复算 `camera_utils.py:37-71` + `mesh_render.py:249-250` 的坐标变换 +
   `rasterizer.cpp:61` 的像素映射，结果见第 7 节的表）：`azim=90` 的相机位于网格 +X，画面中 +Z 在左侧。
4. `MVImageProcessorV2` 的注释（`preprocessors.py:121-123`）：`view order: front, front clockwise 90, back, front clockwise 270`。
   这句话本身有歧义（没说是相机转还是物体转、从哪个方向看），不能单独作为依据；按“物体绕竖直轴顺时针转 90°”理解时与上面的结论一致。

**局限**：官方 14 组示例里**没有任何一张 `right.png`**，所有官方示例代码也只用 front/left/back。
`right` 槽位 = 270° 是由 `left` = 90° 和“front clockwise 270”推出来的，没有官方图片可以直接对照。

## 4. 缺失视角规则

官方实现的真实行为：

| 来源 | 位置 | 行为 |
|---|---|---|
| 图像处理器 | `preprocessors.py:135-159` | 接受 `{front,left,back,right}` 的**任意非空子集**；每张图带上自己的 view index；其它键名 `KeyError`；空字典在 `zip(*...)` 处报错 |
| 条件编码器 | `conditioner.py:154-200` | 视图数可变，token 数 = 视图数 × patch 数；无条件分支同样按视图数构造 |
| Gradio | `gradio_app.py:152-163` | 四张图全空才报错（“Please provide at least one view image.”）；标题写 “1-4 Views”（`gradio_app.py:355-356`） |
| Gradio | `gradio_app.py:238` | `main_image = image['front']`：**没有正面图会 `KeyError`**，即使只生成几何 |
| 纹理 | `examples/textured_shape_gen_multiview.py:42`、`gradio_app.py:287` | 只用正面图作为参考图 |
| 示例 | `examples/*multiview*.py`、HF 模型卡 | 全部是 front + left + back 三张 |

适配器的规则（`check_supported`）：

- 只使用落在槽位上的视图：仰角≈0 且方位角≈0/90/180/270°（容差 `params.azimuth_tolerance_deg`，默认 1°）。
  其它视图（例如 45° 或俯视）**不使用**，记录在 `metadata.ignored_views`，不会就近塞进某个槽位。
- 没有任何视图落在槽位上 → `unsupported`。
- 缺少 `front`（az=0°）：
  - 需要纹理 → `unsupported`（官方纹理必须有正面参考图）。
  - 只要几何 → 默认 `unsupported`（`params.require_front=true`，与官方 Gradio 的实际行为一致）；
    设 `require_front=false` 可以运行（处理器代码允许），但属于官方示例未覆盖的用法，response 里会有说明。
- `left` / `back` / `right` 任意缺失都可以运行，缺失的槽位不传（不复制、不伪造视图），记录在 `metadata.missing_slots`。
- 单张正面图也能运行，但此时用的仍是多视图模型（只有一个 view token 组），不是 Hunyuan3D-2 单图模型。

## 5. 官方预处理（适配器不重复做）

worker 只做 `Image.open(path).convert("RGBA")`（与 `examples/shape_gen_multiview.py:16` 相同），其余交给官方：

- 几何：`ImageProcessorV2.recenter`（`preprocessors.py:36-88`）按**每张图自己的 alpha 包围盒**裁剪，
  缩放到画面的 `1 - border_ratio = 85%`（按 `max(h, w)`），居中，合成到**白底**，再缩到 512。
- 纹理参考图：`recenter_image`（`texgen/pipelines.py:155-187`）按 alpha 裁剪并留 20% 边，然后去光照模型缩到 512。

需要知道的后果：

- 每个视图是**各自**按包围盒居中缩放的，基准预处理提供的“跨视图同一画布、同一比例”不会被保留。
  对站立角色（高度是最大尺寸）各视图比例基本一致；如果某个视图宽度大于高度（例如正面 T-pose 手臂很长），
  该视图会按宽度缩放，与侧视图比例不一致。这是官方预处理的固有行为，适配器没有改动它。
- 输入图 alpha 全为 255（没有抠图）时，recenter 无法裁出前景；worker 会在 `notes` 里提示。

## 6. 纹理阶段到底用了哪些输入图

**官方纹理生成不是多视图纹理融合。** 输入图只作为“参考图”：经去光照后编码成 latent，通过 reference attention
条件化多视图扩散模型；贴图完全来自该模型在 6 个固定视角**重新生成**的图像（第 1.3 节第 5-6 步）。
输入图的像素不会被投影到网格上。

- 官方多视图端到端示例只传正面图：`examples/textured_shape_gen_multiview.py:42`；Gradio 也是（`gradio_app.py:238, 287`）。
  → 适配器默认 `texture_reference_views: front`，`metadata.texture_conditioning_views` 只含正面视图的名字。
- `Hunyuan3DPaintPipeline.__call__` 也接受 list（`texgen/pipelines.py:192-203`），官方另有一个示例传了三张：
  `examples/fast_texture_gen_multiview.py:10-14, 31`（front/left/back，使用 turbo paint 模型）。
  → 可选 `texture_reference_views: all`：把已映射的视图按 front、left、back、right 的顺序全部作为参考图。
- 即使传多张，参考分支的相机编号也被写死为 `camera_info_ref = [[0]]`（`utils/multiview_utils.py:76`），
  所有参考图共用同一个相机嵌入（`hunyuanpaint/unet/modules.py:532-553`）。也就是说模型**并不知道每张参考图是从哪个方位拍的**，
  多张参考图只是多几组可供注意力查询的外观 token。
- `metadata.texture_is_multiview_projection` 恒为 `false`；`metadata.texture_method_description` 用文字写明以上事实。
- 纹理阶段内部的随机种子与步数是官方写死的（多视图扩散 seed 0 / 30 步，去光照 seed 42 / 50 步），
  **不受 `request.seed` 和 `params` 影响**。

**静态分析得出的风险**：`texture_reference_views: all` 搭配**非 turbo** 的 `hunyuan3d-paint-v2-0` 时，
`hunyuanpaint/pipeline.py:338-359` 的 CFG 分支把 `ref_latents` 和 `camera_info_ref` 各复制一份，
`camera_info_ref` 变成 2 个标签，而参考分支的 batch 是 `2 × 参考图数`；UNet 里时间嵌入与类别嵌入相加时形状对不上
（参考图数 > 1 时）。turbo 模型不走这个分支（`pipeline.py:338` 的条件含 `not self.is_turbo`）。
官方也只在 turbo 上演示过多张参考图。worker 遇到这种组合会在日志和 `notes` 里警告，但不会阻止运行。**未经 GPU 验证。**

## 7. 输出坐标系与 `raw_to_canonical`

**结论**：官方输出网格是 **+Y 向上、正面朝 +Z、右手系、未镜像**，与 canonical 朝向相同。

```
raw_to_canonical = I（4×4 单位阵）
```

缩放与居中由主环境完成（官方网格大致落在 `[-1.01, 1.01]^3` 内，样例网格高度约 1.08）。

**证据**

1. 官方样例网格 `assets/1.glb`（解析结果）：包围盒 `x∈[-0.367, 0.367]`、`y∈[-0.542, 0.542]`、`z∈[-0.301, 0.291]`，
   最长轴是 Y（身高）；从 +Z 正交渲染看到脸，且左右没有镜像（见第 3 节证据 2）；有向体积为正（面朝外）。
   它恰好是 40000 面（`FaceReducer` 的默认目标），与本适配器 `mesh_postprocessed.glb` 的处理流程一致。
2. 官方纹理渲染器把 `azim=0, elev=0`（权重最大的“正面”视角，`texgen/pipelines.py:40-42`）放在网格的 +Z 方向，
   上方向是 +Y。按源码公式数值复算的结果（512×512 画面，中心 (256,256)，列增大 = 画面右，行增大 = 画面下）：

   | elev | azim | 相机在网格坐标系的位置 | 网格 +X 落点 | 网格 +Y 落点 | 网格 +Z 落点 |
   |---|---|---|---|---|---|
   | 0 | 0 | (0, 0, +1.45) | 画面右 | 画面上 | 中心（朝向相机） |
   | 0 | 90 | (+1.45, 0, 0) | 中心 | 画面上 | **画面左** |
   | 0 | 180 | (0, 0, −1.45) | 画面左 | 画面上 | 中心（背向相机） |
   | 0 | 270 | (−1.45, 0, 0) | 中心 | 画面上 | 画面右 |
   | 90 | 0 | (0, +1.45, 0) | 画面右 | 中心 | 画面下 |
   | −90 | 180 | (0, −1.45, 0) | 画面左 | 中心 | 画面下 |

   用到的源码：`differentiable_renderer/camera_utils.py:37-71`（`get_mv_matrix`：Z-up 渲染坐标系，`azim += 90`）、
   `mesh_render.py:249-250`（网格坐标 `(x,y,z)` → 渲染坐标 `(-x, z, -y)`）、`mesh_render.py:150-156`（正交投影，`ortho_scale=1.2`）、
   `custom_rasterizer/lib/custom_rasterizer_kernel/rasterizer.cpp:61`（裁剪坐标到像素，**不翻转行**）。
   官方示例把几何 pipeline 的输出不做任何变换直接交给这个渲染器，并以正面图作为参考图，
   所以几何输出的正面必然是 +Z、上方向 +Y。
3. 由此还得到：纹理渲染器的 `azim` 与 canonical `azimuth_deg` 是同一个约定（0° 在 +Z，90° 在 +X）。

**局限**：`assets/1.glb` 是“官方 pipeline 的输出”这一点是根据面数、导出器和它在示例里的用法推断的，仓库里没有文字说明。
首次 GPU 运行后应当用统一渲染器从 az=0° 渲染 `mesh_raw.glb` 与输入正面图对比，确认单位阵成立。

## 8. 低显存

官方实际提供的低显存手段（核对源码后的结论）：

| 手段 | 位置 | 是否可用 | 适配器中的开关 |
|---|---|---|---|
| 纹理模型 `enable_model_cpu_offload()` | `texgen/pipelines.py:106-108`；`gradio_app.py:698-699`（`--low_vram_mode`） | ✅ 官方 Gradio 在用 | `request.low_vram=true` 且 `params.low_vram.texture_cpu_offload=true`（默认） |
| 每次生成后 `torch.cuda.empty_cache()` | `gradio_app.py:296-297, 343-344` | ✅ | worker 每个阶段结束都会 `del` + `gc.collect()` + `empty_cache()` |
| 几何 pipeline `enable_model_cpu_offload()` | `shapegen/pipelines.py:334-402` | ❌ **该 commit 不可用**：方法里用到的 `self.components`（`:319, :379`）在整个 `hy3dgen/shapegen` 中没有定义，调用会 `AttributeError`；而且 `__call__` 用的是 `self.device` 而不是 `_execution_device` | 不提供；`low_vram` 时在 `notes` 中说明 |
| 半精度 | `shapegen/pipelines.py:205` | ✅ 默认就是 `float16` | 固定使用官方默认 |
| `num_chunks` | `shapegen/pipelines.py:696` | ✅ 只影响 VAE 体素查询的分块大小 | `params.num_chunks`；`params.low_vram.num_chunks` 可在低显存时覆盖（默认不覆盖） |
| `octree_resolution` | `shapegen/pipelines.py:693` | ✅ 但会改变几何分辨率 | `params.octree_resolution`；`params.low_vram.octree_resolution`（默认不覆盖） |
| FlashVDM | `shapegen/pipelines.py:258-298`、`models/autoencoders/model.py:178-196` | ✅ 加速 VAE 解码，并把 VAE 换成 `tencent/Hunyuan3D-2/hunyuan3d-vae-v2-0-turbo` | `params.enable_flashvdm` + `params.flashvdm.*` |
| turbo / fast 蒸馏模型 | 见 1.1 节 | ✅ 减少步数/去掉 CFG | `params.shape_subfolder`、`params.num_inference_steps` |
| Hunyuan3D-2mini（0.6B） | `examples/shape_gen_mini.py` | 不适用：它是**单图**模型，没有多视图版本 | 不提供 |

官方给出的显存数字只有一句（`README.md:126`）：“6 GB VRAM for shape generation and 16 GB for shape and texture generation in total”，
没有说明对应哪个模型和参数。

`request.low_vram` 默认是 `true`；此时与非低显存模式相比，默认只多一个纹理模型的 cpu offload，几何参数不变。
实际生效的参数写在 `metadata.effective_params`。

## 9. 环境与编译扩展

详见 `environments/hunyuan.yaml`。要点：

- 官方 `requirements.txt` / `setup.py` 不固定任何版本；yaml 里的版本是本项目选定的组合（已确认在 PyPI 上存在，未实际安装）。
- `scikit-image` 被官方 `requirements.txt:31` 注释掉了，但 `surface_extractors.py:19` 在模块顶层 import 它
  （官方环境靠 rembg 间接带入）；本环境不装 rembg，所以显式列出。`scipy`、`pygltflib` 在 `import custom_rasterizer` 时就需要。
- 纹理阶段的两步官方编译（`README.md:173-185`）写在 `post_install`：
  ```bash
  cd hy3dgen/texgen/custom_rasterizer && python3 setup.py install        # CUDAExtension，需要 nvcc + g++
  cd hy3dgen/texgen/differentiable_renderer && python3 setup.py install  # pybind11，需要 g++
  ```
- `custom_rasterizer` 是必需的；`mesh_processor` 的编译版按官方步骤安装后实际不会被用到
  （`mesh_render.py:28` 的相对导入解析到同目录的纯 Python 版本 `mesh_processor.py`），细节见 yaml 的 notes。
- 几何阶段不依赖这两个扩展：即使扩展编译失败，`stage=geometry` 仍可运行。
- diffusers：纹理阶段依赖“本地目录自定义 pipeline + 两级相对导入 + 权重目录自带的自定义 UNet 组件”这套机制，
  已对照 diffusers v0.30.0 / v0.31.0 / v0.32.2 源码确认支持；选定 0.31.0。

## 10. 权重与缓存

| 用途 | HF 仓库 / 子目录 | 实际读取的文件 | 体积 |
|---|---|---|---|
| 几何 | `tencent/Hunyuan3D-2mv` / `hunyuan3d-dit-v2-mv` | `config.yaml`、`model.fp16.safetensors` | 4.93 GB |
| 去光照 | `tencent/Hunyuan3D-2` / `hunyuan3d-delight-v2-0` | 整个目录 | 4.3 GB |
| 贴图（默认） | `tencent/Hunyuan3D-2` / `hunyuan3d-paint-v2-0-turbo` | 除 `unet/diffusion_pytorch_model.safetensors` 外的全部 | 约 10.3 GB |
| FlashVDM VAE（可选） | `tencent/Hunyuan3D-2` / `hunyuan3d-vae-v2-0-turbo` | `config.yaml`、`model.fp16.safetensors` | 0.41 GB |

- paint 的 UNet 不是标准 diffusers 模型：`model_index.json` 写的是 `"unet": ["modules", "UNet2p5DConditionModel"]`，
  由**权重目录自带**的 `unet/modules.py` 定义和加载，它只读 `diffusion_pytorch_model.bin`（两个 paint 子目录的 .py 文件都已下载核对）。
  因此没有下载同目录的 `diffusion_pytorch_model.safetensors`（turbo 3.7 GB / 非 turbo 3.7 GB）。
  - turbo 目录的 `modules.py` 与仓库里的 `hy3dgen/texgen/hunyuanpaint/unet/modules.py` 只差文件头注释和一处空格。
  - 非 turbo 目录（`hunyuan3d-paint-v2-0`）的 `modules.py` 是**另一个较早的版本**（436 行，仓库版 599 行，没有 `is_turbo` 相关逻辑）。
    也就是说实际运行的 UNet 代码取决于 HF 权重的 revision，而不只是 GitHub commit——这是固定 `texture_revision` 的另一个理由。
- 官方加载代码自己下载时用的是 `allow_patterns=[subfolder/*]`，既不能固定 revision，
  也会把几何模型的 `.ckpt` 和 `.safetensors` 都下一遍（多 4.9 GB）。所以 worker 的做法是：
  1. 自己调用 `huggingface_hub.snapshot_download(repo_id, revision, allow_patterns)`，下到
     `checkpoint_dir/hf_home/hub`（`_common.setup_hf_cache` 设的 `HF_HUB_CACHE`）；本地已有就不联网。
  2. 在 `checkpoint_dir/hy3dgen_models/<repo_id>/<subfolder>` 建符号链接指向快照，并设 `HY3DGEN_MODELS`。
  3. 仍然用官方写法 `from_pretrained('tencent/Hunyuan3D-2mv', subfolder=...)` 加载——官方代码会优先命中上面的本地目录。
     （必须传仓库名而不是本地路径：`enable_flashvdm` 用 `model_path.split('/')[-1]` 查表决定换哪个 VAE，`shapegen/pipelines.py:267-275`。）
- 符号链接建不了（例如无权限的 Windows 文件系统）时，退回官方自带的下载逻辑，并在 `notes` 里说明。
  worker 只会替换自己建的符号链接，不删除任何真实文件。
- 主环境的权重下载脚本需要使用同一个缓存目录（`HF_HOME=<checkpoint_dir>/hf_home`），否则 worker 首次运行时会重新下载。
- 两个 HF 仓库的模型卡都带 `extra_gated_eu_disallowed: true`（见第 12 节）。API 显示当前未设访问门槛（`gated: false`），不需要 token。

## 11. response 里的主要字段

- `raw_mesh_path`：`mesh_raw.glb`（官方 pipeline 原始输出）。
- `textured_mesh_path`：`textured.glb`（官方贴图结果）。
- `extra_files`：`mesh_postprocessed`、`texture_image`、（`stage=texture` 时）`texture_input_mesh`。
- `raw_to_canonical`：单位阵。
- `metadata`：`view_mapping`、`slot_to_view`、`missing_slots`、`ignored_views`、`geometry_conditioning_views`、
  `texture_conditioning_views`、`texture_conditioning_slots`、`texture_is_multiview_projection`、`texture_method_description`、
  `params` / `effective_params`、`shape_model` / `texture_model`（仓库、revision、快照目录）、
  `shape_runtime`（实际加载到的 scheduler / image_processor / `view2idx` 等）、`texture_runtime`（官方写死的纹理设置，运行时从对象读取）、
  `postprocess_applied`、`mesh_stats`、`stage_vram_mb`、`repo_commit`、`versions`、`notes`。
- `camera_model_used`：几何模型**不接收任何相机参数**，只有 4 个离散的 view index；训练时渲染用的相机模型和视场角官方没有公开。
  纹理渲染器是正交相机（`mesh_render.py:123, 150-156`）。

## 12. 许可证

以下是对 `third_party/Hunyuan3D-2/LICENSE` 与 `NOTICE` 的如实摘述，不构成法律意见；使用前请阅读原文。

- 名称：**TENCENT HUNYUAN 3D 2.0 COMMUNITY LICENSE AGREEMENT**（发布日期 2025-01-21）。这不是 OSI 意义上的开源许可证。
  覆盖代码与权重（第 1.j 条：模型权重、推理代码等）。HF 模型卡标注 `license_name: tencent-hunyuan-community`。
- **地域限制**：许可证开头即声明“DOES NOT APPLY IN THE EUROPEAN UNION, UNITED KINGDOM AND SOUTH KOREA”。
  第 1.l 条把 Territory 定义为除欧盟、英国、韩国以外的全球范围；第 2 条的授权“for the Territory only”；
  第 5.c 条：不得在 Territory 之外使用、复制、修改、分发或展示作品**及其输出（Output）**，这类使用属于未授权。
  HF 模型卡也带 `extra_gated_eu_disallowed: true`。**如果实验机器或结果的展示在欧盟、英国或韩国，按该许可证没有使用授权。**
- **不得用于改进其它 AI 模型**（第 5.b 条）：不得用 Hunyuan 3D 2.0 作品或其**任何输出/结果**去改进任何其它 AI 模型
  （Hunyuan 3D 2.0 及其衍生模型除外）。对本项目的直接含义：Hunyuan3D-2mv 的输出可以作为对比基线，
  但不应作为训练数据、伪真值或蒸馏目标用于你自己的算法。
- 商用条款（第 4 条）：在版本发布日，若被许可方全部产品/服务的月活用户超过 100 万，必须另行向腾讯申请许可。
- 分发条件（第 3 条）：仅限 Territory 内；须附带本协议副本；修改过的文件须有显著的修改声明；
  须附带包含指定声明文字的 “Notice” 文件；对外提供服务时须明确说明服务提供方并声明与腾讯无关联（第 3.e 条）。
  本项目不再分发官方代码或权重（`third_party/` 是按固定 commit 克隆的，权重按需从 HF 下载）。
- 可接受使用政策（Exhibit A）：除 Territory 限制外，还包括不得用于军事目的、不得在公开场合发布生成内容而不明确标注为机器生成（第 12 项）等。
- 输出的权利（第 6.d 条）：腾讯不主张对用户生成的输出的权利，用户自行负责。
- 适用法律：香港特别行政区法律，香港法院专属管辖（第 9 条）。
- **不一致之处**：源码文件头（例如 `hy3dgen/shapegen/pipelines.py:1`）写的是 “TENCENT HUNYUAN NON-COMMERCIAL LICENSE AGREEMENT”，
  而仓库根目录的 `LICENSE` 和 `NOTICE` 是 “COMMUNITY LICENSE AGREEMENT”。两者说法不同，本文以 `LICENSE` 文件为准并如实记录这一差异。
- 第三方组件（`NOTICE`）：Stable Diffusion（MIT + CreativeML Open RAIL++-M，`NOTICE:15-18`，纹理与去光照模型基于它）、
  HunyuanDiT（Tencent Hunyuan Community License，`NOTICE:126-129`；仅文生图功能使用，本适配器不涉及）。
  CreativeML Open RAIL++-M 带有基于用途的限制，同样适用于纹理阶段的输出。

## 13. 未能确认 / 有风险的点

按“首次在 GPU 机器上运行时出问题的可能性”大致排序：

1. **`custom_rasterizer` 的编译**（纹理阶段的前提）：需要 nvcc 且版本与 torch 的 CUDA 匹配；`setup.py install` 在较新的 setuptools 下可能被移除；
   `import custom_rasterizer` 之前必须先 `import torch`。未实际编译过。
2. **依赖版本组合**：官方不固定版本。diffusers 0.31.0 对自定义 pipeline / 自定义 UNet 组件的支持是读源码确认的，没有实际加载过；
   pymeshlab / opencv 在无桌面环境下可能缺系统库（libGL 等）。
3. **`right` 槽位的方位角**没有官方示例图可以直接对照（第 3 节“局限”）。`left` 槽位有 14 组图片 + 样例网格两方面证据。
4. **`raw_to_canonical` = 单位阵**依赖“`assets/1.glb` 是官方 pipeline 输出”这一推断和对纹理渲染器的数值复算，没有真实推理输出可核对（第 7 节“局限”）。
5. **纹理 cpu offload**：`Hunyuan3DPaintPipeline.enable_model_cpu_offload()` 是在两个 pipeline 已经 `.to('cuda')` 之后才调用的
   （`texgen/pipelines.py:98-108`），所以加载瞬间的显存峰值不会因为 offload 而降低；自定义 pipeline 里还有若干写死的 `.to("cuda")`
   （`hunyuanpaint/pipeline.py:222, 291`）。官方 Gradio 就是这么用的，但我没有实测过显存。
6. **`texture_reference_views: all` + 非 turbo paint** 可能报形状错误（第 6 节，静态分析）。
7. **纹理输入网格的面数**：官方多视图示例把未简化的原始网格直接交给 xatlas；本适配器默认先简化到 40000 面。
   若改成 `texture_input_mesh: raw`，展 UV 的时间可能非常长（未测）。
8. **paint 权重的精简下载**：没有下载 `unet/diffusion_pytorch_model.safetensors`（依据是 `unet/modules.py` 只读 `.bin`）。
   `image_encoder/` 按 `HunyuanPaintPipeline.__init__` 的签名看不会被加载，但保守起见仍然下载了。
9. **符号链接布局**：`checkpoint_dir` 所在文件系统不支持符号链接时会退回官方下载逻辑（多下载约 4.9 GB 的 `.ckpt`，revision 不固定）。
10. **可复现性**：几何采样的初始噪声来自以 `request.seed` 播种的 CPU generator，是确定的；但没有开启 cuDNN 确定性模式，
    fp16 推理在不同 GPU / 驱动上不保证逐位一致。纹理阶段的随机种子由官方写死。
11. **训练相机分布未知**：官方没有公开 2mv 训练渲染所用的相机模型（正交还是透视、视场角、距离）。
    角色设定图通常接近正交视图；如果训练用的是透视渲染，两者之间存在域差异，适配器无法也没有去补偿。
12. **非默认模型变体**：`hunyuan3d-dit-v2-mv-fast` 没有任何官方示例，推荐步数未知；`hunyuan3d-dit-v2-mv-turbo` 的官方示例是 5 步 + FlashVDM，
    用其它设置时 worker 会在 `notes` 里提示；非 turbo 的 `hunyuan3d-paint-v2-0` 在该 commit 下不是默认值，官方多视图示例也没有用它。
13. **HF revision**：配置里固定的两个 sha 是 2026-12-29 通过 HF API 查到的 `main`；固定的 GitHub commit 晚于其中部分权重的更新时间，
    但“这一 commit 的代码与这一 revision 的权重配套”没有运行验证。
