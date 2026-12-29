# TRELLIS 适配器说明（Pipeline ID: `trellis`）

| 项目 | 内容 |
|------|------|
| 官方仓库 | https://github.com/microsoft/TRELLIS ，固定 commit `193e0502b5cb3eb5997ec457d5340e95d09b158e`（`third_party/TRELLIS`） |
| 权重 | `microsoft/TRELLIS-image-large` @ `25e0d31ffbebe4b5a97464dd851910efc3002d96`（2026-12-29 的 main，lastModified 2024-12-06） |
| 官方入口 | `example_multi_image.py` → `TrellisImageTo3DPipeline.run_multi_image` |
| 交付文件 | `workers/trellis_worker.py`、`configs/trellis.yaml`、`environments/trellis.yaml`、本文 |
| 适配器版本 | `1.0.0` |

下文所有 `文件:行号` 都相对 `third_party/TRELLIS/`，对应上面固定的 commit。

## 0. 验证状态（请先读）

本适配器在**没有 GPU 的机器**上编写。各层级的状态如下，不能因为代码能编译就认为模型已跑通：

| 层级 | 状态 |
|------|------|
| 源码核对（接口签名、参数名、行号） | 已做：通读了第 1 节列出的全部文件 |
| `python3 -m py_compile workers/trellis_worker.py` | 通过 |
| 纯 Python 辅助函数（视图排序、官方裁剪公式复算、`aligned` 预处理、坐标矩阵、参数校验） | 已用合成 RGBA 图测试通过 |
| 适配器控制流 | 已测：在 CPU 上加载**真实的** `trellis/pipelines/trellis_image_to_3d.py` 与 `trellis/pipelines/samplers/*`，配上假的小模型和假的 `to_glb`，走通 worker 的 5 种配置（见第 10 节）。这只说明调用关系正确，**不是模型推理** |
| 依赖安装 | 未验证 |
| 权重下载 | 未验证（只通过 HF API 确认了文件列表、revision 与 `pipeline.json` 内容） |
| 模型加载 / 实际推理 / 导出三维模型 | 未验证 |
| 输出朝向（正面是否朝 canonical +Z） | 仅由源码与数据管线推导，未实测 |

## 1. 官方入口与调用链

### 1.1 官方多图示例 `example_multi_image.py`

| 行 | 内容 |
|----|------|
| `:2-3` | `ATTN_BACKEND`（注释掉）与 `SPCONV_ALGO='native'`，必须在 `import trellis` 之前设置 |
| `:14-15` | `TrellisImageTo3DPipeline.from_pretrained("microsoft/TRELLIS-image-large")`，`pipeline.cuda()` |
| `:18-22` | 读入 3 张图（`assets/example_multi_image/character_{1,2,3}.png`，RGBA、已紧密裁剪、宽度各不相同） |
| `:25-37` | `pipeline.run_multi_image(images, seed=1, sparse_structure_sampler_params={"steps": 12, "cfg_strength": 7.5}, slat_sampler_params={"steps": 12, "cfg_strength": 3})` |
| `:43-46` | `render_utils.render_video` 渲染 Gaussian 颜色 + mesh 法线并拼接成视频 |

示例没有导出 GLB / PLY；导出方式见 README.md:166-176 的单图用法示例（`postprocessing_utils.to_glb(...)`、`gaussian.save_ply(...)`），
worker 把两者组合起来。

### 1.2 加载

- `trellis/pipelines/trellis_image_to_3d.py:45-68` `TrellisImageTo3DPipeline.from_pretrained(path)`
  → `trellis/pipelines/base.py:21-48`：读 `pipeline.json`，对其中 6 个模型逐个调用
  `trellis/models/__init__.py:40-70` 的 `models.from_pretrained`（`<path>.json` + `<path>.safetensors`）。
- 既可传 HF 仓库名也可传本地目录（base.py:28、models/__init__.py:52）。传仓库名时 `hf_hub_download` **不带 revision**
  （base.py:34、models/__init__.py:62-63），永远取 main。
  **worker 的做法**：先 `huggingface_hub.snapshot_download(repo_id, revision=<固定值>, allow_patterns=...)` 得到本地快照目录，
  再把目录交给官方 `from_pretrained`，走官方的"本地目录"分支，从而固定权重版本。
- 采样器与默认参数来自 `pipeline.json`（:58-62）：两个阶段都是 `FlowEulerGuidanceIntervalSampler(sigma_min=1e-5)`，
  默认 `{"steps": 25, "cfg_strength": 5.0, "cfg_interval": [0.5, 1.0], "rescale_t": 3.0}`；`image_cond_model = "dinov2_vitl14_reg"`。
- 图像编码器：`:70-80` `torch.hub.load('facebookresearch/dinov2', name, pretrained=True)`（**官方未固定 dinov2 的代码版本**）。
- base.py:41-44 有一个裸 `except`：任何模型构造失败都会退到 `models.from_pretrained("ckpts/xxx")`，
  报出与真实原因无关的 HF 错误。worker 在加载前先检查依赖是否可导入、FlexiCubes 子模块是否存在。
- 6 个模型的 config 里都是 `use_fp16: true`（权重文件名带 `_fp16`）；mesh 解码器分辨率 64，
  FlexiCubes 网格为 64×4 = 256（`models/structured_latent_vae/decoder_mesh.py:106`）。

### 1.3 `run_multi_image`（`trellis_image_to_3d.py:342-375`）

```python
def run_multi_image(self, images, num_samples=1, seed=42,
                    sparse_structure_sampler_params={}, slat_sampler_params={},
                    formats=['mesh', 'gaussian', 'radiance_field'],
                    preprocess_image=True, mode='stochastic') -> dict
```

| 行 | 步骤 |
|----|------|
| `:364-365` | `preprocess_image=True` 时对每张图调用 `self.preprocess_image` |
| `:366` | `get_cond(images)` → `encode_image`（`:118-143`）：缩放到 518×518、`convert('RGB')`、ImageNet 归一化、DINOv2 `x_prenorm` 再做 `layer_norm`，得到 `[N, T, 1024]` 的 patch token |
| `:367` | 负条件只保留 1 份全零 token |
| `:368` | `torch.manual_seed(seed)` |
| `:369-371` | 注入多图采样逻辑后 `sample_sparse_structure`（`:162-193`）：16³ 潜变量流匹配采样 → 解码成 64³ 占据 → 体素坐标 |
| `:372-374` | 注入后 `sample_slat`（`:219-252`）：在占据体素上采样结构化潜变量，再用 `slat_normalization` 反归一化 |
| `:375` | `decode_slat`（`:195-217`）：按 `formats` 依次解码 `mesh` → `gaussian` → `radiance_field` |

返回 `{'mesh': [MeshExtractResult], 'gaussian': [Gaussian], 'radiance_field': [Strivec]}`，每个列表长度为 `num_samples`。

- `MeshExtractResult`（`representations/mesh/cube2mesh.py:8-25`）：`vertices`（V×3，float）、`faces`（F×3，long）、
  `vertex_attrs`（V×6：颜色 3 + 法线 3，可能为 None）、`face_normal`、`res`、`success`。
- `Gaussian`（`representations/gaussian/gaussian_model.py`）：`get_xyz`（`:83`）、`save_ply(path, transform=...)`（`:125`）。
- `Strivec`（`representations/radiance_field/strivec.py`，继承 `DfsOctree`）：没有导出函数，只有 `state_dict()`（`representations/octree/octree_dfs.py:159`）。

## 2. 多图采样策略

`inject_sampler_multi_image`（`:285-340`）临时替换采样器的 `_inference_model`。`mode` **只有两个取值**
（`:291`、`:352` 的 `Literal['stochastic', 'multidiffusion']`，其他值在 `:332-333` 抛 `ValueError`）。
这是不训练专门模型的 tuning-free 做法，README.md:33 明确说"不一定对所有输入都给出最好的结果"。

| | `stochastic`（官方默认，demo 默认，app.py:284） | `multidiffusion` |
|---|---|---|
| 实现 | `:304-313`：`cond_indices = (np.arange(num_steps) % num_images).tolist()`，每个采样步 `pop(0)` 一个下标，只用那一张图的 token | `:315-330`：每个采样步对 N 张图各做一次条件前向，预测取平均；CFG 区间内再加一次负条件前向 |
| 第 k 步用哪张图 | 第 `k % N` 张（**顺序有影响**，第 0 张负责噪声最大的第 0 步） | 全部（与顺序无关，仅浮点求和顺序不同） |
| 对步数的约束 | `num_images > num_steps` 时只打印警告（`:305-307`），排在第 `num_steps` 位之后的图**完全不会被用到**；`steps` 不能被 N 整除时各图步数不等 | 无 |
| 每步网络前向次数 | 2（CFG 区间内）/ 1（区间外），与单图相同 | N+1 / N |
| 步数来源 | `{**pipeline 默认, **传入}.get('steps')`（`:369`、`:372`），两个阶段各自独立 |同左 |

"每步恰好 pop 一次"的依据：`FlowEulerSampler.sample`（`samplers/flow_euler.py:80-119`）每步调用一次
`sample_once` → `_get_model_prediction` → `self._inference_model`（`:44-47`），被替换的正是这一层；
原来的 `GuidanceIntervalSamplerMixin._inference_model`（`samplers/guidance_interval_mixin.py:9-15`）作为 `_old_inference_model` 被调用。
这一点已用真实源码 + 假模型实际执行确认：4 张图、12 步时条件序列为 `[0,1,2,3,0,1,2,3,0,1,2,3]`。

采样器参数（`sparse_structure_sampler_params` / `slat_sampler_params`，会与 `pipeline.json` 的默认值合并，`:180`、`:239`）：

| 键 | 含义 | `pipeline.json` 默认 | 官方多图示例 / demo | 本基准默认 |
|----|------|------|------|------|
| `steps` | Euler 采样步数 | 25 / 25 | 12 / 12 | 12 / 12 |
| `cfg_strength` | CFG 强度，`(1+s)·pred − s·neg_pred` | 5.0 / 5.0 | 7.5 / 3.0 | 7.5 / 3.0 |
| `cfg_interval` | 只在 `t ∈ [a, b]` 内做 CFG | [0.5, 1.0] | 未覆盖 | [0.5, 1.0] |
| `rescale_t` | 时间重映射 `t' = r·t / (1 + (r−1)·t)`（`flow_euler.py:109-110`） | 3.0 | 未覆盖 | 3.0 |

（斜杠前后分别是稀疏结构阶段 / SLat 阶段。12 步、`rescale_t=3` 时前 10 步落在 CFG 区间内。）

**worker 的图片顺序**：默认 `view_order: azimuth`——以 `azimuth_deg` 最接近 0° 的视图为第一张，其余按方位角递增
（基准默认即 front → right → back → left）；也可在 params 里给出视图名列表。顺序与 stochastic 调度表写入
`metadata.view_order`、`metadata.multi_image.stochastic_schedule_*`。

**只有 1 个视图时**：worker 仍调用 `run_multi_image`；此时 `k % 1 ≡ 0`，计算过程与官方单图 `run` 等价（metadata.notes 里注明）。
worker 从不调用单图 `run`。

## 3. 预处理行为（`preprocess_image`，`:82-116`）

| 行 | 行为 |
|----|------|
| `:87-91` | 输入是 RGBA 且 alpha **不全为 255** → 认为"已有 alpha" |
| `:92-93` | 已有 alpha：直接使用输入，**不调用 rembg** |
| `:94-102` | 否则：转 RGB，长边超过 1024 时缩小，用 `rembg`（`u2net`）抠图 |
| `:103-106` | 取 `alpha > 0.8*255` 的像素包围盒 |
| `:107-110` | 以包围盒中心为中心、边长 `int(max(w, h) * 1.2)` 的正方形 |
| `:111` | 裁剪（超出图像的部分由 PIL 以透明黑填充） |
| `:112` | LANCZOS 缩放到 **518×518** |
| `:113-115` | `RGB * alpha`，即合成到**黑色背景**，输出 RGB 图 |

要点：

1. **rembg 依赖**：`import rembg` 在文件顶层（`:9`），环境里必须装；但基准输入自带 alpha，运行时不会真正调用，
   也不会下载 u2net 权重。若某张图的 alpha 全为 255，官方会改走 rembg（worker 会在 notes 里提示）。
2. **逐视图独立裁剪**：`:365` 对每张图分别调用上述函数。裁剪框大小由**该视图自己的**包围盒最大边决定，
   因此不同视图的缩放系数可以不同，各视图也被各自重新居中——**视图间的相对尺度与对齐被破坏**。
   例如正面图带有横向展开的道具/翅膀（宽 > 高）时，正面会被缩得比侧面小。
   对站立角色（各视图都是高度为最大边）影响很小。worker 按同一公式复算每个视图的裁剪框与缩放系数，写入
   `metadata.preprocess.per_view`，缩放差异超过 2% 时在 notes 里告警。
3. **与训练分布的关系**：训练时条件图也是按 alpha 包围盒 ×1.2 裁剪、缩放到 518、乘 alpha
   （`trellis/datasets/components.py:116-133`），而且三维目标总是归一化到单位立方体。也就是说模型从未见过"图中物体大小"的变化，
   官方裁剪是分布内的做法。
4. **`preprocess_image=False` 的含义**：跳过上述全部步骤，直接进 `encode_image`（`:131-136`），那里只做
   `resize((518, 518))` 和 `convert('RGB')`——**`convert('RGB')` 会直接丢弃 alpha 而不是合成**，
   所以传 `False` 时调用方必须自己先把图合成到黑底。官方 demo 就是这样用的：上传时先调
   `pipeline.preprocess_image`（app.py:42、:57），推理时传 `preprocess_image=False`（app.py:144、:159）。

### worker 提供的两种模式（`params.preprocess_mode`）

| 模式 | `run_multi_image(preprocess_image=…)` | 做法 | 适用 |
|------|------|------|------|
| `official`（默认） | `True` | 把基准的 RGBA 图原样交给官方。另用同一个官方函数生成副本存到 `preprocessed/` 供检查 | 想要"官方行为"的主实验 |
| `aligned` | `False` | 不裁剪；worker 自己逐行复现 `:112-115`（LANCZOS 缩放到 518、`RGB*alpha` 合成黑底）后传入 | 想保留基准画布统一尺度/对齐的对照实验 |

`aligned` 模式下前景占画面的比例由基准画布决定（`ortho_scale=1.1765` 时约 0.85，官方裁剪后恒为 1/1.2 ≈ 0.833），
实际比例写在 `metadata.preprocess.per_view[*].fill_ratio_uncropped`。非正方形输入会先用透明像素居中补成正方形
（适配器补充，避免拉伸；基准输入本身是正方形）。`aligned_preprocess` 的输出已与官方 `:112-115` 逐像素比对一致。

## 4. 相机：TRELLIS 不接收任何相机参数

- `run_multi_image` 的参数里没有相机、位姿或视角编号（`:343-353`）。条件只是每张图的 DINOv2 token（`:118-160`），
  token 里也没有加任何视角嵌入。
- 训练时每个样本只用**一张**随机视角的条件图（`datasets/components.py:110`），视角在整个球面上均匀采样
  （`dataset_toolkits/render_cond.py:35`），是**透视**渲染，fov 在 10°~70° 之间（`render_cond.py:38-45`）；
  三维目标始终在数据集的固定规范坐标系里。
- 因此：request 里的 `c2w`、`ortho_scale`、`fov_y_deg`、`K` **全部未被使用**；基准的正交设定图不在训练分布内
  （最接近 fov=10° 的长焦情形）。
- `metadata.camera_model_used = "none (image-conditioned, no explicit camera)"`。

**"正面"由哪张图决定？** 都不是。输出的朝向不是相对某张输入图定义的，而是模型从图像内容推断出的、
训练数据里的规范朝向（见第 5 节）。图片顺序只通过 stochastic 的调度影响结果（第 0 张图负责第 0 步，对整体结构影响最大），
所以 worker 把 azimuth=0 的正面图放在第一位；官方自带的多图示例并不保证第一张是正面
（`character_1.png` 是 3/4 侧面，`character_2.png` 才是正面）。

## 5. 输出坐标系与 `raw_to_canonical`

基准 canonical：右手系、+Y 向上、角色正面朝 +Z、角色自身左手在 +X。

### 5.1 TRELLIS 内部坐标系：Blender 世界系（+Z 上、正面 −Y）

1. 训练数据由 Blender 渲染（`dataset_toolkits/blender_script/render.py`）：glTF/GLB 用 `bpy.ops.import_scene.gltf`
   以默认参数导入（`:249`），Blender 会把 glTF 的 Y-up 转成 Z-up，即 glTF `(x, y, z)` → Blender `(x, −z, y)`；
   glTF 规范约定资产正面朝 +Z，所以导入后**正面朝 −Y、上方向 +Z**。
2. 场景被归一化到 `[-0.5, 0.5]³`（`:391-397`），训练用的网格在同一 Blender 世界系里导出
   （`:507`，`export_mesh.ply` 默认不换轴），体素化、Gaussian/mesh 解码器的监督相机也都在这个坐标系里
   （相机位置 `:459-463`，上方向为 Z）。
3. 推理代码同样把它当作 Z-up：`render_utils.py:33` 的相机上方向是 `(0, 0, 1)`；`to_glb` 的注释写明
   `# rotate mesh (from z-up to y-up)`（`postprocessing_utils.py:456`）。
4. 顶点范围：`get_defomed_verts` 把网格顶点放在 `[-0.5, 0.5]³`（`representations/mesh/utils_cube.py:59-60`）；
   Gaussian 的 aabb 是 `[-0.5, -0.5, -0.5, 1, 1, 1]`（`decoder_gs.py:95`）。**输出没有真实尺度**，缩放与居中由主环境完成。

上/下方向（+Z）由上述代码保证。"正面朝 −Y"是**数据先验**：对按规范朝向制作的资产成立，模型学到的也是这个统计规律，
但它不是硬约束（见第 11 节风险 1）。

旁证：官方 `render_utils` 的相机位置是 `(sin(yaw)cos(pitch), cos(yaw)cos(pitch), sin(pitch))·r`（`render_utils.py:28-32`），
`render_video` 从 `yaw=0` 开始（`:95`），即相机在 +Y 一侧——按上面的推导，官方环绕视频的第一帧看到的是物体**背面**。
这可以在第一次 GPU 运行时用 `params.render_video=true` 直接核对。

### 5.2 三种输出各自的变换

| 输出 | 官方做的轴变换 | 文件里的坐标系 | `→ canonical`（列向量左乘的 4×4） | 放在哪 |
|------|------|------|------|------|
| (a) `textured.glb`（`to_glb`） | `vertices @ [[1,0,0],[0,0,-1],[0,1,0]]`（`postprocessing_utils.py:457`），即 `(x,y,z) → (x, z, −y)` | +Y 上、正面 +Z（glTF 约定） | **单位阵** | response 顶层 `raw_to_canonical`，同时写在 `metadata.textured_glb_to_canonical` |
| (b) `mesh_raw.ply`（`MeshExtractResult` 原样） | 无 | 内部系：+Z 上、正面 −Y | `[[1,0,0,0],[0,0,1,0],[0,-1,0,0],[0,0,0,1]]` | `metadata.raw_mesh_to_canonical` |
| (c) `gaussian.ply`（`save_ply` 默认参数） | `xyz @ T.T`，`T = [[1,0,0],[0,0,-1],[0,1,0]]`（`gaussian_model.py:125,133-138`），即 `(x,y,z) → (x, −z, y)` | **Y 朝下**、正面 −Z（3DGS/COLMAP 习惯） | `diag(1, −1, −1, 1)`（绕 X 轴 180°） | `metadata.gaussian_to_canonical` |

注意 (a) 与 (c) 用的是**同一个 3×3 数组但作用方式不同**（一个是 `v @ M`，一个是 `v @ T.T`），结果互为逆旋转，
所以 GLB 和 Gaussian PLY 的坐标系并不相同。三个矩阵都是行列式为 +1 的纯旋转；已数值验证：
(b) 的矩阵作用在原始顶点上与 `to_glb` 的轴变换逐点一致，(c) 的矩阵作用在官方 PLY 坐标上与 (b) 的结果一致。

补充：

- `params.gaussian_ply_transform: none` 时 worker 调用 `save_ply(path, transform=None)`，PLY 保持内部坐标，
  此时 `gaussian_to_canonical` 与 (b) 相同。
- 把 Gaussian 转到 canonical 时，除位置外还要用同一旋转左乘每个高斯的旋转（PLY 里的 `rot_*` 四元数）。
- `request.generate_texture=false` 时没有 GLB，顶层 `raw_to_canonical` 改为 (b) 的矩阵；
  `metadata.raw_to_canonical_applies_to` 标明顶层矩阵对应的是哪个文件。
- 可选的辐射场与"无纹理后处理网格"都在内部坐标系里，用 (b) 的矩阵。
- `params.extra_yaw_deg`（默认 0，只允许 90 的倍数）会在以上三个矩阵左边再乘一个绕 canonical +Y 的旋转，
  用于实测后修正系统性的朝向偏差。

## 6. 后处理 `to_glb`（`trellis/utils/postprocessing_utils.py:399-464`）

```python
def to_glb(app_rep, mesh, simplify=0.95, fill_holes=True, fill_holes_max_size=0.04,
           texture_size=1024, debug=False, verbose=True) -> trimesh.Trimesh
```

| 步骤 | 行 | 说明 |
|------|----|------|
| 减面 | `:426-437` → `postprocess_mesh`（`:200-256`）→ `:233-236` | `pyvista` 的 `decimate(simplify)`。`simplify` 是**要移除**的面比例（`to_glb` 的文档字符串正确；`postprocess_mesh` 的文档写成"保留比例"是笔误）。0.95 即保留约 5%。只有 `simplify > 0` 才减面 |
| 补洞 / 去内部面 | `:241-252` → `_fill_holes`（`:21-197`） | 从 1000 个视角以 1024 分辨率光栅化统计可见性，mincut 去掉不可见的内部面，再用 `pymeshfix` 填小孔（`fill_small_boundaries(nbe=int(250*sqrt(1-simplify)))`，`:432`、`:193`） |
| UV 展开 | `:440` → `parametrize_mesh`（`:259-273`） | `xatlas.parametrize` 默认参数；顶点会按 UV 接缝被复制 |
| 纹理烘焙 | `:443-453` → `bake_texture`（`:276-396`） | 用 `render_multiview(app_rep, resolution=1024, nviews=100)` 渲染 **生成的 Gaussian** 的 100 个视角作为观测；`mode='opt'`：Adam 优化 2500 步（`:372`）、`lambda_tv=0.01`，最后用 `cv2.inpaint` 补未覆盖的纹素 |
| 轴变换 | `:457` | Z-up → Y-up（见第 5 节） |
| 材质 | `:458-463` | `PBRMaterial(roughnessFactor=1.0, baseColorTexture=texture)`，返回 `trimesh.Trimesh`；调用方 `.export("x.glb")` |

- **纹理来自生成的 3D Gaussian，而不是输入设定图的投影**。输入图只是生成条件。报告结果时应如实描述为
  "TRELLIS 原生纹理（由生成的 Gaussian 烘焙）"。
- `bake_texture` 需要梯度，`to_glb` 不能放在 `torch.no_grad()` 里（worker 没有包）。
- 烘焙时用 `np.random.randint` 随机选视角（`:376`）；worker 在调用前执行 `np.random.seed(seed)`（适配器补充），
  使纹理不受之前步骤消耗随机数多少的影响。CUDA 光栅化/散射求和本身仍可能有非确定性。
- 官方 demo 的取值范围：`simplify` 0.9~0.98，`texture_size` 512~2048（app.py:289-290）。
- worker 把 `to_glb` 的 6 个实参原样写入 `metadata.to_glb.args`，把函数内部写死、无法配置的量
  （1000 视角@1024、100 视角@1024、2500 步等）写入 `metadata.to_glb.hardcoded_internals`，并记录输出网格的顶点/面数。
- `debug` 固定为 `False`（为 `True` 时会向当前目录写 `dbg_dual.ply` / `dbg_cut.ply`）。
- `request.generate_texture=false`：不调用 `to_glb`。若 `params.postprocess_geometry_when_untextured=true`，
  用与 `to_glb` 内部相同的实参直接调用官方 `postprocess_mesh`，另存一份无纹理的后处理网格（内部坐标系）。

## 7. 低显存

**官方没有低显存选项。** 仓库里搜不到 `low_vram` / offload / `enable_model_cpu_offload` 之类的开关；
README.md:41 要求"至少 16GB 显存"。与显存/速度相关、确实存在的东西只有：

| 项 | 来源 | worker 的处理 |
|----|------|------|
| fp16 | 各模型 config 的 `use_fp16`（已发布权重全部为 `true`），由权重决定，不是运行时开关 | 无需也无法配置 |
| `ATTN_BACKEND` | `modules/attention/__init__.py:12-16`：稠密注意力可取 `xformers` / `flash_attn` / `sdpa` / `naive`；`modules/sparse/__init__.py:16-25`：稀疏注意力只认 `xformers` / `flash_attn`（未设置 `SPARSE_ATTN_BACKEND` 时沿用 `ATTN_BACKEND`）。默认 `flash_attn`。**注意**示例注释里写的 `'flash-attn'`（连字符）不是合法值，会被静默忽略 | `params.attn_backend`: `auto`（能导入 `flash_attn` 就用，否则 `xformers`）/ `flash_attn` / `xformers`。这是兼容性选项，不是省显存选项 |
| `SPCONV_ALGO` | `modules/sparse/conv/__init__.py:4-13`：`auto` / `implicit_gemm` / `native`；官方示例用 `native`（`auto` 会在开头做基准测试） | `params.spconv_algo`，默认 `native` |
| `formats` | `run_multi_image` 的参数；demo 只解码 `["gaussian", "mesh"]`（app.py:158） | 默认只解码 `mesh` + `gaussian`，`save_radiance_field=true` 时才加 `radiance_field` |
| `Elastic*` 模型 | `models/__init__.py:13-19` 的"elastic memory"变体 | 只用于训练，与推理无关，未使用 |

`request.low_vram=true` 且 `params.low_vram_offload=true` 时，worker 启用一个**适配器级**的分阶段搬运
（`make_staged_offload_class`）——明确不是官方功能：

- 构造 `TrellisImageTo3DPipeline` 的子类，覆盖 `get_cond` / `sample_sparse_structure` / `sample_slat` / `decode_slat`，
  每个方法只做"把本阶段要用的子模型搬上 GPU → 调用官方实现（`super()`）→ 搬回 CPU 并 `empty_cache`"；
  `run_multi_image` 本身仍是继承来的官方方法，官方源码一行未改。
- 覆盖 `device` 属性为固定的 `cuda`（官方实现返回"第一个模型所在设备"，base.py:50-58，搬运时不可靠）。
- 数值结果不变：计算内容、顺序与随机数消耗都和官方一致（噪声本来就在 CPU 上生成再 `.to(device)`，`:179`、`:236`）。
- 收益有限：只省掉"权重常驻"的部分（6 个模型约 3 GB + DINOv2 ViT-L），不降低单阶段的激活峰值
  （256³ 的 FlexiCubes 稠密网格、`to_glb` 的 1024 分辨率渲染与纹理优化）。实际峰值未测。
- 另外（与 `low_vram` 无关，总是执行）：`run_multi_image` 返回后立即释放 pipeline 再做导出与 `to_glb`。

`request.low_vram=false` 时与官方示例完全一致：`pipeline.cuda()`。

## 8. 环境（`environments/trellis.yaml`）

依赖逐项取自官方 `setup.sh`（对照表在该文件的 notes 里）。与官方的差异及原因：

| 项 | 官方 | 本项目 | 原因 |
|----|------|------|------|
| pip 包版本 | 不写版本 | 固定到 2024-12 前后的版本 | 可复现 |
| kaolin 索引 | torch 2.4.0 一律用 `torch-2.4.0_cu121.html`（setup.sh:197） | `torch-2.4.0_cu118.html` + `kaolin==0.17.0` | 与 cu118 的 torch 一致 |
| flash-attn | `pip install flash-attn`（源码包） | 官方 release 的预编译 wheel 2.6.3，失败不致命 | 避免长时间现场编译 |
| nvdiffrast | 克隆 master | 固定 v0.3.3（`729261dc`） | master 现为 0.4.0，文档建议 PyTorch 2.7+ |
| mip-splatting / diffoctreerast | 克隆 master | 固定 2026-12-29 的 master commit，`--no-build-isolation` | 可复现；setup.py 构建时要 import torch |
| FlexiCubes 子模块 | `git clone --recurse-submodules` | post_install 里 `git submodule update --init --recursive` | 当前检出里子模块目录是空的 |
| vox2seq | demo 命令不装 | 不装 | 已发布权重的注意力为 full / swin，不走 serialized 分支（已查各模型 config） |

运行时还需要联网一次：DINOv2（torch.hub，GitHub + dl.fbaipublicfiles.com）。

## 9. 许可证

| 组件 | 许可证 | 依据 | 备注 |
|------|--------|------|------|
| TRELLIS 代码 | MIT | `third_party/TRELLIS/LICENSE`（Copyright (c) Microsoft Corporation） | README.md:329："TRELLIS models and the majority of the code are licensed under the MIT License" |
| TRELLIS-image-large 权重 | MIT | HF 模型卡 `license: mit` | |
| FlexiCubes（修改版，子模块） | Apache-2.0 | 子模块仓库的 `LICENSE.txt`；README.md:333 | NVIDIA 原版同为 Apache-2.0 |
| **diffoctreerast** | 自定义，派生自 Gaussian-Splatting License | 其仓库 `LICENSE` 第 2 节（:29）与 :64 | **仅限非商业的研究/评估用途**；只在渲染辐射场时用到，默认流程不需要 |
| **diff-gaussian-rasterization**（mip-splatting 内） | Gaussian-Splatting License（Inria & MPII） | `submodules/diff-gaussian-rasterization/LICENSE.md` :36、:71；mip-splatting README："Please follow the license of 3DGS" | **仅限非商业的研究/评估用途**；`to_glb` 烘焙纹理必须用它 |
| **nvdiffrast** | Nvidia Source Code License (1-Way Commercial) | `third_party/nvdiffrast/LICENSE.txt` 第 3.3 条 | **仅限非商业的研究/评估用途**；`to_glb` 补洞与烘焙必须用它 |
| kaolin 0.17.0 | Apache-2.0（wheel 内另含 `LICENSE.NSCL`，覆盖其非商业模块） | wheel 的 METADATA 与 dist-info | TRELLIS 只用到 `kaolin.utils.testing.check_tensor` |
| DINOv2（代码与权重） | Apache-2.0 | facebookresearch/dinov2 的 `LICENSE` | 运行时由 torch.hub 下载 |
| utils3d | MIT | 其 `LICENSE` / `pyproject.toml` | |
| spconv | Apache-2.0 | PyPI 元数据 | |
| xformers / flash-attn | BSD | PyPI 元数据 | |
| open3d、trimesh、xatlas、pyvista、rembg、onnxruntime | MIT | PyPI 元数据 | |
| pymeshfix 0.17.0 | **GPLv3** | PyPI 元数据（最新的 0.18.x 为 AGPLv3） | copyleft；`to_glb` 补洞用 |
| igraph | **GPL** | PyPI 元数据 | copyleft；`to_glb` 的 mincut 用 |
| plyfile | **GPLv3+** | PyPI 元数据 | copyleft；Gaussian PLY 读写 |
| easydict | LGPLv3 | PyPI 元数据 | |

结论：TRELLIS 自身是 MIT，但**带纹理 GLB 的生成路径依赖 nvdiffrast 与 diff-gaussian-rasterization，二者都只允许非商业的研究/评估用途**；
另有若干 GPL 系依赖。本项目是科研基准，符合其用途限制；任何商业化使用都需要重新评估。
"PyPI 元数据"一栏只查了 pypi.org 上的声明，没有逐个阅读许可证全文。

## 10. Worker 接口

### 10.1 params（默认值见 `configs/trellis.yaml`）

| 参数 | 默认 | 说明 |
|------|------|------|
| `hf_repo` / `hf_revision` / `hf_allow_patterns` | `microsoft/TRELLIS-image-large` / `25e0d31f…` / 5 个 pattern | 权重版本；约 3.0 GB |
| `local_model_dir` | `null` | 直接指定含 `pipeline.json` 的本地目录 |
| `multi_image_mode` | `stochastic` | `stochastic` \| `multidiffusion` |
| `view_order` | `azimuth` | `azimuth` 或视图名列表 |
| `sparse_structure_sampler_params` | `{steps: 12, cfg_strength: 7.5, cfg_interval: [0.5, 1.0], rescale_t: 3.0}` | 见第 2 节 |
| `slat_sampler_params` | `{steps: 12, cfg_strength: 3.0, cfg_interval: [0.5, 1.0], rescale_t: 3.0}` | 见第 2 节 |
| `preprocess_mode` | `official` | `official` \| `aligned`，见第 3 节 |
| `save_gaussian` | `true` | 保存原始 Gaussian PLY |
| `gaussian_ply_transform` | `official` | `official` \| `none`，见第 5 节 |
| `save_radiance_field` | `false` | 额外解码并保存辐射场（`torch.save` 的 state_dict） |
| `save_raw_vertex_attrs` | `false` | 另存原始网格的逐顶点属性 |
| `to_glb.simplify` / `fill_holes` / `fill_holes_max_size` / `texture_size` / `verbose` | `0.95` / `true` / `0.04` / `1024` / `true` | 官方默认值，见第 6 节 |
| `postprocess_geometry_when_untextured` | `true` | `generate_texture=false` 时是否仍做官方的减面 + 补洞 |
| `render_video` + `video.*` | `false` | 官方 `render_utils.render_video`（300 帧、30 fps、512、r=2、fov=40） |
| `attn_backend` / `spconv_algo` | `auto` / `native` | 见第 7 节 |
| `low_vram_offload` | `true` | 仅在 `request.low_vram=true` 时生效 |
| `extra_yaw_deg` | `0.0` | 朝向人工修正 |

`num_samples` 固定为 1；`seed` 取 `request.seed`；只支持 `stage="run"`。

### 10.2 输出文件（都在 `request.output_dir` 下）

| response 字段 | 文件 | 内容 |
|------|------|------|
| `raw_mesh_path` | `mesh_raw.ply` | `MeshExtractResult` 的 `vertices` / `faces` 原样（`process=False`），内部 Z-up 坐标，未减面（通常数十万到上百万面） |
| `gaussian_path` | `gaussian.ply` | 官方 `Gaussian.save_ply` |
| `textured_mesh_path` | `textured.glb` | 官方 `to_glb` 结果 |
| `extra_files.preprocessed_<视图名>` | `preprocessed/NN_<视图名>.png` | 实际送入编码器的 518×518 黑底图 |
| `extra_files.radiance_field` | `radiance_field.pt` | 可选 |
| `extra_files.raw_mesh_vertex_attrs` | `mesh_raw_vertex_attrs.npy` | 可选 |
| `extra_files.postprocessed_mesh_untextured` | `mesh_postprocessed_untextured.ply` | 仅 `generate_texture=false` |
| `extra_files.official_video` / `official_video_radiance_field` | `official_video_*.mp4` | 可选 |

### 10.3 计时口径

- `model_load`：快照定位 + `from_pretrained`（含 DINOv2 的 torch.hub 加载）。
- `preprocess`：读图 + 预处理副本落盘。
- `geometry`：`run_multi_image` 整体。TRELLIS 的几何与外观由同一个 SLat 联合生成，无法拆出"纯几何时间"；
  细分（`get_cond` / `sample_sparse_structure` / `sample_slat` / `decode_slat`）在 `metadata.geometry_stage_breakdown_sec`。
- `postprocess`：`to_glb` 内的 `postprocess_mesh`（减面 + 补洞）。
- `texture`：`to_glb` 的其余部分（UV 展开 + 渲染 100 个视角 + 纹理优化）。细分在 `metadata.to_glb.breakdown_sec`。
- `export` / `render_video`：保存原始输出 / 可选视频。

细分计时通过临时包装官方函数实现（只测耗时，不改变行为）。低显存模式下模型搬运的时间计入各阶段。

### 10.4 已做的控制流验证（无 GPU）

临时测试脚本（未放入项目）在 CPU 上把真实的 `trellis_image_to_3d.py`、`samplers/*` 与假的小模型、假的 `to_glb` 组装起来，
对 worker 跑了 5 种配置，全部通过：

1. stochastic + 分阶段搬运 + 辐射场 + 视频：条件序列为 `k % N`；解码顺序 mesh → gaussian → rf；
   `to_glb` 收到的实参与配置一致；原始网格乘 `raw_mesh_to_canonical` 后与 GLB 顶点逐点相等；计时包装用后已还原。
2. 不分阶段（`pipeline.cuda()` 路径）：对假模型的调用序列与 1 完全相同。
3. multidiffusion：每步对 4 张图各前向一次。
4. `aligned` 预处理 + 缺 right 视图 + `generate_texture=false`：顺序 front → back → left；顶层矩阵切换为原始网格的矩阵；
   `postprocess_mesh` 收到的 `fill_holes_max_hole_nbe` 与官方公式一致。
5. 单视图。

## 11. 未能确认 / 有风险的点

1. **绕竖直轴的朝向（最重要）**。"正面朝内部 −Y → GLB 的 +Z"来自数据管线推导，是模型学到的先验，没有任何代码强制。
   对正交设定图这种分布外输入，尤其多张视角相差 90° 的图轮流做条件时，模型可能把某张侧面/背面当成"正面"，
   输出相对预期转 90°/180°。**主环境应在标准化后做一次绕 +Y 的 4 向朝向校验**（例如把 0/90/180/270° 四个候选的正视轮廓
   与输入正面 mask 比 IoU），不要无条件信任 `raw_to_canonical`。系统性偏差可用 `params.extra_yaw_deg` 修正。
2. **多图条件本身是 tuning-free 的近似**（README.md:33）。四张相差 90° 的正交图轮流/平均做条件，模型是否能融合成一个一致的形体
   没有保证；stochastic 的结果依赖图片顺序与步数，属于方法本身的性质，应在报告里注明所用顺序。
3. **依赖组合未安装验证**。尤其是：三个 CUDA 扩展的编译（需要与 torch 匹配的 nvcc、合适版本的 GCC）、
   kaolin cu118 wheel 与本环境的兼容性、nvdiffrast 0.3.3 首次调用时的现场编译、`pymeshfix._meshfix.PyTMesh` 私有接口。
4. **dinov2 的 torch.hub 代码未固定版本**（官方代码所致，适配器无法在不改官方源码的前提下固定）。
   它的 main 分支变化可能导致加载失败或细微数值差异；建议首次成功运行后备份 `<checkpoint_dir>/torch_home/hub`。
5. **低显存搬运未在真实 GPU 上验证**。逻辑已用假模型走通，但真实模型的 `.to()` 往返、`SLatMeshDecoder` 里常驻 GPU 的
   FlexiCubes 网格表（不是 `nn.Module` 的 buffer，不随 `.to('cpu')` 移动）等细节只做了源码层面的检查。
   若出问题，设 `low_vram_offload: false` 即回到官方的 `pipeline.cuda()`。
6. **显存与耗时没有实测数据**。16 GB 是官方 README 的说法。
7. **确定性**。相同 seed 下采样噪声在 CPU 上生成，理论上可复现；但 flash-attn / xformers 两种后端、不同 GPU 型号之间
   不保证逐位一致，`to_glb` 的纹理优化也可能有 CUDA 层面的非确定性。实际使用的后端记录在 `metadata.backend`。
8. **`aligned` 模式的分布偏移**。前景占比约 0.85 而非 0.833，差异很小；但若用户把基准画布边距改大，
   物体在条件图里会明显偏小，偏离训练分布。
9. **原始网格的顶点颜色**（`vertex_attrs`）取值范围未确认，因此没有写进 `mesh_raw.ply`，只提供可选的 `.npy` 原样导出。
10. **许可证**一节中标注"PyPI 元数据"的条目没有逐个阅读全文。
