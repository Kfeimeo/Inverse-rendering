# 设定图 → 3D 粗模 → Mitsuba 3 多视角轮廓拟合

把原创或有权使用的角色设定图（正 / 侧 / 背，可加斜视、俯视、配饰图）转成可编辑的静态三角网格粗模，
并用 Mitsuba 3 可微渲染对几何做多视角轮廓拟合。主入口是 `character_reconstruction.ipynb`，
**Run All 默认跑自带的合成样例**（程序生成的原创几何体；不联网、不用预训练权重或第三方素材）。

| 文件 | 作用 |
|---|---|
| `character_reconstruction.ipynb` | 主 Notebook（说明 + 可执行单元） |
| `charrecon.py` | 重建用的函数：相机 / 清单 / 视觉外壳 / Marching Cubes / 配饰 / Mitsuba 拟合 / 评估 |
| `synthetic_target.py` | 只负责生成合成参考图、遮罩、清单和独立评估用的真值 |
| `examples/scene.example.json` | 用户数据的完整清单示例（正、侧、背、45°、俯视 + 一个配饰） |
| `requirements.txt` | 实测通过的版本 |
| `character_reconstruction.executed.ipynb`、`outputs/` | 本次实测的执行结果与产物 |

## 安装

```bash
python3 -m venv .venv
```

```bash
. .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

`llvm_ad_rgb` 需要系统里有 LLVM 动态库（Dr.Jit 在运行时加载它）。缺少时 Notebook 第 1 节会报出具体错误：
Linux `apt install llvm`，macOS `brew install llvm`，或设置 `DRJIT_LIBLLVM_PATH` 指向 `libLLVM.so`。

## 内核选择

在 JupyterLab / VS Code 里选择上面这个 `.venv` 的 Python 作为内核。想让它出现在内核列表里：

```bash
python -m ipykernel install --user --name charrecon --display-name "Python (charrecon)"
```

（无界面执行时加 `--ExecutePreprocessor.kernel_name=charrecon`；不加则使用当前环境的 `python3` 内核。）

## 运行

普通 CPU，交互式：打开 Notebook → Run All。

无界面执行（本仓库实测使用的命令）：

```bash
jupyter nbconvert --to notebook --execute character_reconstruction.ipynb --output character_reconstruction.executed.ipynb
```

高质量配置（384px、体素 0.0125、更多迭代；本机 4 核 CPU 实测约 16 分钟）：

```bash
CHARRECON_MODE=full jupyter nbconvert --to notebook --execute character_reconstruction.ipynb --output character_reconstruction.full.executed.ipynb --ExecutePreprocessor.timeout=3600
```

用自己的数据：在配置文件里写 `"data": "user"` 和 `"manifest": "..."`（见下一节），或者

```bash
CHARRECON_DATA=user CHARRECON_MANIFEST=my_character/scene.json jupyter nbconvert --to notebook --execute character_reconstruction.ipynb --output my_character.executed.ipynb
```

可用的环境变量：`CHARRECON_MODE`（quick / full）、`CHARRECON_DATA`（synthetic / sheet / images / user）、`CHARRECON_SHEET`、`CHARRECON_SHEET_VIEWS`、`CHARRECON_IMAGES`、`CHARRECON_MANIFEST`、
`CHARRECON_OUT`（产物目录）、`CHARRECON_SYNTH_PROJECTION`（合成清单用 orthographic 或 perspective）、
`CHARRECON_DEVICE`（auto / cuda / llvm）、`CHARRECON_GPU_INDEX`、`CHARRECON_GPU_PRESET`（1 = 采样数 ×4）、`CHARRECON_BACKWARD_PER_VIEW`（auto / 1 / 0）。

## 结构与配置文件

| 文件 | 内容 | 什么时候改 |
|---|---|---|
| `configs/*.json` | 一次运行的全部参数 | 换数据、调参 |
| `character_reconstruction.ipynb` | 只有逐步调用和说明文字，不含参数和算法 | 基本不用改 |
| `charrecon_pipeline.py` | 每一步做什么（读输入、外壳、拟合、导出、评估、断言） | 代码更新时 |
| `charrecon.py` | 算法库（相机、外壳、网格、Mitsuba 拟合、上色、查看器） | 代码更新时 |

Notebook 第一格里的 `CONFIG` 指向配置文件（或设环境变量 `CHARRECON_CONFIG`），默认 `configs/synthetic.json`。
不开 Notebook 也可以运行，产物相同：

```bash
python charrecon_pipeline.py configs/sheet.example.json
```

配置文件是 JSON：以 `_` 开头的键当作注释；没写的项用默认值（`charrecon_pipeline.DEFAULT_RUN_CONFIG`）；键名写错会直接报错并列出可用的名字。
路径相对于运行时的当前目录。`CHARRECON_*` 环境变量仍然有效，优先级高于配置文件。

| 配置项 | 含义 | 本文其他小节里的旧写法 |
|---|---|---|
| `mode` | `quick` / `full` | `MODE` |
| `data` | `synthetic` / `sheet` / `images` / `user` | `DATA` |
| `out_dir` | 输出目录，`null` = `outputs/<data>_<mode>` | `OUT_DIR` |
| `sheet.path`、`sheet.views`、`sheet.ignore_boxes` | 设定表、每个人物的视角、要抹掉的矩形 | `SHEET`、`SHEET_VIEWS`、`SHEET_IGNORE_BOXES` |
| `images` | 视图名 → 图片 | `IMAGES` |
| `layers` | 分层标注：JSON 路径或直接写字典，`null` = 不分层 | `LAYERS` |
| `color.enabled`、`color.fill`、`color.subdivide`、`color.mirror` | 上色开关、填充方式、取色前细分次数、是否用对侧镜像补缺的一侧 | `COLORIZE`、`COLOR_FILL`、`COLOR_SUBDIVIDE` |
| `image_canvas_h`、`bg_tolerance` | 图片统一缩放到的图高、抠背景容差 | `IMAGE_CANVAS_H`、`BG_TOLERANCE` |
| `manifest` | `data = user` 时的清单路径 | `USER_MANIFEST` |
| `device.prefer`、`gpu_index`、`gpu_preset`、`backward_per_view` | 计算设备 | `DEVICE` 等 |
| `hull`、`render`、`stages`、`weights` 等 | 算法参数，直接写在顶层，如 `"hull": {"voxel_size": 0.0125}`、`"render": {"sppp": 64}`；`device` 里也可以写 `max_wavefront` 等其余设备项。写在 `overrides` 里等价 | `cfg["hull"]["voxel_size"] = ...` |

下面各小节的 Python 片段沿用旧的变量名写法，对应关系见上表；JSON 里 `None` 写成 `null`，`True` 写成 `true`。
`configs/sheet.example.json` 是一份完整的设定表配置（分层 + 取色视图），可以直接复制修改。

## GPU

默认 `DEVICE="auto"`：有可用的 NVIDIA GPU 就用 `cuda_ad_rgb`，否则自动回退到 `llvm_ad_rgb` 并打印原因。
需要 NVIDIA 显卡和较新的驱动（≥ 535，自带 OptiX）；`pip install mitsuba` 的官方轮子已包含 CUDA variant，不需要另装 CUDA Toolkit。

强制用 GPU（不可用时报错而不是悄悄用 CPU）、指定第 0 块显卡、采样数 ×4：

```bash
CHARRECON_DEVICE=cuda CHARRECON_GPU_INDEX=0 CHARRECON_GPU_PRESET=1 CHARRECON_MODE=full jupyter nbconvert --to notebook --execute character_reconstruction.ipynb --output character_reconstruction.gpu.executed.ipynb --ExecutePreprocessor.timeout=3600
```

**`cuda_ad_rgb` 路径在编写时没有 GPU 可用，未实测**；实测过的是自动回退到 CPU，以及在 CPU 上验证的两条 GPU 专用代码路径
（逐视图反传的梯度与一次性反传一致到 1e-7；评估渲染分遍与单遍只差采样噪声）。第一次在 GPU 上跑如果报错，
请把 Notebook 第 1 节打印的后端日志发回来。

可调的 GPU 相关超参数（都在 `cfg["device"]` 与 `cfg["render"]`，Notebook 第 1 节有同一张表）：

| 参数 | 作用 | 建议 |
|---|---|---|
| `device.prefer` | `auto` / `cuda` / `llvm` | 要确保在 GPU 上跑用 `cuda` |
| `device.gpu_index` | 选显卡（`CUDA_VISIBLE_DEVICES`，须在导入 mitsuba 前设置） | 多卡机器 |
| `render.spp_train` | 每步主采样数；显存、耗时线性增长 | GPU 上 32~64 |
| `render.sppp` | 轮廓边界采样数，决定梯度噪声 | GPU 上 64~128，最值得加 |
| `render.spp_eval` | 评估 / 检查点渲染采样数 | 64~256 |
| 图像分辨率 | 波前 = 宽 × 高 × spp | 显存不够先降它或降 spp |
| `device.backward_per_view` | 逐视图渲染 + 反传，显存峰值约 1 个视图 | GPU 默认开；显存充裕可关 |
| `device.max_wavefront` | 评估渲染单遍波前上限，超过自动分遍 | 默认 2^26；≤ 8 GB 显存用 2^24 |
| `device.flush_malloc_every` | 每隔几步归还缓存的显存 | 共用显卡时调小，独占可设 0 |
| `device.gpu_preset` / `gpu_spp_scale` | 在 GPU 上把三个采样数统一乘倍数 | 默认 ×4 |
| `stages.*.iters`、`hull.voxel_size` | 迭代数、网格密度 | GPU 上可用 `full` 或更细 |
| `device.llvm_threads` | CPU 后端线程数 | 仅回退到 CPU 时有用 |
| `device.launch_blocking` | CUDA 同步执行 | 仅排查报错 |

视觉外壳、Marching Cubes、指标计算仍在 CPU 上（NumPy / SciPy，耗时很小），GPU 只加速 Mitsuba 的渲染与反传。

## 一张设定表包含所有视角（`DATA="sheet"`）

```python
DATA = "sheet"
SHEET = "my_character/sheet.png"
SHEET_VIEWS = ["front", "side", "back"]          # 表上人物从左到右各是什么视角；不用的填 None
# 带斜视图的例子： ["front", "side", "back", {"id": "oblique45", "azimuth_deg": 45, "use": "holdout"}]
```

```bash
CHARRECON_DATA=sheet CHARRECON_SHEET=my_character/sheet.png jupyter nbconvert --to notebook --execute character_reconstruction.ipynb --output my_character.executed.ipynb
```

拆分用的是前景连通块分析：先得到前景（透明通道或纯色背景），直接做连通块标记，高度达到最高者 60% 的算人物视图；
离人物很近的小块（悬浮的头饰、飘带）归给最近的人物，其余（标题文字、色标、头像特写、单独画的配饰）忽略。
贴着人物的水印可以用 `SHEET_IGNORE_BOXES` 抹掉。手绘图建议设 `CHARRECON_TOL_PX=2`（外壳容差）。Notebook 会画出 `sheet_split.png` 供核对。之后的流程与下面的图片模式相同，限制也相同。
额外要求：人物之间不能接触；互相接触或重叠时会连成一块（会有警告），请改用 `charrecon.split_sheet()` 手工给框。
哪个人物是正面、侧面、背面无法自动判断，需要你在 `SHEET_VIEWS` 里写明；`side` 表示看到角色左侧（人物面朝画面左边），面朝右边用 `side_right`。

实测：把合成样例的四个视图排在一张米色背景的图上，加上标题文字、色标和一个头像大小的圆，四个人物被正确拆出，quick 配置下拟合视图 IoU 0.879 → 0.967，留出 45° 视图 0.858 → 0.864。另外用一张真实的两行十人物手绘设定表试过：十个人物全部正确分开，取其中背、正、侧三个视图重建，拟合视图 IoU 0.909 → 0.964（没有留出视图，无法评估未观测角度）。

**截面收圆**（`hull.round_cross_sections`，默认开）：只有正/侧轮廓时外壳的水平截面是矩形，这一步把矩形角收圆。
默认的 `hull.round_mode: "local"` 按每个体素所在的 x 向、z 向线段来收圆，再沿高度方向平滑（`hull.round_smooth_voxels`，默认 2），
相邻层的截面是连贯的。旧做法 `"bbox"`（每层包围盒的内切椭圆）逐层独立，头发这类轮廓起伏大的形状会出现满表面的波纹。

**只重建一部分（例如头部）**：`sheet.crop_rows: [起, 止]` 把每个人物图裁成一段行再重建（比例或像素行；单个视图可用 `"rows"` 覆盖）。
`configs/head.example.json` 是正、左、右、背四视图重建头部的例子。裁剪处的截面是人为切口。

## 分层外壳（身体 / 长发 / 飘带分开）

只有正 + 侧两个视图时，外壳是"正面轮廓 × 侧面轮廓"：正面有 N 根竖条（腿、马尾、飘带）、侧面有 M 根，就会留下 N×M 根，多数并不存在。
解决办法是给每个结构标一个区域，每层只和自己的区域求外壳，再取并集。区域是**人工标注**（多边形），不是自动分割；
各层可以重叠，表示"这个结构可能在这里，包括被挡住的部分"。

```python
LAYERS = {                       # 或者 CHARRECON_LAYERS=标注.json
  "front": {"body": {"include": "all", "exclude": [[[20, 150], [60, 150], [60, 250], [20, 250]]]},
            "hair": {"include": [[[20, 80], [70, 80], [70, 250], [20, 250]]]}},
  "side":  {"body": {"include": "all", "exclude": [[[90, 90], [150, 90], [150, 250], [90, 250]]]},
            "hair": {"include": [[[90, 90], [150, 90], [150, 250], [90, 250]]]}},
}
```

多边形坐标是该视图图片的像素（sheet 模式下是 `input_sheet/view_k.png`）。Notebook 会画出 `layers_overview.png` 供核对，
并报告分层后外壳对轮廓的覆盖率（标注漏了区域时会下降并给出警告）。拟合仍然对整体轮廓进行；结束后把细化网格按最近的分层体素切开，
导出 `model_layers.glb`（每层一个命名节点）和 `layer_<名字>.ply`，查看器多一个"细化模型（分层）"标签。切口处是开口的，各层不是独立的封闭实体。
手写清单时，在视图里加 `"layers": {"层名": "区域遮罩.png"}` 即可。

**交互式标注**：用浏览器打开 `tools/layer_annotator.html`（单个文件，不联网、不用安装）。载入拆分后的人物图
（先运行到"加载输入"一步，图在输出目录的 `input_sheet/view_N.png`），把每张图改名成配置里的视图 id，新建层，
在图上点多边形，最后导出 `layers.json`。也可以导入已有的标注继续改。多边形不用沿边描，把部件整个圈进去即可。

**换了分辨率**：标注里的坐标是像素。设定图放大 k 倍后，不用重画，在标注文件顶层加 `"scale": k` 即可
（多边形、`below_row`、`grow_px`、`search` 都会乘以 k）。同时记得把配置里 `color_rows` 也乘以 k。

**用别的图限定某一层的范围**（`limit_to_image`）：设定表上常有"去掉头发的服装图""去掉手臂的侧面图"这类局部图，它们直接画出了被挡住的边界。
在某层里加 `"limit_to_image": {"image": 0, "below_row": 115}`（sheet 模式下 `image` 是人物序号，也可以给路径），这一层在第 115 行以下就只保留落在那张图轮廓内的部分。
局部图必须和该视图同比例；程序按脚底和包围盒中心对齐后再小范围平移配准，`metrics.json` 的 `layers_aux_registration` 给出落在轮廓内的比例。
`"mirror": true` 用于拿右侧面图约束左侧面视图。

**方位角未知的视图**：写成 `{"id": "x", "azimuth_deg": "auto", "azimuth_range": [95, 265], "use": "holdout"}`，程序在范围内搜索与其余视图外壳最吻合的角度。
这是估计值；最优值落在范围边界时（`hit_range_boundary`）说明范围给错了。注意正对面的两个正交视图轮廓互为镜像，不提供新的形状信息，也不能当作"未观测角度"的留出视图。

实测：两根竖条的合成例子，不分层得到 4 根柱子，分层后 2 根。一张真实设定表（正 + 侧，身体 / 双马尾 / 飘带三层）：
外壳体素比不分层少 30%，拟合视图 IoU 0.855 → 0.948；没有留出视图，未观测角度只做了目视检查。

## 颜色

默认会把参考图**投影**到细化网格的顶点上（`COLORIZE`，环境变量 `CHARRECON_COLOR=0` 可关闭），输出 `refined_color.ply`、
`model_color.glb`，查看器多一个"细化模型（上色）"标签。这是投影贴色，不是可微渲染拟合：每个顶点取它在各参考图里的像素，
按法线朝向相机的程度加权，被挡住的视图不参与。颜色存在顶点上，分辨率取决于顶点密度；`COLOR_SUBDIVIDE` 控制取色前细分几次（默认 1）。
参考图里画上去的阴影和线条会原样带到模型上。

没有任何视图正对着看到的面是**填充**，不是观测，`metrics.json` 的 `color.filled_fraction` 给出这部分顶点的比例。`COLOR_FILL` 选择填法：
`"diffuse"`（默认）沿网格表面把附近已上色的颜色延伸过去；`"project"` 把最正对的那张图穿透过去（只有正面图时，脸会印到后脑勺上）。

**线稿的描边**：轮廓处的像素是黑色描边。取色前会把前景向内收缩（图高的 0.6%，至少 2 像素），填充的起点只用足够正对相机的顶点，
并且先用灰度闭运算抹掉细的暗线，否则贴着轮廓的描边色会被延伸到整片没看到的区域（表现为后脑勺或腿侧一大块黑）。

**左右对称**（`color.mirror`，默认开）：某个方向 60° 内没有真实视图时，用对侧视图的镜像上色，例如只有左侧面图时右侧用它的镜像。
这是假设不是观测，`metrics.json` 的 `color.mirrored_fraction` 给出这部分顶点的比例；角色左右不对称时请关掉。

**只用来取颜色的视图**：有些图不能参与形状重建（例如没画头的背面服装图，或另一套服装里只有头部可用），可以只拿来上色：

```python
SHEET_VIEWS = [None, {"id": "back_body", "azimuth_deg": 180, "use": "color", "align_to": "front"}, "front", "side", ...,
               {"id": "back_head", "azimuth_deg": 180, "use": "color", "color_rows": [0, 105]}, ...]
```

`use: "color"` 的视图不进外壳、不参与拟合和评估；`align_to` 让局部图沿用另一个视图的缩放并按脚底对齐（否则会按自己的包围盒高度归一化）；
`color_rows` 只取图片里这几行像素的颜色。图片模式的 `IMAGES` 字典里同样可以写；手写清单时放在顶层的 `"color_views"` 里，格式同 `views`。
各图是分开画的，对齐只靠脚底和统一比例，会有几个像素的错位。

## 线条先验（只允许在深色线条处出现深度不连续）

二次元画稿里，前后遮挡的边界通常描了线。配置里的 `line_prior` 把这一点变成细化阶段的一项损失：

```json
"line_prior": {"enabled": "auto", "weight": 0.5, "tau_px": 3.0, "stride": 1, "width_frac": 0.008, "min_contrast": 0.12}
```

**先检验，再启用。** 图片/设定表模式每次都会做线稿检验（`line_check.png`，`metrics.json` 的 `line_check`）：

| 指标 | 含义 | 通过条件 |
|---|---|---|
| `line_width_px` | 线条平均宽度 | ≥ 1.5 px |
| `line_contrast_median` | 线条比周围暗多少（0~1） | ≥ 0.2 |
| `outline_coverage` | 外轮廓有多大比例描了线 | ≥ 0.8 |
| `leak_fraction` | 线条围出的区域里，把线加粗 1 px 就会裂开的面积比例（= 线有缺口） | ≤ 0.15 |
| `impure_fraction` | 区域内混了多种颜色的面积比例（= 线没把不同部分隔开，或不是平涂） | ≤ 0.25 |

这些阈值是经验值。`enabled: "auto"` 只在检验通过的视图上启用；`true` 强制启用并在 `warnings` 里记一笔；
`false`（默认）只检验不启用。线条检测取的是"暗且细"的结构（灰度闭运算 − 原图），深蓝、深灰的描线也算，
`width_frac`（线宽上限占图高的比例）和 `min_contrast` 可调。

**损失。** 对每个拟合视图，从前景像素沿固定视线求交得到深度；相邻两像素之间如果没有线条，
深度差超过 `tau_px` 个像素对应的世界长度（约 72° 以上的陡坡）就按超出量受罚。梯度把断开的两片表面沿视线互相拉近。
`metrics.json` 的 `line_prior` 记录细化前后的跳变比例。自检 `charrecon.depth_line_selftest`（启用时自动运行）
验证：无线的台阶有损失且自动微分与差分梯度一致、有线的台阶损失为 0、普通斜面损失为 0。

局限：只约束拟合视图里看得见的表面；细化位移上限（`max_displacement_voxels`）之内才能拉动，
大的台阶要靠分层外壳解决；线条有缺口时会把真实的台阶压平，所以默认关闭。

## 只给图片就运行（`DATA="images"`）

不想写清单时，把每个视图的图片路径填进配置文件的 `images`，并把 `data` 改成 `"images"`：

```python
DATA = "images"
IMAGES = {
    "front": "my_character/front.png",
    "side":  "my_character/side.png",      # side = 看到角色左侧；看右侧用 side_right
    "back":  "my_character/back.png",
    "oblique45": {"path": "my_character/45.png", "azimuth_deg": 45, "use": "holdout"},   # 可选
}
```

程序会自动：用透明通道、或"与图像边界连通的纯色背景"得到遮罩 → 按遮罩包围盒把各图缩放到同一身高并对齐 →
斜视图与其余视图的外壳做水平配准 → 写出 `input_images/scene.json`。无界面执行时可以把这个字典存成 JSON 文件：

```bash
CHARRECON_DATA=images CHARRECON_IMAGES=my_character/images.json jupyter nbconvert --to notebook --execute character_reconstruction.ipynb --output my_character.executed.ipynb
```

要求与限制：

* 各图是**同一姿势的正交视图**，角色完整不被裁切；至少要有 正面或背面 + 侧面。
* 背景须透明或纯色（容差 `BG_TOLERANCE`）。渐变、有纹理、带投影的背景抠不干净，给该视图加 `"mask": "手工遮罩.png"`。
* 只重建整体外形。配饰、部件遮罩、关键点要在生成的 `scene.json` 里手工补充，再改用 `DATA="user"`。
* Notebook 2.1 节会显示实际得到的遮罩，**请先看一眼再相信结果**。

实测：把合成样例的四张图分别缩放、平移并贴到白色 / 米色 / 透明 / 深色背景上再输入，quick 配置下
拟合视图 IoU 0.893 → 0.947，留出 45° 视图 0.865 → 0.887。没有用真实手绘设定图测过。

## 交互式 3D 查看器

每次运行都会写出 `viewer.html`：一个自包含的网页（three.js 已内嵌，不联网），用浏览器直接打开即可。
左键拖动旋转、滚轮缩放、右键拖动平移，顶部按钮在 细化模型 / 粗模 / 严格外壳 之间切换，侧栏显示顶点数、面数和指标。
Notebook 第 6.0 节也会内嵌显示细化模型（Jupyter 和 Colab 都可以）。`examples/viewer.sample.html` 是合成样例的查看器，可以先打开看效果。
其他软件（Blender 等）请导入 `model.glb` 或 `refined.ply`。

## CoNR 对比实验（视角数量 × 两种可微渲染）

`conr_experiment.ipynb`（为 Colab 写的，自带克隆仓库和安装依赖）在 [CoNR 数据集](https://github.com/P2Oileen/CoNR_Dataset)
的 MMD 角色模型上回答两个问题：**要几个视角才不出现多余的"幻影"几何**，以及 **Mitsuba（光线追踪）与 nvdiffrast（光栅化）哪个拟合得更好、更快**。

| 文件 | 内容 |
|---|---|
| `conr_experiment.ipynb` | 只调用函数：`configure → preflight → prepare_data → run → summarize → pack_results` |
| `configs/conr_experiment.json` | 角色数量、视角组、留出视角、两种方法的参数 |
| `conr_experiment.py` | 实验编排、指标、汇总图表；每个算例单独落盘，可断点续跑 |
| `conr_data.py` | 下载分卷、只解出模型文件、PMX/PMD 读取、筛选"站姿干净、无披风长裙"的角色、CPU 轮廓光栅化 |
| `raster_fit.py` | nvdiffrast 版轮廓拟合（与 Mitsuba 版同样的损失、阶段、Large Steps 参数化和位移上限） |

流程：读入模型并归一化 → 用 CPU 光栅化生成各角度的真值遮罩 → 每个视角组做可视外壳和粗模 → 两种方法各自细化 →
在**留出视角**上算 IoU，并对真值外表面点云算 Chamfer 距离、幻影比例（重建表面离真值超过身高 3% 的部分）。
真值遮罩和所有评估都用同一个 CPU 光栅化器，不偏向任何一种被比较的渲染器。

也可以不用 Notebook：`python conr_experiment.py configs/conr_experiment.json`。

注意：
- 数据集仅供研究使用，各模型有自己的使用条款；**不要把模型文件或渲染图提交到公开仓库**（`data/`、`outputs/` 都不要提交）。
- `raster_fit.py` 需要 NVIDIA GPU，在没有 GPU 的环境里写成；其余部分（数据、外壳、Mitsuba 拟合、指标、汇总）在 CPU 上用真实模型跑通过。
  `preflight()` 会先自检 nvdiffrast 的成像方向和梯度，不通过会直接报错。
- Mitsuba 的 GPU 后端不可用时会回退到 CPU，并且只跑 `mitsuba.cpu_groups` 里的视角组。

## 准备自己的数据

1. 每个视图一张图。必需的几何输入是**轮廓遮罩**：同尺寸灰度 PNG（白 = 角色），或带透明通道的 PNG。
   不透明设定图需要手工把角色涂白、背景涂黑另存为遮罩。一张设定表上的多个视图先用 `charrecon.split_sheet()` 裁开。
2. 照 `examples/scene.example.json` 写清单，路径相对清单文件。坐标约定：右手系、Y 向上、+Z 是角色正面、
   +X 是角色自己的左手；`azimuth_deg` 0 = 正面、90 = 角色左侧、180 = 背面；像素原点在左上角，像素中心在 `i + 0.5`。
   没有物理尺寸就用归一化身高（脚底 y=0，头顶 y=1），`ortho_height = 图高(px) ÷ 每世界单位的像素数`。
3. 建议在所有视图上点同一套关键点（`foot_sole`、`head_top`、`shoulder_l/r` 等）：Notebook 2.2 节用它们检查左右、正背和比例。
4. 部件 / 配饰：`part_masks` 用三态灰度（白 = 看得见的部件，灰 = 被遮挡不确定，黑 = 不是）；
   配饰另给独立图遮罩、宽度（`real_width` 或 `width_rel_head`）、厚度、锚点。

## 产物（`outputs/<data>_<mode>/`）

`coarse.ply`（拟合起点）、`refined.ply`、`hull_strict.ply`（纯视觉外壳）、`coarse_body.ply` / `refined_body.ply`、
`accessory_<名>_local.ply`（局部坐标）与 `accessory_<名>_placed.ply`、`placement.json`（4×4 放置矩阵与锚点）、
`model.glb`（带 `body` / 配饰节点名）、`viewer.html`（交互式 3D 查看器）、`comparison.png`（参考 / 粗模 / 细化 / 重叠误差图）、`turntable.png`、
`loss_log.csv`（逐步损失分项）、`loss_curves.png`、`metrics.json`（版本、配置、各项检查、逐视图指标、假设与警告）。

## 已知限制

* 只有轮廓约束：所有给定视图都看不到的凹陷不会被重建；正 + 侧两方向的外壳会在斜角出现多余体积
  （Notebook 用可关闭的截面先验缓解，并如实报告留出视图指标）。多给一张斜视图作为 `fit` 最有效。
* 正交设定图用窄视场远距离透视相机求导（Mitsuba 的 projective sampling 只支持透视相机），偏差在 Notebook 第 3 节量化。
* 随机种子固定；但 LLVM 后端多线程累加的浮点顺序不固定，重复运行的指标会在约 1e-3 量级内波动。
* 第一版只输出静态网格和平涂色代理，不拟合贴图、描线、阴影或高光。
