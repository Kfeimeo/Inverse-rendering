# continuous-remeshing 与 nvdiffrast API 调研（stage = `optimize` 的依据）

本文只做 API 调研，供 `workers/normal_optimize.py` 的实现者照抄；不包含优化实现本身。

- continuous-remeshing：<https://github.com/Profactor/continuous-remeshing>，固定 commit
  `2e556421a6096701519c4f106d4af1f0588e19dd`（2022-10-28），目录 `third_party/continuous-remeshing`（下文简写 **CR**）
- nvdiffrast：<https://github.com/NVlabs/nvdiffrast>，固定 commit
  `253ac4fcea7de5f396371124af597e6cc957bfae`，版本 **0.4.0**（`pyproject.toml:11`），目录 `third_party/nvdiffrast`（下文简写 **NVDR**）

> **验证状态**：本机没有 GPU、没有安装 torch / torch_scatter / nvdiffrast。以下结论全部来自**阅读源码**；
> “能否在 CPU 上运行”等运行期结论均标注为未验证。第 5 节示例只通过了语法检查，其中的投影/法线变换公式用 numpy 做过数值核对。

---

## 1. continuous-remeshing

### 1.1 依赖与许可证

| 项 | 内容 | 依据 |
|---|---|---|
| 许可证 | MIT，Copyright (c) 2022 Profactor GmbH | `CR/LICENSE` |
| 核心依赖 | `torch`、**`torch_scatter`** | `CR/README.md:6`；`core/opt.py:3-4`、`core/remesh.py:1-3` |
| 示例依赖 | `nvdiffrast`、`imageio`、`tqdm`；另外 `util/func.py:6-7` import `trimesh`、`imageio`，`util/render.py:1` import `matplotlib` | `CR/README.md:7` |
| 可选 | `open3d`（`util/view.py`）、`igl`（`util/igl.py`）、`pyremesh`（`paper/optimize.py:15`，仅对比方法） | `CR/README.md:8-9` |
| Python | ≥ 3.9（源码用了 `tuple[torch.Tensor, ...]` 内置泛型注解，如 `core/opt.py:181`、`core/remesh.py:8`） | |
| 安装方式 | **不是 pip 包**（没有 setup.py / pyproject）。用法是把仓库根目录加进 `sys.path` 后 `from core.opt import MeshOptimizer` | `example.py:1-4` |
| 入口 | 仓库里**没有 notebook**；官方起点是 `example.py`（`README.md:12`），完整实验循环在 `paper/optimize.py` | |

`torch_scatter` 被用到的 3 处：`scatter_mean`（`core/opt.py:137`）、`scatter_max`（`core/remesh.py:217`、`:335`）。
PyPI 上只有源码包，预编译 wheel 在 `https://data.pyg.org/whl/torch-<ver>+<cuda>.html`（见 `environments/normal.yaml`）。

### 1.2 `MeshOptimizer`（`core/opt.py:60-190`）

构造函数（`core/opt.py:63-78`），**全部真实参数与默认值**：

```python
MeshOptimizer(
    vertices: torch.Tensor,        # V,3
    faces: torch.Tensor,           # F,3
    lr=0.3,                        # 学习率（相对量：每步位移 = lr * velocity * 局部参考边长，:169-170）
    betas=(0.8, 0.8, 0),           # betas[0:2] 同 Adam；betas[2] 用于对相对速度 nu 做时间平滑
    gammas=(0, 0, 0),              # 对 m1、m2、nu 的可选空间平滑，0~1
    nu_ref=0.3,                    # 边长控制器的参考速度
    edge_len_lims=(.01, .15),      # 参考边长的下限/上限（世界单位）
    edge_len_tol=.5,               # split / collapse 的边长容差
    gain=.2,                       # 边长控制器增益
    laplacian_weight=.02,          # 拉普拉斯平滑/正则权重（直接加到梯度上，:148-149）
    ramp=1,                        # 学习率预热，实际宽度 ramp/(1-betas[0])
    grad_lim=10.,                  # 梯度裁剪到 m1.abs()*grad_lim
    remesh_interval=1,             # 更新参考边长的间隔（步）
    local_edgelen=True,            # False 时使用全局标量参考边长
)
```

方法与属性：

| 成员 | 位置 | 签名 / 返回 | 说明 |
|---|---|---|---|
| `vertices`（属性） | `:104-106` | `Tensor [V,3]`，`requires_grad=True` | 是内部 `_vertices_etc[:, :3]` 的视图，**渲染/求损失必须用它** |
| `faces`（属性） | `:108-110` | `Tensor [F,3]` | |
| `zero_grad()` | `:122-123` | 无返回 | `self._vertices.grad = None` |
| `step()` | `:125-179` | **无参数、无返回**，`@torch.no_grad()` | 读取 `self._vertices.grad`（`:149`，为 `None` 会报错），做拉普拉斯项、梯度裁剪、动量更新、原地移动顶点、更新参考边长 |
| `remesh(flip: bool = True)` | `:181-190` | 返回 `(vertices, faces)` 元组 | 调模块级 `remesh()`（`:8-49`）做 collapse → split → pack →（可选）flip；之后重新切分内部状态并 `requires_grad_()` |

模块级函数 `remesh(vertices_etc, faces, min_edgelen, max_edgelen, flip, max_vertices=1e6)`（`core/opt.py:8-15`）：
`max_vertices` 只能在这里改，`MeshOptimizer.remesh` 没有透传（`:185`）。

**对张量 dtype / device 的要求（由源码推出）**

- `vertices`：`[V,3]`，浮点；内部状态固定为 `torch.zeros([V,9], device=vertices.device)`（`:98`，即默认 float32），
  构造时 `copy_` 进去（`:100`），所以传 float32 最稳妥。构造后请改用 `opt.vertices`（`example.py:28-29`）。
- `faces`：`[F,3]`，必须是 **`torch.long`（int64）**，且与 vertices 在同一设备：
  它被用作索引（`core/remesh.py:84`）、作为 `scatter_add_` 的 index（`:103`）、并与 long 类型的哑元面拼接（`:12`）。
  送进 nvdiffrast 前再转 int32（官方渲染器的做法：`util/render.py:35`）。
- `remesh()` **返回新张量**：顶点数/面数都会变，旧的 `vertices` / `faces` 引用作废，每次都要接住返回值（`example.py:43`）。
- 返回的 `vertices` 带 `requires_grad=True`，导出前要 `.detach()`。
- 网格应是共享顶点索引的流形三角网格（边/邻接关系全靠顶点索引推导，`core/remesh.py:23-61`）；
  `MeshOptimizer.remesh` 调 `flip_edges(..., with_border=False)`（`core/opt.py:47`），即不对开放边界做特殊处理。
- 网格完全塌缩时顶点数可能变为 0（`paper/optimize.py:194-195` 专门检查了 `vertices.shape[0]==0`）。

**尺度相关的默认值**：官方示例把目标网格归一化到单位球（`util/func.py:125-131`，`example.py:20`），
初始球半径 0.5（`example.py:26`），`edge_len_lims=(.01, .15)` 是在这个尺度下取的。
本项目 canonical 空间里角色高度为 1.0（半径约 0.5），如需更细的细节应相应减小下限
（例如 1024 像素、`ortho_scale≈1.18` 时 1 像素 ≈ 0.00115 世界单位）。具体取值属于实验参数，需实测。

**可复现性提示**：`calc_face_collapses` 用 `torch.randint` 随机选边（`core/remesh.py:274-279`），
`collapse_edges` / `flip_edges` 里的 `sort(stable=False)`（`:211`、`:331`）在并列时顺序不保证。
固定随机种子是必要的，但 GPU 上是否逐位可复现**未验证**。

### 1.3 官方优化循环（`example.py:28-43`，省略了 `:30`、`:40-41` 的快照代码，其余原样）

```python
opt = MeshOptimizer(vertices,faces)
vertices = opt.vertices
for i in tqdm(range(steps)):
    opt.zero_grad()
    normals = calc_vertex_normals(vertices,faces)
    images = renderer.render(vertices,normals,faces)
    loss = (images-target_images).abs().mean()
    loss.backward()
    opt.step()
    vertices,faces = opt.remesh()
```

`paper/optimize.py:89-92` 展示了把全部超参传给 `MeshOptimizer` 的写法；论文实验的默认值是
`lr=0.5, laplacian_weight=.1, ramp=3.`（`paper/optimize.py:43-45`），与类默认值（0.3 / .02 / 1）不同。

### 1.4 `core/remesh.py` 中常用的辅助函数

| 函数 | 位置 | 说明 |
|---|---|---|
| `calc_vertex_normals(vertices, faces, face_normals=None)` | `:91-105` | 面积加权、已归一化的顶点法线 `[V,3]`，与 vertices 处于同一坐标系（世界空间） |
| `calc_face_normals(vertices, faces, normalize=False)` | `:72-89` | 面法线；顶点逆时针为正面（`:78-83` 注释） |
| `calc_edges(faces, with_edge_to_face=False)` | `:23-61` | 唯一边 `[E,2]` 与 `face_to_edge [F,3]` |
| `calc_edge_length(vertices, edges)` | `:63-70` | |

### 1.5 `util/render.py` 的 `NormalsRenderer`（`:13-44`）

| 问题 | 结论 | 依据 |
|---|---|---|
| 构造 | `NormalsRenderer(mv, proj, image_size)`；`self._mvp = proj @ mv` | `:17-26` |
| MVP 约定 | 列向量约定的 4×4 矩阵，使用时写成行向量右乘转置：`vertices_clip = vert_hom @ self._mvp.transpose(-2,-1)` → `[C,V,4]` | `:36-37` |
| 投影矩阵 | OpenGL 风格透视截锥体；`p[3,2] = -1`（相机看向 −Z）；默认 `flip_y=True` 把 `p[1,1]` 取负，使输出图像行序为自上而下 | `util/func.py:160-175` |
| 视图矩阵 | `mv = T(0,0,-distance) @ R`（世界→相机）；`make_star_cameras(az_count, pol_count, distance=10., r=None, image_size=[512,512], device='cuda')` 返回 `(mv [C,4,4], proj [4,4])` | `util/func.py:177-203` |
| 输出法线所在空间 | **取决于传入的 normals，渲染器不做任何旋转**：颜色 = `(normals+1)/2` 直接插值。官方示例传入的是 `calc_vertex_normals(vertices, faces)`，所以是**世界（物体）空间法线**，不是相机空间 | `:39-40`；`example.py:34-35` |
| 输出 | `[C,H,W,4]`：RGB = `(n+1)/2`，A = `clamp(rast[..., -1:], max=1)`（覆盖率） | `:41-42` |
| 是否调用 `dr.antialias` | **是**，对 4 通道图整体做抗锯齿 | `:43` |
| `rasterize` 参数 | `resolution=self._image_size, grad_db=False` | `:38` |
| 光栅化上下文 | `dr.RasterizeGLContext()`；在 nvdiffrast 0.4.0 中它只是转调 CUDA 光栅化器的弃用壳（会有 `DeprecationWarning`） | `:25`；`NVDR/nvdiffrast/torch/ops.py:550-553` |
| 硬编码设备 | `_warmup` 里 `torch.tensor(..., device='cuda')`，不可配置 | `:5-11` |

对本项目的含义：我们需要“**相机空间**法线 + **正交**相机”，官方 `NormalsRenderer` 两点都不满足，
且顶层 `from matplotlib import image` 是无用依赖。建议按第 5 节自己写渲染函数，只从 CR 引入 `core/`。

### 1.6 能否原样在 CPU 上运行

| 部分 | 是否硬编码 cuda | 结论 |
|---|---|---|
| `core/opt.py` | 否。所有新张量都用 `device=vertices.device` / `min_edgelen.device`（`:20`、`:98`） | 理论上可在 CPU 运行（需 CPU 版 torch_scatter）— **未验证** |
| `core/remesh.py` | 否。全部使用 `vertices.device` / `faces.device`（如 `:11-12`、`:57-58`、`:102`、`:132`、`:139`、`:214`、`:301`） | 同上 — **未验证** |
| `util/func.py` | 仅默认参数：`load_obj(device='cuda')`（`:35`）、`make_star_cameras(device='cuda')`（`:177`）、`make_sphere(device='cuda')`（`:205`），可传参覆盖 | 可用 |
| `util/render.py` | **是**（`_warmup`，`:8`），且依赖 nvdiffrast | 不能在 CPU 运行 |
| `core/tests/*.py` | 是（`device='cuda'` 写死，如 `test_calc_normals.py:8`） | 官方单测只能在 GPU 上跑 |

CPU 路径上值得在第一次运行时留意的写法（都没有实测）：

- `core/remesh.py:133`：对 **bool** 张量调用 `scatter_(..., value=True, reduce='add')`；
- `core/remesh.py:352-354`：`torch.cross` 没有指定 `dim`（新版 PyTorch 会给弃用警告；当参与的张量第一维恰好等于 3 时
  旧语义会选错维度，这是上游潜在缺陷，不是 CPU 特有）；
- `util/func.py:47-56`：`np.long` 在 numpy 1.24–1.26 中不存在，`load_obj` 在本环境（numpy 1.26.4）会抛
  `AttributeError` — 读网格请用 trimesh；
- `util/func.py:144,150`：`torch.sparse.FloatTensor` 为已弃用 API（只在 `laplacian()` 里，`MeshOptimizer` 不用它）。

结论：**remesh 核心（`core/`）没有 CUDA 硬依赖；但整个“渲染 → 损失 → 优化”回路需要 nvdiffrast，因此 `optimize` 阶段实际上需要 CUDA。**
无 GPU 时最多只能对 `MeshOptimizer.step()/remesh()` 做不含渲染的单元测试（例如用解析损失把球拉向椭球）。

---

## 2. nvdiffrast 0.4.0

### 2.1 安装（0.4 起方式改变）

| | ≤ 0.3.x | 0.4.0（当前固定版本） |
|---|---|---|
| 安装 | `pip install .`（纯 Python 包） | `pip install setuptools wheel ninja` 后 `pip install . --no-build-isolation`（`README.md:11-15`） |
| 编译时机 | 首次调用时即时编译插件 | **pip install 阶段**用 `torch.utils.cpp_extension.CUDAExtension` 编译 `_nvdiffrast_c`（`setup.py:14,25-55`） |
| 前置条件 | torch、编译器 | 已安装的 torch（因此必须 `--no-build-isolation`，`setup.py:15-23` 会在找不到 torch 时直接报错退出）、与 torch 匹配的 CUDA Toolkit（nvcc）、g++、ninja |
| 光栅化器 | OpenGL（EGL）或 CUDA | **只有 CUDA**；`RasterizeGLContext` 只是兼容壳 |

官方文档（`docs/index.html` 的 “Installation” 小节）给出的“推荐最低要求”：Linux 或 Windows、64 位 Python 3.9+、
**PyTorch 2.7+**、NVIDIA GPU 与驱动、**与 PyTorch 安装匹配的 CUDA toolkit**。
`environments/normal.yaml` 为了与 StableNormal 固定的 torch 2.2.0 保持一致而低于该推荐值，能否编译通过**未验证**
（备选方案写在该文件的 notes 里）。

其他要点：

- 默认只为本机 GPU 架构编译；跨机器使用时设 `TORCH_CUDA_ARCH_LIST`（`Dockerfile:20`；文档 “Install into Docker container”）。
- 没有系统级 CUDA Toolkit 时可装到用户目录并把 `bin` 加入 `PATH`，再设 `CXX=g++`（文档 “Custom install on Linux”）。
- 直接在 `third_party/nvdiffrast` 里 `pip install .` 会在该目录留下 `build/`、`*.egg-info`；
  建议用 `git+https://...@<commit>` 或 `git archive` 导出的副本安装（见 `environments/normal.yaml`）。
- 许可证：**NVIDIA Source Code License (1-Way Commercial)**，仅限非商业的研究或评估用途（`LICENSE.txt` 第 3.3 条）；
  再分发须附带该许可证全文并保留版权声明（第 3.1 条）。

### 2.2 Python API（`NVDR/nvdiffrast/torch/ops.py`）

导出列表（`nvdiffrast/torch/__init__.py:9-10`）：`RasterizeCudaContext, get_log_level, set_log_level, rasterize, DepthPeeler,
interpolate, texture, texture_construct_mip, antialias, antialias_construct_topology_hash, RasterizeGLContext`。

| API | 位置 | 签名 | 返回 |
|---|---|---|---|
| `RasterizeCudaContext` | `:47-68` | `RasterizeCudaContext(device=None)`；`device` 可为 `torch.device` / `'cuda:1'` / int，缺省为当前 CUDA 设备 | 上下文对象 |
| `RasterizeGLContext` | `:550-559`（弃用警告在 `:552`） | `RasterizeGLContext(output_db=True, mode='automatic', device=None)` — **已弃用**，内部直接 `super().__init__(device=device)` | 同上 |
| `rasterize` | `:93` 起 | `rasterize(glctx, pos, tri, resolution, ranges=None, grad_db=True)` | `(rast, rast_db)`，形状均为 `[N,H,W,4]` |
| `interpolate` | `:241` 起 | `interpolate(attr, rast, tri, rast_db=None, diff_attrs=None)` | `(out [N,H,W,A], out_da)`；不求像素微分时 `out_da` 形状为 `[N,H,W,0]` |
| `antialias` | `:489` 起 | `antialias(color, rast, pos, tri, topology_hash=None, pos_gradient_boost=1.0)` | 与 `color` 同形状的张量 |
| `antialias_construct_topology_hash` | `:529` 起 | `antialias_construct_topology_hash(tri)` | 可复用的拓扑哈希（三角形不变时才有意义；remesh 之后必须重建或不传） |
| `texture` | `:345` | `texture(tex, uv, uv_da=None, mip_level_bias=None, mip=None, filter_mode='auto', boundary_mode='wrap', max_mip_level=None)` | 采样结果 |
| `DepthPeeler` | `:141` 起（`rasterize_next_layer` 在 `:191`） | `DepthPeeler(glctx, pos, tri, resolution, ranges=None, grad_db=True)`，`with` 语句内调 `rasterize_next_layer()` | 逐层 `(rast, rast_db)` |

**`rasterize` 的输入约定**

- `pos`：**裁剪空间（clip space）齐次坐标**，即已乘过 MVP；`torch.float32`；
  形状 `[N,V,4]`（instanced 模式，一批 N 个视图共享拓扑）或 `[V,4]`（range 模式，需要 `ranges`）。
  视锥体是 `x/w, y/w, z/w ∈ [-1, 1]` 的立方体（`docs/index.html` “Rasterization” 小节；形状与 dtype 见 docstring `:102-104`）。
- `tri`：`[F,3]`，**`torch.int32`**（`:105`）。
- `resolution`：`(height, width)`（`:106`）。
- `ranges`：仅 range 模式，`[N,2]` int32，**必须在 CPU 上**（`:96-98,107-109`）。
- 所有张量必须 **contiguous 且位于 GPU**（C++ 侧检查：`csrc/torch/torch_rasterize.cpp:50-54`）；
  上下文与输入必须在同一块 GPU（`:57`）。
- `grad_db=False` 可省去重心坐标像素微分的梯度（CR 的做法）。

**`rast` 各通道含义**（`docs/index.html` “Rasterization” 小节；docstring `:113-117`；实现 `csrc/common/rasterize.cu:94`）

| 通道 | 含义 |
|---|---|
| 0, 1 | 重心坐标 `(u, v)`：三角形第 1 个顶点为 `(1,0)`，第 2 个为 `(0,1)`，第 3 个为 `(0,0)` |
| 2 | `z/w`（归一化深度，仅供 `antialias` 判断遮挡，不向顶点传梯度） |
| 3 | `triangle_id + 1`（float）；**没有三角形覆盖的像素四个通道全为 0** |

`rast_db`：`(du/dX, du/dY, dv/dX, dv/dY)`。

**其他语义**

- 坐标系遵循 OpenGL（文档 “Coordinate systems” 小节）：透视投影下视图空间 z 朝向观察者为正，
  而 `z/w` **离观察者越远越大**；图像内存顺序为**自下而上**（张量第 0 行是画面最底一行），
  与常规自上而下的图像数组对接时要垂直翻转一次（或像 CR 那样把投影矩阵的 y 取负）。
- 点采样光栅化、**不做背面剔除**（`csrc/torch/torch_rasterize.cpp:94` 注释 “No backface culling”）。
  所以翻转 y 导致的屏幕空间绕序改变不影响结果。
- 可见性/轮廓相关的梯度**只来自 `antialias`**（文档 “Rasterization” 末段）；
  `antialias` 依赖顶点索引判断轮廓边：同一顶点在不同三角形里必须用同一个索引，否则相邻边会被当成轮廓边（docstring `:495-501`）。
- `interpolate` 的 `attr` 形状 `[V,A]`（range 模式）或 `[N,V,A]`（instanced 模式），float32，沿 batch 维可广播（docstring `:248-251`）。
- 分辨率超过 2048 时内部自动分块（`csrc/common/cudaraster/impl/Constants.hpp:13`；`torch_rasterize.cpp:98-106`）；
  子三角形总数上限 2^24，超出会报 “subtriangle count overflow”（`Constants.hpp:30`；`torch_rasterize.cpp:123`）。

### 2.3 是否存在 CPU 路径

**不存在。** 依据：

- `rasterize` 的唯一实现是 `_nvdiffrast_c.rasterize_fwd_cuda`（`ops.py:78`）；`RasterizeCudaContext.__init__`
  直接调用 `torch.cuda.current_device()`（`ops.py:62-66`）。
- 所有算子的 docstring 都写明 “All input tensors must be contiguous and reside in GPU memory”
  （`ops.py:96-98`、`:244-245`、`:492-493`），C++ 侧用 `NVDR_CHECK_DEVICE` 强制
  （`torch_rasterize.cpp:50`、`torch_interpolate.cpp:53,60`）。
- 构建脚本只有一个 `CUDAExtension`，源文件含 `.cu`（`setup.py:27-52`），没有 nvcc 无法安装。
- 0.4.0 已无 OpenGL 光栅化器，所以也没有“无 CUDA 但有 EGL”的退路。

因此无 GPU 的机器上不要安装 nvdiffrast；`optimize` 阶段应在 `device != "cuda"` 时明确报错（`_common.require_cuda`）。

---

## 3. 与 `normal_worker` 输出的衔接

`stage=normals` 为每个视图保存 `<view>_normal_cam.npy`：`H×W×3` float32，**OpenGL 相机空间**
（+X 右、+Y 上、+Z 朝向相机），行序自上而下，背景为 0（详见 `docs/adapters/stablenormal.md`）。

- 协议里的 `c2w` 同为 OpenGL 相机约定，因此网格的世界空间顶点法线变到某视图相机空间是
  `n_cam = R_c2w^T · n_world`（行向量写法：`n_world @ c2w[:3,:3]`），无需再翻转任何轴。
- nvdiffrast 输出自下而上，渲染结果要 `.flip(1)`（对 `[C,H,W,·]` 翻转高度维）后再与 npy 逐像素比较。
- 预测法线是单目估计：只应在其有效区域（模长 > 0）内计算法线损失，轮廓损失用协议里的 `mask`。

---

## 4. 正交相机 → clip 矩阵

协议相机：`c2w`（OpenGL）、`ortho_scale` = 画面**高度**对应的世界长度。对应的 clip 变换：

```
w2c  = inverse(c2w)
half_h = ortho_scale / 2,  half_w = half_h * width / height
proj = [[1/half_w, 0,        0,             0            ],
        [0,        1/half_h, 0,             0            ],
        [0,        0,        -2/(far-near), -(far+near)/(far-near)],
        [0,        0,        0,             1            ]]
mvp  = proj @ w2c
```

相机看向 −Z：`z_cam = -near → z/w = -1`，`z_cam = -far → z/w = +1`（近处值小，符合 nvdiffrast 的深度约定）。
numpy 数值核对（相机距离 2.5、`ortho_scale=1.1765`）：正面相机下头顶 `(0,0.5,0)` 的 clip y = +0.85，
角色左手侧 `(+0.3,0,0)` 的 clip x = +0.51（画面右侧）；背面相机下同一点 clip x = −0.51；
世界法线 `+Z` 在正面相机空间为 `(0,0,1)`、在 az=90° 相机空间为 `(-1,0,0)`。与协议的坐标定义一致。

---

## 5. 可直接照抄的最小调用示例

> 只通过了 `py_compile`；**没有在 GPU 上运行过**。超参（步数、损失权重、`edge_len_lims`）是占位值。

```python
"""最小示例：用 continuous-remeshing 的 MeshOptimizer + nvdiffrast 做“法线图 + 轮廓”引导的网格优化。"""
import sys

import torch
import torch.nn.functional as F
import nvdiffrast.torch as dr

sys.path.insert(0, "third_party/continuous-remeshing")   # 不是 pip 包，靠 sys.path 导入
from core.opt import MeshOptimizer                         # core/opt.py:60
from core.remesh import calc_vertex_normals                # core/remesh.py:91


def ortho_mvp(c2w: torch.Tensor, ortho_scale: float, width: int, height: int,
              near: float = 0.1, far: float = 10.0) -> torch.Tensor:
    """协议里的正交相机（OpenGL 约定的 c2w，ortho_scale = 画面高度对应的世界长度）→ clip 矩阵 [4,4]。"""
    w2c = torch.linalg.inv(c2w)
    half_h = ortho_scale / 2.0
    half_w = half_h * width / height
    proj = torch.tensor([
        [1.0 / half_w, 0.0, 0.0, 0.0],
        [0.0, 1.0 / half_h, 0.0, 0.0],
        [0.0, 0.0, -2.0 / (far - near), -(far + near) / (far - near)],   # 相机看向 -Z；近处 z/w 小
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=torch.float32, device=c2w.device)
    return proj @ w2c


def render_normals(glctx, vertices, faces, mvp, c2w, hw):
    """返回 [C,H,W,4]：前 3 通道是 OpenGL 相机空间法线（背景为 0），第 4 通道是覆盖率（抗锯齿后的轮廓）。

    vertices [V,3] float32；faces [F,3] int64；mvp、c2w [C,4,4]；全部在同一块 GPU 上。
    """
    tri = faces.type(torch.int32)                                    # nvdiffrast 要 int32（util/render.py:35）
    vnormals = calc_vertex_normals(vertices, faces)                  # [V,3] 世界空间、已归一化
    ones = torch.ones(vertices.shape[0], 1, device=vertices.device)
    pos_clip = torch.cat([vertices, ones], dim=-1) @ mvp.transpose(-2, -1)   # [C,V,4]（util/render.py:36-37）
    rast, _ = dr.rasterize(glctx, pos_clip, tri, resolution=hw, grad_db=False)  # [C,H,W,4]=(u,v,z/w,tri_id+1)
    n_cam = (vnormals[None] @ c2w[:, :3, :3]).contiguous()           # 行向量右乘 R_c2w == R_c2w^T · n
    n_img, _ = dr.interpolate(n_cam, rast, tri)                      # [C,H,W,3]，未覆盖像素为 0
    alpha = torch.clamp(rast[..., 3:], max=1.0)                      # tri_id+1 > 0 → 1（util/render.py:41）
    n_img = F.normalize(n_img, dim=-1, eps=1e-6) * alpha             # 插值后重新归一化，背景保持 0
    out = torch.cat([n_img, alpha], dim=-1)
    out = dr.antialias(out, rast, pos_clip, tri)                     # 轮廓/遮挡梯度只来自这一步
    return out.flip(1)                                               # nvdiffrast 第 0 行是图像底部 → 翻成自上而下


def optimize(vertices, faces, mvp, c2w, target_normal, target_valid, target_mask,
             steps=300, mask_weight=1.0, edge_len_lims=(0.005, 0.075)):
    """target_normal [C,H,W,3]（normal_worker 的 *_normal_cam.npy）、target_valid/target_mask [C,H,W,1]。"""
    device = vertices.device
    glctx = dr.RasterizeCudaContext(device=device)                   # nvdiffrast/torch/ops.py:47
    opt = MeshOptimizer(vertices, faces, edge_len_lims=edge_len_lims)  # 其余参数用官方默认
    vertices = opt.vertices                                          # 必须换成优化器内部的叶子张量（example.py:29）
    hw = tuple(target_normal.shape[1:3])
    for _ in range(steps):
        opt.zero_grad()                                              # example.py:33
        pred = render_normals(glctx, vertices, faces, mvp, c2w, hw)
        loss_normal = ((pred[..., :3] - target_normal) * target_valid).abs().mean()
        loss_mask = (pred[..., 3:] - target_mask).abs().mean()
        loss = loss_normal + mask_weight * loss_mask
        loss.backward()                                              # example.py:37
        opt.step()                                                   # example.py:38
        vertices, faces = opt.remesh()                               # 拓扑已改变，必须用返回的新张量（example.py:43）
    return vertices.detach(), faces
```

实现时还需要自己决定并记录的事项（官方代码没有给出答案）：

1. 所有视图需要相同分辨率才能用 instanced 模式一次渲染；否则逐视图调用 `rasterize`。
2. 初始网格必须是共享顶点的流形网格（Visual Hull 的 marching cubes 输出通常满足；从 GLB 读入时要合并重复顶点）。
3. `far` 要大于相机到最远顶点的距离；`near/far` 只影响 `z/w` 的数值精度。
4. `MeshOptimizer` 不保留 UV / 顶点色：优化后的网格只有几何，纹理需要之后重新投影。
5. 优化结束后记录最终的顶点数/面数、步数、各项损失，写入 `response.metadata`；原始输入网格要另存一份（协议要求保留原始输出）。

---

## 6. 本项目的实现（`workers/normal_optimize.py`）

> 第 1–5 节是对官方代码的调研记录；本节描述最终落地的实现。它是把官方组件组合起来的**实验性基线**，不是任何论文的官方实现。

### 6.1 流程

```
输入视图 ──StableNormal（官方 torch.hub 入口）──▶ 各视图相机空间法线图 *_normal_cam.npy
输入 mask ──Visual Hull（normal_remesh）或生成模型结果（generative_refine）──▶ 初始网格（canonical 世界系）
初始网格 + 法线图 + mask ──官方 MeshOptimizer + 可微渲染──▶ 优化后的网格 ──▶ 统一纹理投影
```

### 6.2 损失

```
L_total = lambda_normal * L_normal + lambda_mask * L_silhouette + lambda_lap * L_laplacian + lambda_edge * L_edge
```

| 项 | 定义 | 说明 |
|---|---|---|
| `L_normal` | 各视图有效像素上 `1 − cos(n_render, n_pred)` 的均值，再对视图取平均 | 有效像素 = 渲染覆盖 ∩ 预测法线模长 > `normal_valid_threshold` ∩ 输入 mask；**背景与无效法线不参与**。`n_render` 是顶点法线重心插值后变到相机空间（`n_world @ c2w[:3,:3]`）。可选 `normal_facing_power` 按 `n_z^p` 给掠射角像素降权 |
| `L_silhouette`（`antialias`，nvdiffrast） | `mean(|alpha_antialiased − mask|)` | 轮廓梯度来自 `dr.antialias` |
| `L_silhouette`（`sdf`，CPU） | `ℓ/(H·W) · [Σ_{v∈渲染轮廓} |sdf(v)| + Σ_v relu(sdf(v))]` | `sdf` 是目标 mask 的有符号距离（像素，轮廓外为正），在顶点投影处双线性采样；`ℓ` = 轮廓像素数 / 轮廓顶点数。量纲与“mask L1 的像素均值”一致（两条轮廓之间的面积 / 总像素数） |
| `L_laplacian` | `mean ‖v_i − mean_{j∈N(i)} v_j‖² / mean_edge_len²` | 均匀拉普拉斯，按平均边长归一化 |
| `L_edge` | `mean (len_e / mean_len − 1)²` | 惩罚边长不均匀；不用 `mean(len²)` 是因为后者会整体收缩网格 |

权重全部在 YAML 的 `params.optimize` 里（`lambda_normal / lambda_mask / lambda_lap / lambda_edge`）。
注意官方 `MeshOptimizer` 内部还有自己的拉普拉斯平滑（`optimizer_laplacian_weight`，官方默认 0.02），与 `L_laplacian` 是两回事。

### 6.3 两个渲染后端

| | `nvdiffrast`（CUDA） | `cpu`（无 GPU 后备） |
|---|---|---|
| 可见性 | `dr.rasterize` | 项目自带的 numba 软件光栅化器（`src/animemv3d/rendering/rasterizer.py`，按文件路径加载） |
| 法线插值 | `dr.interpolate` | torch 里按重心坐标插值（对顶点可导） |
| 轮廓梯度 | `dr.antialias` | 上表的 SDF 形式 |
| 实测状态 | **未验证**（开发机没有 GPU） | 已在开发机 CPU 上实测（见 `IMPLEMENTATION_STATUS.md`） |

`backend: auto` 在有 CUDA 且 nvdiffrast 可用时选前者，否则选后者。两种后端的轮廓损失形式不同，
因此 **CPU 与 GPU 的结果不保证一致**；论文实验请固定用同一后端，并在结果里记录 `metadata.optimize.render_backend`。

### 6.4 重网格化

- 初始网格是封闭流形（每条边恰好两个面）时使用官方 `MeshOptimizer`：每步 `zero_grad → loss.backward → step → remesh`，与官方 `example.py` 的循环一致。
- 否则（常见于生成模型输出的非流形网格）在 `use_remeshing: auto` 下退化为固定拓扑的 `torch.optim.Adam`，并在 `metadata.optimize.use_remeshing` 中记录。
- 官方把初始参考边长设为 `edge_len_lims` 的上限（先粗后细，官方示例从球开始）。从 Visual Hull 或生成网格出发时这会先把细节坍缩掉；
  `init_ref_len` 可把初始参考边长设小（通过写官方对象的 `_ref_len`，属于适配层的非官方调整，会记录在 metadata 里）。
- 输入读取时只做“按位置合并重复顶点 + 去退化面”，不做简化。

### 6.5 产物

`raw/optimize/`：`mesh_init.ply`、`intermediate/mesh_XXXXX.ply`（每 `save_interval` 步）、`mesh_optimized.ply`、
`loss_curve.json / .png`（各项未加权损失、轮廓 IoU、面数随迭代的变化）、`compare_before_<view>.png / compare_after_<view>.png`
（渲染法线 | 目标法线 | 轮廓差异：红 = 多出、蓝 = 缺失）。主环境另外在 `refine/` 下生成优化前后的白模 / 法线 / 顶点位移热力图对比。
