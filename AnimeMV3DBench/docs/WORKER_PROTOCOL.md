# Worker 子进程协议（v1）

主环境（Notebook / `BenchmarkRunner`）不直接 import 任何第三方模型代码，
而是用**该模型独立环境的 Python 解释器**启动 `workers/*_worker.py`：

```bash
envs/<env>/bin/python workers/<x>_worker.py --input request.json --output response.json
```

Worker 只依赖：标准库 + 该模型自己的依赖 + `workers/_common.py`（纯标准库，torch 惰性导入）。
**Worker 不允许 import `animemv3d` 包**（主环境与模型环境的 Python/依赖版本不同）。

## 1. 基准（canonical）世界坐标系

- 右手系，**+Y 向上**，角色正面朝 **+Z**，X 为水平轴（角色自身左手在 +X）。
- 方位角 `azimuth_deg`：绕 +Y 旋转，`0°` 相机在 +Z（正面），`90°` 相机在 +X，`180°` 在 −Z（背面），`270°` 在 −X。
  相机位置 = `d * (sin(az)cos(el), sin(el), cos(az)cos(el))`，始终朝向原点，上方向 +Y。
- `c2w` 为 4×4 **OpenGL 相机约定**（相机 +X 向右、+Y 向上、**看向 −Z**），把相机坐标变到上述世界坐标。
- 默认 left/right 表示**相机位置（观察者视角）**：`left` 相机在 −X（az=270°，画面中角色面朝右），
  `right` 相机在 +X（az=90°）。可在 `configs/cameras.yaml` 切换成角色自身左右。
  **Worker 不要依赖视图名字推断方向，一律以 request 里每个视图的 `azimuth_deg` 为准。**
- 预处理后角色包围盒中心在原点、高度为 `1.0` 世界单位（Y∈[−0.5,0.5]）。

## 2. request.json

```jsonc
{
  "protocol_version": 1,
  "method": "trellis",              // Pipeline ID
  "stage": "run",                   // 可选：部分 worker 支持分阶段（如 "geometry" / "texture" / "normals" / "optimize"）
  "seed": 42,
  "device": "cuda",                 // "cuda" | "cpu"
  "low_vram": true,
  "generate_texture": true,
  "output_dir": "/abs/outputs/character_001/trellis/raw",   // worker 只往这里写文件
  "repo_dir": "/abs/third_party/TRELLIS",                   // 官方仓库（已固定 commit）
  "checkpoint_dir": "/abs/checkpoints/trellis",             // 权重缓存目录（也会被设为 HF_HOME）
  "views": [
    {
      "name": "front",
      "image": "/abs/.../input/front.png",   // 预处理后的 RGBA PNG，正方形画布，alpha 为前景
      "mask": "/abs/.../input/front_mask.png", // 8-bit 单通道前景 mask
      "azimuth_deg": 0.0,
      "elevation_deg": 0.0,
      "camera": {
        "type": "orthographic",       // "orthographic" | "perspective"
        "width": 1024, "height": 1024,
        "c2w": [[...4x4...]],         // OpenGL 相机约定，canonical 世界
        "ortho_scale": 1.1765,        // 正交：画面**高度**对应的世界长度（宽度 = ortho_scale * width/height）
        "fov_y_deg": null,            // 透视：垂直视场角
        "distance": 2.5,              // 相机到原点距离
        "K": [[fx,0,cx],[0,fy,cy],[0,0,1]]  // 像素单位；正交时 fx,fy 为 px / 世界单位
      }
    }
    // back / left / right ...（缺失的视图不会出现在列表中）
  ],
  "params": { /* 来自 configs/<method>.yaml 的 params，全部是该模型的推理参数 */ },
  "extra": { /* 阶段间传递的路径，例如 {"mesh_path": "..."} */ }
}
```

## 3. response.json

```jsonc
{
  "protocol_version": 1,
  "status": "success",              // "success" | "failed" | "unsupported"
  "error_message": null,            // failed/unsupported 时必须给出具体原因
  "traceback": null,
  "raw_mesh_path": "/abs/.../raw/mesh_raw.glb",       // 模型原始几何（未贴图、未后处理）
  "textured_mesh_path": "/abs/.../raw/textured.glb", // 官方纹理结果（native_texture）
  "gaussian_path": null,                              // 原始 Gaussian PLY（如有）
  "extra_files": {"key": "/abs/path"},                // 其余原始产物（后处理前网格、官方渲染视频、法线图等）
  "raw_to_canonical": [[...4x4...]],  // 把模型输出坐标旋转到 canonical 朝向的矩阵（只含旋转/翻转；缩放和居中由主环境做）
  "timings": {"model_load": 0.0, "preprocess": 0.0, "geometry": 0.0, "texture": 0.0, "postprocess": 0.0, "total": 0.0},
  "peak_vram_allocated_mb": 0.0,    // torch.cuda.max_memory_allocated
  "peak_vram_reserved_mb": 0.0,     // torch.cuda.max_memory_reserved
  "gpu_name": "NVIDIA ...",
  "metadata": {
    "camera_model_used": "perspective_approx",  // 模型实际使用的相机模型（不能把透视近似写成严格正交）
    "view_mapping": {"front": "front", "...": "..."}, // 基准视图 → 模型输入槽位
    "official_entry": "example_multi_image.py::run_multi_image",
    "notes": []
  }
}
```

规则：

1. **任何情况下都要写出 response.json**（用 `_common.run_worker(main)` 包装即可，异常会被转成 `failed`）。
2. 输入不满足模型要求（例如 LGM 只有 3 个视图）时返回 `unsupported`，**禁止复制/伪造视图**。
3. 阶段进度用 `_common.stage("geometry")` 打印 `[[STAGE]] geometry` 到 stdout，主进程据此显示实时状态。
4. 计时用 `_common.Timer`（内部做 `torch.cuda.synchronize()`），首次加载模型和纯推理分开计。
5. 结束前 `_common.release_cuda()`；进程退出后显存由操作系统回收。
6. 固定随机种子：`_common.seed_everything(seed)`。
7. 不得联网更新第三方仓库；权重只从 `checkpoint_dir`（HF 缓存）读取，缺失时可按需下载。

## 4. 配置文件 schema

`configs/<method>.yaml`：

```yaml
method: trellis
display_name: TRELLIS
env: trellis                     # environments/<env>.yaml
worker: workers/trellis_worker.py
requires_cuda: true
repo:
  url: https://github.com/microsoft/TRELLIS
  commit: <已测试的 commit>
  dir: third_party/TRELLIS
weights:
  - hf_repo: microsoft/TRELLIS-image-large
    revision: <commit sha 或 main>
    allow_patterns: null         # 可选，只下载需要的文件
supported_views: {min: 1, max: 4, required: [front]}
params: {...}                    # 推理参数，全部进入缓存哈希
```

`environments/<env>.yaml`（本项目自定义的中立格式，`scripts/setup.py` 用 conda 或 uv/venv 创建到 `envs/<env>/`）：

```yaml
name: trellis
python: "3.10"
torch:
  version: "2.4.0"
  torchvision: "0.19.0"
  cuda: "cu118"                  # 用于拼 --index-url https://download.pytorch.org/whl/<cuda>
pip:                             # 普通 pip 依赖（固定版本）
  - pillow==10.4.0
pip_extra:                       # 需要特殊参数的安装步骤，按顺序执行；{python} {repo} {env} 会被替换
  - "{python} -m pip install xformers==0.0.27.post2 --index-url https://download.pytorch.org/whl/cu118"
post_install: []                 # 编译扩展等 shell 命令
system_packages: []              # 需要用户自行 apt 安装的系统依赖（只提示，不自动执行）
notes: |
  中文说明：依赖来源（官方 setup.sh / requirements.txt 的哪几行）、已知坑。
```
