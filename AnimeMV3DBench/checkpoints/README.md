# checkpoints/

官方预训练权重的本地缓存（不进入版本库）。布局为 HuggingFace 缓存格式：

```
checkpoints/<method>/hf_home/hub/models--<org>--<name>/snapshots/<revision>/...
checkpoints/<method>/torch_home/...        # 个别模型通过 torch.hub 下载的辅助权重（如 DINOv2）
```

- 下载：`python scripts/download_weights.py --method <名称|all>`（`--dry-run` 只列出体积）；不提前下载时，首次运行会按需下载。
- worker 运行时把 `HF_HOME` / `TORCH_HOME` 指到这里，因此下载一次后可以离线复用。
- `normal_remesh` 与 `generative_refine` 共用 `checkpoints/stablenormal/`。
- 仓库名与固定 revision 写在 `configs/<method>.yaml` 的 `weights` 列表里；框架不会删除这里的任何文件。

| 方法 | 权重 | 约需磁盘 |
|---|---|---|
| `pixal3d_mv` | `TencentARC/Pixal3D`、`camenduru/dinov3-vitl16-pretrain-lvd1689m` | 23.5 GB |
| `hunyuan3d_2mv` | `tencent/Hunyuan3D-2mv`、`tencent/Hunyuan3D-2`（纹理） | 18.2 GB |
| `trellis` | `microsoft/TRELLIS-image-large`（另有 torch.hub 的 DINOv2 约 1.2 GB） | 2.8 GB |
| `instantmesh` | `TencentARC/InstantMesh`（instant_mesh_large.ckpt）、`facebook/dino-vitb16` | 1.7 GB |
| `lgm` | `ashawkey/LGM`（model_fp16_fixrot.safetensors） | 0.8 GB |
| `normal_remesh` / `generative_refine` | `Stable-X/yoso-normal-v0-3`（turbo）；可选 `Stable-X/stable-normal-v0-1` | 3.1 GB（+4.1 GB） |

体积为 2026-12-29 通过 HuggingFace API 按 `allow_patterns` 统计的结果。
