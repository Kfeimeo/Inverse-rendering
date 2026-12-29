# third_party/

各模型的**官方开源仓库**克隆到这里（由 `python scripts/setup.py --method <名称>` 按 `configs/<method>.yaml` 中固定的 commit 获取）。
本目录的内容不进入版本库，本项目也不会修改这些仓库里的任何文件——适配逻辑全部在 `workers/` 与 `src/animemv3d/pipelines/` 中。

| 目录 | 来源 | 固定 commit | 用于 |
|---|---|---|---|
| `Pixal3D/` | https://github.com/TencentARC/Pixal3D | `f7cf38429b0bd264f1995f0f8743a88b1c728b94` | `pixal3d_mv` |
| `Hunyuan3D-2/` | https://github.com/Tencent-Hunyuan/Hunyuan3D-2 | `f8db63096c8282cb27354314d896feba5ba6ff8a` | `hunyuan3d_2mv` |
| `TRELLIS/` | https://github.com/microsoft/TRELLIS | `193e0502b5cb3eb5997ec457d5340e95d09b158e` | `trellis`（含 FlexiCubes 子模块，安装时初始化） |
| `InstantMesh/` | https://github.com/TencentARC/InstantMesh | `08822c52fdc399b93ea00e4fa9e596344ed52ccc` | `instantmesh` |
| `LGM/` | https://github.com/3DTopia/LGM | `fe8d12cff8c827df7bb77a3c8e8b37408cb6fe4c` | `lgm` |
| `StableNormal/` | https://github.com/Stable-X/StableNormal | `594b934630ab3bc71f35c77d14ec7feb98480cd0` | `normal_remesh`、`generative_refine` |
| `continuous-remeshing/` | https://github.com/Profactor/continuous-remeshing | `2e556421a6096701519c4f106d4af1f0588e19dd` | `normal_remesh`、`generative_refine` |
| `nvdiffrast/` | https://github.com/NVlabs/nvdiffrast | `253ac4fcea7de5f396371124af597e6cc957bfae` | 接口核对用的参考克隆（各环境通过 pip 从 git 安装） |
| `NOVA-3D-anime/` | https://github.com/skyiron/NOVA-3D-anime | `6a11f10226f78c4d371343501a71a8ba9e5b865c` | 仅用于核查（状态 blocked，不运行） |

许可证见项目根目录的 `LICENSES.md`。
