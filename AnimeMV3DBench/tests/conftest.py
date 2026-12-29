# -*- coding: utf-8 -*-
"""pytest 公共配置与 fixture。

要点
----
- 所有测试数据都由 ``animemv3d.utils.synthetic`` 程序化生成到 ``tmp_path_factory`` 下的临时目录，
  **合成角色只用于验证框架代码，绝不当作任何深度学习模型的输出**；
- 所有 Pipeline 的 ``output_root`` 都指向临时目录，绝不写进项目的 ``outputs/``
  （会话结束时有一个守卫 fixture 检查这一点）；
- ``--run-gpu``：运行标了 ``@pytest.mark.gpu`` 的真实模型冒烟测试（默认跳过）；
- ``--run-slow``：运行标了 ``@pytest.mark.slow`` 的慢测试（512³ Visual Hull、Notebook 执行；默认跳过）。
"""
from __future__ import annotations

import copy
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:          # 让 ``from helpers... import`` 在任何 import 模式下都可用
    sys.path.insert(0, str(TESTS_DIR))

# 测试样本统一用这个前缀，方便守卫 fixture 检查项目 outputs/ 没有被污染
SAMPLE_PREFIX = "pytest_"
DATASET_NAME = SAMPLE_PREFIX + "char_000"
DATASET_SIZE = 256          # 合成输入图的边长（像素）：小尺寸保证速度


# ----------------------------------------------------------------------------
# 命令行选项与标记
# ----------------------------------------------------------------------------
def pytest_addoption(parser):
    parser.addoption("--run-gpu", action="store_true", default=False,
                     help="运行需要 NVIDIA GPU 与模型权重的冒烟测试（@pytest.mark.gpu）")
    parser.addoption("--run-slow", action="store_true", default=False,
                     help="运行慢测试（@pytest.mark.slow：512³ Visual Hull、Notebook 执行等）")


def pytest_configure(config):
    # pyproject.toml 里已经声明过；这里再注册一次，保证单独拷贝 tests/ 时也不会有未知标记警告
    config.addinivalue_line("markers", "gpu: 需要 NVIDIA GPU 与模型权重的冒烟测试（默认跳过，--run-gpu 开启）")
    config.addinivalue_line("markers", "slow: 耗时较长的测试（默认跳过，--run-slow 开启）")


def pytest_collection_modifyitems(config, items):
    skip_gpu = pytest.mark.skip(reason="GPU 冒烟测试默认跳过：加 --run-gpu 才运行")
    skip_slow = pytest.mark.skip(reason="慢测试默认跳过：加 --run-slow 才运行")
    for item in items:
        if "gpu" in item.keywords and not config.getoption("--run-gpu"):
            item.add_marker(skip_gpu)
        if "slow" in item.keywords and not config.getoption("--run-slow"):
            item.add_marker(skip_slow)


# ----------------------------------------------------------------------------
# 小配置：调小画布 / 渲染 / 评测 / 贴图分辨率以加速
# ----------------------------------------------------------------------------
def make_small_config(output_root, **overrides: Any) -> Dict[str, Any]:
    """生成加速用的小配置。``output_root`` 必须是临时目录。"""
    from animemv3d.config import deep_merge

    cfg: Dict[str, Any] = {
        "output_root": str(output_root),
        "preprocess": {"canvas_size": 256},
        "render": {
            "resolution": 128, "supersample": 1,
            "turntable": True, "turntable_frames": 4, "turntable_fps": 4, "turntable_resolution": 96,
            "extra_elevations": [30.0], "extra_elevation_views": ["front"],
        },
        "texture_projection": {"texture_size": 256},
        "evaluation": {
            "resolution": 128, "supersample": 1, "n_points": 5000, "voxel_resolution": 48,
            "deep_metrics": [],          # 测试里不加载 LPIPS / CLIP / DINOv2（需要联网下载权重）
        },
        "worker": {"timeout_seconds": 180, "vram_poll_interval": 0.2},
    }
    return deep_merge(cfg, overrides)


def visual_hull_overrides(resolution: int = 64, **params: Any) -> Dict[str, Any]:
    """Visual Hull 的方法级覆盖（低体素分辨率）。"""
    return {"method_config": {"params": {"resolution": int(resolution), **params}}}


# ----------------------------------------------------------------------------
# 会话级 fixture
# ----------------------------------------------------------------------------
@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def main_python() -> Path:
    """主环境解释器（envs/main/bin/python）；不存在时退回当前解释器。"""
    p = PROJECT_ROOT / "envs" / "main" / "bin" / "python"
    return p if p.exists() else Path(sys.executable)


@pytest.fixture(scope="session", autouse=True)
def _guard_project_outputs():
    """守卫：测试绝不能把结果写进项目的 outputs/。"""
    out = PROJECT_ROOT / "outputs"
    before = {p.name for p in out.iterdir()} if out.exists() else set()
    yield
    after = {p.name for p in out.iterdir()} if out.exists() else set()
    leaked = sorted(n for n in after - before if n.startswith(SAMPLE_PREFIX))
    assert not leaked, f"测试把结果写进了项目 outputs/（应写到临时目录）: {leaked}"


@pytest.fixture(scope="session")
def dataset_root(tmp_path_factory) -> Path:
    """正交相机的小尺寸合成数据集：``<root>/inputs/<name>`` + ``<root>/ground_truth/<name>``。"""
    from animemv3d.utils.synthetic import generate_test_dataset

    root = tmp_path_factory.mktemp("animemv3d_dataset") / "data"
    generate_test_dataset(root / "inputs" / DATASET_NAME, root / "ground_truth" / DATASET_NAME,
                          variant=0, size=DATASET_SIZE)
    return root


@pytest.fixture(scope="session")
def dataset_inputs(dataset_root) -> Path:
    return dataset_root / "inputs" / DATASET_NAME


@pytest.fixture(scope="session")
def dataset_gt(dataset_root) -> Path:
    return dataset_root / "ground_truth" / DATASET_NAME


@pytest.fixture(scope="session")
def perspective_dataset_inputs(tmp_path_factory) -> Path:
    """透视相机渲染的合成数据集（cameras.json 里 camera_type=perspective）。"""
    from animemv3d.utils.synthetic import generate_test_dataset

    name = SAMPLE_PREFIX + "char_persp"
    root = tmp_path_factory.mktemp("animemv3d_dataset_persp") / "data"
    generate_test_dataset(root / "inputs" / name, root / "ground_truth" / name, variant=0,
                          size=DATASET_SIZE, camera_type="perspective")
    return root / "inputs" / name


@pytest.fixture(scope="session")
def test_mesh():
    """非对称合成测试角色（会话内共享，**只读**；需要修改时请用 ``.copy()`` / ``.transformed()``）。"""
    from animemv3d.utils.synthetic import make_test_character

    return make_test_character(0)


@pytest.fixture(scope="session")
def ortho_views(test_mesh):
    """测试角色的四视图正交渲染：``{name: (rgba uint8, Camera)}``。"""
    from helpers.common import render_four_views

    return render_four_views(test_mesh, "orthographic", 256)


@pytest.fixture(scope="session")
def persp_views(test_mesh):
    """测试角色的四视图透视渲染：``{name: (rgba uint8, Camera)}``。"""
    from helpers.common import render_four_views

    return render_four_views(test_mesh, "perspective", 256)


# ----------------------------------------------------------------------------
# 函数级 fixture
# ----------------------------------------------------------------------------
@pytest.fixture
def small_config(tmp_path) -> Dict[str, Any]:
    """指向 ``tmp_path/outputs`` 的小配置（每个测试一份独立副本）。"""
    return copy.deepcopy(make_small_config(tmp_path / "outputs"))


@pytest.fixture
def vh_config(small_config) -> Dict[str, Any]:
    """小配置 + Visual Hull 低分辨率参数（直接传给 ``PipelineRegistry.create('visual_hull', config=...)``）。"""
    from animemv3d.config import deep_merge

    return deep_merge(small_config, visual_hull_overrides(64))


@pytest.fixture
def sample_factory(tmp_path, dataset_inputs, dataset_gt):
    """派生样本工厂：从合成数据集中挑选若干视图拷到临时目录，返回 ``ReconstructionInput``。

    用法::

        s3 = sample_factory(views=("front", "back", "left"))          # 3 视图
        s2 = sample_factory(views=("front", "left"))                  # 2 视图
        nf = sample_factory(views=("back", "left", "right"))          # 缺 front
        s4 = sample_factory(with_gt=True)                             # 4 视图 + GT

    绝不生成/复制缺失视图：目录里只有被选中的那几张图。
    """
    from animemv3d.types import ReconstructionInput

    counter = {"n": 0}

    def make(views: Iterable[str] = ("front", "back", "left", "right"), name: Optional[str] = None,
             with_gt: bool = False, cameras_json: Optional[Dict[str, Any]] = None,
             extra_files: Optional[Dict[str, str]] = None, src_dir: Optional[Path] = None,
             drop_camera_keys: Iterable[str] = (), **kwargs: Any) -> ReconstructionInput:
        views = tuple(views)
        counter["n"] += 1
        name = name or f"{SAMPLE_PREFIX}{len(views)}v_{'_'.join(views)}_{counter['n']}"
        if not name.startswith(SAMPLE_PREFIX):
            name = SAMPLE_PREFIX + name
        src = Path(src_dir) if src_dir else dataset_inputs
        d = tmp_path / "data" / "inputs" / name
        d.mkdir(parents=True, exist_ok=True)
        for v in views:
            shutil.copy2(src / f"{v}.png", d / f"{v}.png")
        for dst_name, src_view in (extra_files or {}).items():
            shutil.copy2(src / f"{src_view}.png", d / dst_name)
        meta = json.loads((src / "cameras.json").read_text(encoding="utf-8"))
        for k in drop_camera_keys:          # 从 cameras.json 中去掉某些全局键（让全局配置生效）
            meta.pop(k, None)
        if cameras_json is not None:
            meta.update(cameras_json)
        (d / "cameras.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        sample = ReconstructionInput.from_directory(d, **kwargs)
        assert sample.ground_truth_dir is None, "派生样本默认不应自动关联到任何 GT"
        if with_gt:
            sample.ground_truth_dir = str(dataset_gt)
        return sample

    return make


@pytest.fixture
def full_sample(sample_factory):
    """四视图样本（带合成 GT）。"""
    return sample_factory(with_gt=True)


@pytest.fixture
def registry_cleanup():
    """测试里临时注册的 Pipeline 在结束后从全局注册表移除，避免影响其它测试。"""
    from animemv3d import registry

    registry.PipelineRegistry.names()          # 先触发内置 Pipeline 的惰性加载
    before = dict(registry._REGISTRY)
    yield
    registry._REGISTRY.clear()
    registry._REGISTRY.update(before)
