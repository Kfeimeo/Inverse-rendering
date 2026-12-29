# -*- coding: utf-8 -*-
"""缺失视图处理测试。

基准规则：**绝不复制、镜像或生成图片去充当缺失的视角**。视图不够时该方法返回 ``unsupported``
（并给出原因），其它方法照常运行。本文件不会真正运行任何深度学习模型：
需要 GPU / 独立环境的方法在本机要么因输入不满足而 ``unsupported``，要么 ``unavailable``。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from animemv3d.config import deep_merge
from animemv3d.geometry.mesh import load_mesh
from animemv3d.registry import PipelineRegistry
from animemv3d.runner import BenchmarkRunner
from animemv3d.types import ReconstructionInput
from conftest import visual_hull_overrides
from helpers.common import list_images

DL_METHODS = ["pixal3d_mv", "hunyuan3d_2mv", "trellis", "instantmesh", "lgm"]


def _create(method, cfg, **method_cfg):
    return PipelineRegistry.create(method, config=deep_merge(cfg, {"method_config": method_cfg} if method_cfg else {}))


def _input_hashes(sample):
    return {n: hashlib.sha256(Path(p).read_bytes()).hexdigest() for n, p in sample.view_paths.items()}


def _add_extra_view(sample, test_mesh, name="front_left", azimuth=315.0):
    """给样本目录增加一张**真实渲染**的额外视角（不是复制已有图片），并写进 cameras.json。"""
    from PIL import Image

    from animemv3d.geometry.cameras import make_camera
    from animemv3d.rendering.renderer import render_mesh

    d = Path(sample.source_dir)
    cam = make_camera(azimuth, 0.0, "orthographic", 256, 256, ortho_scale=1.25, name=name)
    Image.fromarray(render_mesh(test_mesh, cam, "unlit", supersample=2, background=None)).save(d / f"{name}.png")
    meta = json.loads((d / "cameras.json").read_text(encoding="utf-8"))
    meta.setdefault("views", {})[name] = {"image": f"{name}.png", "azimuth_deg": azimuth, "elevation_deg": 0.0}
    (d / "cameras.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return ReconstructionInput.from_directory(d)


# ----------------------------------------------------------------------------
# 样本本身：缺的视图就是缺
# ----------------------------------------------------------------------------
def test_derived_samples_only_contain_selected_views(sample_factory):
    s3 = sample_factory(views=("front", "back", "left"))
    assert s3.available_views == ["front", "back", "left"]
    assert s3.right is None and "right" not in s3.view_paths, "缺失的视图应为 None，而不是被别的图顶替"
    assert sorted(p.name for p in list_images(s3.source_dir)) == ["back.png", "front.png", "left.png"]
    s2 = sample_factory(views=("front", "left"))
    assert s2.available_views == ["front", "left"] and s2.back is None and s2.right is None
    nf = sample_factory(views=("back", "left", "right"))
    assert nf.front is None and nf.available_views == ["back", "left", "right"]
    hashes = _input_hashes(s3)
    assert len(set(hashes.values())) == 3, "三张输入图内容应互不相同"


def test_preprocessing_does_not_invent_views(sample_factory, small_config):
    s3 = sample_factory(views=("front", "back", "left"))
    prep = s3.prepare(deep_merge(small_config, {}))
    assert list(prep.views) == ["front", "back", "left"] and list(prep.cameras) == ["front", "back", "left"]
    assert "right" not in prep.views, "预处理不应补出缺失的视图"
    out = Path(small_config["output_root"]) / "prep_check"
    prep.save(out)
    names = sorted(p.name for p in list_images(out))
    assert not any("right" in n for n in names), f"保存的预处理结果里出现了 right: {names}"
    assert [v["name"] for v in prep.worker_views(out)] == ["front", "back", "left"]
    assert prep.cameras["left"].azimuth_deg == pytest.approx(270.0), "缺少 right 不应影响 left 的方位角"


# ----------------------------------------------------------------------------
# LGM：必须恰好 4 个视图
# ----------------------------------------------------------------------------
def test_lgm_three_views_is_unsupported_and_copies_nothing(sample_factory, small_config):
    sample = sample_factory(views=("front", "back", "left"))
    before = _input_hashes(sample)
    src_files = sorted(p.name for p in Path(sample.source_dir).iterdir())
    pipe = _create("lgm", small_config)
    ok, reason = pipe.validate_input(sample)
    assert ok is False and "4" in reason and "3" in reason
    res = pipe.run(sample)
    assert res.status == "unsupported", f"LGM 只有 3 个视图应返回 unsupported，实际 {res.status}: {res.error_message}"
    assert "LGM" in res.error_message and "至少需要 4 个视图" in res.error_message and "只有 3 个" in res.error_message
    assert res.mesh_path is None and res.textured_mesh_path is None and res.gaussian_path is None
    assert res.from_cache is False and res.metrics == {}
    out = Path(res.output_dir)
    assert str(small_config["output_root"]) in str(out)
    assert list_images(out) == [], f"unsupported 时输出目录里不应有任何图片（更不能有被复制的视图）: {list_images(out)}"
    assert sorted(p.name for p in out.rglob("*")) == ["result.json", "run.log"], "只记录结果与原因"
    stored = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert stored["status"] == "unsupported" and stored["error_message"] == res.error_message
    assert "unsupported" in (out / "run.log").read_text(encoding="utf-8")
    # 输入目录没有被改动：没有多出 right.png，已有图片内容不变
    assert sorted(p.name for p in Path(sample.source_dir).iterdir()) == src_files, "输入目录不应被写入任何文件"
    assert _input_hashes(sample) == before
    assert not (Path(sample.source_dir) / "right.png").exists()
    # 再跑一次结果一致（unsupported 不依赖环境是否安装）
    again = pipe.run(sample)
    assert again.status == "unsupported" and again.error_message == res.error_message


@pytest.mark.parametrize("views", [("front", "back"), ("front",), ("back", "left", "right")])
def test_lgm_fewer_than_four_views_unsupported(sample_factory, small_config, views):
    res = _create("lgm", small_config).run(sample_factory(views=views))
    assert res.status == "unsupported" and f"只有 {len(views)} 个" in res.error_message
    assert list_images(res.output_dir) == []


def test_lgm_five_views_exceeds_max(sample_factory, small_config, test_mesh):
    """supported_views.max：LGM 最多 4 个视图，多给一张时不会自动丢弃某一张，而是 unsupported。"""
    sample = _add_extra_view(sample_factory(), test_mesh)
    assert sample.available_views == ["front", "back", "left", "right", "front_left"]
    pipe = _create("lgm", small_config)
    ok, reason = pipe.validate_input(sample)
    assert ok is False and "最多支持 4 个视图" in reason and "5 个" in reason
    assert "不会自动丢弃视图" in reason, "原因应说明不会自动丢弃视图"
    res = pipe.run(sample)
    assert res.status == "unsupported" and list_images(res.output_dir) == []


def test_lgm_four_views_passes_input_validation(full_sample, small_config):
    pipe = _create("lgm", small_config)
    assert pipe.validate_input(full_sample) == (True, "")
    ok, reason = pipe.check_available()
    if ok:
        pytest.skip("本机 LGM 可用（有 GPU 与环境）：真实运行属于 test_gpu_smoke.py，这里不运行模型")
    res = pipe.run(full_sample)
    assert res.status == "unavailable", f"四视图齐全但环境不可用时应为 unavailable，实际 {res.status}"
    assert res.error_message == reason and reason
    assert not Path(res.output_dir).exists(), "unavailable 不落盘：装好环境后应能直接运行，而不是命中一个旧的失败记录"


# ----------------------------------------------------------------------------
# Visual Hull：2 个以上视图即可
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("views", [("front", "back", "left"), ("front", "left"), ("back", "right"), ("left", "front", "right")])
def test_visual_hull_with_two_or_three_views(sample_factory, vh_config, views, test_mesh):
    sample = sample_factory(views=views, with_gt=True)
    res = _create("visual_hull", vh_config).run(sample)
    assert res.status == "success", f"Visual Hull 用 {len(views)} 个视图应能运行: {res.error_message}"
    assert res.metadata["n_views"] == len(views) and sorted(res.metadata["views_used"]) == sorted(views)
    assert res.face_count > 500 and res.metadata["mesh_stats"]["watertight"] is True
    assert res.metrics["in_mask_iou"] > 0.93, f"输入视角轮廓 IoU={res.metrics['in_mask_iou']}"
    out = Path(res.output_dir)
    # input/ 里只有实际提供的视图
    # （input/ 里每个视图有三张图：<view>.png 预处理结果、<view>_mask.png、<view>_original.png 原图）
    saved = sorted({p.stem.replace("_mask", "").replace("_original", "") for p in (out / "input").glob("*.png")})
    assert saved == sorted(views), f"input/ 里应只有提供的视图，实际 {saved}"
    mj = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert sorted(mj["input_views"]["projected"]["per_view"]) == sorted(views), "输入视角指标只在真实提供的视图上计算"
    assert sorted(mj["input_silhouette_iou"]["per_view"]) == sorted(views)
    # 几何范围仍与真实角色一致（高度 1）
    geo = load_mesh(res.mesh_path)
    ext = geo.bounds[1] - geo.bounds[0]
    assert ext[1] == pytest.approx(1.0, abs=0.05)
    gt_ext = test_mesh.bounds[1] - test_mesh.bounds[0]
    np.testing.assert_allclose(ext, gt_ext, atol=0.06, err_msg="正交的两个视图（正/背 + 侧）足以约束包围盒")


def test_visual_hull_fewer_views_gives_larger_or_equal_hull(sample_factory, vh_config):
    vols = {}
    for views in (("front", "left"), ("front", "back", "left"), ("front", "back", "left", "right")):
        res = _create("visual_hull", vh_config).run(sample_factory(views=views))
        assert res.status == "success"
        vols[len(views)] = res.metadata["visual_hull"]["occupied_volume"]
    assert vols[2] >= vols[3] >= vols[4] > 0, f"视图越少约束越少，Hull 体积不应变小: {vols}"


def test_visual_hull_single_view_is_unsupported(sample_factory, vh_config):
    sample = sample_factory(views=("front",))
    pipe = _create("visual_hull", vh_config)
    ok, reason = pipe.validate_input(sample)
    assert ok is False and "至少需要 2 个视图" in reason
    res = pipe.run(sample)
    assert res.status == "unsupported" and "只有 1 个" in res.error_message
    assert res.mesh_path is None and list_images(res.output_dir) == []
    assert sorted(p.name for p in Path(res.output_dir).iterdir()) == ["result.json", "run.log"]


def test_visual_hull_opposite_views_only_runs_but_is_flagged_by_metrics(sample_factory, vh_config):
    """只有 front + back（视线共线）：满足“≥2 个视图”，能跑，但深度方向没有任何约束。
    基准如实给出结果，由 GT 指标体现它不可靠（而不是悄悄补一个侧视图）。"""
    sample = sample_factory(views=("front", "back"), with_gt=True)
    res = _create("visual_hull", vh_config).run(sample)
    assert res.status == "success", res.error_message
    geo = load_mesh(res.mesh_path)
    ext = geo.bounds[1] - geo.bounds[0]
    assert ext[2] > 0.9, "front+back 无法约束前后方向的厚度（挤出体一直延伸到画面范围）"
    assert res.metrics["in_mask_iou"] > 0.93, "但两个输入视角的轮廓仍然吻合"
    assert res.metrics["geo_volumetric_iou"] < 0.5, "GT 体积 IoU 应如实反映几何不可靠"
    assert res.metrics["nv_mask_iou"] < res.metrics["in_mask_iou"] - 0.2


# ----------------------------------------------------------------------------
# supported_views 的 min / max / required
# ----------------------------------------------------------------------------
def test_validate_input_max_views_override(full_sample, sample_factory, vh_config):
    pipe = _create("visual_hull", vh_config, supported_views={"min": 2, "max": 3})
    ok, reason = pipe.validate_input(full_sample)
    assert ok is False and "最多支持 3 个视图" in reason and "4 个" in reason and "不会自动丢弃视图" in reason
    res = pipe.run(full_sample)
    assert res.status == "unsupported" and res.mesh_path is None
    assert pipe.validate_input(sample_factory(views=("front", "back", "left"))) == (True, "")
    assert pipe.validate_input(sample_factory(views=("front", "left"))) == (True, "")
    # max 恰好等于视图数：允许
    assert _create("visual_hull", vh_config, supported_views={"min": 2, "max": 4}).validate_input(full_sample)[0]
    # 没有 max：不限制上限
    assert _create("visual_hull", vh_config).validate_input(full_sample) == (True, "")


def test_validate_input_min_and_required_override(full_sample, sample_factory, vh_config):
    s3 = sample_factory(views=("back", "left", "right"))
    need_front = _create("visual_hull", vh_config, supported_views={"min": 2, "required": ["front"]})
    ok, reason = need_front.validate_input(s3)
    assert ok is False and "front" in reason and "缺少" in reason
    assert "不会用生成或复制的方式补全" in reason, "原因应说明不会补全缺失视角"
    assert need_front.validate_input(full_sample) == (True, "")
    need4 = _create("visual_hull", vh_config, supported_views={"min": 4})
    ok, reason = need4.validate_input(s3)
    assert ok is False and "至少需要 4 个视图" in reason
    # 配置覆盖类属性：类上 min_views=2，配置放宽到 1
    relaxed = _create("visual_hull", vh_config, supported_views={"min": 1})
    assert relaxed.validate_input(sample_factory(views=("front",))) == (True, "")


def test_extra_view_counts_toward_view_number(sample_factory, vh_config, test_mesh):
    sample = _add_extra_view(sample_factory(views=("front", "left")), test_mesh, "front_left", 315.0)
    assert sample.available_views == ["front", "left", "front_left"]
    res = _create("visual_hull", vh_config).run(sample)
    assert res.status == "success" and res.metadata["n_views"] == 3
    assert sorted(res.metadata["views_used"]) == ["front", "front_left", "left"]
    assert res.metrics["in_mask_iou"] > 0.93, "额外的 3/4 视角按 cameras.json 给出的方位角参与雕刻"


# ----------------------------------------------------------------------------
# 其它方法的视图要求（只做输入检查，不运行模型）
# ----------------------------------------------------------------------------
def test_hunyuan_missing_front_is_unsupported(sample_factory, small_config):
    sample = sample_factory(views=("back", "left", "right"))
    pipe = _create("hunyuan3d_2mv", small_config)
    res = pipe.run(sample)
    assert res.status == "unsupported", f"Hunyuan3D-2mv 缺少 front 应为 unsupported，实际 {res.status}: {res.error_message}"
    assert "front" in res.error_message and "缺少" in res.error_message
    assert list_images(res.output_dir) == []
    assert not (Path(sample.source_dir) / "front.png").exists()
    # 只有 front：满足输入要求（min=1, required=[front]）
    assert pipe.validate_input(sample_factory(views=("front",))) == (True, "")
    assert pipe.validate_input(sample_factory(views=("front", "back"))) == (True, "")


@pytest.mark.parametrize("method,views,supported", [
    ("trellis", ("back", "left", "right"), False),          # 需要 front
    ("trellis", ("front",), True),
    ("trellis", ("front", "back", "left", "right"), True),
    ("instantmesh", ("front",), False),                      # 至少 2 个
    ("instantmesh", ("front", "back"), True),
    ("pixal3d_mv", ("front",), True),
    ("pixal3d_mv", ("back", "left"), True),
    ("lgm", ("front", "back", "left", "right"), True),
    ("lgm", ("front", "back", "left"), False),
    ("hunyuan3d_2mv", ("front", "back", "left", "right"), True),
    ("normal_remesh", ("front",), False),
    ("normal_remesh", ("front", "left"), True),
    ("generative_refine", ("back",), False),
    ("generative_refine", ("front", "back", "left"), True),
])
def test_view_requirements_per_method(sample_factory, small_config, method, views, supported):
    pipe = _create(method, small_config)
    ok, reason = pipe.validate_input(sample_factory(views=views))
    assert ok is supported, f"{method} 对视图 {views} 的支持情况应为 {supported}（原因: {reason}）"
    if not ok:
        assert pipe.display_name in reason and reason.strip(), "不支持时应给出包含方法名的原因"


def test_unsupported_result_does_not_overwrite_existing_success(sample_factory, vh_config, full_sample):
    """同一个输出目录里已有成功结果时，一次 unsupported 的调用不应覆盖它。"""
    ok_res = _create("visual_hull", vh_config).run(full_sample)
    assert ok_res.status == "success"
    one_view = sample_factory(views=("front",))
    res = _create("visual_hull", vh_config).run(one_view, output_dir=ok_res.output_dir)
    assert res.status == "unsupported"
    stored = json.loads((Path(ok_res.output_dir) / "result.json").read_text(encoding="utf-8"))
    assert stored["status"] == "success" and Path(ok_res.mesh_path).exists(), "已有的成功结果必须原样保留"


# ----------------------------------------------------------------------------
# runner：某个方法 unsupported / unavailable 时继续运行其它方法
# ----------------------------------------------------------------------------
def test_runner_continues_when_methods_are_unsupported(sample_factory, small_config, capsys):
    sample = sample_factory(views=("back", "left", "right"), with_gt=True)       # 没有 front，也不足 4 个
    methods = ["lgm", "hunyuan3d_2mv", "trellis", "visual_hull"]
    runner = BenchmarkRunner(methods=methods, config=small_config, method_configs={"visual_hull": visual_hull_overrides(48)})
    results = runner.run(sample, show_progress=False)
    assert list(results) == methods, "每个方法都应有一条结果，顺序与方法列表一致"
    for m in ("lgm", "hunyuan3d_2mv", "trellis"):
        assert results[m].status == "unsupported", f"{m}: {results[m].status} / {results[m].error_message}"
        assert results[m].error_message and results[m].mesh_path is None
        assert list_images(results[m].output_dir) == [], f"{m} unsupported 时输出目录不应有图片"
    assert results["visual_hull"].status == "success", "前面的方法 unsupported 不应影响 Visual Hull"
    assert results["visual_hull"].metadata["n_views"] == 3
    printed = capsys.readouterr().out
    assert printed.count("unsupported") >= 3 and "success" in printed, "每个方法的状态都应打印出来"
    # 评测表：unsupported 的方法也有一行，指标为空，原因写在 error 列
    df = runner.evaluate(deep=False)
    assert list(df["method"]) == methods
    assert list(df["status"]) == ["unsupported", "unsupported", "unsupported", "success"]
    assert df["in_psnr_fg"].isna().tolist() == [True, True, True, False]
    assert all(isinstance(e, str) and e for e in df["error"][:3])
    assert df.loc[1, "display_name"] == "Hunyuan3D-2mv" and "Adapted" in df.loc[0, "display_name"]
    # 输入目录保持原样
    assert sorted(p.name for p in list_images(sample.source_dir)) == ["back.png", "left.png", "right.png"]


def test_runner_continues_when_methods_are_unavailable(full_sample, small_config):
    """四视图齐全：需要 GPU / 独立环境的方法在本机不可用 → unavailable，Visual Hull 照常成功。"""
    unavailable = [m for m in DL_METHODS if not _create(m, small_config).check_available()[0]]
    if not unavailable:
        pytest.skip("本机所有深度学习方法都可用（有 GPU 且环境齐全），没有 unavailable 的方法可测")
    methods = unavailable + ["visual_hull"]               # 只放“确定不可用”的方法，保证不会真的运行任何模型
    runner = BenchmarkRunner(methods=methods, config=small_config, method_configs={"visual_hull": visual_hull_overrides(48)})
    results = runner.run(full_sample, show_progress=False)
    assert list(results) == methods
    for m in unavailable:
        r = results[m]
        assert r.status == "unavailable", f"{m}: {r.status} / {r.error_message}"
        assert r.error_message, "unavailable 必须说明原因（环境未安装 / 没有 CUDA / 缺权重）"
        assert r.mesh_path is None and not Path(r.output_dir).exists()
    assert results["visual_hull"].status == "success"
    df = runner.evaluate(deep=False)
    assert list(df["status"]) == ["unavailable"] * len(unavailable) + ["success"]
    # 对比图 / 报告对不可用的方法不报错
    files = runner.export_report(results, full_sample)
    assert files, "导出报告应返回生成的文件"
    for p in (files.values() if isinstance(files, dict) else files):
        assert str(small_config["output_root"]) in str(p), f"报告必须写在临时输出目录: {p}"


def test_runner_mixed_statuses_with_two_views(sample_factory, small_config):
    """2 视图（front + left）：LGM unsupported（不足 4 个），其它方法输入合法；Visual Hull 成功。"""
    sample = sample_factory(views=("front", "left"))
    runner = BenchmarkRunner(methods=["lgm", "visual_hull"], config=small_config,
                             method_configs={"visual_hull": visual_hull_overrides(48)})
    results = runner.run(sample, show_progress=False)
    assert results["lgm"].status == "unsupported" and results["visual_hull"].status == "success"
    assert runner.last_results is results or runner.last_results == results
    # run_one 单独重跑某个方法
    again = runner.run_one("visual_hull", sample)
    assert again.status == "success" and again.from_cache is True
