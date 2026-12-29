# -*- coding: utf-8 -*-
"""实验缓存测试：cache key 稳定且对 seed / 参数 / 输入敏感；第二次运行命中缓存；
参数变化后旧结果被**移动**到 ``_archive/`` 而不是删除；``force_rerun`` 强制重跑。"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from animemv3d import cache as cache_mod
from animemv3d.config import deep_merge, stable_hash
from animemv3d.pipelines.base import BasePipeline, RawOutput, UnsupportedInputError
from animemv3d.registry import PipelineRegistry
from animemv3d.runner import BenchmarkRunner
from animemv3d.types import ReconstructionInput, ReconstructionResult
from conftest import visual_hull_overrides
from helpers.common import box_mesh


def _vh(cfg, resolution=48, **params):
    return PipelineRegistry.create("visual_hull", config=deep_merge(cfg, visual_hull_overrides(resolution, **params)))


def _tree(root: Path):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())


class _CountingPipeline(BasePipeline):
    """测试用的极简 Pipeline：返回一个盒子，并记录 reconstruct 被调用的次数。不是任何模型。"""

    name = "pytest_counting"
    display_name = "计数桩（测试）"
    output_in_world_frame = True
    behaviour = "ok"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.calls = 0

    def reconstruct(self, prepared, ctx):
        self.calls += 1
        if self.behaviour == "fail":
            raise RuntimeError("测试用的失败")
        if self.behaviour == "unsupported":
            raise UnsupportedInputError("测试用的不支持")
        return RawOutput(mesh=box_mesh((0.3, 1.0, 0.2)))


# ----------------------------------------------------------------------------
# 哈希本身
# ----------------------------------------------------------------------------
def test_stable_hash_is_order_insensitive_and_type_stable():
    a = {"x": 1, "y": [1.5, 2, "s"], "z": {"k": None, "b": True}}
    b = {"z": {"b": True, "k": None}, "y": [1.5, 2, "s"], "x": 1}
    assert stable_hash(a) == stable_hash(b), "字典键顺序不应影响哈希"
    assert stable_hash({"v": np.float64(0.25), "n": np.int64(3), "a": np.array([1, 2])}) == \
        stable_hash({"v": 0.25, "n": 3, "a": [1, 2]}), "numpy 标量/数组应与等价的 Python 值哈希相同"
    assert stable_hash({"p": Path("a/b")}) == stable_hash({"p": "a/b"})
    assert stable_hash(a) != stable_hash({**a, "x": 2})
    assert stable_hash([1, 2]) != stable_hash([2, 1]), "列表顺序有意义"
    assert len(stable_hash(a)) == 16 and len(stable_hash(a, length=8)) == 8
    key = cache_mod.make_cache_key(a)
    assert len(key) == 20 and key == cache_mod.make_cache_key(b) and int(key, 16) >= 0
    # 跨进程稳定（不依赖 Python 的随机化 hash）：就是规范化 JSON 的 SHA-256 前缀
    import hashlib

    assert cache_mod.make_cache_key({"a": 1}) == hashlib.sha256(b'{"a": 1}').hexdigest()[:20]


def test_cache_payload_is_stable_and_sensitive(sample_factory, small_config):
    sample = sample_factory(name="pytest_cache_payload")
    sample.seed = 42

    def key(pipe, s=sample):
        return cache_mod.make_cache_key(pipe.cache_payload(s, s.prepare(pipe.cfg)))

    base = key(_vh(small_config))
    assert base == key(_vh(small_config)), "同样的输入与参数，cache key 应稳定"
    again = ReconstructionInput.from_directory(sample.source_dir)
    again.seed = 42
    assert key(_vh(small_config), again) == base, "重新读取同一目录得到的 key 应相同"

    # 对推理参数敏感
    assert key(_vh(small_config, resolution=64)) != base, "resolution 变化应改变 key"
    assert key(_vh(small_config, mode="tolerant")) != base, "mode 变化应改变 key"
    assert key(_vh(small_config, smooth_iterations=7)) != base
    # 对随机种子敏感
    sample.seed = 43
    assert key(_vh(small_config)) != base, "seed 变化应改变 key"
    sample.seed = 42
    assert key(_vh(small_config)) == base
    # 对预处理 / 渲染 / 标准化 / 投影纹理配置敏感
    assert key(_vh(deep_merge(small_config, {"preprocess": {"canvas_size": 192}}))) != base
    assert key(_vh(deep_merge(small_config, {"render": {"resolution": 96}}))) != base
    assert key(_vh(deep_merge(small_config, {"standardize": {"target_height": 2.0}}))) != base
    assert key(_vh(deep_merge(small_config, {"texture_projection": {"texture_size": 128}}))) != base
    # 对 output_root 不敏感（搬动输出目录不应让缓存失效）
    assert key(_vh(deep_merge(small_config, {"output_root": str(Path(small_config["output_root"]) / "other")}))) == base
    # 对开关敏感
    p = PipelineRegistry.create("visual_hull", config=deep_merge(small_config, visual_hull_overrides(48)),
                                generate_texture=False)
    assert key(p) != base, "generate_texture 开关应改变 key"
    # 对相机类型敏感
    sample.camera_type = "perspective"
    sample.__dict__.pop("_prepared_cache", None)
    assert key(_vh(small_config)) != base, "camera_type 变化应改变 key"


def test_cache_key_depends_on_image_content_not_path(sample_factory, small_config):
    from PIL import Image

    a = sample_factory(name="pytest_cache_a")
    b = sample_factory(name="pytest_cache_b")                    # 内容相同、路径不同
    assert a.content_hash() == b.content_hash(), "输入哈希应只取决于图片内容与相机描述，不取决于路径"
    pipe = _vh(small_config)
    ka = cache_mod.make_cache_key(pipe.cache_payload(a, a.prepare(pipe.cfg)))
    kb = cache_mod.make_cache_key(pipe.cache_payload(b, b.prepare(pipe.cfg)))
    assert ka == kb
    # 改动一个像素
    img = np.asarray(Image.open(b.view_paths["front"]).convert("RGBA")).copy()
    img[img.shape[0] // 2, img.shape[1] // 2, :3] = (1, 2, 3)
    Image.fromarray(img).save(b.view_paths["front"])
    assert b.content_hash() != a.content_hash(), "图片内容变化应改变输入哈希"
    # 少一个视图
    c = sample_factory(views=("front", "back", "left"), name="pytest_cache_c")
    assert c.content_hash() != a.content_hash()
    # 另一个方法
    other = _CountingPipeline(config=small_config)
    assert cache_mod.make_cache_key(other.cache_payload(a, a.prepare(other.cfg))) != ka, "方法名参与哈希"


# ----------------------------------------------------------------------------
# VisualHullPipeline：命中缓存 / 归档 / 强制重跑
# ----------------------------------------------------------------------------
def test_second_run_is_served_from_cache(full_sample, small_config):
    pipe = _vh(small_config)
    events = []
    first = pipe.run(full_sample, progress=events.append)
    assert first.status == "success", first.error_message
    assert first.from_cache is False and first.cache_key and len(first.cache_key) == 20
    out = Path(first.output_dir)
    assert {e["stage"] for e in events} >= {"preprocess", "reconstruct", "postprocess", "done"}
    stored = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert stored["cache_key"] == first.cache_key and stored["from_cache"] is False
    payload = json.loads((out / "cache_payload.json").read_text(encoding="utf-8"))
    assert cache_mod.make_cache_key(payload) == first.cache_key, "cache_payload.json 应能复算出同一个 key"
    assert payload["method"] == "visual_hull" and payload["seed"] == full_sample.seed
    assert payload["params"]["resolution"] == 48
    assert (out / "config.yaml").exists()
    mtimes = {p: (out / p).stat().st_mtime_ns for p in _tree(out)}

    events2 = []
    second = _vh(small_config).run(full_sample, progress=events2.append)        # 新建实例也能命中
    assert second.from_cache is True, "第二次运行应命中缓存"
    assert second.status == "success" and second.cache_key == first.cache_key
    assert second.mesh_path == first.mesh_path and second.metrics == first.metrics
    assert second.face_count == first.face_count and second.runtime_seconds == first.runtime_seconds
    assert [e["stage"] for e in events2] == ["cached"], "命中缓存时只汇报一个 cached 阶段"
    assert {p: (out / p).stat().st_mtime_ns for p in _tree(out)} == mtimes, "命中缓存时不应改写任何输出文件"
    assert not (out.parent / "_archive").exists(), "命中缓存时不应产生归档"
    assert json.loads((out / "result.json").read_text(encoding="utf-8"))["from_cache"] is False, \
        "磁盘上的 result.json 记录的是原始运行，from_cache 只是本次返回对象的标记"


def test_changed_params_archive_old_result_instead_of_deleting(full_sample, small_config):
    first = _vh(small_config, resolution=48).run(full_sample)
    assert first.status == "success", first.error_message
    out = Path(first.output_dir)
    old_files = _tree(out)
    old_mesh_bytes = Path(first.mesh_path).read_bytes()
    assert "result.json" in old_files and "geometry/mesh.obj" in old_files

    second = _vh(small_config, resolution=40).run(full_sample)
    assert second.status == "success", second.error_message
    assert second.from_cache is False, "参数变了不应命中缓存"
    assert second.cache_key != first.cache_key
    assert Path(second.output_dir) == out, "新结果仍写在同一个输出目录"
    archive = out.parent / "_archive"
    entries = sorted(p.name for p in archive.iterdir())
    assert len(entries) == 1, f"应恰好归档一次，实际: {entries}"
    assert entries[0].startswith(f"visual_hull_{first.cache_key[:10]}_"), f"归档目录名应包含旧 key 的前 10 位: {entries[0]}"
    archived = archive / entries[0]
    assert _tree(archived) == old_files, "旧结果的所有文件都应被移动到 _archive/（一个都不能丢）"
    assert (archived / "geometry" / "mesh.obj").read_bytes() == old_mesh_bytes, "归档的网格内容应与原来完全一致"
    old_result = json.loads((archived / "result.json").read_text(encoding="utf-8"))
    assert old_result["cache_key"] == first.cache_key and old_result["status"] == "success"
    assert json.loads((out / "result.json").read_text(encoding="utf-8"))["cache_key"] == second.cache_key
    assert "已移动到" in (out / "run.log").read_text(encoding="utf-8"), "日志应说明旧结果去了哪里"
    assert second.metadata["visual_hull"]["resolution"] == 40

    # 换回旧参数：输出目录里是新参数的结果 → 再次归档并重跑（归档里的旧结果不会被自动搬回来）
    third = _vh(small_config, resolution=48).run(full_sample)
    assert third.from_cache is False and third.cache_key == first.cache_key
    entries = sorted(p.name for p in archive.iterdir())
    assert len(entries) == 2 and any(e.startswith(f"visual_hull_{second.cache_key[:10]}_") for e in entries)
    # 归档目录不会被当成一个样本/方法的输出
    assert not (archive / "result.json").exists()


def test_force_rerun_recomputes_and_archives(full_sample, small_config):
    pipe = _vh(small_config)
    first = pipe.run(full_sample)
    out = Path(first.output_dir)
    forced = pipe.run(full_sample, force_rerun=True)
    assert forced.status == "success" and forced.from_cache is False, "force_rerun 应忽略缓存"
    assert forced.cache_key == first.cache_key, "参数没变，key 不变"
    entries = [p.name for p in (out.parent / "_archive").iterdir()]
    assert len(entries) == 1 and entries[0].startswith(f"visual_hull_{first.cache_key[:10]}_"), \
        "强制重跑时旧结果同样被归档而不是删除"
    assert (out.parent / "_archive" / entries[0] / "result.json").exists()
    assert forced.metrics["in_mask_iou"] == pytest.approx(first.metrics["in_mask_iou"], abs=1e-9), "确定性算法重跑结果一致"
    # 之后的普通运行重新命中缓存
    assert pipe.run(full_sample).from_cache is True


def test_runner_cache_flags_and_seed(full_sample, vh_config):
    r1 = BenchmarkRunner(methods=["visual_hull"], seed=1, config=vh_config)
    a = r1.run(full_sample, show_progress=False)["visual_hull"]
    assert a.status == "success" and not a.from_cache and a.seed == 1
    b = r1.run(full_sample, show_progress=False)["visual_hull"]
    assert b.from_cache is True
    archive = Path(a.output_dir).parent / "_archive"
    assert not archive.exists()
    # run_one(force_rerun=True) 覆盖 runner 级别的设置
    c = r1.run_one("visual_hull", full_sample, force_rerun=True)
    assert c.from_cache is False and c.cache_key == a.cache_key
    assert len(list(archive.iterdir())) == 1
    # use_cache=False：不读取缓存
    r_nc = BenchmarkRunner(methods=["visual_hull"], seed=1, use_cache=False, config=vh_config)
    d = r_nc.run(full_sample, show_progress=False)["visual_hull"]
    assert d.from_cache is False and d.cache_key == a.cache_key
    assert len(list(archive.iterdir())) == 2, "use_cache=False 时旧结果也只是被归档"
    # 换 seed：key 变化，旧结果归档
    r2 = BenchmarkRunner(methods=["visual_hull"], seed=2, config=vh_config)
    e = r2.run(full_sample, show_progress=False)["visual_hull"]
    assert e.from_cache is False and e.cache_key != a.cache_key and e.seed == 2, "seed 变化应使缓存失效"
    assert len(list(archive.iterdir())) == 3
    # force_rerun=True 的 runner
    r3 = BenchmarkRunner(methods=["visual_hull"], seed=2, force_rerun=True, config=vh_config)
    assert r3.run(full_sample, show_progress=False)["visual_hull"].from_cache is False


def test_cache_miss_when_mesh_file_is_gone(full_sample, small_config):
    pipe = _vh(small_config)
    first = pipe.run(full_sample)
    Path(first.mesh_path).unlink()                    # 模拟用户手动删掉了结果网格（临时目录里的文件）
    assert cache_mod.load_cached(first.output_dir, first.cache_key) is None, "关键文件缺失时不应算命中缓存"
    again = pipe.run(full_sample)
    assert again.from_cache is False and Path(again.mesh_path).exists()


# ----------------------------------------------------------------------------
# 失败 / 不支持 的结果
# ----------------------------------------------------------------------------
def test_failed_results_are_not_reused(full_sample, small_config):
    pipe = _CountingPipeline(config=small_config)
    pipe.behaviour = "fail"
    r1 = pipe.run(full_sample)
    assert r1.status == "failed" and "测试用的失败" in r1.error_message and pipe.calls == 1
    out = Path(r1.output_dir)
    assert json.loads((out / "result.json").read_text(encoding="utf-8"))["status"] == "failed"
    assert "Traceback" in (out / "run.log").read_text(encoding="utf-8"), "失败时日志应包含完整 traceback"
    assert cache_mod.load_cached(out, r1.cache_key) is None, "失败的结果不应被缓存复用"
    _wait_for_next_second()      # 归档目录名精确到秒（见报告：同一秒内重复归档同一个 key 会嵌套）
    pipe.behaviour = "ok"
    r2 = pipe.run(full_sample)
    assert pipe.calls == 2 and r2.status == "success" and r2.from_cache is False, "失败后再次运行应真正重跑"
    assert r2.cache_key == r1.cache_key
    archived = list((out.parent / "_archive").iterdir())
    assert len(archived) == 1 and (archived[0] / "run.log").exists(), "失败那次的日志被归档保留，便于排查"
    r3 = pipe.run(full_sample)
    assert pipe.calls == 2 and r3.from_cache is True


def test_unsupported_result_from_reconstruct_is_cached(full_sample, small_config):
    pipe = _CountingPipeline(config=small_config)
    pipe.behaviour = "unsupported"
    r1 = pipe.run(full_sample)
    assert r1.status == "unsupported" and "测试用的不支持" in r1.error_message
    r2 = pipe.run(full_sample)
    assert r2.status == "unsupported" and r2.from_cache is True and pipe.calls == 1, \
        "输入确定不被支持时没必要重复尝试（结果可复用）"


# ----------------------------------------------------------------------------
# cache 模块的工具函数
# ----------------------------------------------------------------------------
def _wait_for_next_second():
    """归档目录名精确到秒；等到下一秒，避免与上一次归档重名。"""
    import time

    now = time.time()
    time.sleep(1.02 - (now % 1.0))


def test_archive_existing_edge_cases(tmp_path):
    assert cache_mod.archive_existing(tmp_path / "missing") is None, "目录不存在时不归档"
    empty = tmp_path / "sample" / "method"
    empty.mkdir(parents=True)
    assert cache_mod.archive_existing(empty) is None, "空目录不归档"
    assert empty.exists()
    # 没有 result.json：用时间戳命名
    (empty / "note.txt").write_text("旧文件", encoding="utf-8")
    (empty / "sub").mkdir()
    (empty / "sub" / "data.bin").write_bytes(b"\x00\x01")
    dest = cache_mod.archive_existing(empty)
    assert dest is not None and dest.parent == tmp_path / "sample" / "_archive"
    assert dest.name.startswith("method_") and not empty.exists()
    assert (dest / "note.txt").read_text(encoding="utf-8") == "旧文件" and (dest / "sub" / "data.bin").read_bytes() == b"\x00\x01"
    # result.json 损坏：仍然归档，不抛异常
    _wait_for_next_second()
    empty.mkdir()
    (empty / "result.json").write_text("{ 不是合法 JSON", encoding="utf-8")
    dest2 = cache_mod.archive_existing(empty)
    assert dest2 is not None and dest2 != dest and (dest2 / "result.json").exists()
    # result.json 里带 cache_key
    empty.mkdir()
    cache_mod.write_json(empty / "result.json", {"cache_key": "abcdef0123456789abcd"})
    dest3 = cache_mod.archive_existing(empty)
    assert dest3.name.startswith("method_abcdef0123_") and (dest3 / "result.json").exists()
    assert len(list((tmp_path / "sample" / "_archive").iterdir())) == 3


def test_archive_twice_within_same_second_gets_distinct_destinations(tmp_path):
    import time

    out = tmp_path / "sample" / "method"
    while time.time() % 1.0 > 0.2:           # 对齐到一秒的开头，保证三次归档发生在同一秒内
        time.sleep(0.01)
    dests = []
    for i in range(3):
        out.mkdir(parents=True)
        cache_mod.write_json(out / "result.json", {"cache_key": "abcdef0123456789abcd", "run": i})
        dests.append(cache_mod.archive_existing(out))
    assert len(set(dests)) == 3, f"每次归档都应得到独立的目录，实际: {[d.name for d in dests]}"
    for i, d in enumerate(dests):
        assert json.loads((d / "result.json").read_text(encoding="utf-8"))["run"] == i


def test_archive_within_same_second_never_loses_files(tmp_path):
    """即使撞上同一秒，旧文件也不能丢（当前实现会嵌套到上一次的归档目录里，但内容都在）。"""
    import time

    out = tmp_path / "sample" / "method"
    while time.time() % 1.0 > 0.2:
        time.sleep(0.01)
    for i in range(2):
        out.mkdir(parents=True)
        (out / f"run_{i}.txt").write_text(str(i), encoding="utf-8")
        cache_mod.archive_existing(out)
        assert not out.exists(), "归档后原目录应被移走"
    kept = sorted(p.name for p in (tmp_path / "sample" / "_archive").rglob("run_*.txt"))
    assert kept == ["run_0.txt", "run_1.txt"], f"归档不应丢失任何旧文件: {kept}"


def test_load_cached_rules(tmp_path):
    out = tmp_path / "s" / "m"
    assert cache_mod.load_cached(out, "k") is None, "没有 result.json"
    out.mkdir(parents=True)
    (out / "result.json").write_text("oops", encoding="utf-8")
    assert cache_mod.load_cached(out, "k") is None, "result.json 损坏时视为未命中，不抛异常"
    mesh = out / "mesh.obj"
    mesh.write_text("v 0 0 0\n", encoding="utf-8")
    res = ReconstructionResult(method_name="m", status="success", output_dir=str(out), mesh_path=str(mesh), cache_key="k")
    res.save()
    hit = cache_mod.load_cached(out, "k")
    assert hit is not None and hit.from_cache is True and hit.method_name == "m"
    assert cache_mod.load_cached(out, "other") is None, "key 不同不命中"
    for status, expect in (("failed", False), ("unavailable", False), ("unsupported", True)):
        res.status = status
        res.save()
        assert (cache_mod.load_cached(out, "k") is not None) is expect, f"status={status} 的结果是否复用应为 {expect}"


def test_file_hash_and_git_commit(tmp_path, project_root):
    f = tmp_path / "a.bin"
    assert cache_mod.file_hash(f) is None
    f.write_bytes(b"hello")
    h = cache_mod.file_hash(f)
    assert h == "2cf24dba5fb0a30e" and len(h) == 16
    assert cache_mod.file_hash(f, length=8) == h[:8]
    f.write_bytes(b"hello!")
    assert cache_mod.file_hash(f) != h
    assert cache_mod.git_commit(tmp_path) is None, "不是 git 仓库时返回 None"
    commit = cache_mod.git_commit(project_root)
    if (project_root / ".git").exists():
        assert commit and len(commit) == 40


def test_imported_mesh_cache_depends_on_mesh_content(full_sample, small_config, tmp_path):
    from animemv3d.geometry.mesh import save_mesh

    runner = BenchmarkRunner(methods=[], config=small_config)
    p = save_mesh(box_mesh((0.3, 1.0, 0.2)), tmp_path / "ext.obj")
    a = runner.import_mesh("pytest_ext", p, full_sample)
    b = runner.import_mesh("pytest_ext", p, full_sample)
    assert a.status == "success" and not a.from_cache and b.from_cache, "同一个外部网格第二次导入应命中缓存"
    save_mesh(box_mesh((0.5, 1.0, 0.2)), p)                    # 同一路径、内容变了
    c = runner.import_mesh("pytest_ext", p, full_sample)
    assert c.from_cache is False and c.cache_key != a.cache_key, "外部网格内容变化应使缓存失效"
    archive = Path(a.output_dir).parent / "_archive"
    assert len(list(archive.iterdir())) == 1
    d = runner.import_mesh("pytest_ext", p, full_sample, raw_to_canonical=np.eye(4))
    assert d.cache_key != c.cache_key, "raw_to_canonical 参与哈希"
