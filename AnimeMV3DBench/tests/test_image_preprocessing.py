# -*- coding: utf-8 -*-
"""输入图像预处理测试：统一人物高度、各向同性缩放、不裁剪前景、保存前后图像与变换矩阵、
关闭预处理、纯色背景移除、设定图切分，以及预处理后相机与图像的一致性。"""
from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image, ImageDraw

from animemv3d.config import deep_merge, default_config
from animemv3d.geometry.cameras import Camera, make_camera, view_azimuth
from animemv3d.preprocessing import (DEFAULT_PREPROCESS, compute_alignment, extract_alpha, foreground_bbox,
                                     load_image, preprocess_views, split_sheet, warp_rgba)
from animemv3d.preprocessing.background import solid_background_alpha
from animemv3d.rendering.renderer import render_silhouette

S = 256                      # 测试用画布边长
PP = {"canvas_size": S}      # 其余用 DEFAULT_PREPROCESS


def ellipse_rgba(width, height, box, color=(200, 60, 60)) -> Image.Image:
    """透明背景上画一个实心椭圆（box = x0,y0,x1,y1），返回 RGBA PIL 图。"""
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    ImageDraw.Draw(img).ellipse([box[0], box[1], box[2] - 1, box[3] - 1], fill=(*color, 255))
    return img


def bbox_of(view) -> tuple:
    return foreground_bbox(view.mask, 0.5)


def bbox_wh(view) -> tuple:
    x0, y0, x1, y1 = bbox_of(view)
    return x1 - x0, y1 - y0


@pytest.fixture
def uneven_views():
    """四张大小、位置、画布尺寸、人物宽高比都不同的输入图（模拟未对齐的设定图）。"""
    return {
        "front": ellipse_rgba(400, 400, (150, 40, 270, 360), (200, 60, 60)),      # 120×320
        "back": ellipse_rgba(600, 500, (100, 20, 300, 480), (60, 160, 60)),        # 200×460
        "left": ellipse_rgba(300, 300, (40, 90, 100, 290), (60, 60, 200)),         # 60×200
        "right": ellipse_rgba(350, 520, (200, 10, 330, 510), (200, 200, 40)),      # 130×500
    }


ORIG_WH = {"front": (120, 320), "back": (200, 460), "left": (60, 200), "right": (130, 500)}


# ----------------------------------------------------------------------------
# 统一人物高度 + 各向同性缩放
# ----------------------------------------------------------------------------
def test_unified_character_height(uneven_views):
    prep = preprocess_views(uneven_views, preprocess=PP)
    target = S * DEFAULT_PREPROCESS["foreground_ratio"]
    assert prep.preprocess["_character_height_px"] == pytest.approx(target), "宽度未溢出时人物高度应为 画布×foreground_ratio"
    heights = {n: bbox_wh(v)[1] for n, v in prep.views.items()}
    for n, h in heights.items():
        assert abs(h - target) <= 1.5, f"{n} 预处理后人物高度 {h}px，应约为 {target:.1f}px"
    assert max(heights.values()) - min(heights.values()) <= 1, f"各视图人物高度应统一: {heights}"
    for n, v in prep.views.items():
        assert v.image.shape == (S, S, 4) and v.image.dtype == np.uint8, "预处理后应是统一的正方形 RGBA 画布"
        x0, y0, x1, y1 = bbox_of(v)
        assert abs((x0 + x1) / 2 - S / 2) <= 1.0 and abs((y0 + y1) / 2 - S / 2) <= 1.0, f"{n} 前景应居中"


def test_isotropic_scaling_keeps_aspect_ratio(uneven_views):
    prep = preprocess_views(uneven_views, preprocess=PP)
    widths = {}
    for n, v in prep.views.items():
        M = v.transform
        assert M.shape == (3, 3)
        assert M[0, 0] == pytest.approx(M[1, 1]), f"{n}: x/y 缩放系数必须相同（各向同性）"
        assert M[0, 0] > 0
        assert M[0, 1] == 0 and M[1, 0] == 0, f"{n}: 变换不应包含旋转/错切"
        np.testing.assert_allclose(M[2], [0, 0, 1], atol=0)
        w0, h0 = ORIG_WH[n]
        w1, h1 = bbox_wh(v)
        assert h1 / h0 == pytest.approx(M[0, 0], rel=0.01), f"{n}: 高度缩放比例应等于变换矩阵的缩放系数"
        assert abs(w1 - w0 * M[0, 0]) <= 1.5, f"{n}: 宽度应按同一比例缩放（{w0}→{w1}，s={M[0, 0]:.4f}）"
        assert w1 / h1 == pytest.approx(w0 / h0, abs=0.012), f"{n}: 宽高比被改变（{w0 / h0:.3f}→{w1 / h1:.3f}）"
        widths[n] = w1
    # 宽度不能被分别拉到同一尺寸：四个视图的宽度应保持各自的真实比例
    assert max(widths.values()) - min(widths.values()) > 20, f"各视图宽度不应被统一: {widths}"
    assert widths["back"] > widths["front"] > widths["right"] > 0


def test_transform_maps_original_bbox_to_processed_bbox(uneven_views):
    prep = preprocess_views(uneven_views, preprocess=PP)
    for n, v in prep.views.items():
        x0, y0, x1, y1 = v.bbox_original
        assert (x1 - x0, y1 - y0) == ORIG_WH[n], f"{n}: bbox_original 应是原图中的前景包围盒"
        corners = np.array([[x0, y0, 1.0], [x1, y1, 1.0]]) @ v.transform.T
        np.testing.assert_allclose(corners[:, :2].ravel(), bbox_of(v), atol=1.5,
                                   err_msg=f"{n}: 变换矩阵应把原图包围盒映射到预处理后的包围盒")


def test_width_overflow_shrinks_all_views_together():
    """某个视图很宽时，所有视图一起缩小：高度仍统一、任何视图都不被裁剪。"""
    views = {
        "front": ellipse_rgba(600, 300, (20, 50, 580, 250), (200, 60, 60)),       # 560×200，宽高比 2.8
        "left": ellipse_rgba(300, 300, (120, 50, 180, 250), (60, 60, 200)),        # 60×200
    }
    prep = preprocess_views(views, preprocess=PP)
    limit = S * DEFAULT_PREPROCESS["max_width_ratio"]
    wf, hf = bbox_wh(prep.views["front"])
    wl, hl = bbox_wh(prep.views["left"])
    assert wf <= limit + 1.0, f"最宽视图的宽度 {wf} 不应超过 画布×max_width_ratio={limit:.1f}"
    assert abs(wf - limit) <= 2.0, "宽度溢出时应恰好缩到上限"
    assert abs(hf - hl) <= 1, f"缩小后各视图高度仍应统一（{hf} vs {hl}）"
    assert hf < S * DEFAULT_PREPROCESS["foreground_ratio"] - 10, "所有视图应一起缩小"
    assert prep.preprocess["_character_height_px"] == pytest.approx(hf, abs=1.5)
    for n, v in prep.views.items():
        x0, y0, x1, y1 = bbox_of(v)
        assert x0 > 0 and y0 > 0 and x1 < S and y1 < S, f"{n}: 前景包围盒贴到了画布边缘（可能被裁剪）"
    # 相机的 ortho_scale 与实际人物高度同步：人物高度恒为 1 个世界单位
    assert prep.ortho_scale == pytest.approx(S / prep.preprocess["_character_height_px"])
    assert prep.views["front"].camera.ortho_scale == pytest.approx(prep.ortho_scale)


def test_unify_height_false_uses_one_scale_for_all_views(uneven_views):
    prep = preprocess_views(uneven_views, preprocess={**PP, "unify_height": False})
    scales = [v.transform[0, 0] for v in prep.views.values()]
    np.testing.assert_allclose(scales, scales[0], rtol=1e-12, err_msg="unify_height=false 时所有视图应使用同一个缩放系数")
    heights = {n: bbox_wh(v)[1] for n, v in prep.views.items()}
    assert abs(max(heights.values()) - S * DEFAULT_PREPROCESS["foreground_ratio"]) <= 1.5, "最高的视图应占 foreground_ratio"
    assert heights["left"] < heights["right"] - 20, "各视图保持原始相对大小"


# ----------------------------------------------------------------------------
# 不裁剪前景
# ----------------------------------------------------------------------------
def test_foreground_not_cropped_alpha_mass_preserved(uneven_views):
    prep = preprocess_views(uneven_views, preprocess=PP)
    for n, v in prep.views.items():
        s = v.transform[0, 0]
        before = (v.original[..., 3].astype(np.float64) / 255.0).sum()
        after = (v.mask.astype(np.float64) / 255.0).sum()
        ratio = after / (before * s * s)
        assert ratio == pytest.approx(1.0, abs=0.02), f"{n}: 预处理后 alpha 总量应等于 原 alpha 总量×s²（比值 {ratio:.4f}）"
        x0, y0, x1, y1 = bbox_of(v)
        assert x0 > 0 and y0 > 0 and x1 < S and y1 < S, f"{n}: 前景包围盒不应贴边"
        # 画布最外一圈像素必须完全透明
        border = np.concatenate([v.mask[0], v.mask[-1], v.mask[:, 0], v.mask[:, -1]])
        assert border.max() == 0, f"{n}: 画布边缘有前景像素，前景被裁剪了"


def test_dataset_views_not_cropped_and_height_unified(full_sample, small_config):
    """合成数据集（每个视图有不同的平移与留白）经过预处理后：高度统一、居中、不裁剪。"""
    prep = full_sample.prepare(deep_merge(default_config(), small_config))
    assert prep.view_names == ["front", "back", "left", "right"]
    target = prep.preprocess["_character_height_px"]
    assert target == pytest.approx(S * 0.85)
    for n, v in prep.views.items():
        w, h = bbox_wh(v)
        assert abs(h - target) <= 1.5, f"{n}: 高度 {h} 应约为 {target}"
        s = v.transform[0, 0]
        ratio = (v.mask / 255.0).sum() / ((v.original[..., 3] / 255.0).sum() * s * s)
        assert ratio == pytest.approx(1.0, abs=0.02), f"{n}: alpha 总量比值 {ratio:.4f}"
        x0, y0, x1, y1 = bbox_of(v)
        assert x0 > 0 and y0 > 0 and x1 < S and y1 < S
        assert abs((x0 + x1) / 2 - S / 2) <= 1.0, f"{n}: 人为平移应被预处理消除（水平居中）"
    wf, wl = bbox_wh(prep.views["front"])[0], bbox_wh(prep.views["left"])[0]
    assert wf > wl + 10, "front 比 left 宽（真实比例），宽度不能被统一"
    assert bbox_wh(prep.views["front"])[0] == bbox_wh(prep.views["back"])[0], "正交下 front/back 宽度相同"


def test_warp_rgba_identity_and_premultiplied_edges():
    img = np.asarray(ellipse_rgba(64, 64, (10, 8, 50, 60), (10, 200, 30)))
    out = warp_rgba(img, np.eye(3), 64)
    assert np.abs(out.astype(int) - img.astype(int))[..., 3].max() <= 1, "单位变换不应改变 alpha"
    # 放大后半透明边缘的颜色不应被透明区域的黑色污染（预乘 alpha）
    M = np.array([[2.0, 0, 0], [0, 2.0, 0], [0, 0, 1.0]])
    big = warp_rgba(img, M, 128)
    edge = (big[..., 3] > 40) & (big[..., 3] < 215)
    assert edge.any()
    assert np.abs(big[edge][:, :3].astype(int) - [10, 200, 30]).max() <= 12, "半透明边缘出现了背景色渗色"


def test_compute_alignment_matrix_form():
    mats, target_h = compute_alignment({"a": (10, 20, 60, 220), "b": (0, 0, 40, 100)}, 200, 0.8, 0.96, True)
    assert target_h == pytest.approx(160.0)
    for k, M in mats.items():
        assert M[0, 0] == M[1, 1] and M[0, 1] == 0 and M[1, 0] == 0
    np.testing.assert_allclose(mats["a"] @ [35, 120, 1], [100, 100, 1], atol=1e-9, err_msg="包围盒中心应映射到画布中心")
    assert mats["a"][0, 0] == pytest.approx(0.8) and mats["b"][0, 0] == pytest.approx(1.6)


def test_foreground_bbox_raises_on_empty_alpha():
    with pytest.raises(ValueError):
        foreground_bbox(np.zeros((8, 8), dtype=np.uint8))
    with pytest.raises(ValueError):
        preprocess_views({"front": Image.new("RGBA", (32, 32), (0, 0, 0, 0))}, preprocess=PP)


# ----------------------------------------------------------------------------
# 保存预处理前后图像与变换矩阵
# ----------------------------------------------------------------------------
def test_prepared_sample_save(full_sample, small_config, tmp_path):
    prep = full_sample.prepare(deep_merge(default_config(), small_config))
    out = tmp_path / "prepared"
    manifest = prep.save(out)
    saved = json.loads((out / "preprocess.json").read_text(encoding="utf-8"))
    cams = json.loads((out / "cameras.json").read_text(encoding="utf-8"))
    assert saved["name"] == full_sample.name and saved["camera_type"] == "orthographic"
    assert saved["input_hash"] == full_sample.content_hash()
    assert saved["preprocess"]["canvas_size"] == S
    assert set(saved["views"]) == set(prep.views) == set(cams) == set(manifest["views"])
    for n, v in prep.views.items():
        entry = saved["views"][n]
        # 预处理后图像 / mask / 预处理前图像
        img = np.asarray(Image.open(out / f"{n}.png"))
        mask = np.asarray(Image.open(out / f"{n}_mask.png"))
        orig = np.asarray(Image.open(out / f"{n}_original.png"))
        assert np.array_equal(img, v.image), f"{n}: 保存的预处理后图像与内存不一致"
        assert mask.ndim == 2 and mask.dtype == np.uint8 and np.array_equal(mask, v.image[..., 3]), f"{n}: mask 应是 8-bit 单通道 alpha"
        assert np.array_equal(orig, v.original), f"{n}: 保存的预处理前图像与内存不一致"
        assert orig.shape[:2] == (256, 256) and img.shape == (S, S, 4)
        # 预处理前的图像就是输入文件本身（带 alpha 的输入不改像素）
        assert np.array_equal(orig, np.asarray(Image.open(full_sample.view_paths[n]).convert("RGBA")))
        # 变换矩阵、包围盒、相机
        np.testing.assert_allclose(entry["transform_original_to_processed"], v.transform, atol=1e-12)
        assert entry["bbox_original"] == list(v.bbox_original)
        assert entry["source_path"] == full_sample.view_paths[n]
        for key in ("image", "mask", "original"):
            assert (out / entry[key].split("/")[-1]).exists()
        cam = Camera.from_dict(cams[n])
        np.testing.assert_allclose(cam.c2w, v.camera.c2w, atol=1e-12)
        assert cam.fx == pytest.approx(v.camera.fx) and (cam.width, cam.height) == (S, S)
        assert entry["camera"] == cams[n]
    # worker_views 指向刚保存的文件
    for wv in prep.worker_views(out):
        assert (out / f"{wv['name']}.png").samefile(wv["image"]) and (out / f"{wv['name']}_mask.png").samefile(wv["mask"])


# ----------------------------------------------------------------------------
# preprocess.enabled = false
# ----------------------------------------------------------------------------
def test_preprocess_disabled_leaves_images_untouched(uneven_views):
    prep = preprocess_views(uneven_views, preprocess={"enabled": False, "canvas_size": S})
    for n, v in prep.views.items():
        src = np.asarray(uneven_views[n])
        assert v.image.shape == src.shape, f"{n}: 关闭预处理后图像尺寸不应改变"
        assert np.array_equal(v.image, src), f"{n}: 关闭预处理后像素不应改变"
        assert np.array_equal(v.image, v.original)
        np.testing.assert_allclose(v.transform, np.eye(3), atol=0, err_msg="关闭预处理时变换矩阵应为单位阵")
        h, w = src.shape[:2]
        assert (v.camera.width, v.camera.height) == (w, h), "相机分辨率应等于原图尺寸"
        assert v.camera.azimuth_deg == pytest.approx(view_azimuth(n))
        assert list(v.bbox_original) == list(foreground_bbox(src[..., 3]))


def test_preprocess_disabled_via_sample_config(sample_factory, small_config):
    sample = sample_factory()
    cfg = deep_merge(deep_merge(default_config(), small_config), {"preprocess": {"enabled": False}})
    prep = sample.prepare(cfg)
    for n, v in prep.views.items():
        src = np.asarray(Image.open(sample.view_paths[n]).convert("RGBA"))
        assert np.array_equal(v.image, src), f"{n}: preprocess.enabled=false 时不应改动输入图"
    # 样本级覆盖：ReconstructionInput.preprocess 优先于全局配置
    sample2 = sample_factory(preprocess={"enabled": False})
    prep2 = sample2.prepare(deep_merge(default_config(), small_config))
    assert prep2.preprocess["enabled"] is False
    assert np.array_equal(prep2.views["front"].image,
                          np.asarray(Image.open(sample2.view_paths["front"]).convert("RGBA")))


def test_prepare_is_memoized_per_config(sample_factory, small_config):
    sample = sample_factory()
    cfg = deep_merge(default_config(), small_config)
    a, b = sample.prepare(cfg), sample.prepare(cfg)
    assert a is b, "同一配置下 prepare 应复用同一份预处理结果（所有方法共用，保证公平）"
    c = sample.prepare(deep_merge(cfg, {"preprocess": {"canvas_size": 128}}))
    assert c is not a and c.views["front"].image.shape == (128, 128, 4)


# ----------------------------------------------------------------------------
# 背景移除
# ----------------------------------------------------------------------------
def _white_bg_figure() -> Image.Image:
    """白底 RGB 图：红色矩形（内部有一块与边框不连通的白色“眼白”）。"""
    arr = np.full((120, 100, 3), 255, dtype=np.uint8)
    arr[20:100, 30:70] = (200, 30, 30)
    arr[40:55, 42:58] = (255, 255, 255)
    return Image.fromarray(arr, "RGB")


def test_solid_background_removal():
    rgba, info = extract_alpha(_white_bg_figure(), "auto")
    assert info["mode_used"] == "solid", "没有 alpha 通道的图在 auto 模式下应走纯色背景移除"
    np.testing.assert_allclose(info["background_color"], [255, 255, 255], atol=1.0, err_msg="应估计出白色背景")
    a = rgba[..., 3]
    assert a[:15].max() == 0 and a[:, :25].max() == 0 and a[105:].max() == 0 and a[:, 75:].max() == 0, "背景应完全透明"
    assert a[25:95, 35:65].min() == 255, "前景内部（含与边框不连通的白色区域）应保持不透明"
    assert a[45, 50] == 255, "角色内部的白色（眼白/白衣服）不能被当成背景删除"
    assert foreground_bbox(a) == (30, 20, 70, 100), "抠出的前景包围盒应等于红色矩形"
    np.testing.assert_array_equal(rgba[60, 35, :3], [200, 30, 30])


def test_solid_background_removal_non_white_and_tolerance():
    arr = np.full((80, 80, 3), (30, 180, 60), dtype=np.uint8)           # 绿幕
    rng = np.random.default_rng(0)
    arr = np.clip(arr.astype(int) + rng.integers(-4, 5, arr.shape), 0, 255).astype(np.uint8)   # 轻微噪声
    arr[20:60, 25:55] = (240, 240, 240)
    alpha, bg = solid_background_alpha(arr, tolerance=18.0)
    np.testing.assert_allclose(bg, [30, 180, 60], atol=3.0)
    assert alpha[:18].max() == 0 and alpha[22:58, 27:53].min() == 255
    # 容差太小：带噪声的背景移除不干净
    alpha_tight, _ = solid_background_alpha(arr, tolerance=0.5)
    assert (alpha_tight > 0).sum() > (alpha > 0).sum()


def test_extract_alpha_modes():
    rgba_img = ellipse_rgba(64, 64, (10, 10, 54, 54))
    out, info = extract_alpha(rgba_img, "auto")
    assert info["mode_used"] == "alpha", "带有意义 alpha 的图在 auto 模式下应直接使用 alpha"
    assert np.array_equal(out, np.asarray(rgba_img)), "alpha 模式不应改动像素"
    out, info = extract_alpha(rgba_img, "none")
    assert out[..., 3].min() == 255, "none 模式整幅图视为前景"
    out, info = extract_alpha(_white_bg_figure(), "alpha")
    assert out[..., 3].min() == 255, "alpha 模式下没有 alpha 通道的图视为全不透明"
    out, info = extract_alpha(_white_bg_figure(), "solid")
    assert info["mode_used"] == "solid" and out[..., 3].min() == 0
    # 全不透明的 RGBA（alpha 没有信息量）在 auto 模式下退回纯色背景移除
    opaque = _white_bg_figure().convert("RGBA")
    out, info = extract_alpha(opaque, "auto")
    assert info["mode_used"] == "solid" and out[0, 0, 3] == 0
    with pytest.raises(ValueError):
        extract_alpha(rgba_img, "magic")


def test_white_background_input_matches_alpha_input(full_sample, small_config, tmp_path):
    """同一组图分别以“透明背景 PNG”和“白底 JPG/PNG（无 alpha）”输入，预处理得到的前景应基本一致。"""
    cfg = deep_merge(default_config(), small_config)
    ref = full_sample.prepare(cfg)
    white = {}
    for n, p in full_sample.view_paths.items():
        a = np.asarray(Image.open(p).convert("RGBA")).astype(np.float32) / 255.0
        rgb = a[..., :3] * a[..., 3:4] + (1.0 - a[..., 3:4])
        q = tmp_path / f"{n}.png"
        Image.fromarray((rgb * 255 + 0.5).astype(np.uint8), "RGB").save(q)
        white[n] = str(q)
    prep = preprocess_views(white, preprocess=cfg["preprocess"], camera_cfg=cfg["camera"])
    from scipy import ndimage

    for n, v in prep.views.items():
        assert v.info["mode_used"] == "solid"
        a, b = v.mask > 127, ref.views[n].mask > 127
        iou = (a & b).sum() / (a | b).sum()
        # 256 像素的小图上，抗锯齿边缘像素在两种输入下的归属会差 1 像素左右（周长/面积比很大），
        # 再加上封闭空洞不会被移除，因此 IoU 阈值取 0.92，并额外要求差异只出现在轮廓附近的窄带内。
        assert iou > 0.92, f"{n}: 白底输入与透明背景输入的前景 IoU={iou:.4f}"
        # 在原图分辨率下比较抠出的 alpha（两者没有缩放差异）
        ao, bo = v.original[..., 3] > 127, ref.views[n].original[..., 3] > 127
        # 真实覆盖率 > 0 的像素（含 alpha<0.5 的抗锯齿细尖）都可能在白底图里显出颜色，算作合法前景
        # 被前景完全包围、与边框不连通的空洞（如下垂手臂与躯干之间的缝隙）按设计不会被移除
        # （“只移除与边框连通的区域”，以免误删角色内部的白色），因此与填洞后的真实前景比较。
        any_cov = ref.views[n].original[..., 3] > 0
        allowed = ndimage.binary_fill_holes(ndimage.binary_dilation(any_cov, iterations=1))
        outside = ao & ~allowed
        assert outside.sum() == 0, f"{n}: 白底抠图在真实前景 1 像素之外出现了 {outside.sum()} 个前景像素（背景没去干净）"
        # 与边框连通的纯白部件（如侧面露出的白色徽章）会被当成背景，这是纯色抠图的固有局限，只允许极少量
        lost = ndimage.binary_erosion(bo, iterations=2) & ~ao
        assert lost.sum() < 0.005 * bo.sum(), f"{n}: 白底抠图丢失了 {lost.sum()} 个内部前景像素"
        assert v.transform[0, 0] == pytest.approx(ref.views[n].transform[0, 0], rel=0.02)
        np.testing.assert_allclose(v.bbox_original, ref.views[n].bbox_original, atol=2)


def test_load_image_modes(tmp_path):
    gray = tmp_path / "g.png"
    Image.new("L", (8, 8), 128).save(gray)
    assert load_image(gray).mode == "RGB"
    pal = tmp_path / "p.png"
    Image.new("RGBA", (8, 8), (255, 0, 0, 0)).convert("P").save(pal, transparency=0)
    assert load_image(pal).mode in ("RGB", "RGBA")
    rgba = tmp_path / "a.png"
    Image.new("RGBA", (8, 8), (1, 2, 3, 4)).save(rgba)
    assert load_image(rgba).mode == "RGBA"


# ----------------------------------------------------------------------------
# 设定图切分
# ----------------------------------------------------------------------------
def _sheet(widths=(100, 100, 100, 100), height=120, gap_fill=True) -> Image.Image:
    """横向排列的四视图设定图：每格里一个颜色不同的椭圆。"""
    colors = [(200, 60, 60), (60, 160, 60), (60, 60, 200), (200, 200, 40)]
    sheet = Image.new("RGBA", (sum(widths), height), (0, 0, 0, 0))
    x = 0
    d = ImageDraw.Draw(sheet)
    for w, c in zip(widths, colors):
        d.ellipse([x + 15, 10, x + w - 16, height - 11], fill=(*c, 255))
        x += w
    return sheet


def _dominant_color(img: Image.Image):
    a = np.asarray(img.convert("RGBA"))
    return tuple(int(x) for x in np.median(a[a[..., 3] > 200][:, :3], axis=0))


def test_split_sheet_equal():
    parts = split_sheet(_sheet())
    assert list(parts) == ["front", "left", "back", "right"], "默认从左到右是 front / left / back / right"
    for p in parts.values():
        assert p.size == (100, 120)
    assert _dominant_color(parts["front"]) == (200, 60, 60)
    assert _dominant_color(parts["left"]) == (60, 160, 60)
    assert _dominant_color(parts["back"]) == (60, 60, 200)
    assert _dominant_color(parts["right"]) == (200, 200, 40)
    # 自定义视图名与数量：切几个就是几个，不会补全
    two = split_sheet(_sheet((100, 100)), view_names=("front", "back"))
    assert list(two) == ["front", "back"] and two["front"].size == (100, 120)


def test_split_sheet_boundaries_and_gap():
    widths = (80, 140, 90, 110)                     # 不等宽
    sheet = _sheet(widths)
    parts = split_sheet(sheet, boundaries=[80, 220, 310])
    assert [p.size[0] for p in parts.values()] == list(widths), "应按用户给出的分割位置切分"
    assert _dominant_color(parts["back"]) == (60, 60, 200)
    gap = split_sheet(sheet, mode="gap")
    assert list(gap) == ["front", "left", "back", "right"]
    cuts = np.cumsum([p.size[0] for p in gap.values()])[:-1]
    np.testing.assert_allclose(cuts, [80, 220, 310], atol=2, err_msg="gap 模式应在视图之间的空白处切分")
    for name, p in gap.items():
        a = np.asarray(p)[..., 3]
        assert a[:, 0].max() == 0 and a[:, -1].max() == 0, f"gap 切分不应切到 {name} 的前景"
    # 等宽切分在不等宽的图上会切到前景——确认 gap/boundaries 的结果与 equal 不同
    eq = split_sheet(sheet, mode="equal")
    assert [p.size[0] for p in eq.values()] == [105, 105, 105, 105]


def test_split_sheet_errors():
    sheet = _sheet()
    with pytest.raises(ValueError):
        split_sheet(sheet, boundaries=[100, 200])                 # 数量不对
    with pytest.raises(ValueError):
        split_sheet(sheet, boundaries=[200, 100, 300])            # 不递增
    with pytest.raises(ValueError):
        split_sheet(sheet, mode="smart")
    solid = Image.new("RGBA", (400, 100), (200, 60, 60, 255))
    with pytest.raises(ValueError):
        split_sheet(solid, mode="gap", remove_background="alpha")  # 没有空隙，自动切分应报错而不是瞎切


def test_reconstruction_input_from_sheet(tmp_path):
    from animemv3d.types import ReconstructionInput

    sheet_path = tmp_path / "sheet.png"
    _sheet().save(sheet_path)
    work = tmp_path / "pytest_sheet_char"
    sample = ReconstructionInput.from_sheet(sheet_path, work)
    assert sample.name == "pytest_sheet_char"
    assert sample.available_views == ["front", "back", "left", "right"]
    for n in sample.available_views:
        assert (work / f"{n}.png").exists()
    assert _dominant_color(Image.open(sample.left)) == (60, 160, 60), "from_sheet 默认顺序 front/left/back/right"
    # 只切出 3 个视图：缺失的视图不会被生成
    work3 = tmp_path / "pytest_sheet_char3"
    s3 = ReconstructionInput.from_sheet(sheet_path, work3, view_names=("front", "left", "back"),
                                        boundaries=[100, 200])
    assert s3.available_views == ["front", "back", "left"] and s3.right is None
    assert not (work3 / "right.png").exists()


# ----------------------------------------------------------------------------
# 预处理后相机与图像的一致性
# ----------------------------------------------------------------------------
def test_prepared_cameras_reproject_ground_truth(full_sample, small_config, test_mesh):
    """预处理把图像缩放/平移后，相机必须同步：GT 网格在预处理后相机下的轮廓应与预处理后的 mask 重合。"""
    prep = full_sample.prepare(deep_merge(default_config(), small_config))
    assert prep.calibrated is False
    assert prep.ortho_scale == pytest.approx(1.0 / 0.85), "人物高度 1 个世界单位占画布 0.85"
    for n, v in prep.views.items():
        sil = render_silhouette(test_mesh, v.camera, 1) > 0.5
        m = v.mask > 127
        iou = (sil & m).sum() / (sil | m).sum()
        assert iou > 0.97, f"{n}: GT 轮廓与预处理后 mask 的 IoU={iou:.4f}（相机与图像没有同步？）"


@pytest.mark.parametrize("camera_type", ["orthographic", "perspective"])
def test_calibrated_cameras_follow_image_transform(sample_factory, small_config, test_mesh, dataset_inputs,
                                                   perspective_dataset_inputs, camera_type):
    """cameras.json 给出完整标定（c2w + K）时：预处理对图像做的缩放/平移同步写入内参。"""
    # 合成数据集的真实相机：标准相机 + generate_test_dataset 里的人为像素平移
    offsets = {"front": (0, 0), "back": (14, -9), "left": (-21, 6), "right": (9, 12)}
    specs = {}
    for n, (dx, dy) in offsets.items():
        cam = make_camera(view_azimuth(n), 0.0, camera_type, 256, 256, ortho_scale=1.0 / 0.8, name=n)
        cam = cam.with_image_affine(1.0, dx, dy)
        specs[n] = {"c2w": cam.c2w.tolist(), "K": cam.K.tolist(), "type": camera_type, "near": cam.near, "far": cam.far}
    src = dataset_inputs if camera_type == "orthographic" else perspective_dataset_inputs
    sample = sample_factory(cameras_json={"views": specs, "camera_type": camera_type}, src_dir=src)
    assert sample.camera_type == camera_type
    prep = sample.prepare(deep_merge(default_config(), small_config))
    assert prep.calibrated is True, "含 c2w/K 的输入应被标记为已标定"
    for n, v in prep.views.items():
        M = v.transform
        # 新旧相机的投影满足 uv' = M · uv
        cam0 = make_camera(view_azimuth(n), 0.0, camera_type, 256, 256, ortho_scale=1.0 / 0.8).with_image_affine(1.0, *offsets[n])
        pts = np.random.default_rng(1).uniform(-0.4, 0.4, (20, 3))
        uv0, _ = cam0.project(pts)
        uv1, _ = v.camera.project(pts)
        np.testing.assert_allclose(uv1, uv0 * M[0, 0] + M[:2, 2], atol=1e-6,
                                   err_msg=f"{n}: 预处理没有把图像变换同步到相机内参")
        np.testing.assert_allclose(v.camera.c2w, cam0.c2w, atol=1e-9, err_msg="预处理不应改变已标定相机的外参")
        sil = render_silhouette(test_mesh, v.camera, 1) > 0.5
        m = v.mask > 127
        iou = (sil & m).sum() / (sil | m).sum()
        assert iou > 0.97, f"{n}: 已标定相机下 GT 轮廓与预处理后 mask 的 IoU={iou:.4f}"


def test_non_standard_view_requires_camera():
    img = ellipse_rgba(64, 64, (10, 10, 54, 54))
    with pytest.raises(ValueError):
        preprocess_views({"three_quarter": img}, preprocess=PP)
    prep = preprocess_views({"three_quarter": img}, preprocess=PP,
                            camera_specs={"three_quarter": {"azimuth_deg": 45.0, "elevation_deg": 10.0}})
    cam = prep.views["three_quarter"].camera
    assert cam.azimuth_deg == pytest.approx(45.0) and cam.elevation_deg == pytest.approx(10.0)


def test_prepared_view_helpers(uneven_views):
    prep = preprocess_views(uneven_views, preprocess=PP, camera_type="perspective")
    v = prep.views["front"]
    assert np.array_equal(v.mask, v.image[..., 3])
    white = v.rgb_on_white
    assert white.shape == (S, S, 3) and tuple(white[0, 0]) == (255, 255, 255), "透明区域合成到白底"
    assert prep.camera_type == "perspective" and not v.camera.is_orthographic
    # 透视相机下：人物高度仍对应 1 个世界单位（过原点的平面上）
    top = v.camera.project(np.array([[0, 0.5, 0.0], [0, -0.5, 0.0]]))[0][:, 1]
    assert top[1] - top[0] == pytest.approx(prep.preprocess["_character_height_px"], abs=1e-6)
    assert prep.ortho_scale == pytest.approx(S / prep.preprocess["_character_height_px"])
