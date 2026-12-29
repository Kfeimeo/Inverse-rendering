# -*- coding: utf-8 -*-
"""法线 + 轮廓引导的网格优化（normal_worker 的 ``stage="optimize"``）。

本模块是 **本项目自己编写的实验性基线**，不是任何论文的官方实现：

- 网格优化器 / 连续重网格化：直接调用官方 continuous-remeshing 的 ``core.opt.MeshOptimizer``
  （Palfinger 2022，MIT），不重新实现；
- 可微渲染：有 CUDA 时用 nvdiffrast（rasterize + interpolate + antialias）；
  没有 CUDA 时退回 CPU 路径：用项目自带的 numba 软件光栅化器求可见性（face_id / 重心坐标，不可导），
  再在 torch 里对顶点法线做重心插值（可导），轮廓项改用“目标轮廓有符号距离场”形式（可导）；
- 损失：``L_total = λ_normal·L_normal + λ_mask·L_silhouette + λ_lap·L_laplacian + λ_edge·L_edge``。

请求约定（docs/WORKER_PROTOCOL.md 之上的扩展字段）：

- ``req["views"]``：canonical 世界系下的输入视图（图片、mask、相机）；
- ``req["extra"]["init_mesh"]``：初始网格路径（**已在 canonical 世界系中、与相机对齐**）；
- ``req["extra"]["normal_maps"]``：``{视图名: *_normal_cam.npy}``（OpenGL 相机空间，行序自上而下，背景为 0）；
- ``req["extra"]["remeshing_repo_dir"]``：third_party/continuous-remeshing；
- ``req["extra"]["rasterizer_path"]``：src/animemv3d/rendering/rasterizer.py（CPU 路径用，按文件路径加载）；
- ``req["params"]``：见 configs/normal_remesh.yaml 的 ``optimize`` 小节。

输出网格仍在 canonical 世界系（``raw_to_canonical`` 为单位阵）。
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import _common as C

DEFAULTS: Dict[str, Any] = {
    "backend": "auto",              # auto | nvdiffrast | cpu
    "iterations": 300,
    "render_resolution": 512,       # 优化时的渲染分辨率（最长边；目标法线/mask 会缩放到该分辨率）
    "lambda_normal": 1.0,
    "lambda_mask": 1.0,
    "lambda_lap": 0.1,
    "lambda_edge": 0.1,
    "silhouette_mode": "auto",      # auto | antialias（仅 nvdiffrast）| sdf | both
    "normal_facing_power": 0.0,     # >0 时按目标法线朝向相机的程度 (n_z^p) 给像素加权
    "normal_valid_threshold": 0.5,  # 目标法线模长大于该值才参与法线损失
    "use_remeshing": "auto",        # auto：初始网格是封闭流形时启用；true：强制；false：固定拓扑
    "lr": 0.3,                      # 以下为 MeshOptimizer 的官方参数（默认值与官方一致，edge_len_lims 除外）
    "betas": [0.8, 0.8, 0.0],
    "gammas": [0.0, 0.0, 0.0],
    "nu_ref": 0.3,
    "edge_len_lims": [0.005, 0.05],
    "edge_len_tol": 0.5,
    "gain": 0.2,
    "optimizer_laplacian_weight": 0.02,
    "ramp": 1.0,
    "grad_lim": 10.0,
    "remesh_interval": 1,
    "local_edgelen": True,
    "init_ref_len": None,           # 不为空时把 MeshOptimizer 的初始参考边长设为该值（官方默认从 edge_len_lims 上限开始）
    "adam_lr": 1.0e-3,              # 固定拓扑模式（不重网格化）下 Adam 的学习率（世界单位，角色高度为 1）
    "save_interval": 50,            # 每隔多少步保存一次中间网格（0 = 不保存）
    "log_interval": 10,
    "max_vertices": 400000,         # 安全上限：重网格化后顶点数超过该值则报错停止
}


# ----------------------------------------------------------------------------
# 相机与目标图
# ----------------------------------------------------------------------------
class ViewData:
    """一个视图在优化分辨率下的相机参数与监督信号（全部为 torch 张量）。"""

    def __init__(self, name: str):
        self.name = name
        self.ortho = True
        self.R = None          # (3,3) c2w 旋转
        self.t = None          # (3,) 相机位置
        self.fx = self.fy = self.cx = self.cy = 0.0
        self.H = self.W = 0
        self.mask = None       # (H,W) float [0,1]
        self.sdf = None        # (H,W) float，目标轮廓有符号距离（单位：图像高度的比例；轮廓外为正）
        self.normal = None     # (H,W,3) 目标法线（OpenGL 相机空间）；无法线图时为 None
        self.valid = None      # (H,W) bool，目标法线有效区域


def _render_size(width: int, height: int, res: int) -> Tuple[int, int]:
    k = float(res) / max(width, height)
    return max(8, int(round(width * k))), max(8, int(round(height * k)))


def load_views(req: Dict[str, Any], params: Dict[str, Any], device) -> List[ViewData]:
    """读取相机、mask、法线图并缩放到优化分辨率。"""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from scipy import ndimage

    normal_maps = dict(req["extra"].get("normal_maps") or {})
    res = int(params["render_resolution"])
    thr = float(params["normal_valid_threshold"])
    out: List[ViewData] = []
    for v in req["views"]:
        cam = v["camera"]
        vd = ViewData(v["name"])
        W0, H0 = int(cam["width"]), int(cam["height"])
        vd.W, vd.H = _render_size(W0, H0, res)
        sx, sy = vd.W / W0, vd.H / H0
        K = np.asarray(cam["K"], dtype=np.float64)
        vd.fx, vd.fy, vd.cx, vd.cy = K[0, 0] * sx, K[1, 1] * sy, K[0, 2] * sx, K[1, 2] * sy
        vd.ortho = str(cam["type"]).lower().startswith("ortho")
        c2w = torch.tensor(cam["c2w"], dtype=torch.float32, device=device)
        vd.R, vd.t = c2w[:3, :3].contiguous(), c2w[:3, 3].contiguous()

        # ---- 轮廓 mask（优先用协议里的 mask 文件，否则取图片 alpha）----
        mpath = v.get("mask")
        if mpath and Path(mpath).exists():
            m = np.asarray(Image.open(mpath).convert("L"), dtype=np.float32) / 255.0
        else:
            img = Image.open(v["image"])
            if "A" not in img.getbands():
                raise ValueError(f"视图 {vd.name} 既没有 mask 文件也没有 alpha 通道，无法构造轮廓监督")
            m = np.asarray(img.getchannel("A"), dtype=np.float32) / 255.0
        mt = torch.from_numpy(m)[None, None]
        mt = F.interpolate(mt, size=(vd.H, vd.W), mode="area")[0, 0]
        vd.mask = mt.to(device)
        binm = (mt.numpy() > 0.5)
        if not binm.any():
            raise ValueError(f"视图 {vd.name} 的 mask 为空")
        d_out = ndimage.distance_transform_edt(~binm)
        d_in = ndimage.distance_transform_edt(binm)
        sdf = (d_out - d_in).astype(np.float32)
        sdf = np.where(sdf > 0, sdf - 0.5, sdf + 0.5) / float(vd.H)   # 轮廓线位于像素边界上
        vd.sdf = torch.from_numpy(sdf).to(device)

        # ---- 目标法线 ----
        npath = normal_maps.get(vd.name)
        if npath and Path(npath).exists():
            n = np.load(npath).astype(np.float32)
            if n.ndim != 3 or n.shape[2] != 3:
                raise ValueError(f"法线图 {npath} 形状应为 (H,W,3)，实际 {n.shape}")
            nt = torch.from_numpy(n).permute(2, 0, 1)[None]                       # 1,3,h,w
            val = (nt.norm(dim=1, keepdim=True) > thr).float()
            # 面积平均后重新归一化；只保留“缩放窗口内全部有效”的像素，避免边界混入背景
            n_s = F.interpolate(nt * val, size=(vd.H, vd.W), mode="area")
            v_s = F.interpolate(val, size=(vd.H, vd.W), mode="area")
            keep = (v_s[0, 0] > 0.999) & (n_s[0].norm(dim=0) > 1e-3) & torch.from_numpy(binm)
            n_s = F.normalize(n_s[0].permute(1, 2, 0), dim=-1, eps=1e-6)
            vd.normal = (n_s * keep[..., None]).to(device)
            vd.valid = keep.to(device)
        out.append(vd)
    return out


def project(vd: ViewData, verts):
    """世界顶点 (V,3) → 像素坐标 (V,2)（u 向右、v 向下）与沿视线方向的深度 (V,)。可导。"""
    import torch

    pc = (verts - vd.t) @ vd.R                      # 行向量右乘 R 等价于 R^T (x - t)
    depth = -pc[:, 2]
    if vd.ortho:
        u = vd.fx * pc[:, 0] + vd.cx
        v = vd.cy - vd.fy * pc[:, 1]
    else:
        safe = torch.clamp(depth, min=1e-6)
        u = vd.fx * pc[:, 0] / safe + vd.cx
        v = vd.cy - vd.fy * pc[:, 1] / safe
    return torch.stack([u, v], dim=-1), depth


# ----------------------------------------------------------------------------
# 网格工具（torch）
# ----------------------------------------------------------------------------
def vertex_normals(verts, faces):
    """面积加权顶点法线（世界系，已归一化）。"""
    import torch
    import torch.nn.functional as F

    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = torch.cross(v1 - v0, v2 - v0, dim=-1)       # 模长 = 2×面积，自带面积加权
    vn = torch.zeros_like(verts)
    for k in range(3):
        vn = vn.index_add(0, faces[:, k], fn)
    return F.normalize(vn, dim=-1, eps=1e-8)


def unique_edges(faces):
    import torch

    e = torch.cat([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], dim=0)
    e, _ = torch.sort(e, dim=1)
    return torch.unique(e, dim=0)


def laplacian_loss(verts, edges):
    """均匀拉普拉斯：‖v_i − mean_{j∈N(i)} v_j‖² 的均值，按平均边长的平方归一化（尺度无关）。"""
    import torch

    V = verts.shape[0]
    idx = torch.cat([edges[:, 0], edges[:, 1]])
    nbr = torch.cat([edges[:, 1], edges[:, 0]])
    acc = torch.zeros_like(verts).index_add(0, idx, verts[nbr])
    deg = torch.zeros(V, device=verts.device, dtype=verts.dtype).index_add(
        0, idx, torch.ones(idx.shape[0], device=verts.device, dtype=verts.dtype))
    mean_nbr = acc / deg.clamp(min=1.0)[:, None]
    mean_len = (verts[edges[:, 0]] - verts[edges[:, 1]]).norm(dim=-1).mean().detach().clamp(min=1e-8)
    return ((verts - mean_nbr) ** 2).sum(dim=-1).mean() / (mean_len ** 2)


def edge_loss(verts, edges):
    """边长正则：(len / mean_len − 1)² 的均值，惩罚边长不均匀（不会像 mean(len²) 那样整体收缩网格）。"""
    ln = (verts[edges[:, 0]] - verts[edges[:, 1]]).norm(dim=-1)
    mean_len = ln.mean().detach().clamp(min=1e-8)
    return ((ln / mean_len - 1.0) ** 2).mean()


def load_init_mesh(path: str):
    """读入初始网格并做最小清理（合并重复顶点、去掉退化面），返回 (vertices, faces, info)。"""
    import numpy as np
    import trimesh

    loaded = trimesh.load(path, process=False)
    if isinstance(loaded, trimesh.Scene):
        loaded = trimesh.util.concatenate([g for g in loaded.dump() if isinstance(g, trimesh.Trimesh)])
    v = np.asarray(loaded.vertices, dtype=np.float64)
    f = np.asarray(loaded.faces, dtype=np.int64)
    n_v0, n_f0 = len(v), len(f)
    # 按位置合并重复顶点（GLB 在 UV 接缝处会复制顶点；MeshOptimizer 需要共享顶点索引）
    key = np.round(v / 1e-7).astype(np.int64)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    v = v[first]
    f = inverse[f]
    ok = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])
    f = f[ok]
    used = np.unique(f)
    remap = np.full(len(v), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    v, f = v[used], remap[f]
    # 流形性检查：每条无向边恰好被两个面共享
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    info = {
        "init_vertices_loaded": int(n_v0), "init_faces_loaded": int(n_f0),
        "init_vertices": int(len(v)), "init_faces": int(len(f)),
        "init_boundary_edges": int((counts == 1).sum()),
        "init_nonmanifold_edges": int((counts > 2).sum()),
        "init_closed_manifold": bool((counts == 2).all()),
    }
    return v.astype(np.float32), f, info


def save_ply(path: Path, verts, faces) -> None:
    import numpy as np
    import trimesh

    v = verts.detach().cpu().numpy().astype(np.float64)
    f = faces.detach().cpu().numpy().astype(np.int64)
    trimesh.Trimesh(vertices=v, faces=f, process=False).export(str(path))


# ----------------------------------------------------------------------------
# 渲染后端
# ----------------------------------------------------------------------------
class CpuBackend:
    """numba 软件光栅化求可见性（不可导）+ torch 重心插值（可导）。"""

    name = "cpu-numba-rasterizer"
    supports_antialias = False

    def __init__(self, rasterizer_path: Optional[str]):
        path = Path(rasterizer_path) if rasterizer_path else (
            Path(__file__).resolve().parent.parent / "src" / "animemv3d" / "rendering" / "rasterizer.py")
        if not path.exists():
            raise FileNotFoundError(f"找不到软件光栅化器: {path}")
        # numba 的磁盘缓存按“模块名”反序列化：必须先注册到 sys.modules；
        # 缓存目录放到本环境内，避免与主环境（不同 Python / numba 版本）的缓存互相干扰。
        import os

        os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(sys.prefix) / ".numba_cache"))
        name = "_animemv3d_rasterizer"
        spec = importlib.util.spec_from_file_location(name, str(path))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)                 # 需要当前环境装有 numba
        self._rasterize = mod.rasterize

    def render(self, vd: ViewData, verts, faces, vnormals) -> Dict[str, Any]:
        import numpy as np
        import torch
        import torch.nn.functional as F

        uv, depth = project(vd, verts)
        w = torch.ones_like(depth) if vd.ortho else depth
        sv = torch.cat([uv, depth[:, None], w[:, None]], dim=1).detach().cpu().numpy().astype(np.float64)
        near = -1e30 if vd.ortho else 1e-6
        fid, bary, _ = self._rasterize(sv, faces.detach().cpu().numpy(), vd.H, vd.W, near=near)
        fid_t = torch.from_numpy(fid.astype(np.int64)).to(verts.device)
        hard = fid_t >= 0
        bary_t = torch.from_numpy(bary).to(verts.device)
        tri = faces[fid_t.clamp(min=0)]                                     # H,W,3
        n_world = (vnormals[tri] * bary_t[..., None]).sum(dim=2)            # H,W,3（对顶点可导）
        n_cam = F.normalize(n_world @ vd.R, dim=-1, eps=1e-6) * hard[..., None]
        return {"normal": n_cam, "hard": hard, "alpha": hard.float(), "fid": fid_t, "uv": uv}


class NvdiffrastBackend:
    """nvdiffrast（仅 CUDA）。输出行序已是自上而下（投影时把 y 取反，官方 continuous-remeshing 的同款做法）。"""

    name = "nvdiffrast"
    supports_antialias = True

    def __init__(self, device):
        import nvdiffrast.torch as dr

        self.dr = dr
        self.ctx = dr.RasterizeCudaContext(device=device)

    def render(self, vd: ViewData, verts, faces, vnormals) -> Dict[str, Any]:
        import torch
        import torch.nn.functional as F

        dr = self.dr
        uv, depth = project(vd, verts)
        d = depth.detach()
        near = float(d.min()) - 0.05
        far = float(d.max()) + 0.05
        if not vd.ortho:
            near = max(near, 1e-4)
        x = uv[:, 0] / vd.W * 2.0 - 1.0
        y = uv[:, 1] / vd.H * 2.0 - 1.0              # v 向下 → 第 0 行即图像顶部，无需再翻转
        z = (depth - near) / max(far - near, 1e-6) * 2.0 - 1.0
        w = torch.ones_like(depth) if vd.ortho else depth
        pos = torch.stack([x * w, y * w, z * w, w], dim=-1)[None].contiguous()   # 1,V,4 裁剪空间
        tri = faces.to(torch.int32).contiguous()
        rast, _ = dr.rasterize(self.ctx, pos, tri, resolution=(vd.H, vd.W), grad_db=False)
        n_cam_v = (vnormals @ vd.R)[None].contiguous()
        n_img, _ = dr.interpolate(n_cam_v, rast, tri)
        cover = torch.clamp(rast[..., 3:], max=1.0)
        n_img = F.normalize(n_img, dim=-1, eps=1e-6) * cover
        alpha = dr.antialias(cover, rast, pos, tri)                                # 轮廓梯度只来自这里
        fid = rast[0, ..., 3].long() - 1
        return {"normal": n_img[0], "hard": fid >= 0, "alpha": alpha[0, ..., 0], "fid": fid, "uv": uv}


def make_backend(params: Dict[str, Any], req: Dict[str, Any], device):
    want = str(params["backend"]).lower()
    use_cuda = device.type == "cuda"
    if want == "nvdiffrast" or (want == "auto" and use_cuda):
        if not use_cuda:
            raise RuntimeError("backend=nvdiffrast 需要 CUDA（nvdiffrast 0.4 没有 CPU 实现）")
        try:
            return NvdiffrastBackend(device)
        except Exception as e:  # noqa: BLE001
            if want == "nvdiffrast":
                raise
            C.log(f"[optimize] nvdiffrast 不可用（{type(e).__name__}: {e}），退回 CPU 光栅化后端")
    return CpuBackend(req["extra"].get("rasterizer_path"))


# ----------------------------------------------------------------------------
# 损失
# ----------------------------------------------------------------------------
def sample_sdf(vd: ViewData, uv):
    """在投影点处双线性采样目标轮廓 SDF（对 uv 可导）。"""
    import torch
    import torch.nn.functional as F

    gx = uv[:, 0] / vd.W * 2.0 - 1.0
    gy = uv[:, 1] / vd.H * 2.0 - 1.0
    grid = torch.stack([gx, gy], dim=-1)[None, None]                    # 1,1,V,2
    return F.grid_sample(vd.sdf[None, None], grid, mode="bilinear", padding_mode="border",
                         align_corners=False)[0, 0, 0]


def contour_vertices(out: Dict[str, Any], faces):
    """渲染轮廓线上的顶点：硬 mask 的边界像素所属三角形的顶点。返回 (顶点索引, 边界像素数)。"""
    import torch
    import torch.nn.functional as F

    hard = out["hard"]
    m = hard.float()[None, None]
    eroded = -F.max_pool2d(-m, kernel_size=3, stride=1, padding=1)
    # 图像边缘之外视为背景，保证贴边的前景像素也算轮廓
    border = torch.zeros_like(hard)
    border[0, :] = border[-1, :] = True
    border[:, 0] = border[:, -1] = True
    boundary = hard & ((eroded[0, 0] < 0.5) | border)
    n_bpx = int(boundary.sum())
    fids = torch.unique(out["fid"][boundary])
    if fids.numel() == 0:
        return fids, n_bpx
    return torch.unique(faces[fids].reshape(-1)), n_bpx


def silhouette_sdf_loss(vd: ViewData, out: Dict[str, Any], faces):
    """SDF 形式的轮廓损失（CPU 路径的可导替代，量纲与“mask L1 的像素均值”一致）。

    mask L1 = 两个轮廓之间的面积 / 总像素数。把这块面积沿渲染轮廓离散化：
    每个轮廓顶点代表 ℓ = 边界像素数 / 轮廓顶点数 个像素长的轮廓段，它到目标轮廓的距离为 |sdf|（像素），于是

        L ≈ ℓ / (H·W) · Σ_{v ∈ 渲染轮廓} |sdf_px(v)|                （轮廓顶点应落在目标轮廓线上）
          + ℓ / (H·W) · Σ_{v}            relu(sdf_px(v))            （任何顶点都不应投影到目标轮廓之外）
    """
    import torch

    sdf_px = sample_sdf(vd, out["uv"]) * float(vd.H)
    cv, n_bpx = contour_vertices(out, faces)
    if cv.numel() == 0:
        return torch.relu(sdf_px).sum() / float(vd.H * vd.W)
    scale = (n_bpx / float(cv.numel())) / float(vd.H * vd.W)
    return scale * (sdf_px[cv].abs().sum() + torch.relu(sdf_px).sum())


def compute_losses(views: List[ViewData], backend, verts, faces, params: Dict[str, Any], sil_mode: str):
    import torch

    vn = vertex_normals(verts, faces)
    edges = unique_edges(faces)
    l_normal = verts.new_zeros(())
    l_mask = verts.new_zeros(())
    n_normal_views = 0
    iou_acc = 0.0
    p = float(params["normal_facing_power"])
    for vd in views:
        out = backend.render(vd, verts, faces, vn)
        if vd.normal is not None:
            valid = vd.valid & out["hard"]
            if bool(valid.any()):
                cos = (out["normal"] * vd.normal).sum(dim=-1)
                wgt = valid.float()
                if p > 0:
                    wgt = wgt * vd.normal[..., 2].clamp(min=0.0) ** p
                l_normal = l_normal + ((1.0 - cos) * wgt).sum() / wgt.sum().clamp(min=1.0)
                n_normal_views += 1
        if sil_mode in ("antialias", "both"):
            l_mask = l_mask + (out["alpha"] - vd.mask).abs().mean()
        if sil_mode in ("sdf", "both"):
            l_mask = l_mask + silhouette_sdf_loss(vd, out, faces)
        with torch.no_grad():
            tgt = vd.mask > 0.5
            inter = (out["hard"] & tgt).sum().item()
            union = (out["hard"] | tgt).sum().item()
            iou_acc += inter / max(1, union)
    nv = max(1, len(views))
    l_normal = l_normal / max(1, n_normal_views)
    l_mask = l_mask / nv
    l_lap = laplacian_loss(verts, edges)
    l_edge = edge_loss(verts, edges)
    total = (float(params["lambda_normal"]) * l_normal + float(params["lambda_mask"]) * l_mask
             + float(params["lambda_lap"]) * l_lap + float(params["lambda_edge"]) * l_edge)
    return total, {"normal": float(l_normal), "mask": float(l_mask), "lap": float(l_lap),
                   "edge": float(l_edge), "total": float(total), "silhouette_iou": iou_acc / nv}


# ----------------------------------------------------------------------------
# 诊断图
# ----------------------------------------------------------------------------
def save_diagnostics(out_dir: Path, views: List[ViewData], backend, verts, faces, tag: str) -> Dict[str, str]:
    """保存“渲染法线 | 目标法线 | 轮廓差异”对比图。"""
    import numpy as np
    import torch
    from PIL import Image

    files: Dict[str, str] = {}
    with torch.no_grad():
        vn = vertex_normals(verts, faces)
        for vd in views:
            out = backend.render(vd, verts, faces, vn)
            pred = ((out["normal"] * 0.5 + 0.5) * out["hard"][..., None] + (~out["hard"])[..., None] * 1.0)
            if vd.normal is not None:
                tgt = (vd.normal * 0.5 + 0.5) * vd.valid[..., None] + (~vd.valid)[..., None] * 1.0
            else:
                tgt = torch.ones_like(pred)
            tm = vd.mask > 0.5
            diff = torch.ones_like(pred)
            diff[out["hard"] & tm] = torch.tensor([0.8, 0.8, 0.8], device=pred.device)
            diff[out["hard"] & ~tm] = torch.tensor([0.9, 0.2, 0.2], device=pred.device)   # 多出来的部分：红
            diff[~out["hard"] & tm] = torch.tensor([0.2, 0.3, 0.9], device=pred.device)   # 缺失的部分：蓝
            img = torch.cat([pred, tgt, diff], dim=1).clamp(0, 1).cpu().numpy()
            p = out_dir / f"compare_{tag}_{vd.name}.png"
            Image.fromarray((img * 255).astype(np.uint8)).save(p)
            files[f"optimize_compare_{tag}_{vd.name}"] = str(p)
    return files


def save_loss_curve(out_dir: Path, history: List[Dict[str, Any]], params: Dict[str, Any]) -> Dict[str, str]:
    files: Dict[str, str] = {}
    jp = out_dir / "loss_curve.json"
    with open(jp, "w", encoding="utf-8") as f:
        json.dump({"weights": {k: params[k] for k in ("lambda_normal", "lambda_mask", "lambda_lap", "lambda_edge")},
                   "history": history}, f, ensure_ascii=False, indent=1)
    files["loss_curve_json"] = str(jp)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        it = [h["iter"] for h in history]
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
        for key in ("total", "normal", "mask", "lap", "edge"):
            axes[0].plot(it, [max(h[key], 1e-12) for h in history], label=key)
        axes[0].set_yscale("log")
        axes[0].set_xlabel("iteration")
        axes[0].set_ylabel("loss (unweighted terms)")
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        axes[1].plot(it, [h["silhouette_iou"] for h in history], color="tab:green", label="silhouette IoU")
        axes[1].set_xlabel("iteration")
        axes[1].set_ylabel("silhouette IoU")
        ax2 = axes[1].twinx()
        ax2.plot(it, [h["n_faces"] for h in history], color="tab:gray", linestyle="--", label="#faces")
        ax2.set_ylabel("#faces")
        axes[1].grid(alpha=0.3)
        fig.tight_layout()
        pp = out_dir / "loss_curve.png"
        fig.savefig(pp, dpi=130)
        plt.close(fig)
        files["loss_curve_png"] = str(pp)
    except Exception as e:  # noqa: BLE001
        C.log(f"[optimize] 损失曲线绘图失败（不影响结果）：{type(e).__name__}: {e}")
    return files


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
def run_optimize(req: Dict[str, Any], resp: Dict[str, Any]) -> None:
    import numpy as np
    import torch

    params = dict(DEFAULTS)
    unknown = []
    for k, v in (req.get("params") or {}).items():
        if k in DEFAULTS:
            params[k] = v
        else:
            unknown.append(k)
    if unknown:
        C.log(f"[optimize] 忽略未知参数: {unknown}")

    extra = req["extra"]
    init_path = extra.get("init_mesh")
    if not init_path or not Path(init_path).exists():
        raise FileNotFoundError(f"extra.init_mesh 不存在: {init_path}")
    out_dir = Path(req["output_dir"])
    inter_dir = out_dir / "intermediate"
    inter_dir.mkdir(parents=True, exist_ok=True)

    timer = C.Timer()
    C.seed_everything(int(req["seed"]))
    use_cuda = req.get("device", "cuda") == "cuda" and C.cuda_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    C.reset_vram_stats()

    C.stage("optimize_setup")
    with timer("setup"):
        views = load_views(req, params, device)
        n_with_normal = sum(1 for v in views if v.normal is not None)
        if n_with_normal == 0 and float(params["lambda_normal"]) > 0:
            raise ValueError("extra.normal_maps 中没有任何可用的法线图，无法进行法线引导优化")
        v_np, f_np, info = load_init_mesh(init_path)
        backend = make_backend(params, req, device)
        sil_mode = str(params["silhouette_mode"]).lower()
        if sil_mode == "auto":
            sil_mode = "antialias" if backend.supports_antialias else "sdf"
        if sil_mode in ("antialias", "both") and not backend.supports_antialias:
            raise ValueError(f"silhouette_mode={sil_mode} 需要 nvdiffrast 后端；CPU 后端只支持 sdf")

        use_remesh = params["use_remeshing"]
        if isinstance(use_remesh, str):
            s = use_remesh.lower()
            use_remesh = info["init_closed_manifold"] if s == "auto" else s in ("true", "1", "yes")
        use_remesh = bool(use_remesh)
        if use_remesh and not info["init_closed_manifold"]:
            C.log("[optimize] 警告：初始网格不是封闭流形（边界边 "
                  f"{info['init_boundary_edges']}，非流形边 {info['init_nonmanifold_edges']}），"
                  "continuous-remeshing 可能失败")
        verts = torch.from_numpy(v_np).to(device)
        faces = torch.from_numpy(f_np).to(device)
        save_ply(out_dir / "mesh_init.ply", verts, faces)
        C.log(f"[optimize] 后端={backend.name} 轮廓损失={sil_mode} 重网格化={use_remesh} "
              f"视图={[v.name for v in views]}（含法线 {n_with_normal} 个）"
              f" 分辨率={views[0].W}x{views[0].H} 初始网格 V={len(v_np)} F={len(f_np)}")

        opt = None
        adam = None
        if use_remesh:
            cr_dir = extra.get("remeshing_repo_dir")
            if not cr_dir or not (Path(cr_dir) / "core" / "opt.py").exists():
                raise FileNotFoundError(f"找不到 continuous-remeshing 仓库: {cr_dir}（先运行 scripts/setup.py）")
            if cr_dir not in sys.path:
                sys.path.insert(0, cr_dir)
            from core.opt import MeshOptimizer            # 官方实现（需要 torch_scatter）

            opt = MeshOptimizer(
                verts, faces, lr=float(params["lr"]), betas=tuple(float(b) for b in params["betas"]),
                gammas=tuple(float(g) for g in params["gammas"]), nu_ref=float(params["nu_ref"]),
                edge_len_lims=tuple(float(e) for e in params["edge_len_lims"]),
                edge_len_tol=float(params["edge_len_tol"]), gain=float(params["gain"]),
                laplacian_weight=float(params["optimizer_laplacian_weight"]), ramp=float(params["ramp"]),
                grad_lim=float(params["grad_lim"]), remesh_interval=int(params["remesh_interval"]),
                local_edgelen=bool(params["local_edgelen"]))
            if params.get("init_ref_len") is not None:
                # 官方把初始参考边长设为 edge_len_lims 上限（先粗后细）；精修已有细节的网格时可改小
                with torch.no_grad():
                    opt._ref_len.fill_(float(params["init_ref_len"]))
            verts = opt.vertices
        else:
            verts = verts.clone().requires_grad_(True)
            adam = torch.optim.Adam([verts], lr=float(params["adam_lr"]))

    extra_files: Dict[str, str] = {"mesh_init": str(out_dir / "mesh_init.ply")}
    extra_files.update(save_diagnostics(out_dir, views, backend, verts.detach(), faces, "before"))

    C.stage("optimize_loop")
    iters = int(params["iterations"])
    save_iv = int(params["save_interval"])
    log_iv = max(1, int(params["log_interval"]))
    history: List[Dict[str, Any]] = []
    intermediates: List[str] = []
    t_loop = time.perf_counter()
    with timer("optimize"):
        for it in range(iters):
            if opt is not None:
                opt.zero_grad()
            else:
                adam.zero_grad(set_to_none=True)
            total, terms = compute_losses(views, backend, verts, faces, params, sil_mode)
            if not math.isfinite(terms["total"]):
                raise FloatingPointError(f"第 {it} 步损失出现 NaN/Inf: {terms}")
            total.backward()
            if verts.grad is None:
                raise RuntimeError("损失对顶点没有梯度（所有视图都没有覆盖到网格？）")
            terms.update({"iter": it, "n_vertices": int(verts.shape[0]), "n_faces": int(faces.shape[0]),
                          "time": time.perf_counter() - t_loop})
            history.append(terms)
            if it % log_iv == 0 or it == iters - 1:
                C.log(f"[optimize] it={it:4d} total={terms['total']:.5f} normal={terms['normal']:.5f} "
                      f"mask={terms['mask']:.5f} lap={terms['lap']:.4f} edge={terms['edge']:.4f} "
                      f"IoU={terms['silhouette_iou']:.4f} V={terms['n_vertices']} F={terms['n_faces']}")
            if opt is not None:
                opt.step()
                verts, faces = opt.remesh()
                if verts.shape[0] == 0 or faces.shape[0] == 0:
                    raise RuntimeError(f"第 {it} 步重网格化后网格塌缩为空（检查 edge_len_lims 与损失权重）")
                if verts.shape[0] > int(params["max_vertices"]):
                    raise RuntimeError(f"顶点数 {verts.shape[0]} 超过 max_vertices={params['max_vertices']}")
            else:
                adam.step()
            if save_iv > 0 and (it + 1) % save_iv == 0 and (it + 1) < iters:
                p = inter_dir / f"mesh_{it + 1:05d}.ply"
                save_ply(p, verts, faces)
                intermediates.append(str(p))

    C.stage("optimize_export")
    with timer("export"):
        verts_f = verts.detach()
        final_path = out_dir / "mesh_optimized.ply"
        save_ply(final_path, verts_f, faces)
        with torch.no_grad():
            _, final_terms = compute_losses(views, backend, verts_f, faces, params, sil_mode)
        final_terms.update({"iter": iters, "n_vertices": int(verts_f.shape[0]), "n_faces": int(faces.shape[0]),
                            "time": time.perf_counter() - t_loop})
        history.append(final_terms)
        extra_files.update(save_loss_curve(out_dir, history, params))
        extra_files.update(save_diagnostics(out_dir, views, backend, verts_f, faces, "after"))
        for i, p in enumerate(intermediates):
            extra_files[f"intermediate_{i:03d}"] = p

    resp["status"] = "success"
    resp["raw_mesh_path"] = str(final_path)
    resp["extra_files"].update(extra_files)
    resp["raw_to_canonical"] = np.eye(4).tolist()
    resp["timings"].update(timer.as_dict())
    resp.update(C.vram_stats())
    resp["metadata"].update({
        "stage": "optimize",
        "implementation": "AnimeMV3DBench experimental baseline（非任何论文的官方实现）",
        "optimizer": "continuous-remeshing MeshOptimizer（官方实现）" if opt is not None else "torch.optim.Adam（固定拓扑）",
        "render_backend": backend.name,
        "silhouette_loss": sil_mode,
        "use_remeshing": bool(opt is not None),
        "device": str(device),
        "iterations": iters,
        "render_resolution": [views[0].W, views[0].H],
        "views_used": [v.name for v in views],
        "views_with_normal": [v.name for v in views if v.normal is not None],
        "camera_model_used": "orthographic" if all(v.ortho for v in views) else "perspective/mixed",
        "loss_weights": {k: float(params[k]) for k in ("lambda_normal", "lambda_mask", "lambda_lap", "lambda_edge")},
        "loss_first": {k: history[0][k] for k in ("total", "normal", "mask", "lap", "edge", "silhouette_iou")},
        "loss_final": {k: final_terms[k] for k in ("total", "normal", "mask", "lap", "edge", "silhouette_iou")},
        "final_vertices": int(verts_f.shape[0]),
        "final_faces": int(faces.shape[0]),
        "params": {k: params[k] for k in DEFAULTS},
        **info,
    })
    del opt, adam, backend
    C.release_cuda()
