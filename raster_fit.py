"""可微光栅化（nvdiffrast）版的轮廓拟合，与 charrecon.Fitter（Mitsuba）做同一件事，便于对比。

需要 NVIDIA GPU：nvdiffrast 没有 CPU 模式。**本文件在没有 GPU 的环境里写成，未经实际运行验证**；
preflight() 会在开始实验前自检（成像方向、梯度是否非零），不通过会给出明确报错。

与 Mitsuba 版保持一致的地方：
  * 同样的输入（正交相机 + 轮廓遮罩）、同样的损失（L1 + soft IoU，按视图归一，正/背视图权重各半）；
  * 同样的两个阶段：整体缩放/平移 -> 顶点细化；
  * 细化用同样的 "Large Steps" 参数化：u = (I + λL) x，在 u 上做 Adam，每步解一次线性方程得到顶点；
  * 同样的位移上限（max_displacement_voxels）和位移正则。
不同的地方：轮廓梯度来自 nvdiffrast 的抗锯齿（解析、无噪声），而不是光线追踪的边界采样。
"""
from __future__ import annotations

import time

import numpy as np

DEFAULT = {
    "iters_global": 60, "lr_scale": 0.004, "lr_trans": 0.002, "max_log_scale": 0.15, "max_trans": 0.08,
    "iters_refine": 400, "lr": 0.0015, "lambda": 19.0, "max_displacement_voxels": 1.5,
    "w_l1": 1.0, "w_soft_iou": 1.0, "w_displacement": 0.05,
    "merge_opposite_ortho_weights": True, "log_every": 50,
}
STATE = {"ctx": None, "y_flip": None, "device": None}


def _mods():
    import torch
    import nvdiffrast.torch as dr
    return torch, dr


def context():
    torch, dr = _mods()
    if STATE["ctx"] is None:
        if not torch.cuda.is_available():
            raise RuntimeError("nvdiffrast 需要 CUDA GPU：torch.cuda.is_available() 为 False（Colab 请在 运行时 -> 更改运行时类型 里选 GPU）")
        STATE["device"] = torch.device("cuda")
        STATE["ctx"] = dr.RasterizeCudaContext(device=STATE["device"])
    return STATE["ctx"], STATE["device"]


def view_transforms(views, y_flip: bool, device):
    """每个正交视图一组 (A[3,3], b[3])：世界坐标 -> 裁剪坐标 (x, y, z)，w 恒为 1。
    x = 2u/W − 1，y = 2v/H − 1（u、v 是 charrecon.Camera.project 的像素坐标，v 向下），z = 沿视线的深度 / 4（近的小）。
    nvdiffrast 输出的第 0 行对应 y = −1，所以这样写出来的图像第 0 行就是图像顶部；y_flip 用于自检发现约定相反时翻转。"""
    torch, _ = _mods()
    A, B = [], []
    for v in views:
        c = v.camera
        if c.projection != "orthographic":
            raise ValueError(f"视图 {v.id}: 光栅化后端只支持正交相机")
        d, f, r, u = c.basis()
        t = np.asarray(c.target, float)
        W, H, k = c.width, c.height, float(c.ppu)
        cx, cy = c.center_offset_px
        ax, bx = (2 * k / W) * r, 2 * cx / W
        ay, by = -(2 * k / H) * u, 2 * cy / H
        if y_flip:
            ay, by = -ay, -by
        az = f / 4.0
        M = np.stack([ax, ay, az])
        A.append(M)
        B.append(np.array([bx, by, 0.0]) - M @ t)
    return (torch.tensor(np.stack(A), dtype=torch.float32, device=device),
            torch.tensor(np.stack(B), dtype=torch.float32, device=device))


def render_silhouettes(V, tri, A, B, size, antialias=True):
    """V[n,3]、tri[m,3] int32 -> [视图数, H, W] 的覆盖率图（antialias=True 时对顶点可导）。"""
    torch, dr = _mods()
    ctx, _ = context()
    xyz = torch.einsum("vij,nj->vni", A, V) + B[:, None, :]
    pos = torch.cat([xyz, torch.ones_like(xyz[..., :1])], -1).contiguous()
    rast, _ = dr.rasterize(ctx, pos, tri, resolution=[int(size[0]), int(size[1])])
    m = (rast[..., 3:4] > 0).float()
    if antialias:
        m = dr.antialias(m, rast, pos, tri)
    return m[..., 0]


def view_weights(views, merge=True):
    w = {v.id: float(getattr(v, "confidence", 1.0)) for v in views}
    if merge:
        import charrecon as cr
        for a, b in cr.opposite_ortho_pairs(views):
            w[a.id] *= 0.5
            w[b.id] *= 0.5
    s = sum(w.values())
    return [w[v.id] / s for v in views]


def calibrate(views, V, F, reference_masks, log=print) -> dict:
    """自检并确定成像方向：用 nvdiffrast 渲染 (V,F)，与 CPU 光栅化的参考遮罩比 IoU，取 y_flip ∈ {False, True} 中较好的一个。
    两种都对不上（IoU < 0.9）说明投影有别的问题，直接报错。再检查一次轮廓损失对顶点的梯度是否有限且非零。"""
    torch, _ = _mods()
    _, dev = context()
    Vt = torch.tensor(np.asarray(V), dtype=torch.float32, device=dev)
    tri = torch.tensor(np.asarray(F), dtype=torch.int32, device=dev)
    size = reference_masks[0].shape
    ref = torch.tensor(np.stack(reference_masks) > 0.5, device=dev)
    res = {}
    for flip in (False, True):
        A, B = view_transforms(views, flip, dev)
        with torch.no_grad():
            m = render_silhouettes(Vt, tri, A, B, size, antialias=False) > 0.5
        res[flip] = float((m & ref).sum() / ((m | ref).sum().clamp(min=1)))
    best = max(res, key=res.get)
    log(f"nvdiffrast 成像方向自检: IoU(y_flip=False)={res[False]:.4f}, IoU(y_flip=True)={res[True]:.4f} -> 使用 y_flip={best}")
    if res[best] < 0.9:
        raise RuntimeError(f"nvdiffrast 渲染与参考遮罩对不上（IoU {res}）：投影约定有误，请把这段输出发给开发者")
    STATE["y_flip"] = best
    A, B = view_transforms(views, best, dev)
    Vg = Vt.clone().requires_grad_(True)
    refm = torch.tensor(np.stack(reference_masks), dtype=torch.float32, device=dev)
    shifted = torch.roll(refm, 3, dims=2)                 # 故意错开 3 px，保证损失不为 0
    loss = (render_silhouettes(Vg, tri, A, B, size) - shifted).abs().mean()
    loss.backward()
    g = Vg.grad
    gn = float(g.norm())
    log(f"nvdiffrast 梯度自检: loss={float(loss):.5f}, |grad|={gn:.3e}, finite={bool(torch.isfinite(g).all())}")
    if not bool(torch.isfinite(g).all()) or gn == 0.0:
        raise RuntimeError("nvdiffrast 轮廓梯度为零或非有限：抗锯齿没有把梯度传到顶点")
    return {"iou_no_flip": res[False], "iou_flip": res[True], "y_flip": best, "grad_norm": gn, "loss": float(loss)}


class _LargeSteps:
    """u = (I + λL) x 的参数化（L 为组合拉普拉斯 D − A），与 mi.ad.LargeSteps 的默认形式一致。
    矩阵在 CPU 上分解一次；每步前向、反向各解一次（矩阵对称，所以反向用同一个分解）。"""

    def __init__(self, n, F, lam):
        import scipy.sparse as sp
        from scipy.sparse.linalg import splu
        F = np.asarray(F, np.int64)
        e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        e = np.unique(np.sort(e, 1), axis=0)
        Aj = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
        Aj = Aj + Aj.T
        L = sp.diags(np.asarray(Aj.sum(1)).ravel()) - Aj
        self.M = (sp.identity(n) + lam * L).tocsc()
        self.lu = splu(self.M)

    def to_differential(self, x_np):
        return self.M @ x_np

    def solve(self, u):
        torch, _ = _mods()
        lu = self.lu

        class Solve(torch.autograd.Function):
            @staticmethod
            def forward(ctx, u_):
                x = lu.solve(u_.detach().double().cpu().numpy())
                return torch.as_tensor(x, dtype=u_.dtype, device=u_.device)

            @staticmethod
            def backward(ctx, g):
                x = lu.solve(g.detach().double().cpu().numpy())
                return torch.as_tensor(x, dtype=g.dtype, device=g.device)
        return Solve.apply(u)


def fit(V0, F, views, voxel: float, cfg: dict = None, log=print):
    """从粗模 (V0, F) 出发拟合 views 的轮廓。返回 (V float64[n,3], info)。info["history"] 是逐步损失。"""
    torch, _ = _mods()
    c = {**DEFAULT, **(cfg or {})}
    _, dev = context()
    if STATE["y_flip"] is None:
        raise RuntimeError("请先调用 raster_fit.calibrate() 确定成像方向")
    t0 = time.time()
    V0 = np.asarray(V0, np.float64)
    F = np.asarray(F, np.int64)
    A, B = view_transforms(views, STATE["y_flip"], dev)
    tri = torch.tensor(F, dtype=torch.int32, device=dev)
    ref = torch.tensor(np.stack([v.mask for v in views]), dtype=torch.float32, device=dev)
    size = ref.shape[1:]
    vw = torch.tensor(view_weights(views, c["merge_opposite_ortho_weights"]), dtype=torch.float32, device=dev)
    base = torch.tensor(V0, dtype=torch.float32, device=dev)
    center = base.mean(0)
    max_disp = float(c["max_displacement_voxels"] * voxel)
    ls = _LargeSteps(len(V0), F, c["lambda"])

    g_s = torch.zeros(1, device=dev, requires_grad=True)
    g_t = torch.zeros(3, device=dev, requires_grad=True)
    u = torch.tensor(ls.to_differential(V0), dtype=torch.float32, device=dev, requires_grad=True)

    def vertices(refine):
        if refine:
            disp = ls.solve(u) - base
            n = disp.norm(dim=1, keepdim=True)
            disp = disp * torch.clamp(max_disp / (n + 1e-12), max=1.0)      # 位移限幅
            x = base + disp
        else:
            disp, x = None, base
        return center + torch.exp(g_s) * (x - center) + g_t, disp

    def loss_fn(refine):
        x, disp = vertices(refine)
        img = render_silhouettes(x, tri, A, B, size)
        l1 = ((img - ref).abs().mean((1, 2)) * vw).sum()
        inter = (img * ref).sum((1, 2))
        union = (img + ref - img * ref).sum((1, 2))
        siou = ((1.0 - inter / (union + 1e-6)) * vw).sum()
        terms = {"l1": l1, "soft_iou": siou}
        total = c["w_l1"] * l1 + c["w_soft_iou"] * siou
        if disp is not None and c["w_displacement"] > 0:
            dreg = (disp ** 2).sum(1).mean() / voxel ** 2
            terms["displacement"] = dreg
            total = total + c["w_displacement"] * dreg
        return total, terms, x

    history, step = [], 0
    best = {"loss": float("inf"), "V": V0.copy(), "step": -1, "stage": "init"}

    def run(stage, params, lrs, iters, refine, bounds=None):
        nonlocal step
        if iters <= 0:
            return
        opt = torch.optim.Adam([{"params": [p], "lr": lr} for p, lr in zip(params, lrs)])
        for it in range(iters):
            opt.zero_grad(set_to_none=True)
            total, terms, x = loss_fn(refine)
            lv = float(total)
            if not np.isfinite(lv):
                log(f"[raster/{stage}] 损失非有限，停止并回退到最佳检查点 (step {best['step']})")
                break
            if lv < best["loss"]:
                best.update(loss=lv, V=x.detach().double().cpu().numpy(), step=step, stage=stage,
                            state=(g_s.detach().clone(), g_t.detach().clone(), u.detach().clone()))
            total.backward()
            gn = float(sum((p.grad ** 2).sum() for p in params if p.grad is not None) ** 0.5)
            if not np.isfinite(gn):
                log(f"[raster/{stage}] 梯度非有限，停止并回退到最佳检查点 (step {best['step']})")
                break
            opt.step()
            if bounds:
                with torch.no_grad():
                    for p, b in zip(params, bounds):
                        p.clamp_(-b, b)
            history.append({"step": step, "stage": stage, "total": lv, "grad_norm": gn, **{k: float(v) for k, v in terms.items()}})
            if (it + 1) % c["log_every"] == 0 or it == iters - 1:
                log(f"[raster/{stage}] it {it + 1:4d}/{iters}  loss {lv:.5f}  |grad| {gn:.3e}  (最佳 {best['loss']:.5f} @ {best['step']})")
            step += 1
        with torch.no_grad():                               # 恢复最佳状态再进入下一阶段
            if "state" in best:
                g_s.copy_(best["state"][0]); g_t.copy_(best["state"][1]); u.copy_(best["state"][2])

    with torch.no_grad():
        l0 = float(loss_fn(False)[0])
    run("global", [g_s, g_t], [c["lr_scale"], c["lr_trans"]], c["iters_global"], False,
        bounds=[c["max_log_scale"], c["max_trans"]])
    run("refine", [u], [c["lr"]], c["iters_refine"], True)
    with torch.no_grad():                                   # 最后一步之后的状态也参与"最佳"比较
        total, _, x = loss_fn(True)
        if float(total) < best["loss"]:
            best.update(loss=float(total), V=x.double().cpu().numpy(), step=step, stage="refine")
    V = best["V"]
    n0 = np.cross(V0[F[:, 1]] - V0[F[:, 0]], V0[F[:, 2]] - V0[F[:, 0]])
    n1 = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    info = {"loss_start": l0, "loss_best": best["loss"], "best_step": best["step"], "steps": step,
            "seconds": time.time() - t0, "finite": bool(np.isfinite(V).all()),
            "flipped_frac": float((np.einsum("ij,ij->i", n0, n1) < 0).mean()),
            "max_disp_voxels": float(np.linalg.norm(V - V0, axis=1).max() / voxel),
            "y_flip": STATE["y_flip"], "config": c, "history": history}
    return V, info
