# -*- coding: utf-8 -*-
"""UV 展开（xatlas）。"""
from __future__ import annotations

from typing import Tuple

import numpy as np

from ..geometry.mesh import MeshData


def unwrap(mesh: MeshData) -> Tuple[MeshData, np.ndarray]:
    """用 xatlas 做 UV 展开。

    返回 (新网格, vmapping)：新网格的顶点在 UV 接缝处被拆分（几何形状不变、面数不变），
    ``vmapping[i]`` 是新顶点 i 对应的原顶点索引。UV 的 v 轴向上（与 glTF 导出一致）。
    """
    try:
        import xatlas
    except Exception as e:  # pragma: no cover
        raise RuntimeError("未安装 xatlas（pip install xatlas），无法做 UV 展开") from e

    v = np.ascontiguousarray(mesh.vertices, dtype=np.float32)
    f = np.ascontiguousarray(mesh.faces, dtype=np.uint32)
    vmapping, indices, uvs = xatlas.parametrize(v, f)
    vmapping = np.asarray(vmapping, dtype=np.int64)
    out = MeshData(mesh.vertices[vmapping], np.asarray(indices, dtype=np.int64),
                   uvs=np.asarray(uvs, dtype=np.float64))
    if mesh.vertex_colors is not None:
        out.vertex_colors = mesh.vertex_colors[vmapping]
    return out, vmapping
