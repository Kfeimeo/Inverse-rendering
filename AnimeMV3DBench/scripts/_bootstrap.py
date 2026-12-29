# -*- coding: utf-8 -*-
"""脚本公共引导。

1. 保证能 import animemv3d（未 pip install -e . 时把 src/ 加入 sys.path）；
2. 如果当前解释器缺少主环境的依赖（例如直接用系统的 ``python`` 启动），而 ``envs/main`` 已经装好，
   就自动改用 ``envs/main`` 的解释器重新执行本脚本——这样 ``python scripts/xxx.py`` 与
   ``envs/main/bin/python scripts/xxx.py`` 等价，也不需要往系统 Python 里装任何东西。
"""
import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def _main_python():
    for cand in (ROOT / "envs" / "main" / "bin" / "python", ROOT / "envs" / "main" / "python.exe",
                 ROOT / "envs" / "main" / "Scripts" / "python.exe"):
        if cand.exists():
            return cand
    return None


def _ensure_main_env() -> None:
    missing = [m for m in ("yaml", "numpy", "trimesh") if importlib.util.find_spec(m) is None]
    if not missing:
        return
    py = _main_python()
    if py is None:
        sys.exit(f"当前 Python 缺少依赖 {missing}，且主环境 envs/main 还没有创建。请先运行：python scripts/setup.py --method main")
    if os.environ.get("ANIMEMV3D_BOOTSTRAPPED") == "1":
        sys.exit(f"envs/main 中缺少依赖 {missing}。请运行：python scripts/setup.py --method main --reinstall")
    os.environ["ANIMEMV3D_BOOTSTRAPPED"] = "1"
    script = Path(sys.argv[0]).resolve()
    if os.name == "nt":
        import subprocess

        sys.exit(subprocess.call([str(py), str(script), *sys.argv[1:]]))
    os.execv(str(py), [str(py), str(script), *sys.argv[1:]])


_ensure_main_env()
