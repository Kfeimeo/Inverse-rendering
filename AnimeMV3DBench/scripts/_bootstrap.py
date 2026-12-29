# -*- coding: utf-8 -*-
"""脚本公共引导：保证能 import animemv3d（未 pip install -e . 时把 src/ 加入 sys.path）。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
