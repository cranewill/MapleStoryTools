#!/usr/bin/env python3
"""一键启动入口。

    .venv/bin/python run.py

作用：把 src/ 加入模块搜索路径后启动 GUI，省去记 -m 参数。
"""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from app.main import main

if __name__ == "__main__":
    main()
