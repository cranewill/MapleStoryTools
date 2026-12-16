"""程序入口。

运行：
    cd <项目根>
    .venv/bin/python -m src.app.main        # macOS
    .venv\\Scripts\\python -m src.app.main   # Windows

或直接：
    .venv/bin/python run.py
"""
from __future__ import annotations

import os
import sys

# 让 `src` 下的顶层包（detector / capture / app / ui）可直接 import
_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.dirname(_HERE)
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt
from PySide6.QtGui import QPalette, QColor

from app.paths import ensure_dirs
from ui.main_window import MainWindow


def apply_dark_theme(app: QApplication):
    """统一深色主题，长时间挂机看着不刺眼。"""
    app.setStyle("Fusion")
    p = QPalette()
    bg = QColor("#1f2937")
    base = QColor("#111827")
    text = QColor("#e5e7eb")
    p.setColor(QPalette.Window, bg)
    p.setColor(QPalette.WindowText, text)
    p.setColor(QPalette.Base, base)
    p.setColor(QPalette.AlternateBase, QColor("#273244"))
    p.setColor(QPalette.Text, text)
    p.setColor(QPalette.Button, QColor("#374151"))
    p.setColor(QPalette.ButtonText, text)
    p.setColor(QPalette.Highlight, QColor("#2563eb"))
    p.setColor(QPalette.HighlightedText, QColor("#ffffff"))
    p.setColor(QPalette.ToolTipBase, base)
    p.setColor(QPalette.ToolTipText, text)
    p.setColor(QPalette.Disabled, QPalette.Text, QColor("#6b7280"))
    p.setColor(QPalette.Disabled, QPalette.ButtonText, QColor("#6b7280"))
    app.setPalette(p)


def main():
    ensure_dirs()

    # 高 DPI 适配（Qt6 默认开启，这里显式声明避免平台差异）
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)

    app = QApplication(sys.argv)
    app.setApplicationName("冒险岛测谎监控助手")
    apply_dark_theme(app)

    win = MainWindow()
    win.show()
    code = app.exec()
    sys.exit(code)


if __name__ == "__main__":
    main()
