# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 打包配置。

用途：把 GUI 打包成单文件 exe，供 Windows 实机测试。

    pyinstaller build.spec --noconfirm

关键点：
  1. assets/ 必须打包进去（模板图片是识别的核心资产）
  2. 隐藏导入：win32 系列、psutil 是运行时动态 import 的，PyInstaller 静态分析抓不到
  3. 排除不需要的大模块，控制体积
  4. PySide6 只保留用到的部分，否则会带进 300MB+
"""

import os
import sys

# PyInstaller 执行 spec 时会注入 SPECPATH；直接用它定位项目根目录最可靠
ROOT = os.path.abspath(SPECPATH)

# ---- 需要一起打包的资源 ----
datas = [
    (os.path.join(ROOT, 'assets'), 'assets'),
]

# ---- 运行时动态导入、静态分析抓不到的模块 ----
hiddenimports = [
    'psutil',
    'win32gui',
    'win32ui',
    'win32con',
    'win32process',
    'win32api',
    'win32file',
    'pywintypes',
    'cv2',
    'numpy',
]

# Windows 专属捕获后端，只在 Windows 上存在
if sys.platform == 'win32':
    hiddenimports += ['dxcam', 'windows_capture', 'comtypes']

# ---- 排除体积大又用不到的模块 ----
# 注意：不要排除 test / unittest —— numpy.random 的 secrets 依赖链会被误伤，
# 打包后启动报 ModuleNotFoundError: No module named 'secrets'（实测踩过）。
excludes = [
    'matplotlib', 'scipy', 'pandas', 'IPython', 'jupyter',
    'pydoc_data',
    'PySide6.QtWebEngineCore', 'PySide6.QtWebEngineWidgets',
    'PySide6.Qt3DCore', 'PySide6.QtCharts', 'PySide6.QtDataVisualization',
    'PySide6.QtMultimedia', 'PySide6.QtQuick', 'PySide6.QtQml',
    'PySide6.QtBluetooth', 'PySide6.QtDesigner', 'PySide6.QtHelp',
    'PySide6.QtNetwork', 'PySide6.QtOpenGL', 'PySide6.QtPdf',
    'PySide6.QtPositioning', 'PySide6.QtSql', 'PySide6.QtTest',
    'PySide6.QtWebChannel', 'PySide6.QtWebSockets', 'PySide6.QtXml',
]

a = Analysis(
    ['run.py'],
    pathex=[ROOT, os.path.join(ROOT, 'src')],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='MapleStoryDetector',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,               # UPX 容易被杀软误判，关闭
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,           # 无控制台窗口
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,
)
