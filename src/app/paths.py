"""路径常量集中管理，避免各处硬编码。

## 打包后（PyInstaller）的行为差异

冻结成 exe 后要区分两个位置：

    _BUNDLE_DIR  只读资源，运行时解压到临时目录（sys._MEIPASS）
                 模板图片从这里读
    _DATA_DIR    用户数据目录，必须可写且重启后还在
                 exports / logs / config 放这里

如果用开发时的 "上溯三级" 逻辑，打包后：
  - 资源会指向 exe 所在目录的 ../.. ，找不到 assets
  - 用户数据会写进临时目录，程序一退就消失

所以下面按 sys.frozen 分支处理。
"""
import os
import sys

FROZEN = getattr(sys, "frozen", False)

if FROZEN:
    # 只读资源：PyInstaller 解压目录
    _BUNDLE_DIR = getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
    # 可写数据：exe 同级目录，方便用户查看存档和日志
    _DATA_DIR = os.path.dirname(sys.executable)
else:
    # src/app/paths.py → 上溯三级到项目根
    _BUNDLE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))
    _DATA_DIR = _BUNDLE_DIR

ROOT = _DATA_DIR

# ---- 只读资源 ----
ASSETS = os.path.join(_BUNDLE_DIR, "assets")
ASSETS_RAW = os.path.join(ASSETS, "raw")
ASSETS_TEMPLATES = os.path.join(ASSETS, "templates")
ASSETS_DEBUG = os.path.join(ASSETS, "debug")
ASSETS_SOUNDS = os.path.join(ASSETS, "sounds")

# ---- 可写数据 ----
EXPORTS_DIR = os.path.join(_DATA_DIR, "exports")
LOGS_DIR = os.path.join(_DATA_DIR, "logs")
CONFIG_DIR = os.path.join(_DATA_DIR, "config")


def ensure_dirs():
    """创建可写目录。只读资源目录不创建（打包后本就只读）。"""
    dirs = [EXPORTS_DIR, LOGS_DIR, CONFIG_DIR]
    if not FROZEN:
        # 开发时顺手把资源子目录也建好，方便放素材
        dirs += [ASSETS_TEMPLATES, ASSETS_DEBUG, ASSETS_SOUNDS]
    for d in dirs:
        try:
            os.makedirs(d, exist_ok=True)
        except Exception:
            pass


def template_paths():
    """返回 (整窗模板, 示例图区模板) 路径，找不到返回 (None, None)。"""
    full = os.path.join(ASSETS_RAW, "ref_full.png")
    samp = os.path.join(ASSETS_RAW, "ref_samples.png")
    return (full if os.path.exists(full) else None,
            samp if os.path.exists(samp) else None)
