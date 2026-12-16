"""路径常量集中管理，避免各处硬编码。"""
import os

# src/app/paths.py → 上溯三级到项目根
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))

ASSETS = os.path.join(ROOT, "assets")
ASSETS_RAW = os.path.join(ASSETS, "raw")
ASSETS_TEMPLATES = os.path.join(ASSETS, "templates")
ASSETS_DEBUG = os.path.join(ASSETS, "debug")
ASSETS_SOUNDS = os.path.join(ASSETS, "sounds")

EXPORTS_DIR = os.path.join(ROOT, "exports")
LOGS_DIR = os.path.join(ROOT, "logs")
CONFIG_DIR = os.path.join(ROOT, "config")


def ensure_dirs():
    for d in (ASSETS_TEMPLATES, ASSETS_DEBUG, ASSETS_SOUNDS,
              EXPORTS_DIR, LOGS_DIR, CONFIG_DIR):
        os.makedirs(d, exist_ok=True)
