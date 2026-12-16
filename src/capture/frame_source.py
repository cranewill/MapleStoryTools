"""捕获层抽象。

核心设计：检测逻辑只依赖 FrameSource 接口，不关心帧从哪来。
这样 macOS 上可以用离线源（图片/视频）跑通全流程，
Windows 上换成真实窗口源，检测代码一行都不用改。

见 README §6「为什么 M1 可以在没有真实截图时先做」。
"""
from __future__ import annotations

import glob
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class Frame:
    """一帧画面 + 元信息。"""
    image: np.ndarray
    timestamp: float = 0.0
    index: int = 0
    source_name: str = ""

    @property
    def shape(self) -> Tuple[int, int]:
        return self.image.shape[:2] if self.image is not None else (0, 0)


class FrameSource(ABC):
    """帧来源基类。所有实现必须是非阻塞的 grab()。"""

    name: str = "base"

    @abstractmethod
    def grab(self) -> Optional[Frame]:
        """取一帧。返回 None 表示暂无新帧（不是错误）。"""

    @abstractmethod
    def release(self) -> None:
        """释放资源。"""

    def describe(self) -> str:
        return self.name

    @property
    def is_live(self) -> bool:
        """是否实时源（决定 UI 是否显示"实时"标记）。"""
        return False


# ============================================================
# 离线源 1：静态图片循环播放
# ============================================================
class ImageFolderSource(FrameSource):
    """按文件夹里的图片轮播，模拟游戏画面变化。

    用途：
      - macOS 上开发时当"假游戏"
      - 用负样本图验证不会误报
    """

    def __init__(self, folder: str, fps: float = 2.0, loop: bool = True,
                 shuffle: bool = False):
        self.name = f"图片文件夹: {os.path.basename(folder.rstrip('/')) or folder}"
        exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.webp")
        files: List[str] = []
        for e in exts:
            files.extend(glob.glob(os.path.join(folder, e)))
            files.extend(glob.glob(os.path.join(folder, e.upper())))
        files = sorted(set(files))
        if shuffle:
            import random
            random.shuffle(files)
        self.files = files
        self.fps = max(0.1, fps)
        self.loop = loop
        self._idx = 0
        self._last = 0.0
        self._counter = 0
        self._cache: dict = {}

    def _load(self, path: str) -> Optional[np.ndarray]:
        if path in self._cache:
            return self._cache[path]
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            return None
        if img.ndim == 3 and img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        self._cache[path] = img
        return img

    def grab(self) -> Optional[Frame]:
        if not self.files:
            return None
        now = time.time()
        if now - self._last < 1.0 / self.fps:
            return None
        self._last = now
        if self._idx >= len(self.files):
            if not self.loop:
                return None
            self._idx = 0
        path = self.files[self._idx]
        img = self._load(path)
        self._idx += 1
        self._counter += 1
        if img is None:
            return None
        return Frame(image=img, timestamp=now, index=self._counter,
                     source_name=os.path.basename(path))

    def release(self):
        self._cache.clear()

    def describe(self) -> str:
        return f"{self.name}（{len(self.files)} 张）"


# ============================================================
# 离线源 2：视频文件循环
# ============================================================
class VideoFileSource(FrameSource):
    """按视频原速播放，到结尾自动循环。用来回放录屏验证。"""

    def __init__(self, path: str, fps: float = 4.0, loop: bool = True):
        self.name = f"视频: {os.path.basename(path)}"
        self.path = path
        self.fps = max(0.1, fps)
        self.loop = loop
        self._cap = cv2.VideoCapture(path)
        self._last = 0.0
        self._counter = 0
        self.total = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT)) if self._cap.isOpened() else 0

    def grab(self) -> Optional[Frame]:
        if not self._cap.isOpened():
            return None
        now = time.time()
        if now - self._last < 1.0 / self.fps:
            return None
        self._last = now
        ok, img = self._cap.read()
        if not ok:
            if self.loop:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, img = self._cap.read()
                if not ok:
                    return None
            else:
                return None
        self._counter += 1
        return Frame(image=img, timestamp=now, index=self._counter,
                     source_name=os.path.basename(self.path))

    def release(self):
        if self._cap is not None:
            self._cap.release()

    def describe(self) -> str:
        return f"{self.name}（{self.total} 帧）"


# ============================================================
# 单张图片源（调试最常用：固定喂同一张图）
# ============================================================
class SingleImageSource(FrameSource):
    """一直返回同一张图。用来验证"这张图能不能被检出"。"""

    def __init__(self, path: str, fps: float = 4.0):
        self.name = f"单图: {os.path.basename(path)}"
        self.path = path
        self.fps = max(0.1, fps)
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is not None and img.ndim == 3 and img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        self._img = img
        self._last = 0.0
        self._counter = 0

    def grab(self) -> Optional[Frame]:
        # 说明：始终返回同一张图，仅用 fps 节流。
        # 不能返回 None —— 那会被上层当作"帧源异常"报警，
        # 而离线测试本来就是要反复检测同一张图。
        if self._img is None:
            return None
        now = time.time()
        if now - self._last < 1.0 / self.fps:
            return None
        self._last = now
        self._counter += 1
        return Frame(image=self._img, timestamp=now, index=self._counter,
                     source_name=os.path.basename(self.path))

    def release(self):
        self._img = None

    def describe(self) -> str:
        return self.name


# ============================================================
# 合成测试帧（无需任何素材即可跑通流水线）
# ============================================================
class SyntheticSource(FrameSource):
    """合成假画面：灰色面板 + 模拟地图背景，用来测流水线本身。

    产生两类帧交替出现：
      - "无弹窗"：纯地图色块
      - "有弹窗"：地图 + 浅灰面板 + 绿色圆点
    """

    def __init__(self, fps: float = 2.0, size=(1280, 720), period: float = 6.0):
        self.name = "合成测试帧"
        self.fps = max(0.1, fps)
        self.size = size
        self.period = period
        self._t0 = time.time()
        self._last = 0.0
        self._counter = 0

    def grab(self) -> Optional[Frame]:
        now = time.time()
        if now - self._last < 1.0 / self.fps:
            return None
        self._last = now
        self._counter += 1
        w, h = self.size
        img = np.full((h, w, 3), (40, 60, 40), np.uint8)
        # 加点纹理，避免纯色被帧差门控判死
        cv2.randn(img, (40, 60, 40), (8, 8, 8))

        phase = (now - self._t0) % self.period
        if phase > self.period / 2:
            # 画一个浅灰面板
            pw, ph = int(w * 0.6), int(h * 0.7)
            x0, y0 = (w - pw) // 2, (h - ph) // 2
            cv2.rectangle(img, (x0, y0), (x0 + pw, y0 + ph), (225, 225, 225), -1)
            # 画三个绿圆
            for i in range(3):
                cx = x0 + int(pw * (0.3 + 0.2 * i))
                cy = y0 + int(ph * 0.8)
                cv2.circle(img, (cx, cy), 14, (30, 160, 40), -1)

        return Frame(image=img, timestamp=now, index=self._counter,
                     source_name="synthetic")

    def release(self):
        pass


# ============================================================
# 真实窗口源（仅 Windows，延迟导入避免 macOS 报错）
# ============================================================
class WindowSource(FrameSource):
    """捕获指定 Windows 窗口。多后端自动降级。

    注意：这个类只在 Windows 上可用，导入 win32 相关模块放在 __init__ 里，
    macOS 上仅导入本文件不会报错。
    """

    def __init__(self, hwnd: int, title: str = "", prefer: str = "auto",
                 fps: float = 4.0):
        self.hwnd = hwnd
        self.title = title
        self.fps = max(0.5, fps)
        self.prefer = prefer
        self.name = f"窗口: {title or hwnd}"
        self._last = 0.0
        self._counter = 0
        self._backend = None
        self._err = ""
        self._init_backend()

    def _init_backend(self):
        import sys
        if sys.platform != "win32":
            self._err = "非 Windows 平台"
            return
        try:
            from capture.win_capture import create_backend
            self._backend, self._err = create_backend(self.hwnd, self.prefer)
            if self._backend:
                self.name = f"窗口: {self.title or self.hwnd} [{self._backend.name}]"
        except Exception as e:
            self._err = f"初始化后端失败: {e}"

    @property
    def is_live(self) -> bool:
        return True

    def grab(self) -> Optional[Frame]:
        if self._backend is None:
            return None
        now = time.time()
        if now - self._last < 1.0 / self.fps:
            return None
        self._last = now
        img = self._backend.grab()
        if img is None:
            return None
        self._counter += 1
        return Frame(image=img, timestamp=now, index=self._counter,
                     source_name=self._backend.name)

    def release(self):
        if self._backend is not None:
            self._backend.release()
            self._backend = None

    def describe(self) -> str:
        if self._backend is None:
            return f"{self.name}（未就绪：{self._err}）"
        return self.name
