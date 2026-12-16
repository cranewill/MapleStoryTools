"""Windows 窗口捕获后端（仅 Windows 可用）。

多后端自动降级，优先级：
    1. dxcam / DDA      —— GPU 侧拷贝，延迟最低
    2. PrintWindow(FULLCONTENT) —— 请求窗口自绘
    3. BitBlt           —— 兜底

这个文件在 macOS 上被导入也不会报错：所有 win32 相关 import
都放在函数/类内部，模块顶层只做纯 Python 定义。
"""
from __future__ import annotations

import sys
from typing import List, Optional, Tuple

import numpy as np


# ============================================================
# 窗口枚举（UI 的「选择窗口」用）
# ============================================================
def list_windows(min_cw: int = 200, min_ch: int = 200,
                 include_hidden: bool = False) -> List[dict]:
    """列出可见顶层窗口。仅 Windows。"""
    if sys.platform != "win32":
        raise RuntimeError("窗口枚举仅支持 Windows")

    import win32gui
    import win32process
    try:
        import psutil
    except ImportError:
        psutil = None

    out: List[dict] = []

    def cb(hwnd, _):
        try:
            if not include_hidden and not win32gui.IsWindowVisible(hwnd):
                return True
            title = win32gui.GetWindowText(hwnd)
            if not title.strip():
                return True
            cl, ct, cr, cb_ = win32gui.GetClientRect(hwnd)
            cw, ch = cr - cl, cb_ - ct
            if cw < min_cw or ch < min_ch:
                return True
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            pname = "?"
            if psutil is not None:
                try:
                    pname = psutil.Process(pid).name()
                except Exception:
                    pass
            l, t, r, b = win32gui.GetWindowRect(hwnd)
            out.append({
                "hwnd": hwnd, "title": title, "pid": pid, "proc": pname,
                "cls": win32gui.GetClassName(hwnd),
                "cw": cw, "ch": ch, "rect": (l, t, r, b),
                "iconic": bool(win32gui.IsIconic(hwnd)),
            })
        except Exception:
            pass
        return True

    win32gui.EnumWindows(cb, None)

    # 游戏窗口排最前
    def rank(w):
        p = w["proc"].lower()
        if p == "maplestory_classic.exe":
            return 0
        if "冒险岛" in w["title"]:
            return 1
        return 2

    out.sort(key=rank)
    return out


def find_game_window(exe: str = "Maplestory_Classic.exe",
                     title: str = "冒险岛怀旧服") -> Optional[dict]:
    """按「进程名优先 + 标题兜底」定位游戏窗口。"""
    wins = list_windows()
    for w in wins:
        if w["proc"].lower() == exe.lower():
            return w
    for w in wins:
        if title in w["title"]:
            return w
    base = exe.split(".")[0].lower()
    for w in wins:
        if base in w["proc"].lower():
            return w
    return None


# ============================================================
# 捕获后端
# ============================================================
class BaseBackend:
    name = "base"

    def grab(self) -> Optional[np.ndarray]:
        raise NotImplementedError

    def release(self):
        pass


class PrintWindowBackend(BaseBackend):
    """PrintWindow 抓取。对 D3D 窗口可能黑屏，需实测。"""

    name = "PrintWindow"

    def __init__(self, hwnd: int, flags: int = 2):
        self.hwnd = hwnd
        self.flags = flags

    def grab(self) -> Optional[np.ndarray]:
        import ctypes
        import win32gui
        import win32ui
        import cv2

        l, t, r, b = win32gui.GetWindowRect(self.hwnd)
        w, h = r - l, b - t
        if w <= 0 or h <= 0:
            return None
        hwnd_dc = None
        mfc_dc = save_dc = bmp = None
        try:
            hwnd_dc = win32gui.GetWindowDC(self.hwnd)
            mfc_dc = win32ui.CreateDCFromHandle(hwnd_dc)
            save_dc = mfc_dc.CreateCompatibleDC()
            bmp = win32ui.CreateBitmap()
            bmp.CreateCompatibleBitmap(mfc_dc, w, h)
            save_dc.SelectObject(bmp)
            ctypes.windll.user32.PrintWindow(
                self.hwnd, save_dc.GetSafeHdc(), self.flags)
            info = bmp.GetInfo()
            arr = np.frombuffer(bmp.GetBitmapBits(True), dtype=np.uint8)
            arr = arr.reshape(info["bmHeight"], info["bmWidth"], 4)[::-1]
            return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        except Exception:
            return None
        finally:
            for fn in (lambda: win32gui.DeleteObject(bmp.GetHandle()),
                       lambda: save_dc.DeleteDC(),
                       lambda: mfc_dc.DeleteDC(),
                       lambda: win32gui.ReleaseDC(self.hwnd, hwnd_dc)):
                try:
                    fn()
                except Exception:
                    pass


class BitBltBackend(BaseBackend):
    """GDI BitBlt。窗口被遮挡时拿到遮挡物。"""

    name = "BitBlt"

    def __init__(self, hwnd: int):
        self.hwnd = hwnd

    def grab(self) -> Optional[np.ndarray]:
        import win32gui
        import win32ui
        import win32con
        import cv2

        l, t, r, b = win32gui.GetWindowRect(self.hwnd)
        w, h = r - l, b - t
        if w <= 0 or h <= 0:
            return None
        hwnd_dc = None
        mfc_dc = save_dc = bmp = None
        try:
            hwnd_dc = win32gui.GetWindowDC(self.hwnd)
            mfc_dc = win32ui.CreateDCFromHandle(hwnd_dc)
            save_dc = mfc_dc.CreateCompatibleDC()
            bmp = win32ui.CreateBitmap()
            bmp.CreateCompatibleBitmap(mfc_dc, w, h)
            save_dc.SelectObject(bmp)
            save_dc.BitBlt((0, 0), (w, h), mfc_dc, (0, 0), win32con.SRCCOPY)
            info = bmp.GetInfo()
            arr = np.frombuffer(bmp.GetBitmapBits(True), dtype=np.uint8)
            arr = arr.reshape(info["bmHeight"], info["bmWidth"], 4)[::-1]
            return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        except Exception:
            return None
        finally:
            for fn in (lambda: win32gui.DeleteObject(bmp.GetHandle()),
                       lambda: save_dc.DeleteDC(),
                       lambda: mfc_dc.DeleteDC(),
                       lambda: win32gui.ReleaseDC(self.hwnd, hwnd_dc)):
                try:
                    fn()
                except Exception:
                    pass


class DxcamBackend(BaseBackend):
    """dxcam / Desktop Duplication。只能抓屏幕上可见的内容。"""

    name = "DDA(dxcam)"

    def __init__(self, hwnd: int):
        import win32gui
        self.hwnd = hwnd
        self._cam = None
        self._last_rect = None
        try:
            import dxcam
            self._cam = dxcam.create(output_color="BGR")
        except Exception:
            self._cam = None

    def grab(self) -> Optional[np.ndarray]:
        if self._cam is None:
            return None
        import win32gui
        try:
            l, t, r, b = win32gui.GetWindowRect(self.hwnd)
            if (r - l) <= 0 or (b - t) <= 0:
                return None
            frame = self._cam.grab(region=(l, t, r, b))
            return frame
        except Exception:
            return None

    def release(self):
        self._cam = None


def create_backend(hwnd: int, prefer: str = "auto") -> Tuple[Optional[BaseBackend], str]:
    """按优先级创建可用后端。返回 (backend, 错误信息)。"""
    if sys.platform != "win32":
        return None, "非 Windows 平台"

    import cv2

    def usable(b: BaseBackend) -> bool:
        img = b.grab()
        if img is None or img.size == 0:
            return False
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return (g > 8).mean() > 0.15 and g.std() > 4

    order = []
    if prefer == "printwindow":
        order = [PrintWindowBackend, BitBltBackend]
    elif prefer == "bitblt":
        order = [BitBltBackend]
    elif prefer == "dxcam":
        order = [DxcamBackend, PrintWindowBackend, BitBltBackend]
    else:
        order = [DxcamBackend, PrintWindowBackend, BitBltBackend]

    for cls in order:
        try:
            b = cls(hwnd)
            if usable(b):
                return b, ""
            b.release()
        except Exception as e:
            last = str(e)
            continue
    return None, "所有后端均无法取得有效画面"
