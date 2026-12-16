"""窗口选择器 —— 验证「点击【选择窗口】→ 列出所有窗口 → 选中后自动捕获」这套交互

【只能在 Windows 上运行】

用 Tkinter 实现（Python 自带，无需额外安装），可以在装 PySide6 之前就验证交互。
M1 阶段会用 PySide6 重做成正式版，但交互逻辑与这里完全一致。

用法：
    .venv\\Scripts\\python scripts\\pick_window.py

功能：
    1. 列出当前所有有标题的可见窗口：标题 / 进程名 / 客户区尺寸
    2. 点击某一行即选中该窗口，右侧显示实时捕获预览
    3. 选中后立刻计算并显示「归一化缩放比」—— 证明不需要固定窗口大小
    4. 「刷新列表」按钮重新枚举（对应其他工具的刷新行为）

严格只读：只枚举窗口、只用 PrintWindow/BitBlt 取像素、只画一个高亮边框。
不注入、不发送输入、不读写游戏内存。
"""
import sys

if sys.platform != "win32":
    print("此脚本只能在 Windows 上运行。当前平台：", sys.platform)
    sys.exit(0)

import ctypes
import os
import traceback

# ---- DPI 感知必须在创建任何窗口之前设置，否则坐标错位、画面被系统拉伸 ----
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

import tkinter as tk
from tkinter import ttk

import numpy as np
import cv2

import win32gui
import win32ui
import win32con
import win32process

try:
    import psutil
except ImportError:
    psutil = None

try:
    from PIL import Image, ImageTk
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

# 参考模板的标准尺寸（来自 assets/raw/ref_full.png）
STD_W, STD_H = 782, 684

# 想自动推荐的目标
PREFER_EXE = "Maplestory_Classic.exe"
PREFER_TITLE = "冒险岛怀旧服"


# ============================================================
# 窗口枚举
# ============================================================
def enum_windows(include_hidden=False):
    out = []

    def cb(hwnd, _):
        try:
            if not include_hidden and not win32gui.IsWindowVisible(hwnd):
                return True
            title = win32gui.GetWindowText(hwnd)
            if not title.strip():
                return True
            cl, ct, cr, cb_ = win32gui.GetClientRect(hwnd)
            cw, ch = cr - cl, cb_ - ct
            if cw < 100 or ch < 100:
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
                "hwnd": hwnd, "title": title,
                "cls": win32gui.GetClassName(hwnd),
                "pid": pid, "proc": pname,
                "cw": cw, "ch": ch, "rect": (l, t, r, b),
                "iconic": bool(win32gui.IsIconic(hwnd)),
            })
        except Exception:
            pass
        return True

    win32gui.EnumWindows(cb, None)
    return out


# ============================================================
# 捕获（预览用，优先 PrintWindow，失败退 BitBlt）
# ============================================================
def grab(hwnd, max_w=520):
    """抓一帧用于预览。返回 (图像, 方法名)；失败返回 (None, 原因)。"""
    l, t, r, b = win32gui.GetWindowRect(hwnd)
    w, h = r - l, b - t
    if w <= 0 or h <= 0:
        return None, "窗口尺寸为 0"

    img = None
    method = ""
    for flags, label in [(2, "PrintWindow(FULLCONTENT)"), (0, "PrintWindow"), (None, "BitBlt")]:
        hwnd_dc = None
        mfc_dc = save_dc = bmp = None
        try:
            hwnd_dc = win32gui.GetWindowDC(hwnd)
            mfc_dc = win32ui.CreateDCFromHandle(hwnd_dc)
            save_dc = mfc_dc.CreateCompatibleDC()
            bmp = win32ui.CreateBitmap()
            bmp.CreateCompatibleBitmap(mfc_dc, w, h)
            save_dc.SelectObject(bmp)
            if flags is None:
                save_dc.BitBlt((0, 0), (w, h), mfc_dc, (0, 0), win32con.SRCCOPY)
            else:
                ctypes.windll.user32.PrintWindow(hwnd, save_dc.GetSafeHdc(), flags)
            info = bmp.GetInfo()
            arr = np.frombuffer(bmp.GetBitmapBits(True), dtype=np.uint8)
            arr = arr.reshape(info["bmHeight"], info["bmWidth"], 4)[::-1]
            cand = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
            # 质量判定：非黑比例太低视为失败
            g = cv2.cvtColor(cand, cv2.COLOR_BGR2GRAY)
            if (g > 8).mean() > 0.2 and g.std() > 5:
                img, method = cand, label
        except Exception:
            pass
        finally:
            for fn in (lambda: win32gui.DeleteObject(bmp.GetHandle()),
                       lambda: save_dc.DeleteDC(),
                       lambda: mfc_dc.DeleteDC(),
                       lambda: win32gui.ReleaseDC(hwnd, hwnd_dc)):
                try:
                    fn()
                except Exception:
                    pass
        if img is not None:
            break

    if img is None:
        return None, "所有方式都拿不到有效画面"
    if img.shape[1] > max_w:
        ratio = max_w / img.shape[1]
        img = cv2.resize(img, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
    return img, method


# ============================================================
# 主界面
# ============================================================
class Picker:
    def __init__(self, root):
        self.root = root
        root.title("窗口选择器 — 验证交互原型")
        root.geometry("1080x640")
        self.wins = []
        self.selected = None
        self.preview_img = None
        self._job = None

        # 左侧：窗口列表
        left = ttk.Frame(root)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=False, padx=8, pady=8)

        bar = ttk.Frame(left)
        bar.pack(fill=tk.X)
        ttk.Button(bar, text="刷新列表", command=self.refresh).pack(side=tk.LEFT)
        self.chk_all = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="显示小窗口",
                        variable=self.chk_all,
                        command=self.refresh).pack(side=tk.LEFT, padx=8)

        ttk.Label(left, text="点击选中要监控的窗口：").pack(anchor=tk.W, pady=(8, 2))

        cols = ("title", "proc", "size")
        self.tree = ttk.Treeview(left, columns=cols, show="headings", height=22)
        self.tree.heading("title", text="窗口标题")
        self.tree.heading("proc", text="进程名")
        self.tree.heading("size", text="客户区")
        self.tree.column("title", width=300)
        self.tree.column("proc", width=200)
        self.tree.column("size", width=100, anchor=tk.E)
        self.tree.pack(fill=tk.BOTH, expand=True)
        self.tree.bind("<<TreeviewSelect>>", self.on_select)

        sb = ttk.Scrollbar(left, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        sb.place(in_=self.tree, relx=1.0, rely=0, relheight=1.0, anchor="ne")

        # 右侧：预览 + 信息
        right = ttk.Frame(root)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=8, pady=8)

        ttk.Label(right, text="捕获预览：", font=("", 10, "bold")).pack(anchor=tk.W)
        self.canvas = tk.Label(right, text="（尚未选择窗口）",
                               bg="#222", fg="#888", width=70, height=24)
        self.canvas.pack(fill=tk.BOTH, expand=True, pady=4)

        self.info = tk.Text(right, height=11, wrap=tk.WORD, font=("Consolas", 9))
        self.info.pack(fill=tk.X)
        self.info.configure(state=tk.DISABLED)

        self.refresh()

    # -------- 列表 --------
    def refresh(self):
        for i in self.tree.get_children():
            self.tree.delete(i)
        self.wins = enum_windows()
        if not self.chk_all.get():
            self.wins = [w for w in self.wins if w["cw"] >= 200 and w["ch"] >= 200]

        # 自动把游戏窗口排到最前
        def rank(w):
            if w["proc"].lower() == PREFER_EXE.lower():
                return 0
            if PREFER_TITLE in w["title"]:
                return 1
            return 2

        self.wins.sort(key=rank)
        for idx, w in enumerate(self.wins):
            tag = "pref" if rank(w) < 2 else ""
            self.tree.insert("", tk.END, iid=str(idx),
                             values=(w["title"][:60], w["proc"], f"{w['cw']}x{w['ch']}"),
                             tags=(tag,))
        self.tree.tag_configure("pref", background="#e8f5e9")

        if self.wins and rank(self.wins[0]) < 2:
            self.tree.selection_set("0")
        self.log(f"已枚举 {len(self.wins)} 个候选窗口。绿色行是识别到的游戏窗口。")

    # -------- 选中 --------
    def on_select(self, _evt=None):
        sel = self.tree.selection()
        if not sel:
            return
        self.selected = self.wins[int(sel[0])]
        self.show_info()
        self.start_preview()

    def show_info(self):
        w = self.selected
        cw, ch = w["cw"], w["ch"]
        sx, sy = STD_W / cw, STD_H / ch
        # 若游戏内容区是 4:3，还要考虑黑边；这里先给等比缩放的两种可能
        sx_uni = max(STD_W / cw, STD_H / ch)

        lines = [
            f"标题     : {w['title']}",
            f"进程     : {w['proc']}  (pid {w['pid']})",
            f"窗口句柄 : {w['hwnd']}",
            f"窗口类名 : {w['cls']}",
            f"客户区   : {cw} x {ch}",
            f"窗口矩形 : {w['rect']}",
            f"最小化   : {w['iconic']}",
            "",
            "— 归一化参数（不需要固定窗口大小）—",
            f"参考模板尺寸 : {STD_W} x {STD_H}",
            f"独立缩放系数 : x={sx:.4f}, y={sy:.4f}",
            f"等比缩放系数 : {sx_uni:.4f}",
            f"→ 每帧只需把客户区缩放到 {STD_W}x{STD_H} 再匹配，",
            f"  窗口改成任何分辨率都无需改模板。",
        ]
        self.info.configure(state=tk.NORMAL)
        self.info.delete("1.0", tk.END)
        self.info.insert("1.0", "\n".join(lines))
        self.info.configure(state=tk.DISABLED)

    # -------- 实时预览 --------
    def start_preview(self):
        if self._job:
            self.root.after_cancel(self._job)
            self._job = None
        self.tick()

    def tick(self):
        if not self.selected:
            return
        try:
            img, method = grab(self.selected["hwnd"])
        except Exception:
            img, method = None, "异常: " + traceback.format_exc(limit=1).replace("\n", " ")

        if img is None:
            self.canvas.configure(image="", text=f"捕获失败：{method}")
            self.preview_img = None
        elif not HAS_PIL:
            self.canvas.configure(image="", text="已捕获，但未安装 Pillow 无法显示")
        else:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
            self.preview_img = ImageTk.PhotoImage(pil)
            self.canvas.configure(image=self.preview_img, text="")
            self.canvas.img = self.preview_img

        # 约 4 fps 刷新预览，足够观察，且不吃 CPU
        self._job = self.root.after(250, self.tick)

    def log(self, msg):
        self.info.configure(state=tk.NORMAL)
        self.info.insert(tk.END, "\n" + msg)
        self.info.see(tk.END)
        self.info.configure(state=tk.DISABLED)


def main():
    root = tk.Tk()
    Picker(root)
    root.mainloop()


if __name__ == "__main__":
    main()
