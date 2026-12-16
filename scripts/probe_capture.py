"""Windows 捕获能力探测器（M0-W 交付物）

【只能在 Windows 上运行】macOS 上会直接退出。

目的：回答一个决定项目生死的问题 ——
      「用哪种方式，能从冒险岛窗口里稳定拿到真实画面，而不是黑屏？」

用法：
    .venv\\Scripts\\python scripts\\probe_capture.py
    .venv\\Scripts\\python scripts\\probe_capture.py --exe Maplestory_Classic.exe
    .venv\\Scripts\\python scripts\\probe_capture.py --list        # 只列窗口

输出：
    assets/debug/capture/<方法名>.png    每种方式抓到的帧
    assets/debug/capture/report.txt      各项指标对比
    assets/debug/capture/recommend.txt   最终推荐

全程只读屏幕：不注入游戏、不发送任何输入、不读写游戏内存。
"""
import sys

if sys.platform != "win32":
    print("此脚本只能在 Windows 上运行。")
    print("当前平台：", sys.platform)
    print("macOS 上请用 scripts/probe_match_r2.py 做离线识别验证。")
    sys.exit(0)

import os
import ctypes
import argparse
import traceback

# ---- 必须在导入任何 GUI/截图库之前设置 DPI 感知 ----
# 不设置的话，在 125%/150% 缩放下拿到的是被系统拉伸过的模糊图，且坐标错位
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PER_MONITOR_AWARE_V2
    DPI_MODE = "per-monitor-v2"
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
        DPI_MODE = "system-aware"
    except Exception:
        DPI_MODE = "unaware (可能有缩放问题)"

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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "assets", "debug", "capture")
os.makedirs(OUT, exist_ok=True)

TARGET_EXE = "Maplestory_Classic.exe"
TARGET_TITLE = "冒险岛怀旧服"


# ============================================================
# 1. 窗口枚举
# ============================================================
def list_windows(min_cw=200, min_ch=200, show_all=False):
    """枚举所有可见顶层窗口。

    只做被动枚举（EnumWindows + GetWindowRect），不 hook 任何东西。
    """
    out = []

    def cb(hwnd, _):
        try:
            if not win32gui.IsWindowVisible(hwnd):
                return True
            title = win32gui.GetWindowText(hwnd)
            if not title.strip() and not show_all:
                return True
            cls = win32gui.GetClassName(hwnd)
            l, t, r, b = win32gui.GetWindowRect(hwnd)
            cl, ct, cr, cb_ = win32gui.GetClientRect(hwnd)
            cw, ch = cr - cl, cb_ - ct
            if not show_all and (cw < min_cw or ch < min_ch):
                return True
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            pname = ""
            if psutil is not None:
                try:
                    pname = psutil.Process(pid).name()
                except Exception:
                    pname = "?"
            out.append({
                "hwnd": hwnd,
                "title": title,
                "cls": cls,
                "pid": pid,
                "proc": pname,
                "wrect": (l, t, r, b),
                "csize": (cw, ch),
                "iconic": bool(win32gui.IsIconic(hwnd)),
            })
        except Exception:
            pass
        return True

    win32gui.EnumWindows(cb, None)
    return out


def find_target(wins, exe=TARGET_EXE, title=TARGET_TITLE):
    """按进程名优先、标题兜底来定位游戏窗口。"""
    exact = [w for w in wins if w["proc"].lower() == exe.lower()]
    if exact:
        return exact[0], "进程名精确匹配"
    by_title = [w for w in wins if title in w["title"]]
    if by_title:
        return by_title[0], "标题匹配"
    fuzzy = [w for w in wins if exe.split(".")[0].lower() in w["proc"].lower()]
    if fuzzy:
        return fuzzy[0], "进程名模糊匹配"
    return None, "未找到"


def print_windows(wins, highlight=None):
    print(f"\n{'HWND':>10}  {'PID':>7}  {'客户区':>12}  {'进程':<28} 标题")
    print("-" * 96)
    for w in wins:
        mark = " ★" if highlight and w["hwnd"] == highlight else "  "
        cw, ch = w["csize"]
        proc = w["proc"][:27]
        print(f"{w['hwnd']:>10}{mark} {w['pid']:>7}  {cw:>5}x{ch:<6}  {proc:<28} {w['title'][:40]}")
    print(f"\n共 {len(wins)} 个候选窗口")


# ============================================================
# 2. 图像质量评估
# ============================================================
def evaluate(img, name):
    """判断一帧是真实画面还是黑屏/失败帧。"""
    if img is None or img.size == 0:
        return {"name": name, "ok": False, "reason": "空帧", "mean": 0,
                "nonblack": 0.0, "std": 0.0, "colors": 0, "shape": (0, 0)}
    if img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    mean = float(gray.mean())
    nonblack = float((gray > 8).mean())
    std = float(gray.std())
    # 粗略估计颜色丰富度（降采样后取唯一色数量）
    small = cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA)
    colors = int(len(np.unique(small.reshape(-1, img.shape[2]), axis=0)))
    ok = (nonblack > 0.25) and (std > 6.0) and (w > 50 and h > 50)
    if nonblack < 0.02:
        reason = "几乎全黑"
    elif std < 3.0:
        reason = "纯色/无内容"
    elif not ok:
        reason = "内容过少"
    else:
        reason = "看起来是真实画面"
    return {"name": name, "ok": ok, "reason": reason, "mean": mean,
            "nonblack": nonblack, "std": std, "colors": colors, "shape": (w, h)}


def save(img, name):
    if img is None or img.size == 0:
        return None
    p = os.path.join(OUT, f"{name}.png")
    cv2.imwrite(p, img)
    return p


# ============================================================
# 3. 各种捕获方式
# ============================================================
def cap_printwindow(hwnd, flags=0, client_only=False):
    """PrintWindow：请求窗口把自己画到我们提供的 DC 上。

    flags: 0=默认 1=PW_CLIENTONLY 2=PW_RENDERFULLCONTENT
    对 D3D 窗口经常返回黑屏，只能实测。
    """
    if client_only:
        cl, ct, cr, cb = win32gui.GetClientRect(hwnd)
        w, h = cr - cl, cb - ct
    else:
        l, t, r, b = win32gui.GetWindowRect(hwnd)
        w, h = r - l, b - t
    if w <= 0 or h <= 0:
        return None, "窗口尺寸为 0"

    hwnd_dc = win32gui.GetWindowDC(hwnd)
    mfc_dc = win32ui.CreateDCFromHandle(hwnd_dc)
    save_dc = mfc_dc.CreateCompatibleDC()
    bmp = win32ui.CreateBitmap()
    try:
        bmp.CreateCompatibleBitmap(mfc_dc, w, h)
        save_dc.SelectObject(bmp)
        ok = ctypes.windll.user32.PrintWindow(hwnd, save_dc.GetSafeHdc(), flags)
        info = bmp.GetInfo()
        bits = bmp.GetBitmapBits(True)
        arr = np.frombuffer(bits, dtype=np.uint8)
        arr = arr.reshape(info["bmHeight"], info["bmWidth"], 4)
        arr = arr[::-1]  # GetBitmapBits 是自下而上
        img = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        return img, f"PrintWindow ok={ok}"
    finally:
        try:
            win32gui.DeleteObject(bmp.GetHandle())
        except Exception:
            pass
        try:
            save_dc.DeleteDC()
            mfc_dc.DeleteDC()
        except Exception:
            pass
        win32gui.ReleaseDC(hwnd, hwnd_dc)


def cap_bitblt(hwnd):
    """BitBlt：从窗口 DC 直接拷贝像素。窗口被遮挡时拷到的是遮挡物。"""
    l, t, r, b = win32gui.GetWindowRect(hwnd)
    w, h = r - l, b - t
    if w <= 0 or h <= 0:
        return None, "窗口尺寸为 0"
    hwnd_dc = win32gui.GetWindowDC(hwnd)
    mfc_dc = win32ui.CreateDCFromHandle(hwnd_dc)
    save_dc = mfc_dc.CreateCompatibleDC()
    bmp = win32ui.CreateBitmap()
    try:
        bmp.CreateCompatibleBitmap(mfc_dc, w, h)
        save_dc.SelectObject(bmp)
        save_dc.BitBlt((0, 0), (w, h), mfc_dc, (0, 0), win32con.SRCCOPY)
        info = bmp.GetInfo()
        bits = bmp.GetBitmapBits(True)
        arr = np.frombuffer(bits, dtype=np.uint8)
        arr = arr.reshape(info["bmHeight"], info["bmWidth"], 4)
        arr = arr[::-1]
        img = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        return img, "BitBlt ok"
    finally:
        try:
            win32gui.DeleteObject(bmp.GetHandle())
        except Exception:
            pass
        try:
            save_dc.DeleteDC()
            mfc_dc.DeleteDC()
        except Exception:
            pass
        win32gui.ReleaseDC(hwnd, hwnd_dc)


def cap_dxcam(hwnd, tries=30):
    """DDA / dxcam：从 GPU 侧抓屏。只能抓屏幕上真实可见的内容。"""
    try:
        import dxcam
    except ImportError:
        return None, "未安装 dxcam"
    l, t, r, b = win32gui.GetWindowRect(hwnd)
    cam = None
    try:
        cam = dxcam.create(output_color="BGR")
        if cam is None:
            return None, "dxcam.create 返回 None（无可用输出）"
        frame = None
        for _ in range(tries):
            frame = cam.grab(region=(l, t, r, b))
            if frame is not None:
                break
        if frame is None:
            return None, "dxcam 多次 grab 均为 None"
        return frame, "dxcam ok"
    except Exception as e:
        return None, f"dxcam 异常: {e}"
    finally:
        try:
            if cam is not None:
                del cam
        except Exception:
            pass


def cap_wgc(hwnd, title):
    """Windows Graphics Capture：官方 API，Win10 1903+。首选方案。"""
    try:
        from windows_capture import WindowsCapture
    except ImportError:
        return None, "未安装 windows-capture"
    frames = []
    err = []

    try:
        cap = WindowsCapture(
            cursor_capture=False,
            draw_border=False,
            window_name=title,
        )

        @cap.event
        def on_frame_arrived(frame, capture_control):
            frames.append(frame.frame_buffer.copy())
            capture_control.stop()

        @cap.event
        def on_closed():
            pass

        cap.start()
    except Exception as e:
        return None, f"WGC 异常: {e}"

    if not frames:
        return None, "WGC 未拿到帧"
    arr = frames[0]
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    return arr, "WGC ok"


# ============================================================
# 4. 主流程
# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=TARGET_EXE)
    ap.add_argument("--title", default=TARGET_TITLE)
    ap.add_argument("--list", action="store_true", help="只列出窗口")
    ap.add_argument("--all", action="store_true", help="连无标题/小窗口也列出")
    args = ap.parse_args()

    print("=" * 96)
    print("Windows 捕获能力探测器")
    print("=" * 96)
    print(f"DPI 感知模式 : {DPI_MODE}")
    print(f"目标进程     : {args.exe}")
    print(f"目标标题     : {args.title}")
    print(f"输出目录     : {os.path.relpath(OUT, ROOT)}")

    wins = list_windows(show_all=args.all)
    target, how = find_target(wins, args.exe, args.title)
    print_windows(wins, highlight=target["hwnd"] if target else None)

    if args.list:
        print("\n（--list 模式，仅列窗口）")
        return

    if target is None:
        print(f"\n[×] 没找到目标窗口。")
        print("    请确认：① 游戏已启动且未最小化  ② 进程名/标题是否与上面一致")
        print("    可以用 --exe / --title 指定，或 --all 查看全部窗口")
        return

    hwnd = target["hwnd"]
    cw, ch = target["csize"]
    print(f"\n[√] 命中目标窗口 hwnd={hwnd}  ({how})")
    print(f"    标题   : {target['title']}")
    print(f"    进程   : {target['proc']} (pid {target['pid']})")
    print(f"    窗口矩形: {target['wrect']}")
    print(f"    客户区  : {cw} x {ch}")
    print(f"    是否最小化: {target['iconic']}")

    if target["iconic"]:
        print("\n[!] 窗口处于最小化状态，多数捕获方式会失败。请先还原窗口。")

    results = []

    print("\n" + "-" * 96)
    print("开始逐项测试捕获方式（每次抓 1 帧）")
    print("-" * 96)

    tests = [
        ("01_printwindow_default", lambda: cap_printwindow(hwnd, 0)),
        ("02_printwindow_clientonly", lambda: cap_printwindow(hwnd, 1, client_only=True)),
        ("03_printwindow_renderfull", lambda: cap_printwindow(hwnd, 2)),
        ("04_printwindow_renderfull_client", lambda: cap_printwindow(hwnd, 3, client_only=True)),
        ("05_bitblt", lambda: cap_bitblt(hwnd)),
        ("06_dxcam", lambda: cap_dxcam(hwnd)),
        ("07_wgc", lambda: cap_wgc(hwnd, target["title"])),
    ]

    for name, fn in tests:
        try:
            img, note = fn()
        except Exception:
            img, note = None, "异常: " + traceback.format_exc(limit=1).replace("\n", " ")
        ev = evaluate(img, name)
        ev["note"] = note
        p = save(img, name)
        results.append((ev, p))
        flag = "✅" if ev["ok"] else "❌"
        print(f"\n{flag} {name}")
        print(f"   说明   : {note}")
        print(f"   尺寸   : {ev['shape'][0]}x{ev['shape'][1]}")
        print(f"   亮度   : {ev['mean']:.1f}   非黑像素 {ev['nonblack']:.1%}   "
              f"标准差 {ev['std']:.1f}   唯一色 {ev['colors']}")
        print(f"   判定   : {ev['reason']}")
        if p:
            print(f"   存为   : {os.path.relpath(p, ROOT)}")

    # ---- 汇总 ----
    print("\n" + "=" * 96)
    print("汇总")
    print("=" * 96)
    print(f"{'方式':<36} {'尺寸':>12} {'非黑':>8} {'标准差':>8}  判定")
    print("-" * 96)
    for ev, _ in results:
        w, h = ev["shape"]
        print(f"{ev['name']:<36} {f'{w}x{h}':>12} {ev['nonblack']:>7.1%} "
              f"{ev['std']:>8.1f}  {'可用' if ev['ok'] else '不可用'}")

    good = [ev["name"] for ev, _ in results if ev["ok"]]
    print("\n" + "-" * 96)
    if good:
        print(f"[√] 可用的捕获方式共 {len(good)} 种：")
        for g in good:
            print(f"      - {g}")
        # 优先级：WGC > dxcam > printwindow_renderfull > printwindow > bitblt
        pref = ["07_wgc", "06_dxcam", "03_printwindow_renderfull",
                "04_printwindow_renderfull_client", "01_printwindow_default",
                "02_printwindow_clientonly", "05_bitblt"]
        best = next((p for p in pref if p in good), good[0])
        rec = f"推荐使用：{best}"
        print(f"\n{rec}")
        with open(os.path.join(OUT, "recommend.txt"), "w", encoding="utf-8") as f:
            f.write(rec + "\n")
            f.write("可用列表：\n")
            for g in good:
                f.write(f"  - {g}\n")
    else:
        print("[×] 所有方式都拿不到有效画面。")
        print("    下一步建议：")
        print("      1. 把游戏改成「窗口化」或「无边框窗口化」重试")
        print("      2. 确认窗口未最小化、未被完全遮挡")
        print("      3. 若仍失败，改用 OBS 窗口采集 + 虚拟摄像头方案")

    # ---- 报告落盘 ----
    with open(os.path.join(OUT, "report.txt"), "w", encoding="utf-8") as f:
        f.write(f"DPI 感知: {DPI_MODE}\n")
        f.write(f"目标: {target['proc']} | {target['title']}\n")
        f.write(f"hwnd={hwnd} pid={target['pid']} 客户区={cw}x{ch}\n")
        f.write(f"窗口矩形={target['wrect']}\n\n")
        for ev, p in results:
            f.write(f"[{ev['name']}]\n")
            f.write(f"  ok={ev['ok']} - {ev['reason']}\n")
            f.write(f"  note={ev['note']}\n")
            f.write(f"  shape={ev['shape']} mean={ev['mean']:.1f} "
                    f"nonblack={ev['nonblack']:.3f} std={ev['std']:.1f} "
                    f"colors={ev['colors']}\n\n")

    print(f"\n报告已保存: {os.path.relpath(os.path.join(OUT, 'report.txt'), ROOT)}")
    print("请把 report.txt 内容和各类 *.png 一起带回，用于确定最终捕获方案。")


if __name__ == "__main__":
    main()
