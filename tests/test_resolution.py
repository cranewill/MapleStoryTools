"""分辨率专项测试：1366x768 与 1920x1080 下的真实场景模拟。

背景：开发者确认游戏主要跑这两档分辨率，且测谎窗口**不会覆盖全屏**，
      未被覆盖的地图区域始终在动态变化。

本测试构造贴近真实的合成场景：
  - 16:9 画布（1366x768 / 1920x1080）
  - 地图背景带纹理与逐帧噪声（模拟角色/怪物/特效在动）
  - 测谎窗口按不同缩放比例、不同位置贴上去
  - 同时测试「亮色地图」这一最危险的误判场景

验证目标：
  T1 两档分辨率下，弹窗以各种尺寸位置出现都能检出
  T2 只有地图背景（无弹窗）时不误报，包括亮色地图
  T3 亮色地图 + 弹窗 时仍能正确锁定弹窗而非地图亮区
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import cv2
import numpy as np

from detector.core import Detector, DetectorConfig, Template

PASS = FAIL = 0
FAILED = []


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ✅ {name}")
    else:
        FAIL += 1
        FAILED.append(name)
        print(f"  ❌ {name}  {detail}")


def load(p):
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if im is not None and im.ndim == 3 and im.shape[2] == 4:
        im = cv2.cvtColor(im, cv2.COLOR_BGRA2BGR)
    return im


def make_map_bg(w, h, palette, seed=0, noise=12):
    """造一个有纹理的地图背景，模拟真实游戏画面。

    palette: (b,g,r) 主色
    """
    rng = np.random.default_rng(seed)
    bg = np.zeros((h, w, 3), np.uint8)
    bg[:] = palette
    # 大块色斑，模拟地形/树丛
    for _ in range(40):
        cx, cy = rng.integers(0, w), rng.integers(0, h)
        r = int(rng.integers(30, max(31, min(w, h) // 4)))
        col = tuple(int(c + rng.integers(-45, 45)) for c in palette)
        col = tuple(max(0, min(255, c)) for c in col)
        cv2.circle(bg, (int(cx), int(cy)), r, col, -1)
    # 细纹理 + 逐帧噪声（模拟动画）
    noise_map = rng.integers(-noise, noise + 1, (h, w, 3), dtype=np.int16)
    bg = np.clip(bg.astype(np.int16) + noise_map, 0, 255).astype(np.uint8)
    return bg


def paste_popup(bg, popup, scale, center=None, margin=10):
    """把测谎窗口按 scale 贴到背景上。返回 (合成图, 弹窗bbox)。"""
    h, w = bg.shape[:2]
    ph, pw = popup.shape[:2]
    nw, nh = int(pw * scale), int(ph * scale)
    nw = min(nw, w - margin * 2)
    nh = min(nh, h - margin * 2)
    if nw < 20 or nh < 20:
        return bg, None
    p = cv2.resize(popup, (nw, nh), interpolation=cv2.INTER_AREA)
    if center is None:
        center = (w // 2, h // 2)
    x = int(center[0] - nw / 2)
    y = int(center[1] - nh / 2)
    x = max(0, min(x, w - nw))
    y = max(0, min(y, h - nh))
    out = bg.copy()
    out[y:y + nh, x:x + nw] = p
    return out, (x, y, nw, nh)


def main():
    full_p = os.path.join(ROOT, "assets/raw/ref_full.png")
    samp_p = os.path.join(ROOT, "assets/raw/ref_samples.png")
    popup = load(full_p)
    tpl = Template.from_two_files(full_p, samp_p)

    def fresh(**kw):
        d = Detector(tpl, DetectorConfig(use_frame_gate=False, **kw))
        d.reset()
        return d

    RESOLUTIONS = [(1366, 768), (1920, 1080)]
    # 弹窗在真实画面里的大致尺寸比例：8:7 的原图贴到 16:9 画布上
    # 阴影：scale 使得弹窗高度约占画面高度 60%~92%
    print("=" * 70)
    print("T1 两档分辨率 × 多尺寸位置，弹窗应能检出")
    print("=" * 70)

    dark_palette = (28, 42, 30)   # 深色林地
    for (W, H) in RESOLUTIONS:
        print(f"\n--- {W}x{H} ---")
        bg = make_map_bg(W, H, dark_palette, seed=W)
        ph = popup.shape[0]
        # 弹窗高度占画面 55% ~ 95%
        for frac in (0.55, 0.7, 0.85, 0.95):
            scale = (H * frac) / ph
            if popup.shape[1] * scale > W:
                scale = W / popup.shape[1]
            for center, cname in [((W // 2, H // 2), "居中"),
                                  ((W // 3, H // 2), "偏左"),
                                  ((W // 2, int(H * 0.42)), "偏上")]:
                comp, bbox = paste_popup(bg, popup, scale, center)
                if bbox is None:
                    continue
                r = fresh().detect(comp)
                check(f"{W}x{H} 高{frac:.0%} {cname} 命中", r.hit,
                      f"score={r.score:.3f} match={r.match_score:.3f} "
                      f"green={r.green_count} panel={r.panel_bbox} :: {r.reason[:70]}")

    print("\n" + "=" * 70)
    print("T2 只有地图背景时不误报（含亮色地图）")
    print("=" * 70)

    palettes = {
        "深色林地": (28, 42, 30),
        "沙漠沙地": (120, 165, 200),   # BGR 偏黄
        "雪原亮色": (215, 225, 235),   # 很亮，最容易误判成灰色面板
        "纯白建筑": (240, 240, 238),
        "草地亮绿": (90, 150, 70),
        "蓝色水下": (150, 100, 40),
    }
    for (W, H) in RESOLUTIONS:
        for pname, pal in palettes.items():
            bg = make_map_bg(W, H, pal, seed=hash(pname) % 1000)
            r = fresh().detect(bg)
            check(f"{W}x{H} {pname} 不误报", not r.hit,
                  f"score={r.score:.3f} match={r.match_score:.3f} "
                  f"green={r.green_count} panel={r.panel_bbox} :: {r.reason[:60]}")

    print("\n" + "=" * 70)
    print("T3 亮色地图 + 弹窗（面板定位最易被地图亮区带偏）")
    print("=" * 70)
    for (W, H) in RESOLUTIONS:
        for pname in ("雪原亮色", "纯白建筑"):
            pal = palettes[pname]
            bg = make_map_bg(W, H, pal, seed=7)
            ph = popup.shape[0]
            scale = (H * 0.8) / ph
            comp, bbox = paste_popup(bg, popup, scale)
            r = fresh().detect(comp)
            check(f"{W}x{H} {pname}+弹窗 命中", r.hit,
                  f"score={r.score:.3f} match={r.match_score:.3f} "
                  f"green={r.green_count} panel={r.panel_bbox} "
                  f"真值={bbox} :: {r.reason[:70]}")
            # 定位是否准确
            if r.panel_bbox and bbox:
                px, py, pw2, ph2 = r.panel_bbox
                tx, ty, tw, th = bbox
                iou = _iou(r.panel_bbox, bbox)
                check(f"{W}x{H} {pname} 定位准确(IoU>0.7)", iou > 0.7,
                      f"预测={r.panel_bbox} 真值={bbox} IoU={iou:.3f}")

    print("\n" + "=" * 70)
    print("T4 相邻帧静止 vs 地图在动（帧差门控两种设置下都要能报）")
    print("=" * 70)
    for gate in (False, True):
        for (W, H) in [(1920, 1080)]:
            bg = make_map_bg(W, H, dark_palette, seed=1)
            comp, _ = paste_popup(bg, popup, (H * 0.8) / popup.shape[0])
            d = Detector(tpl, DetectorConfig(use_frame_gate=gate))
            d.reset()
            d.detect(bg)
            hits = sum(1 for _ in range(5) if d.detect(comp).hit)
            check(f"frame_gate={gate} 弹窗静止 5 帧命中>=2", hits >= 2,
                  f"命中 {hits} 次")

    print("\n" + "=" * 70)
    print(f"通过 {PASS}，失败 {FAIL}")
    if FAILED:
        print("失败项：")
        for f in FAILED:
            print("  -", f)
    print("=" * 70)
    return 0 if FAIL == 0 else 1


def _iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


if __name__ == "__main__":
    sys.exit(main())
