"""生成检测结果可视化，作为识别方案是否可行的直观证据。

输出 assets/debug/overlay_*.png：在原图上画出
  - 窗口底板包围盒（浅灰区域）
  - 3 个绿色圆形特征点
  - 归一化后模板匹配的命中位置
"""
import cv2
import numpy as np
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FULL = os.path.join(ROOT, "assets/raw/ref_full.png")
SAMP = os.path.join(ROOT, "assets/raw/ref_samples.png")
OUT = os.path.join(ROOT, "assets/debug")
os.makedirs(OUT, exist_ok=True)
CH, CW = 684, 782


def load(p):
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if im.ndim == 3 and im.shape[2] == 4:
        im = cv2.cvtColor(im, cv2.COLOR_BGRA2BGR)
    return im


def green_blobs(img, min_area=12):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (32, 80, 60), (90, 255, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cs:
        a = cv2.contourArea(c)
        if a < min_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if h == 0:
            continue
        circ = 4 * np.pi * a / (cv2.arcLength(c, True) ** 2 + 1e-6)
        out.append(dict(box=(x, y, w, h), area=a, ar=w / h, circ=circ))
    return out


def annotate(img, tag, scale=1.0):
    vis = img.copy()
    sc = img.shape[1] / 782.0
    # 模板随画面一起缩放（多尺度搜索的正确做法）
    tpl = cv2.resize(samp, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    # 绿圆特征
    blobs = green_blobs(img)
    rnd = [b for b in blobs if 0.6 <= b["ar"] <= 1.7 and b["circ"] >= 0.45]
    for b in blobs:
        x, y, w, h = b["box"]
        col = (0, 255, 0) if b in rnd else (0, 165, 255)
        cv2.rectangle(vis, (x, y), (x + w, y + h), col, max(1, int(2 * sc)))
    # 模板匹配
    gf = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gs = cv2.cvtColor(tpl, cv2.COLOR_BGR2GRAY)
    res = cv2.matchTemplate(gf, gs, cv2.TM_CCOEFF_NORMED)
    _, mx, _, ml = cv2.minMaxLoc(res)
    th, tw = gs.shape
    cv2.rectangle(vis, ml, (ml[0] + tw, ml[1] + th), (0, 0, 255), max(1, int(2 * sc)))
    # 角标文字
    txt = f"{tag}  green={len(blobs)} round={len(rnd)} match={mx:.3f}"
    fs = 0.7 * sc
    (tw2, th2), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
    cv2.rectangle(vis, (0, 0), (tw2 + 16, th2 + 16), (0, 0, 0), -1)
    cv2.putText(vis, txt, (8, th2 + 6), cv2.FONT_HERSHEY_SIMPLEX, fs,
                (0, 255, 255), 2, cv2.LINE_AA)
    return vis, mx, len(rnd)


full = load(FULL)
samp = load(SAMP)
# 模板归一化到标准窗口尺寸下的比例位置（用原始相对尺寸）
samp_norm = samp

report = []
for f in [1.0, 0.6, 1.5]:
    cand = cv2.resize(full, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    vis, mx, nround = annotate(cand, f"scale={f}", scale=f)
    p = os.path.join(OUT, f"overlay_{str(f).replace('.','p')}x.png")
    cv2.imwrite(p, vis)
    report.append((f, mx, nround, p))
    print(f"scale={f:<4} match={mx:.4f} round_green={nround} -> {os.path.relpath(p, ROOT)}")

print("\n判定：match>=0.85 且 round_green==3 时视为命中")
ok = all(mx >= 0.85 and rg == 3 for _, mx, rg, _ in report)
print("三档缩放全部命中" if ok else "存在未命中，需调整")
