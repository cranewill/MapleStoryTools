"""测谎窗口识别探针 R2

修正 R1 中 E3 的实验设计缺陷：
  R1 只缩放模板、未同步缩放候选，测的是"失配"而非"多尺度搜索"。

本探针回答三个决定架构的问题：
  Q1 真实场景下(分辨率不同)多尺度模板搜索能否救回来？
  Q2 "先定位窗口→归一到标准尺寸→再比对" 是否尺度无关？
  Q3 纯颜色+结构特征(3个绿圆图标)是否比像素模板更稳？
"""
import cv2
import numpy as np
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FULL = os.path.join(ROOT, "assets/raw/ref_full.png")
SAMP = os.path.join(ROOT, "assets/raw/ref_samples.png")


def load(p):
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if im.ndim == 3 and im.shape[2] == 4:
        im = cv2.cvtColor(im, cv2.COLOR_BGRA2BGR)
    return im


def sc(img, tpl):
    if img.shape[0] < tpl.shape[0] or img.shape[1] < tpl.shape[1]:
        return -1.0
    r = cv2.matchTemplate(img, tpl, cv2.TM_CCOEFF_NORMED)
    return float(r.max())


def hdr(t):
    print("\n" + "=" * 70)
    print(t)
    print("=" * 70)


full = load(FULL)
samp = load(SAMP)
gf = cv2.cvtColor(full, cv2.COLOR_BGR2GRAY)
gs = cv2.cvtColor(samp, cv2.COLOR_BGR2GRAY)
CH, CW = full.shape[:2]

# ---------- 基准：窗口底板包围盒（作为"检测到的窗口"） ----------
hsv_f = cv2.cvtColor(full, cv2.COLOR_BGR2HSV)
# 浅灰底板：高亮、低饱和
panel = cv2.inRange(hsv_f, (0, 0, 185), (180, 50, 255))
panel = cv2.morphologyEx(panel, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
cnts, _ = cv2.findContours(panel, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
cnts = sorted(cnts, key=cv2.contourArea, reverse=True)
bx, by, bw, bh = cv2.boundingRect(cnts[0])
print(f"[基准] 最大浅色连通域 bbox = ({bx},{by},{bw},{bh})")
print(f"[基准] 占全图 {bw/ (full.shape[1]):.1%} x {bh/(full.shape[0]):.1%}，"
      f"面积占比 {bw*bh/(full.shape[0]*full.shape[1]):.1%}")

# ---------- Q1 正确的多尺度搜索 ----------
hdr("Q1 正确的多尺度模板搜索（候选与模板同步缩放）")
print("模拟：游戏以不同分辨率运行，工具用多尺度网格搜索")
print(f"{'真实比例':>10} {'网格命中比例':>14} {'得分':>10}  {'判定':>6}")
for f in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0]:
    cand = cv2.resize(full, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    # 真实运行比例 = f；假设工具用 0.05 步长网格去搜
    grid = [round(x, 2) for x in np.arange(0.5, 2.05, 0.05)]
    best = max(grid, key=lambda g: -abs(g - f))  # 最近网格点
    tpl = cv2.resize(gs, None, fx=best, fy=best, interpolation=cv2.INTER_AREA)
    s = sc(cv2.cvtColor(cand, cv2.COLOR_BGR2GRAY), tpl)
    tag = "OK" if s >= 0.85 else ("弱" if s >= 0.6 else "失败")
    print(f"{f:>10.2f} {best:>14.2f} {s:>+10.4f}  {tag:>6}")

print("\n→ 结论用：网格步长越粗，容错越差。下面看 0.1 步长（更现实的性能取舍）")
miss = 0
tot = 0
for f in np.arange(0.50, 2.01, 0.05):
    cand = cv2.resize(full, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    grid = [round(x, 1) for x in np.arange(0.5, 2.1, 0.1)]
    best = min(grid, key=lambda g: abs(g - f))
    tpl = cv2.resize(gs, None, fx=best, fy=best, interpolation=cv2.INTER_AREA)
    if tpl.shape[0] > cand.shape[0] or tpl.shape[1] > cand.shape[1]:
        continue
    s = sc(cv2.cvtColor(cand, cv2.COLOR_BGR2GRAY), tpl)
    tot += 1
    if s < 0.85:
        miss += 1
print(f"  0.1 步长网格：{tot} 个比例点，漏检 {miss} 个 ({miss/max(tot,1):.0%})")

# ---------- Q2 窗口归一化后再比对 ----------
hdr("Q2 先定位窗口→归一到标准尺寸→再比对（尺度无关方案）")
print("流程：浅色连通域找窗口 → 透视/缩放到 782x684 → 与 samples 模板比对")
print(f"{'真实比例':>10} {'窗口检出':>10} {'归一后得分':>12}  {'判定':>6}")


def detect_and_normalize(img):
    """找浅灰底板并归一化到标准尺寸"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (0, 0, 185), (180, 50, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None, None
    c = max(cs, key=cv2.contourArea)
    area_ratio = cv2.contourArea(c) / (img.shape[0] * img.shape[1])
    x, y, w, h = cv2.boundingRect(c)
    if w < 30 or h < 30 or area_ratio < 0.15:
        return None, area_ratio
    crop = img[y:y + h, x:x + w]
    return cv2.resize(crop, (CW, CH), interpolation=cv2.INTER_AREA), area_ratio


for f in [0.4, 0.5, 0.6, 0.75, 0.9, 1.0, 1.25, 1.5, 2.0, 2.5]:
    cand = cv2.resize(full, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    norm, ar = detect_and_normalize(cand)
    if norm is None:
        print(f"{f:>10.2f} {'未检出':>10} {'-':>12}  {'失败':>6}")
        continue
    s = sc(cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY), gs)
    tag = "OK" if s >= 0.85 else ("弱" if s >= 0.6 else "失败")
    print(f"{f:>10.2f} {'检出':>10} {s:>+12.4f}  {tag:>6}")

# 归一化方案的抗模糊/JPEG
print("\n归一化 + 画质劣化联合测试")
for kind, lvl in [("blur", 5), ("blur", 9), ("jpeg", 20), ("jpeg", 8)]:
    img = full.copy()
    if kind == "blur":
        img = cv2.GaussianBlur(img, (lvl, lvl), 0)
    else:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, lvl])
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    norm, _ = detect_and_normalize(img)
    if norm is None:
        print(f"  {kind}{lvl}: 窗口未检出")
        continue
    s = sc(cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY), gs)
    print(f"  {kind}{lvl:>3}: {s:+.4f}  {'OK' if s>=0.85 else '弱/失败'}")

# ---------- Q3 纯颜色/结构特征 ----------
hdr("Q3 颜色+结构特征：3 个绿色圆形图标（天然尺度无关）")


def green_blobs(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (32, 80, 60), (90, 255, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cs:
        a = cv2.contourArea(c)
        if a < 12:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if h == 0:
            continue
        ar = w / h
        circ = 4 * np.pi * a / (cv2.arcLength(c, True) ** 2 + 1e-6)
        out.append((x, y, w, h, a, ar, circ))
    return out


print(f"{'比例':>6} {'绿块数':>8} {'近圆形':>8} {'横向对齐':>10}  {'判定':>6}")
for f in [0.4, 0.5, 0.6, 0.75, 0.9, 1.0, 1.25, 1.5, 2.0, 2.5]:
    cand = cv2.resize(full, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    blobs = green_blobs(cand)
    roundish = [b for b in blobs if 0.6 <= b[5] <= 1.7 and b[6] >= 0.45]
    aligned = 0
    if len(roundish) >= 3:
        ys = sorted(b[1] for b in roundish)
        # 找至少 3 个 y 接近的
        for i in range(len(roundish)):
            grp = [b for b in roundish if abs(b[1] - roundish[i][1]) < cand.shape[0] * 0.03]
            aligned = max(aligned, len(grp))
    tag = "OK" if len(roundish) >= 3 and aligned >= 3 else ("弱" if len(roundish) >= 2 else "失败")
    print(f"{f:>6.2f} {len(blobs):>8} {len(roundish):>8} {aligned:>10}  {tag:>6}")

print("\n抗劣化：")
for kind, lvl in [("blur", 5), ("blur", 9), ("blur", 13), ("jpeg", 20), ("jpeg", 8)]:
    img = full.copy()
    if kind == "blur":
        img = cv2.GaussianBlur(img, (lvl, lvl), 0)
    else:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, lvl])
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    blobs = green_blobs(img)
    roundish = [b for b in blobs if 0.6 <= b[5] <= 1.7 and b[6] >= 0.45]
    print(f"  {kind}{lvl:>3}: 绿块 {len(blobs)} / 近圆 {len(roundish)}  "
          f"{'OK' if len(roundish)>=3 else '弱/失败'}")

# ---------- 关键风险：地图里也有绿色 ----------
hdr("Q4 重要风险验证：绿色特征在普通游戏画面里是否常见？")
print("若地图/道具/技能特效也是绿色，纯颜色特征会大量误报。")
print("→ 此项无法用现有 2 张素材验证，需负样本。列为待办。")
hsv_s = cv2.cvtColor(samp, cv2.COLOR_BGR2HSV)
gs_ = cv2.inRange(hsv_s, (32, 80, 60), (90, 255, 255))
print(f"参考：samples 中绿像素占比 {(gs_>0).mean()*100:.2f}%")

# ---------- Q5 ORB 特征匹配(备选) ----------
hdr("Q5 ORB 特征匹配（尺度/旋转鲁棒，作为备选交叉验证）")
orb = cv2.ORB_create(nfeatures=800, scaleFactor=1.2, nlevels=8)
kf, df = orb.detectAndCompute(gf, None)
ks, ds = orb.detectAndCompute(gs, None)
print(f"  full 关键点 {len(kf)}，samples 关键点 {len(ks)}")
if ds is not None and len(ks) >= 2:
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    ms = bf.match(ds, df) if df is not None else []
    ms = sorted(ms, key=lambda m: m.distance)
    good = [m for m in ms if m.distance < 60]
    print(f"  匹配点 {len(ms)}，优质匹配 {len(good)}")
    for f in [0.7, 0.8, 1.25, 1.5]:
        cand = cv2.resize(full, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        kc, dc = orb.detectAndCompute(cv2.cvtColor(cand, cv2.COLOR_BGR2GRAY), None)
        if dc is None:
            print(f"  缩放 x{f}: 无描述子")
            continue
        m2 = bf.match(ds, dc)
        good2 = [m for m in m2 if m.distance < 60]
        print(f"  缩放 x{f}: 优质匹配 {len(good2)} (模板 {len(ks)} 个关键点)")

print("\n完成 R2。")
