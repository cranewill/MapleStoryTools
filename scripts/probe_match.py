"""测谎窗口识别可行性探针

目的：用 view_1.png(整窗) 与 view_2.png(示例图区) 两份视频截帧，
在纯离线条件下量化评估"直接模板比对"的可行性与脆弱点。

实验：
  E0 素材体检        —— 尺寸/颜色/压缩伪影
  E1 自比对 sanity   —— 完美条件上限
  E2 samples 定位 full —— 两张图互相能不能对上
  E3 缩放鲁棒性      —— 分辨率变化(最主要现实风险)
  E4 画质劣化鲁棒性  —— 模糊/JPEG/亮度
  E5 多方法对比      —— 灰度/边缘/颜色掩膜
  E6 误报面           —— 负样本得分分布(阈值依据)
"""
import cv2
import numpy as np
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FULL = os.path.join(ROOT, "assets/raw/ref_full.png")
SAMP = os.path.join(ROOT, "assets/raw/ref_samples.png")


def load(p):
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise SystemExit(f"读不到 {p}")
    if im.ndim == 3 and im.shape[2] == 4:
        im = cv2.cvtColor(im, cv2.COLOR_BGRA2BGR)
    return im


def score(img, tpl, method=cv2.TM_CCOEFF_NORMED):
    """返回 (最高分, 左上角坐标)"""
    if img.shape[0] < tpl.shape[0] or img.shape[1] < tpl.shape[1]:
        return -1.0, None
    r = cv2.matchTemplate(img, tpl, method)
    _, mx, _, ml = cv2.minMaxLoc(r)
    return float(mx), ml


def hdr(t):
    print("\n" + "=" * 68)
    print(t)
    print("=" * 68)


full = load(FULL)
samp = load(SAMP)
gray_f = cv2.cvtColor(full, cv2.COLOR_BGR2GRAY)
gray_s = cv2.cvtColor(samp, cv2.COLOR_BGR2GRAY)

# ---------------- E0 素材体检 ----------------
hdr("E0 素材体检")
print(f"full     : {full.shape[1]}x{full.shape[0]}")
print(f"samples  : {samp.shape[1]}x{samp.shape[0]}")

# 窗口区域(灰白底板)大致范围：人工定位灰白区域
# 通过找大面积浅灰像素确定窗口包围盒
hsv_f = cv2.cvtColor(full, cv2.COLOR_BGR2HSV)
# 明亮低饱和 = 窗口底板
light = cv2.inRange(hsv_f, (0, 0, 190), (180, 45, 255))
ys, xs = np.where(light > 0)
if len(xs):
    print(f"窗口浅色底板包围盒: x[{xs.min()},{xs.max()}] y[{ys.min()},{ys.max()}] "
          f"=> {xs.max()-xs.min()+1}x{ys.max()-ys.min()+1}")

# 鲜明绿色像素(示例图里的绿圆图标)
green = cv2.inRange(hsv_f, (35, 90, 80), (85, 255, 255))
gy, gx = np.where(green > 0)
print(f"鲜明绿色像素数: {len(gx)}")
if len(gx):
    print(f"  绿色像素分布: x[{gx.min()},{gx.max()}] y[{gy.min()},{gy.max()}]")

# 拉普拉斯方差 = 清晰度(视频截帧通常偏低)
print(f"full 清晰度(Laplacian var): {cv2.Laplacian(gray_f, cv2.CV_64F).var():.1f}")

# ---------------- E1 自比对 sanity ----------------
hdr("E1 自比对 sanity（完美条件上限）")
s, loc = score(gray_f, gray_f.copy())
print(f"整图 vs 自身           : {s:.4f} @ {loc}")

# samples 从 full 里裁出来再做自比对
s, loc = score(gray_f, gray_s)
print(f"samples vs full(直接)  : {s:.4f} @ {loc}")

# ---------------- E2 samples 在 full 中定位 ----------------
hdr("E2 view_2(samples) 能否在 view_1(full) 中定位")
print("→ 验证『两张图互相比对』这一步本身是否成立")
s, loc = score(gray_f, gray_s)
print(f"  灰度 TM_CCOEFF_NORMED : {s:.4f} @ {loc}")
s2, loc2 = score(full, samp)
print(f"  彩色 TM_CCOEFF_NORMED : {s2:.4f} @ {loc2}")
s3, loc3 = score(gray_f, gray_s, cv2.TM_CCORR_NORMED)
print(f"  灰度 TM_CCORR_NORMED  : {s3:.4f} @ {loc3}")

# ---------------- E3 缩放鲁棒性 ----------------
hdr("E3 缩放鲁棒性（现实中最主要的风险）")
print("模板=samples原尺寸, 候选=full按不同比例缩放后再匹配")
base = samp
for scale in [0.5, 0.6, 0.75, 0.8, 1.0, 1.25, 1.5, 1.75, 2.0]:
    # 候选整体缩放(模拟游戏分辨率/窗口大小变化)
    cand = cv2.resize(full, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    tpl = base  # 模板不变
    s, loc = score(cv2.cvtColor(cand, cv2.COLOR_BGR2GRAY), gray_s)
    tag = "OK" if s >= 0.8 else ("弱" if s >= 0.6 else "失败")
    print(f"  候选缩放 x{scale:<5} : 最高分 {s:+.4f}  [{tag}]")

print("\n→ 反过来：模板一起缩放（现实的正确做法，多尺度搜索）")
for scale in [0.5, 0.6, 0.75, 0.8, 1.0, 1.25, 1.5, 1.75, 2.0]:
    tpl = cv2.resize(gray_s, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if tpl.shape[0] > gray_f.shape[0] or tpl.shape[1] > gray_f.shape[1]:
        print(f"  模板缩放 x{scale:<5} : 超出画面，跳过")
        continue
    s, loc = score(gray_f, tpl)
    tag = "OK" if s >= 0.8 else ("弱" if s >= 0.6 else "失败")
    print(f"  模板缩放 x{scale:<5} : 最高分 {s:+.4f}  [{tag}] @ {loc}")

# ---------------- E4 画质劣化 ----------------
hdr("E4 画质劣化鲁棒性（模拟游戏内抗锯齿/录屏/压缩）")


def degrade(img, kind, lvl):
    if kind == "blur":
        k = 2 * lvl + 1
        return cv2.GaussianBlur(img, (k, k), 0)
    if kind == "jpeg":
        q = lvl
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if kind == "bright":
        return np.clip(img.astype(np.int16) + lvl, 0, 255).astype(np.uint8)
    return img


for kind, lvls, label in [
    ("blur", [1, 2, 3, 5], "高斯模糊 k=2n+1"),
    ("jpeg", [50, 30, 15, 5], "JPEG 质量"),
    ("bright", [-60, -30, 30, 60], "亮度偏移"),
]:
    for lvl in lvls:
        cand = degrade(full, kind, lvl)
        s, loc = score(cv2.cvtColor(cand, cv2.COLOR_BGR2GRAY), gray_s)
        tag = "OK" if s >= 0.8 else ("弱" if s >= 0.6 else "失败")
        print(f"  {label} {str(lvl):<4} : 最高分 {s:+.4f}  [{tag}]")

# ---------------- E5 多方法横向对比 ----------------
hdr("E5 检测方法横向对比（在同一对图上）")


def canny(img, lo=50, hi=150):
    return cv2.Canny(img, lo, hi)


methods = {
    "灰度 TM_CCOEFF_NORMED": (gray_f, gray_s, cv2.TM_CCOEFF_NORMED),
    "灰度 TM_CCORR_NORMED": (gray_f, gray_s, cv2.TM_CCORR_NORMED),
    "灰度 TM_SQDIFF_NORMED": (gray_f, gray_s, cv2.TM_SQDIFF_NORMED),
    "边缘 TM_CCOEFF_NORMED": (canny(gray_f), canny(gray_s), cv2.TM_CCOEFF_NORMED),
}
for name, (a, b, m) in methods.items():
    if a.shape[0] < b.shape[0] or a.shape[1] < b.shape[1]:
        print(f"  {name:<26}: 模板大于画面")
        continue
    s, loc = score(a, b, m)
    if m == cv2.TM_SQDIFF_NORMED:
        print(f"  {name:<26}: {s:.4f} (越小越好) @ {loc}")
    else:
        print(f"  {name:<26}: {s:.4f} @ {loc}")

# 颜色掩膜：鲜明绿色计数（尺度无关的独立信号）
hsv_s = cv2.cvtColor(samp, cv2.COLOR_BGR2HSV)
g_samp = cv2.inRange(hsv_s, (35, 90, 80), (85, 255, 255))
print(f"\n  颜色特征: samples 中鲜明绿像素 {int((g_samp>0).sum())} 个 "
      f"/ 占比 {(g_samp>0).mean()*100:.2f}%")

# ---------------- E6 误报面 ----------------
hdr("E6 误报面：负样本上的最高分")
print("用 full 中非示例图区域裁块当负样本，看模板会不会误命中")

pos = (loc if loc else (0, 0))
neg_scores = []
step = 40
th, tw = gray_s.shape
for y in range(0, gray_f.shape[0] - th, step):
    for x in range(0, gray_f.shape[1] - tw, step):
        patch = gray_f[y:y + th, x:x + tw]
        if patch.shape != gray_s.shape:
            continue
        s, _ = score(patch, gray_s)
        neg_scores.append(s)
    if len(neg_scores) > 4000:
        break
neg_scores = np.array(neg_scores)
if len(neg_scores):
    print(f"  负样本数 {len(neg_scores)}")
    print(f"  最高 {neg_scores.max():+.4f} / 均值 {neg_scores.mean():+.4f} "
          f"/ P99 {np.percentile(neg_scores,99):+.4f}")
    print(f"  超过 0.8 的比例: {(neg_scores>=0.8).mean()*100:.2f}%")
    print(f"  超过 0.9 的比例: {(neg_scores>=0.9).mean()*100:.2f}%")

print("\n完成。")
