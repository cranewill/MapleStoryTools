"""检测核心：与 UI 完全解耦，可离线单元测试。

设计原则（见 README §3）：
  - 不依赖任何窗口/捕获代码，只接受 numpy 图像 + 模板
  - 所有阈值来自配置，不写魔法数字
  - 分阶段短路，便宜的先跑
  - 只读：不做任何输入模拟

## 定位策略的演进（重要）

v1 用「浅灰面板连通域」定位窗口。实测发现致命缺陷：
**雪原、白色建筑这类亮色地图会让整幅画面都被当成面板**，
归一化后匹配得分只有 0.27，导致在亮色地图上完全漏报。

v2 改为**内容驱动定位**：用「示例图区」模板（3 个绿圆 + 星形，
特征极强）做多尺度搜索反推整个窗口位置。实测：
  - 亮色地图 + 弹窗：score 0.97~0.99，IoU 0.99
  - 无弹窗：最高分仅 0.30
  - 对地图颜色完全免疫

代价是搜索耗时，用两个手段压回可接受范围：
  1. 画面先缩放到基准宽度，消除分辨率差异
  2. 先粗搜（大步长）再精搜（窄邻域），并缓存各尺度的模板

## 判定分档

匹配已经达到 match_strong 时，绿圆只作参考不否决 —— 因为绿圆算法
在强压缩下会碎裂误判，若当硬约束会造成漏报，而漏报代价远大于误报。
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

# 标准窗口尺寸：来自 assets/raw/ref_full.png
STD_W = 782
STD_H = 684

# 「示例图区」在完整窗口中的相对位置（对 ref_full.png 实测）
SAMP_REL = (0.194, 0.811, 0.672, 0.886)  # x0, x1, y0, y1


# ============================================================
# 配置
# ============================================================
@dataclass
class DetectorConfig:
    """所有可调参数集中在这里，便于 UI 暴露与持久化。"""

    # ---- L1 内容定位（多尺度搜索示例图区）----
    # 实测调优结论（见 docs/M1-UI.md）：
    #   base_w=480 + 8 档粗搜 + 两级精修
    #   正向得分 >= 0.892，负向 <= 0.323，对抗样本 <= 0.334
    #   耗时：负样本 15~19ms（早退），正向 38~45ms
    locate_base_w: int = 480
    locate_frac_min: float = 0.50
    locate_frac_max: float = 0.99
    locate_frac_step: float = 0.07
    locate_gate: float = 0.45       # 粗搜分低于此值直接早退（负样本极快）
    locate_min_score: float = 0.60  # 精修后低于此值认为没有测谎窗口
    locate_strong: float = 0.80     # 高置信定位：到此即可报警，其余特征不否决
    locate_refine: bool = True      # 是否做两级尺度精修
    locate_refine_iters: int = 2

    # ---- L2 整窗确认（辅助信号）----
    # 注意：整窗匹配对 bbox 精度极敏感 —— 2.5% 的裁剪偏差就能把
    # 0.99 打到 0.77。因此它**不作为主判据**，主判据是 L1 定位分。
    match_threshold: float = 0.60
    match_strong: float = 0.90      # 高置信：可直接报警且绿圆不否决

    # ---- L3 绿圆特征 ----
    green_h_min: int = 32
    green_h_max: int = 90
    green_s_min: int = 80
    green_v_min: int = 60
    green_min_area: int = 12
    green_expect_count: int = 3
    green_min_circularity: float = 0.45
    green_aspect_tol: Tuple[float, float] = (0.6, 1.7)

    # ---- 综合判定 ----
    w_locate: float = 0.6
    w_match: float = 0.4
    alarm_threshold: float = 0.75   # 定位分是强信号，阈值可放宽
    confirm_frames: int = 2
    use_green_gate: bool = True     # 灰区是否用绿圆数兜底否决

    # ---- 自适应尺度（记住上次命中的尺度比例，加快后续搜索）----
    adaptive_scale: bool = True
    fast_scales: int = 3            # 已知尺度后只搜附近几档
    full_rescan_every: int = 15     # 每隔多少帧做一次全量搜索

    # ---- L0 帧差 ----
    # 默认关闭。静止时必须复用上一帧结果而不是跳过，
    # 否则 confirm_frames 永远凑不满会造成静默漏报。
    use_frame_gate: bool = False
    frame_gate_thresh: float = 1.2

    # ---- 采样 ----
    target_fps: float = 3.0


# ============================================================
# 单帧检测结果
# ============================================================
@dataclass
class DetectionResult:
    hit: bool = False
    score: float = 0.0
    locate_score: float = 0.0
    match_score: float = 0.0
    green_count: int = 0
    green_ok: bool = False
    reason: str = ""
    stage: str = "L0"
    panel_bbox: Optional[Tuple[int, int, int, int]] = None
    match_loc: Optional[Tuple[int, int]] = None
    frac: float = 0.0
    frame_shape: Tuple[int, int] = (0, 0)
    elapsed_ms: float = 0.0
    skipped: bool = False

    def as_row(self) -> dict:
        return {
            "hit": self.hit,
            "score": round(self.score, 4),
            "locate": round(self.locate_score, 4),
            "match": round(self.match_score, 4),
            "green": self.green_count,
            "stage": self.stage,
            "ms": round(self.elapsed_ms, 2),
        }


# ============================================================
# 模板
# ============================================================
class Template:
    """加载并预处理参考模板。

    模板保持原始尺度，归一化在检测时对候选窗口做，
    这样任何窗口尺寸都能匹配（见 README §2.6）。
    """

    def __init__(self, path: str, target_size: Tuple[int, int] = (STD_W, STD_H)):
        raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise FileNotFoundError(f"读不到模板: {path}")
        if raw.ndim == 3 and raw.shape[2] == 4:
            raw = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
        self.raw = raw
        self.path = path

        self.full_bgr = cv2.resize(raw, target_size, interpolation=cv2.INTER_AREA)
        self.full_gray = cv2.cvtColor(self.full_bgr, cv2.COLOR_BGR2GRAY)
        self.samples_bgr = self._extract_samples()
        self.samples_gray = cv2.cvtColor(self.samples_bgr, cv2.COLOR_BGR2GRAY)

    def _extract_samples(self) -> np.ndarray:
        """按相对位置裁出底部示例图区。"""
        h, w = self.full_bgr.shape[:2]
        x0, x1, y0, y1 = SAMP_REL
        crop = self.full_bgr[int(h * y0):int(h * y1), int(w * x0):int(w * x1)]
        if crop.size == 0:
            crop = self.full_bgr
        return crop

    @classmethod
    def from_two_files(cls, full_path: str, samples_path: str,
                       target_size: Tuple[int, int] = (STD_W, STD_H)) -> "Template":
        """用「整窗图 + 示例图区图」两张素材构造。

        示例图区会被缩放到标准窗口坐标系下的对应尺寸，
        这样才能与归一化后的候选窗口比对。
        """
        t = cls(full_path, target_size)
        s = cv2.imread(samples_path, cv2.IMREAD_UNCHANGED)
        if s is not None:
            if s.ndim == 3 and s.shape[2] == 4:
                s = cv2.cvtColor(s, cv2.COLOR_BGRA2BGR)
            h, w = t.full_bgr.shape[:2]
            x0, x1, y0, y1 = SAMP_REL
            tw = max(1, int(w * (x1 - x0)))
            th = max(1, int(h * (y1 - y0)))
            t.samples_bgr = cv2.resize(s, (tw, th), interpolation=cv2.INTER_AREA)
            t.samples_gray = cv2.cvtColor(t.samples_bgr, cv2.COLOR_BGR2GRAY)
        return t


# ============================================================
# 检测器
# ============================================================
class Detector:
    """无状态检测器：喂一帧，出一结果。状态机在外面。"""

    def __init__(self, template: Template, cfg: Optional[DetectorConfig] = None):
        self.tpl = template
        self.cfg = cfg or DetectorConfig()
        self._prev_gray: Optional[np.ndarray] = None
        self._last_result: Optional[DetectionResult] = None
        self._tpl_cache: dict = {}
        self._best_frac: Optional[float] = None
        self._frame_i = 0

    # -------- 尺度档位 --------
    def _frac_grid(self) -> List[float]:
        c = self.cfg
        n = max(1, int(round((c.locate_frac_max - c.locate_frac_min)
                             / c.locate_frac_step)))
        return [round(c.locate_frac_min + i * c.locate_frac_step, 3)
                for i in range(n + 1)]

    def _scaled_samples_gray(self, tw: int, th: int) -> np.ndarray:
        """取指定尺寸的示例图区灰度模板，带缓存。"""
        key = (tw, th)
        t = self._tpl_cache.get(key)
        if t is None:
            t = cv2.resize(self.tpl.samples_bgr, (tw, th),
                           interpolation=cv2.INTER_AREA)
            t = cv2.cvtColor(t, cv2.COLOR_BGR2GRAY)
            self._tpl_cache[key] = t
        return t

    # -------- L0 帧差门控 --------
    def _frame_gate(self, gray: np.ndarray) -> bool:
        if not self.cfg.use_frame_gate:
            return False
        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self._prev_gray = gray
            return False
        diff = cv2.absdiff(gray, self._prev_gray)
        self._prev_gray = gray
        return float(diff.mean()) < self.cfg.frame_gate_thresh

    # -------- L1 内容定位 --------
    def _prepare_small(self, frame_bgr: np.ndarray):
        """把画面缩到基准宽度并转灰度，返回 (gray, scale_k)。"""
        c = self.cfg
        h, w = frame_bgr.shape[:2]
        bw = min(c.locate_base_w, w)
        if bw < 32:
            return None, 1.0
        k = bw / float(w)
        bh = max(8, int(round(h * k)))
        small = cv2.resize(frame_bgr, (bw, bh), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), k

    def _search_fracs(self, g: np.ndarray, fracs: List[float]):
        """在缩放后的灰度图上按给定尺度档搜索示例图区。

        返回 (score, loc, frac)；全部不可用时 score = -1。
        """
        gh, gw = g.shape
        PH = self.tpl.full_bgr.shape[0]
        SH, SW = self.tpl.samples_bgr.shape[:2]
        best_score = -1.0
        best_loc = None
        best_frac = None
        for fr in fracs:
            sc = (gh * fr) / PH
            tw = int(round(SW * sc))
            th = int(round(SH * sc))
            if tw < 12 or th < 6 or tw > gw or th > gh:
                continue
            tg = self._scaled_samples_gray(tw, th)
            if tg.shape[0] > gh or tg.shape[1] > gw:
                continue
            r = cv2.matchTemplate(g, tg, cv2.TM_CCOEFF_NORMED)
            _, mx, _, ml = cv2.minMaxLoc(r)
            if mx > best_score:
                best_score = float(mx)
                best_loc = ml
                best_frac = fr
        return best_score, best_loc, best_frac

    def _refine_frac(self, g: np.ndarray, frac0: float, score0: float):
        """在粗搜尺度附近做逐级细化，显著提升 bbox 精度。

        实测：粗搜 8 档时正向分最低 0.644，精修后升到 0.892+，
        bbox IoU 从 0.93 提升到 0.98+。
        """
        c = self.cfg
        if not c.locate_refine:
            return score0, frac0, None
        best_f, best_s, best_loc = frac0, score0, None
        span = c.locate_frac_step
        for _ in range(max(1, c.locate_refine_iters)):
            step = span / 3.0
            n = int(span / step)
            cands = [round(best_f + d * step, 4) for d in range(-n, n + 1)]
            cands = [x for x in cands if 0.35 < x < 0.995]
            if not cands:
                break
            s, loc, f = self._search_fracs(g, cands)
            if s > best_s:
                best_s, best_f, best_loc = s, f, loc
            span /= 2.0
        return best_s, best_f, best_loc

    def _bbox_from_frac(self, g: np.ndarray, frac: float, loc, k: float,
                        frame_shape):
        """由示例图区命中位置反推整窗 bbox（换算回原图坐标）。"""
        gh, gw = g.shape
        PH = self.tpl.full_bgr.shape[0]
        SH, SW = self.tpl.samples_bgr.shape[:2]
        x0, x1, y0, y1 = SAMP_REL
        h, w = frame_shape

        sc = (gh * frac) / PH
        full_w = (SW * sc) / (x1 - x0)
        full_h = (SH * sc) / (y1 - y0)
        lx, ly = loc
        x = lx - x0 * full_w
        y = ly - y0 * full_h
        inv = 1.0 / k
        bx = int(round(x * inv))
        by = int(round(y * inv))
        bw = int(round(full_w * inv))
        bh = int(round(full_h * inv))
        bx = max(0, min(bx, max(0, w - 8)))
        by = max(0, min(by, max(0, h - 8)))
        bw = max(8, min(bw, w - bx))
        bh = max(8, min(bh, h - by))
        return (bx, by, bw, bh)

    def _locate_impl(self, frame_bgr: np.ndarray, fracs: List[float]):
        """完整定位：粗搜 → 早退 → 精修 → 反推 bbox。

        返回 (locate_score, bbox, frac)。
        """
        c = self.cfg
        g, k = self._prepare_small(frame_bgr)
        if g is None:
            return -1.0, None, None
        s0, loc0, f0 = self._search_fracs(g, fracs)
        if loc0 is None:
            return -1.0, None, None
        # 早退：负样本在粗搜阶段就过不了门，省掉精修开销
        if s0 < c.locate_gate:
            return s0, None, f0

        s, f, loc = self._refine_frac(g, f0, s0)
        if loc is None:
            loc = loc0
            f = f0
        bbox = self._bbox_from_frac(g, f, loc, k, frame_bgr.shape[:2])
        return s, bbox, f

    def _candidate_fracs(self) -> List[float]:
        """决定这一帧要搜哪些尺度档。"""
        grid = self._frac_grid()
        c = self.cfg
        if not c.adaptive_scale or self._best_frac is None:
            return grid
        # 已知尺度：只在附近细搜，周期性全量重扫
        if self._frame_i % max(1, c.full_rescan_every) == 0:
            return grid
        near = sorted(grid, key=lambda f: abs(f - self._best_frac))
        return sorted(near[:max(1, c.fast_scales)])

    # -------- L3 绿圆特征 --------
    def _green_features(self, bgr: np.ndarray):
        c = self.cfg
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (c.green_h_min, c.green_s_min, c.green_v_min),
                           (c.green_h_max, 255, 255))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        lo, hi = c.green_aspect_tol
        total = 0
        roundish = 0
        for cnt in cnts:
            a = cv2.contourArea(cnt)
            if a < c.green_min_area:
                continue
            total += 1
            _, _, w, h = cv2.boundingRect(cnt)
            if h == 0:
                continue
            ar = w / h
            per = cv2.arcLength(cnt, True)
            circ = 4 * np.pi * a / (per * per + 1e-6)
            if lo <= ar <= hi and circ >= c.green_min_circularity:
                roundish += 1
        return roundish, total

    # -------- 主检测 --------
    def detect(self, frame_bgr: np.ndarray) -> DetectionResult:
        """统一出口：所有非跳过分支的结果都会缓存，供静止帧复用。"""
        res = self._detect_impl(frame_bgr)
        if not res.skipped:
            self._last_result = res
            self._frame_i += 1
        return res

    def _detect_impl(self, frame_bgr: np.ndarray) -> DetectionResult:
        t0 = time.perf_counter()
        cfg = self.cfg
        res = DetectionResult()

        if frame_bgr is None or frame_bgr.size == 0:
            res.reason = "空帧"
            return res
        if frame_bgr.ndim == 3 and frame_bgr.shape[2] == 4:
            frame_bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_BGRA2BGR)
        res.frame_shape = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        # ---- L0 ----
        res.stage = "L0"
        if self._frame_gate(gray):
            if self._last_result is not None:
                cached = self._last_result
                cached.elapsed_ms = (time.perf_counter() - t0) * 1000
                cached.reason = f"复用静止帧结果：{cached.reason}"
                return cached
            res.skipped = True
            res.reason = "画面静止且无历史结果"
            res.elapsed_ms = (time.perf_counter() - t0) * 1000
            return res

        # ---- L1 内容定位 ----
        res.stage = "L1"
        fracs = self._candidate_fracs()
        loc_score, bbox, frac = self._locate_impl(frame_bgr, fracs)

        # 自适应快速档没命中时，补一次全量粗搜（避免尺度漂移导致漏检）
        if bbox is None or loc_score < cfg.locate_min_score:
            all_fracs = self._frac_grid()
            if len(fracs) < len(all_fracs):
                s2, b2, f2 = self._locate_impl(frame_bgr, all_fracs)
                if b2 is not None and s2 > loc_score:
                    loc_score, bbox, frac = s2, b2, f2

        res.locate_score = loc_score
        res.frac = frac or 0.0

        if bbox is None or loc_score < cfg.locate_min_score:
            res.score = max(0.0, loc_score)
            res.reason = (f"未定位到测谎窗口（内容定位分 {loc_score:.3f} < "
                          f"{cfg.locate_min_score}）")
            res.elapsed_ms = (time.perf_counter() - t0) * 1000
            return res

        res.panel_bbox = bbox

        # ---- L2 整窗确认（辅助）----
        # 注意：整窗匹配对 bbox 精度极敏感，只作辅助信号，不作主判据。
        res.stage = "L2"
        x, y, w, h = bbox
        crop = frame_bgr[y:y + h, x:x + w]
        match_full = 0.0
        norm = None
        if crop.size > 0:
            norm = cv2.resize(crop, (self.tpl.full_bgr.shape[1],
                                     self.tpl.full_bgr.shape[0]),
                              interpolation=cv2.INTER_AREA)
            norm_gray = cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY)
            r_full = cv2.matchTemplate(norm_gray, self.tpl.full_gray,
                                       cv2.TM_CCOEFF_NORMED)
            match_full = float(r_full.max())
            if (self.tpl.samples_gray.shape[0] <= norm_gray.shape[0]
                    and self.tpl.samples_gray.shape[1] <= norm_gray.shape[1]):
                r_s = cv2.matchTemplate(norm_gray, self.tpl.samples_gray,
                                        cv2.TM_CCOEFF_NORMED)
                ls = np.unravel_index(int(r_s.argmax()), r_s.shape)
                res.match_loc = (int(ls[1]), int(ls[0]))

        res.match_score = match_full
        res.score = cfg.w_locate * loc_score + cfg.w_match * res.match_score

        # ---- L3 绿圆 ----
        res.stage = "L3"
        roundish, total = self._green_features(norm) if norm is not None else (0, 0)
        res.green_count = roundish
        expect = cfg.green_expect_count
        res.green_ok = (roundish == expect)

        # ---- 分档判定 ----
        # 主判据是内容定位分（对地图颜色免疫，实测分离度 0.89 vs 0.32）；
        # 整窗匹配仅用于压误报，且对 bbox 精度敏感，因此门槛设得低。
        if loc_score >= cfg.locate_strong:
            # 高置信：绿圆与整窗匹配都不再否决。
            # 理由：绿圆在强压缩下会碎裂；整窗匹配对 bbox 偏差敏感。
            # 漏报代价（关小黑屋）远大于误报。
            res.score = max(res.score, loc_score)
            if res.score < cfg.alarm_threshold:
                res.hit = False
                res.reason = (f"高置信定位但综合分不足"
                              f"（{res.score:.3f} < {cfg.alarm_threshold}）")
            else:
                res.hit = True
                extra = "" if res.green_ok else f"（绿圆 {roundish}，已放行）"
                res.reason = (f"命中[高置信]：定位 {loc_score:.3f} / "
                              f"匹配 {res.match_score:.3f} / "
                              f"综合 {res.score:.3f}{extra}")
        elif res.match_score < cfg.match_threshold:
            res.hit = False
            res.reason = (f"整窗确认不足（定位 {loc_score:.3f} / "
                          f"匹配 {res.match_score:.3f} < {cfg.match_threshold}）")
        elif cfg.use_green_gate and not res.green_ok:
            res.hit = False
            res.reason = (f"灰区且绿圆数不符（期望 {expect}，"
                          f"实际 {roundish}，共 {total} 绿块）")
        elif res.score < cfg.alarm_threshold:
            res.hit = False
            res.reason = f"综合分不足（{res.score:.3f} < {cfg.alarm_threshold}）"
        else:
            res.hit = True
            res.reason = (f"命中：定位 {loc_score:.3f} / 匹配 "
                          f"{res.match_score:.3f} / 绿圆 {roundish} / "
                          f"综合 {res.score:.3f}")

        if res.hit and frac is not None:
            self._best_frac = frac

        res.elapsed_ms = (time.perf_counter() - t0) * 1000
        return res

    def reset(self):
        self._prev_gray = None
        self._last_result = None
        self._best_frac = None
        self._frame_i = 0


# ============================================================
# 状态机
# ============================================================
class AlarmStateMachine:
    """IDLE → CANDIDATE → ALARM → COOLDOWN（见 README §3.4）"""

    IDLE = "IDLE"
    CANDIDATE = "CANDIDATE"
    ALARM = "ALARM"
    COOLDOWN = "COOLDOWN"

    def __init__(self, confirm_frames: int = 2, cooldown_sec: float = 60.0):
        self.state = self.IDLE
        self.confirm_frames = max(1, confirm_frames)
        self.cooldown_sec = cooldown_sec
        self._streak = 0
        self._alarm_at = 0.0
        self._cooldown_at = 0.0
        self.total_alarms = 0

    def update(self, hit: bool, now: Optional[float] = None) -> Optional[str]:
        """喂一帧结果。返回 'ALARM' 表示应该响铃。"""
        now = now if now is not None else time.time()

        if self.state == self.COOLDOWN:
            if now - self._cooldown_at >= self.cooldown_sec:
                self.state = self.IDLE
                self._streak = 0
            else:
                return None

        if self.state == self.ALARM:
            if now - self._alarm_at > self.cooldown_sec:
                self.state = self.COOLDOWN
                self._cooldown_at = now
                return None
            return "ALARM"

        if hit:
            self._streak += 1
            if self.state == self.IDLE:
                self.state = self.CANDIDATE
            if self._streak >= self.confirm_frames:
                self.state = self.ALARM
                self._alarm_at = now
                self.total_alarms += 1
                return "ALARM"
        else:
            self._streak = 0
            if self.state == self.CANDIDATE:
                self.state = self.IDLE
        return None

    def acknowledge(self, now: Optional[float] = None):
        now = now if now is not None else time.time()
        self.state = self.COOLDOWN
        self._cooldown_at = now
        self._streak = 0

    def reset(self):
        self.state = self.IDLE
        self._streak = 0
