"""检测核心：与 UI 完全解耦，可离线单元测试。

设计原则（见 README §3）：
  - 不依赖任何窗口/捕获代码，只接受 numpy 图像 + 模板
  - 所有阈值来自配置，不写魔法数字
  - 分阶段短路，便宜的先跑（L0 帧差 → L1 定位 → L2 匹配 → L3 绿圆）
  - 只读：不做任何输入模拟

数据流：
    frame (BGR ndarray)
      → L0 帧差门控
      → L1 窗口定位（浅色面板）
      → L2 归一化 + 模板匹配
      → L3 绿圆特征
      → Score 综合评分 → 状态机
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional, List, Tuple

import cv2
import numpy as np

# 标准窗口尺寸：来自 assets/raw/ref_full.png
STD_W = 782
STD_H = 684


# ============================================================
# 配置
# ============================================================
@dataclass
class DetectorConfig:
    """所有可调参数集中在这里，便于 UI 暴露与持久化。"""

    # ---- L1 窗口定位 ----
    panel_v_min: int = 185          # 浅色面板：亮度下限
    panel_s_max: int = 50           # 浅色面板：饱和度上限
    panel_min_area_ratio: float = 0.15   # 连通域至少占画面多少
    panel_close_ksize: int = 9      # 形态学闭运算核

    # ---- L2 模板匹配 ----
    match_threshold: float = 0.85   # 低于此分直接否决

    # ---- L3 绿圆特征 ----
    green_h_min: int = 32
    green_h_max: int = 90
    green_s_min: int = 80
    green_v_min: int = 60
    green_min_area: int = 12
    green_expect_count: int = 3     # 期望恰好 3 个
    green_min_circularity: float = 0.45
    green_aspect_tol: float = (0.6, 1.7)

    # ---- 综合判定 ----
    w_match: float = 0.7
    w_green: float = 0.3
    alarm_threshold: float = 0.88
    confirm_frames: int = 2         # 连续命中帧数
    use_green_gate: bool = True     # 灰区是否用绿圆数兜底否决

    # 高置信区间：匹配分达到此值即认为"几乎肯定就是测谎窗口"，
    # 此时绿圆数量异常不再否决（绿圆算法在强压缩下会碎裂误判）。
    # 工程权衡：宁可多响一次，也不漏报 —— 漏报的代价是关小黑屋。
    match_strong: float = 0.95

    # ---- L0 帧差 ----
    # ⚠️ 默认关闭。原因：测谎窗口弹出后游戏画面往往是静态的（角色站着不动），
    # 若开帧差门控，弹窗出现后的第二帧就会被判为"静止"而跳过，
    # 导致 confirm_frames 永远凑不满 → 静默漏报。
    # 只有在 CPU 确实吃紧时才手动打开，并同时把 confirm_frames 设为 1。
    use_frame_gate: bool = False
    frame_gate_thresh: float = 1.2  # 灰度均方差低于此视为静止

    # ---- 采样 ----
    target_fps: float = 4.0


# ============================================================
# 单帧检测结果
# ============================================================
@dataclass
class DetectionResult:
    """一帧的完整检测信息，无论是否报警都保留，用于统计调参。"""

    hit: bool = False
    score: float = 0.0
    match_score: float = 0.0
    green_count: int = 0
    green_ok: bool = False
    reason: str = ""
    stage: str = "L0"                     # 停在哪个阶段
    panel_bbox: Optional[Tuple[int, int, int, int]] = None
    match_loc: Optional[Tuple[int, int]] = None
    frame_shape: Tuple[int, int] = (0, 0)
    elapsed_ms: float = 0.0
    skipped: bool = False

    def as_row(self) -> dict:
        return {
            "hit": self.hit,
            "score": round(self.score, 4),
            "match": round(self.match_score, 4),
            "green": self.green_count,
            "stage": self.stage,
            "reason": self.reason,
            "ms": round(self.elapsed_ms, 2),
        }


# ============================================================
# 模板
# ============================================================
class Template:
    """加载并预处理参考模板。

    注意：模板本身保持原始尺度，归一化在检测时对**候选窗口**做，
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

        # 完整窗口模板统一缩放到标准尺寸
        self.full_bgr = cv2.resize(raw, target_size, interpolation=cv2.INTER_AREA)
        self.full_gray = cv2.cvtColor(self.full_bgr, cv2.COLOR_BGR2GRAY)

        # 示例图区模板：从完整窗口中裁出，也归一到标准尺寸坐标系
        self.samples_bgr = self._extract_samples()
        self.samples_gray = cv2.cvtColor(self.samples_bgr, cv2.COLOR_BGR2GRAY)

    def _extract_samples(self) -> np.ndarray:
        """自动裁出底部"示例图区"。

        策略：标准窗口尺寸下的固定相对位置。
        ref_full.png 中示例图区约为 x[152,634] y[460,606]，
        按标准尺寸比例换算，换素材也能自适应。
        """
        h, w = self.full_bgr.shape[:2]
        # 相对比例（来自对 ref_full.png 的实测）
        x0, x1 = int(w * 0.194), int(w * 0.811)
        y0, y1 = int(h * 0.672), int(h * 0.886)
        crop = self.full_bgr[y0:y1, x0:x1]
        if crop.size == 0:  # 兜底：退化为整图
            crop = self.full_bgr
        return crop

    @classmethod
    def from_two_files(cls, full_path: str, samples_path: str,
                       target_size: Tuple[int, int] = (STD_W, STD_H)) -> "Template":
        """用分开的两张图构造：整窗图 + 示例图区图。

        示例图区模板会被缩放到标准窗口坐标系下的对应尺寸，
        这样才能和"归一化后的候选窗口"直接比对。
        """
        t = cls(full_path, target_size)
        s = cv2.imread(samples_path, cv2.IMREAD_UNCHANGED)
        if s is not None:
            if s.ndim == 3 and s.shape[2] == 4:
                s = cv2.cvtColor(s, cv2.COLOR_BGRA2BGR)
            h, w = t.full_bgr.shape[:2]
            tw = int(w * (0.811 - 0.194))
            th = int(h * (0.886 - 0.672))
            if tw > 0 and th > 0:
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

    # -------- L0 帧差门控 --------
    def _frame_gate(self, gray: np.ndarray) -> bool:
        """返回 True 表示"画面几乎没变"。

        注意：调用方不应直接跳过，而应复用上一次结果 —— 测谎弹窗出现后
        画面本身是静止的，直接跳过会导致漏报。
        """
        if not self.cfg.use_frame_gate:
            return False
        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self._prev_gray = gray
            return False
        diff = cv2.absdiff(gray, self._prev_gray)
        self._prev_gray = gray
        return float(diff.mean()) < self.cfg.frame_gate_thresh

    # -------- L1 窗口定位 --------
    def _locate_panel(self, bgr: np.ndarray):
        """找浅灰色窗口面板。返回 (bbox, 面积占比) 或 (None, ratio)。"""
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv,
                           (0, 0, self.cfg.panel_v_min),
                           (180, self.cfg.panel_s_max, 255))
        k = self.cfg.panel_close_ksize
        if k > 0:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                                    np.ones((k, k), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None, 0.0
        total = bgr.shape[0] * bgr.shape[1]
        best = max(cnts, key=cv2.contourArea)
        area = cv2.contourArea(best)
        ratio = area / total if total else 0.0
        if ratio < self.cfg.panel_min_area_ratio:
            return None, ratio
        return cv2.boundingRect(best), ratio

    # -------- L3 绿圆特征 --------
    def _green_features(self, bgr: np.ndarray):
        """统计近圆形绿色块。返回 (近圆数量, 全部绿块数)。"""
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        c = self.cfg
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
            x, y, w, h = cv2.boundingRect(cnt)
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
        """统一出口：所有分支的结果都会缓存，供静止帧复用。"""
        res = self._detect_impl(frame_bgr)
        if not res.skipped:
            self._last_result = res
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

        # L0 帧差门控
        # 关键：静止时**复用上一帧结果**而不是跳过。
        # 测谎弹窗出现后画面静止，若直接跳过则永远凑不满 confirm_frames，
        # 会导致静默漏报 —— 这是本项目最不能接受的失效方式。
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

        # L1 定位窗口
        res.stage = "L1"
        bbox, ratio = self._locate_panel(frame_bgr)
        if bbox is None:
            res.reason = f"未找到窗口面板（最大连通域占 {ratio:.1%}）"
            res.elapsed_ms = (time.perf_counter() - t0) * 1000
            return res
        res.panel_bbox = bbox
        x, y, w, h = bbox
        crop = frame_bgr[y:y + h, x:x + w]
        if crop.size == 0:
            res.reason = "裁剪区域为空"
            res.elapsed_ms = (time.perf_counter() - t0) * 1000
            return res

        # L2 归一化 + 匹配
        res.stage = "L2"
        norm = cv2.resize(crop, (self.tpl.full_gray.shape[1],
                                 self.tpl.full_gray.shape[0]),
                          interpolation=cv2.INTER_AREA)
        norm_gray = cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY)

        # 主匹配：整窗模板
        r_full = cv2.matchTemplate(norm_gray, self.tpl.full_gray,
                                   cv2.TM_CCOEFF_NORMED)
        m_full = float(r_full.max())

        # 辅匹配：示例图区模板（在归一化空间内搜索，更抗局部变化）
        m_samp = 0.0
        loc_full = np.unravel_index(int(r_full.argmax()), r_full.shape)
        if (self.tpl.samples_gray.shape[0] <= norm_gray.shape[0]
                and self.tpl.samples_gray.shape[1] <= norm_gray.shape[1]):
            r_s = cv2.matchTemplate(norm_gray, self.tpl.samples_gray,
                                    cv2.TM_CCOEFF_NORMED)
            m_samp = float(r_s.max())
            loc_s = np.unravel_index(int(r_s.argmax()), r_s.shape)
            res.match_loc = (int(loc_s[1]), int(loc_s[0]))
        else:
            res.match_loc = (int(loc_full[1]), int(loc_full[0]))

        # 取两者较优者为主分
        res.match_score = max(m_full, m_samp)
        if m_full < cfg.match_threshold and m_samp < cfg.match_threshold:
            res.score = res.match_score
            res.reason = (f"模板匹配不足（整窗 {m_full:.3f} / "
                          f"示例区 {m_samp:.3f}）")
            res.elapsed_ms = (time.perf_counter() - t0) * 1000
            return res

        # L3 绿圆
        res.stage = "L3"
        roundish, total = self._green_features(norm)
        res.green_count = roundish
        expect = cfg.green_expect_count
        res.green_ok = (roundish == expect)

        # 绿圆得分：完全符合 1.0，否则按偏差衰减
        if res.green_ok:
            g_score = 1.0
        elif expect > 0:
            g_score = max(0.0, 1.0 - abs(roundish - expect) / max(expect, 1))
        else:
            g_score = 0.0

        res.score = cfg.w_match * res.match_score + cfg.w_green * g_score

        # 分档判定
        strong = res.match_score >= cfg.match_strong
        if strong:
            # 高置信：匹配已经非常高，绿圆只作参考，既不否决也不稀释分数。
            # 原因：强压缩/低码率下绿圆会碎成多个小块，若当作硬约束会漏报；
            # 若参与加权又会把 0.99 的匹配拉到 0.79，同样导致漏报。
            # 漏报的代价（关小黑屋）远大于一次多余提醒。
            res.score = max(res.score, res.match_score)
            if res.score < cfg.alarm_threshold:
                res.hit = False
                res.reason = (f"高置信匹配但综合分不足（{res.score:.3f} < "
                              f"{cfg.alarm_threshold}）")
            else:
                res.hit = True
                extra = "" if res.green_ok else f"（绿圆异常 {roundish}，已由高置信匹配放行）"
                res.reason = (f"命中[高置信]：匹配 {res.match_score:.3f} / "
                              f"综合 {res.score:.3f}{extra}")
        else:
            # 灰区：必须绿圆数吻合才认，用于压制误报
            if cfg.use_green_gate and not res.green_ok:
                res.hit = False
                res.reason = (f"灰区且绿圆数不符（期望 {expect}，实际 {roundish}，"
                              f"共 {total} 绿块）")
            elif res.score < cfg.alarm_threshold:
                res.hit = False
                res.reason = f"综合分不足（{res.score:.3f} < {cfg.alarm_threshold}）"
            else:
                res.hit = True
                res.reason = (f"命中：匹配 {res.match_score:.3f} / "
                              f"绿圆 {roundish} / 综合 {res.score:.3f}")

        res.elapsed_ms = (time.perf_counter() - t0) * 1000
        return res

    def reset(self):
        self._prev_gray = None
        self._last_result = None


# ============================================================
# 状态机
# ============================================================
class AlarmStateMachine:
    """IDLE → CANDIDATE → ALARM → COOLDOWN

    见 README §3.4。
    """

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
        """喂一帧结果。返回 'ALARM' 表示应该响铃，None 表示无事发生。"""
        now = now if now is not None else time.time()

        if self.state == self.COOLDOWN:
            if now - self._cooldown_at >= self.cooldown_sec:
                self.state = self.IDLE
                self._streak = 0
            else:
                return None

        if self.state == self.ALARM:
            # 报警中：每帧都返回 ALARM，让 UI 维持提醒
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
        """用户点「我已处理」→ 进入冷却，避免同一弹窗反复报。"""
        now = now if now is not None else time.time()
        self.state = self.COOLDOWN
        self._cooldown_at = now
        self._streak = 0

    def reset(self):
        self.state = self.IDLE
        self._streak = 0
