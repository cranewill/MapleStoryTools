"""检测引擎：在独立线程里跑「取样 → 检测 → 状态机」，通过 Qt 信号回传 UI。

线程模型（见 README §3.1）：
    CaptureThread（本文件）负责 取样+检测
    UI 线程只负责显示，不参与任何计算
    两者通过 Qt Signal 通信，跨线程安全

关键约束：本模块的所有槽函数都不得阻塞超过一帧的时间，
          否则会拖慢采样并影响游戏体验。
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import List, Optional

import cv2
import numpy as np

from PySide6.QtCore import QThread, Signal, QMutex, QMutexLocker

from detector.core import (AlarmStateMachine, DetectionResult, Detector,
                           DetectorConfig, Template)
from capture.frame_source import FrameSource, Frame


@dataclass
class SessionStats:
    """本次运行的统计，用于调阈值（README §3.3 要求的必做项）。"""

    frames_total: int = 0
    frames_skipped: int = 0
    frames_detected: int = 0
    hits: int = 0
    alarms: int = 0
    scores: List[float] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)

    def add(self, res: DetectionResult):
        self.frames_total += 1
        if res.skipped:
            self.frames_skipped += 1
            return
        self.frames_detected += 1
        if res.score > 0:
            self.scores.append(res.score)
        if res.hit:
            self.hits += 1

    def summary(self) -> dict:
        s = sorted(self.scores) if self.scores else []
        n = len(s)

        def pct(p):
            if not n:
                return 0.0
            i = min(n - 1, int(round(p / 100.0 * (n - 1))))
            return s[i]

        return {
            "总帧数": self.frames_total,
            "跳过(静止)": self.frames_skipped,
            "实际检测": self.frames_detected,
            "命中帧": self.hits,
            "报警次数": self.alarms,
            "分数样本": n,
            "最高分": round(s[-1], 4) if s else 0.0,
            "P99": round(pct(99), 4),
            "P95": round(pct(95), 4),
            "中位数": round(pct(50), 4),
            "运行秒数": round(time.time() - self.started_at, 1),
        }

    def reset(self):
        self.__init__()


class CaptureThread(QThread):
    """采样 + 检测 + 状态机，全部在这个线程里完成。"""

    # 新一帧检测结果（含可视化用水印图）
    frame_ready = Signal(object, object)     # (DetectionResult, annotated BGR)
    alarm_triggered = Signal(object)         # DetectionResult
    alarm_cleared = Signal()
    status_changed = Signal(str)             # 状态机状态字符串
    error_occurred = Signal(str)

    def __init__(self, source: FrameSource, template: Template,
                 cfg: DetectorConfig, parent=None):
        super().__init__(parent)
        self.source = source
        self.template = template
        self.cfg = cfg
        self._running = False
        self._mutex = QMutex()

        self.detector = Detector(template, cfg)
        self.machine = AlarmStateMachine(
            confirm_frames=cfg.confirm_frames, cooldown_sec=60.0)
        self.stats = SessionStats()

        # 环形缓冲：保留最近 N 帧，命中时回溯存档（README §3 要点 1）
        self._ring: deque = deque(maxlen=40)
        self._last_state = ""
        self._no_source_warned = False
        self._none_streak = 0

    # -------- 外部控制 --------
    def stop(self):
        self._running = False

    def acknowledge(self):
        """用户点「我已处理」。"""
        with QMutexLocker(self._mutex):
            self.machine.acknowledge()
        self.alarm_cleared.emit()
        self.status_changed.emit(self.machine.state)

    def update_config(self, cfg: DetectorConfig):
        with QMutexLocker(self._mutex):
            self.cfg = cfg
            self.detector.cfg = cfg
            self.machine.confirm_frames = max(1, cfg.confirm_frames)

    def snapshot_ring(self) -> list:
        """取出环形缓冲里存的帧（用于命中时存档）。"""
        with QMutexLocker(self._mutex):
            return list(self._ring)

    # -------- 主循环 --------
    def run(self):
        self._running = True
        self.detector.reset()
        interval = 1.0 / max(self.cfg.target_fps, 0.5)
        next_t = time.time()

        while self._running:
            try:
                frame = self.source.grab()
                if frame is None:
                    # fps 节流也会返回 None，这属于正常情况，不报错。
                    # 只有连续多次拿不到才说明真的有问题。
                    self._none_streak += 1
                    if self._none_streak == 25 and not self._no_source_warned:
                        self._no_source_warned = True
                        self.error_occurred.emit(
                            f"帧源持续无画面：{self.source.describe()}")
                    # 无新帧：小睡，避免空转吃 CPU
                    self.msleep(int(min(interval * 1000, 200)))
                    next_t = time.time() + interval
                    continue

                self._none_streak = 0
                self._no_source_warned = False

                with QMutexLocker(self._mutex):
                    cfg = self.cfg
                    res = self.detector.detect(frame.image)

                self.stats.add(res)
                self._ring.append((frame.timestamp, frame.image.copy()))

                # 状态机
                with QMutexLocker(self._mutex):
                    action = self.machine.update(res.hit)
                    state = self.machine.state

                if state != self._last_state:
                    self._last_state = state
                    self.status_changed.emit(state)

                vis = annotate(frame.image, res, self.template)
                self.frame_ready.emit(res, vis)

                if action == "ALARM":
                    if res.hit:
                        self.stats.alarms = self.machine.total_alarms
                        self.alarm_triggered.emit(res)
                    else:
                        # 报警中但当前帧未命中：维持提醒
                        self.alarm_triggered.emit(res)
                elif state == "COOLDOWN":
                    self.alarm_cleared.emit()

                # 控制采样节奏
                next_t += interval
                sleep_s = next_t - time.time()
                if sleep_s > 0:
                    self.msleep(int(sleep_s * 1000))
                else:
                    next_t = time.time()

            except Exception as e:
                import traceback
                self.error_occurred.emit(
                    f"检测线程异常: {e}\n{traceback.format_exc(limit=2)}")
                self.msleep(500)

        try:
            self.source.release()
        except Exception:
            pass


def annotate(img: np.ndarray, res: DetectionResult, tpl: Template) -> np.ndarray:
    """在画面上画检测结果，给 UI 预览用。

    只在检测结果落盘时也要用，所以做成独立函数。
    """
    if img is None:
        return img
    vis = img.copy()
    if vis.ndim == 2:
        vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)

    # 窗口面板框
    if res.panel_bbox:
        x, y, w, h = res.panel_bbox
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 200, 0), 2)

    # 匹配位置
    if res.match_loc and res.panel_bbox:
        px, py, pw, ph = res.panel_bbox
        tpl_w = tpl.samples_bgr.shape[1]
        tpl_h = tpl.samples_bgr.shape[0]
        # 归一化坐标 → 原图坐标
        sx = pw / tpl.full_bgr.shape[1]
        sy = ph / tpl.full_bgr.shape[0]
        mx = int(px + res.match_loc[0] * sx)
        my = int(py + res.match_loc[1] * sy)
        cv2.rectangle(vis, (mx, my),
                      (mx + int(tpl_w * sx), my + int(tpl_h * sy)),
                      (0, 0, 255), 2)

    # 顶部状态条
    color = (0, 0, 255) if res.hit else (150, 150, 150)
    bar = f"{'HIT' if res.hit else '-'}  score={res.score:.3f}  " \
          f"match={res.match_score:.3f}  green={res.green_count}  " \
          f"{res.elapsed_ms:.1f}ms"
    cv2.rectangle(vis, (0, 0), (min(vis.shape[1], 640), 26), (0, 0, 0), -1)
    cv2.putText(vis, bar, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (0, 255, 255), 1, cv2.LINE_AA)
    return vis
