"""离线回归测试：用静态素材验证检测核心，不需要任何游戏窗口。

用法：
    .venv/bin/python tests/test_detector_offline.py

覆盖：
  1. 多尺度命中（0.4x ~ 2.5x）
  2. 画质劣化命中（模糊 / JPEG / 亮度）
  3. 负样本拒绝（不该报警的必须不报）
  4. 静止帧复用（防止静默漏报的关键回归）
  5. 状态机流转
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import cv2
import numpy as np

from detector.core import (AlarmStateMachine, Detector, DetectorConfig,
                           Template)

PASS, FAIL = 0, 0
FAILED = []


def check(name: str, cond: bool, detail: str = ""):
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


def main():
    full_p = os.path.join(ROOT, "assets/raw/ref_full.png")
    samp_p = os.path.join(ROOT, "assets/raw/ref_samples.png")
    if not os.path.exists(full_p):
        print("缺少 assets/raw/ref_full.png，无法测试")
        return 1

    tpl = Template.from_two_files(full_p, samp_p)
    base = load(full_p)

    def fresh_det(**kw):
        cfg = DetectorConfig(use_frame_gate=False, **kw)
        d = Detector(tpl, cfg)
        d.reset()
        return d

    # ---------- 1 多尺度 ----------
    print("\n[1] 多尺度命中（不需要固定窗口大小）")
    for f in [0.4, 0.5, 0.6, 0.75, 0.9, 1.0, 1.25, 1.5, 2.0, 2.5]:
        cand = cv2.resize(base, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        r = fresh_det().detect(cand)
        check(f"scale {f}x 命中", r.hit,
              f"score={r.score:.3f} match={r.match_score:.3f} "
              f"green={r.green_count} :: {r.reason}")

    # ---------- 2 画质劣化 ----------
    print("\n[2] 画质劣化鲁棒性")
    cases = []
    for k in (3, 5, 9, 13):
        cases.append((f"模糊 k={k}",
                      cv2.GaussianBlur(base, (k, k), 0)))
    for q in (60, 30, 15, 8):
        ok, buf = cv2.imencode(".jpg", base, [cv2.IMWRITE_JPEG_QUALITY, q])
        cases.append((f"JPEG q={q}", cv2.imdecode(buf, cv2.IMREAD_COLOR)))
    for b in (-60, -30, 30, 60):
        cases.append((f"亮度 {b:+d}",
                      np.clip(base.astype(np.int16) + b, 0, 255).astype(np.uint8)))
    for name, img in cases:
        r = fresh_det().detect(img)
        check(f"{name} 命中", r.hit,
              f"score={r.score:.3f} match={r.match_score:.3f} :: {r.reason}")

    # ---------- 3 负样本 ----------
    print("\n[3] 负样本必须不报警")
    negs = {
        "纯黑": np.zeros((720, 1280, 3), np.uint8),
        "纯白": np.full((720, 1280, 3), 255, np.uint8),
        "随机噪声": np.random.randint(0, 256, (720, 1280, 3), np.uint8),
        "灰色面板无内容": np.full((720, 1280, 3), 210, np.uint8),
        "窗口文字区": cv2.resize(base[80:130, 250:530], (1280, 720)),
        "示例图区放大": cv2.resize(load(samp_p), (1280, 400)),
    }
    # 加一个"有绿圆但内容不对"的对抗样本：最容易被误报的情形
    adv = np.full((720, 1280, 3), 220, np.uint8)
    for i in range(3):
        cv2.circle(adv, (420 + i * 220, 560), 22, (30, 160, 40), -1)
    negs["灰面板+3绿圆(对抗)"] = adv

    for name, img in negs.items():
        r = fresh_det().detect(img)
        check(f"{name} 不报警", not r.hit,
              f"score={r.score:.3f} match={r.match_score:.3f} "
              f"green={r.green_count} :: {r.reason}")

    # ---------- 4 静止帧复用（关键回归）----------
    print("\n[4] 静止帧复用（防止测谎弹窗静止时漏报）")
    cfg = DetectorConfig(use_frame_gate=True, confirm_frames=2)
    d = Detector(tpl, cfg)
    d.reset()

    # 先喂一帧"没有弹窗"的画面建立基线
    plain = np.full((720, 1280, 3), 60, np.uint8)
    d.detect(plain)

    # 再连续喂多帧完全相同的测谎截图（完全静止）
    hits = 0
    for i in range(6):
        r = d.detect(base)
        if r.hit:
            hits += 1
    check("静止画面连续 6 帧仍能命中 >=2 次", hits >= 2,
          f"实际命中 {hits} 次")

    # 状态机应能在静止条件下走到 ALARM
    m = AlarmStateMachine(confirm_frames=2, cooldown_sec=60)
    d2 = Detector(tpl, DetectorConfig(use_frame_gate=True))
    d2.reset()
    d2.detect(plain)
    alarmed = False
    for _ in range(6):
        r = d2.detect(base)
        if m.update(r.hit) == "ALARM":
            alarmed = True
            break
    check("静止条件下状态机能进入 ALARM", alarmed)

    # ---------- 5 状态机 ----------
    print("\n[5] 状态机流转")
    m = AlarmStateMachine(confirm_frames=2, cooldown_sec=0.5)
    t = 1000.0
    check("单帧命中只在候选态", m.update(True, t) is None
          and m.state == AlarmStateMachine.CANDIDATE)
    check("第二帧命中触发警报", m.update(True, t + 0.1) == "ALARM")
    check("冷却前不重复计数", m.total_alarms == 1)
    m.acknowledge(t + 0.2)
    check("确认后进入冷却", m.state == AlarmStateMachine.COOLDOWN)
    check("冷却期内不报警", m.update(True, t + 0.3) is None)
    m.update(False, t + 1.0)
    check("冷却结束回到空闲", m.state == AlarmStateMachine.IDLE)

    # 单帧误报不应触发
    m2 = AlarmStateMachine(confirm_frames=2, cooldown_sec=60)
    m2.update(True, 0)
    out = m2.update(False, 0.1)
    check("单帧抖动不触发警报", out is None and m2.total_alarms == 0)

    # ---------- 汇总 ----------
    print("\n" + "=" * 60)
    print(f"通过 {PASS}，失败 {FAIL}")
    if FAILED:
        print("失败项：")
        for f in FAILED:
            print(f"  - {f}")
    print("=" * 60)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
