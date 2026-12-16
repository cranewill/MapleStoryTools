"""报警通知：声音 + 可选的系统级提示。

声音策略：
  - 用户指定文件 → 播放该文件
  - 否则生成一个内置的合成警报音（不依赖任何素材文件）
  - 播放期间重复触发不会叠加，避免刺耳

只做"提醒"，不做任何输入模拟 —— 见 README §1 边界。
"""
from __future__ import annotations

import os
import sys
import tempfile
import wave
import struct
import math
import threading
import time
from typing import Optional


def _generate_alarm_wav(path: str, duration=0.9, sr=44100):
    """生成一个双音交替的警报音，比单调蜂鸣更容易引起注意。"""
    n = int(sr * duration)
    frames = bytearray()
    for i in range(n):
        t = i / sr
        # 两个频率交替，形成"滴-嘟"感
        seg = int(t / 0.15) % 2
        freq = 880.0 if seg == 0 else 660.0
        # 加轻微颤音，避免听起来太平
        freq *= 1.0 + 0.02 * math.sin(2 * math.pi * 6 * t)
        # 淡入淡出，消除爆音
        env = min(1.0, t / 0.01) * min(1.0, (duration - t) / 0.05)
        v = int(22000 * env * math.sin(2 * math.pi * freq * t))
        frames += struct.pack("<h", max(-32768, min(32767, v)))
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(bytes(frames))


class AlarmNotifier:
    """跨平台报警音。Windows 用 winsound，macOS/Linux 用系统命令。"""

    def __init__(self, sound_path: Optional[str] = None):
        self.enable_sound = True
        self.sound_path = sound_path
        self._lock = threading.Lock()
        self._last_play = 0.0
        self._min_interval = 1.2          # 最短重复间隔，避免吵
        self._stop_flag = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._tmp_wav: Optional[str] = None

    # ---------- 音源 ----------
    def _resolve_sound(self) -> Optional[str]:
        if self.sound_path and os.path.exists(self.sound_path):
            return self.sound_path
        if self._tmp_wav and os.path.exists(self._tmp_wav):
            return self._tmp_wav
        try:
            fd, p = tempfile.mkstemp(suffix=".wav", prefix="maple_alarm_")
            os.close(fd)
            _generate_alarm_wav(p)
            self._tmp_wav = p
            return p
        except Exception:
            return None

    def set_sound(self, path: Optional[str]):
        self.sound_path = path

    # ---------- 播放 ----------
    def trigger(self):
        """触发一次提醒。内部限流，可安全地每帧调用。"""
        if not self.enable_sound:
            return
        now = time.time()
        with self._lock:
            if now - self._last_play < self._min_interval:
                return
            self._last_play = now
        path = self._resolve_sound()
        if not path:
            return
        self._stop_flag.clear()
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(
                target=self._play_loop, args=(path,), daemon=True)
            self._thread.start()

    def _play_loop(self, path: str):
        """持续播放直到 stop() 被调用，实现"报警中一直响"。"""
        import subprocess
        while not self._stop_flag.is_set():
            try:
                if sys.platform == "win32":
                    import winsound
                    winsound.PlaySound(path, winsound.SND_FILENAME)
                elif sys.platform == "darwin":
                    p = subprocess.Popen(
                        ["afplay", path],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    while p.poll() is None:
                        if self._stop_flag.is_set():
                            p.terminate()
                            return
                        time.sleep(0.05)
                else:
                    p = subprocess.Popen(
                        ["aplay", "-q", path],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    p.wait()
            except Exception:
                return
            # 间隔后再响，形成"滴 滴 滴"节奏
            for _ in range(6):
                if self._stop_flag.is_set():
                    return
                time.sleep(0.05)

    def stop(self):
        self._stop_flag.set()

    def cleanup(self):
        self.stop()
        if self._tmp_wav and os.path.exists(self._tmp_wav):
            try:
                os.unlink(self._tmp_wav)
            except Exception:
                pass
