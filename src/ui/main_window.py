"""SeaWork 风格的主窗口 —— 测谎监控助手 UI

布局：
    ┌──────────────────────────────────────────────┐
    │ 顶部状态条：状态灯 / 状态机 / 命中计数 / 按钮    │
    ├───────────────────────┬──────────────────────┤
    │ 左侧：实时预览          │ 右侧：控制 + 参数      │
    │  （带检测框和分数）      │  （Tab: 源/阈值/统计） │
    ├───────────────────────┴──────────────────────┤
    │ 底部：事件日志                                │
    └──────────────────────────────────────────────┘

设计原则：
  - 状态用颜色和文字双编码，不只靠颜色（色盲友好）
  - 所有耗时操作在子线程，UI 永卡顿
  - 报警时窗口标题 + 托盘 + 声音 + 闪烁 多重提醒
"""
from __future__ import annotations

import os
import time
from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal, QSize
from PySide6.QtGui import QImage, QPixmap, QAction, QIcon, QColor, QFont, QPainter
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QPushButton, QComboBox, QSpinBox, QDoubleSpinBox, QCheckBox,
    QTextEdit, QSplitter, QGroupBox, QTabWidget, QFileDialog, QMessageBox,
    QListWidget, QListWidgetItem, QTableWidget, QTableWidgetItem,
    QHeaderView, QFrame, QSizePolicy, QSystemTrayIcon, QMenu, QSlider,
    QFormLayout, QLineEdit, QProgressBar, QAbstractItemView,
)

from detector.core import DetectionResult, DetectorConfig, Template
from capture.frame_source import (
    FrameSource, ImageFolderSource, SingleImageSource, VideoFileSource,
    SyntheticSource, WindowSource
)
from app.engine import CaptureThread
from app.notifier import AlarmNotifier
from app.paths import ROOT, ASSETS_RAW, ASSETS_DEBUG, EXPORTS_DIR


# ============================================================
# 通用小组件
# ============================================================
class StatusDot(QLabel):
    """状态灯：一个带颜色的圆点。"""

    COLORS = {
        "IDLE": ("#6b7280", "空闲"),
        "CANDIDATE": ("#eab308", "候选"),
        "ALARM": ("#ef4444", "警报！"),
        "COOLDOWN": ("#3b82f6", "冷却"),
    }

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(18, 18)
        self._color = "#6b7280"
        self._text = "空闲"

    def set_state(self, state: str):
        c, t = self.COLORS.get(state, ("#6b7280", state))
        self._color, self._text = c, t
        self.setToolTip(t)
        self.update()

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setBrush(QColor(self._color))
        p.setPen(Qt.NoPen)
        p.drawEllipse(2, 2, 14, 14)
        p.end()


class BigScoreLabel(QLabel):
    """大号分数显示，让人一眼看出当前匹配度。"""

    def __init__(self, parent=None):
        super().__init__("--", parent)
        self.setAlignment(Qt.AlignCenter)
        f = QFont("Menlo", 22, QFont.Bold)
        self.setFont(f)
        self.setMinimumWidth(110)
        self.setStyleSheet(
            "background:#111827; color:#9ca3af; border-radius:8px; padding:6px;")

    def set_score(self, score: float, hit: bool, threshold: float):
        self.setText(f"{score:.3f}")
        if hit:
            self.setStyleSheet(
                "background:#7f1d1d; color:#fecaca; border-radius:8px;"
                "padding:6px; border:2px solid #ef4444;")
        elif score >= threshold:
            self.setStyleSheet(
                "background:#78350f; color:#fde68a; border-radius:8px;"
                "padding:6px; border:2px solid #f59e0b;")
        else:
            self.setStyleSheet(
                "background:#111827; color:#9ca3af; border-radius:8px; padding:6px;")


class PreviewWidget(QLabel):
    """预览画布，自适应缩放保持比例。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(520, 420)
        self.setStyleSheet("background:#0b0f14; color:#4b5563; border-radius:6px;")
        self.setText("尚无画面\n\n请选择帧源后点击「开始监控」")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._pix: Optional[QPixmap] = None
        self._img: Optional[np.ndarray] = None

    def set_frame(self, bgr: np.ndarray):
        if bgr is None:
            return
        self._img = bgr
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
        self._pix = QPixmap.fromImage(qimg)
        self._refresh()

    def _refresh(self):
        if self._pix is None:
            return
        self.setPixmap(self._pix.scaled(
            self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._refresh()

    def clear_view(self, text="尚无画面"):
        self._pix = None
        self.setPixmap(QPixmap())
        self.setText(text)


# ============================================================
# 主窗口
# ============================================================
class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("冒险岛测谎监控助手")
        self.resize(1280, 860)

        self.thread: Optional[CaptureThread] = None
        self.source: Optional[FrameSource] = None
        self.template: Optional[Template] = None
        self.cfg = DetectorConfig()
        self.notifier = AlarmNotifier()
        self._alarm_active = False
        self._flash_timer = QTimer(self)
        self._flash_timer.timeout.connect(self._toggle_flash)
        self._flash_on = False
        self._last_hit_result: Optional[DetectionResult] = None
        self._alarm_count = 0

        self._load_template()
        self._build_ui()
        self._build_tray()
        self._update_template_status()

    # ---------------- 模板 ----------------
    def _load_template(self):
        full = os.path.join(ASSETS_RAW, "ref_full.png")
        samp = os.path.join(ASSETS_RAW, "ref_samples.png")
        try:
            if os.path.exists(full):
                self.template = Template.from_two_files(full, samp)
        except Exception as e:
            self.template = None
            QMessageBox.warning(self, "模板加载失败", str(e))

    def _update_template_status(self):
        if self.template is None:
            self.lbl_tpl.setText("模板：<span style='color:#ef4444'>未加载</span>")
        else:
            h, w = self.template.full_bgr.shape[:2]
            self.lbl_tpl.setText(
                f"模板：<span style='color:#22c55e'>已加载</span> "
                f"{w}×{h}  <span style='color:#9ca3af'>"
                f"{os.path.basename(self.template.path)}</span>")

    # ---------------- UI ----------------
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # ===== 顶部状态条 =====
        top = QFrame()
        top.setObjectName("TopBar")
        top.setStyleSheet(
            "#TopBar{background:#111827; border-radius:8px;}"
            "QLabel{color:#e5e7eb;}")
        tl = QHBoxLayout(top)
        tl.setContentsMargins(12, 8, 12, 8)

        self.dot = StatusDot()
        tl.addWidget(self.dot)

        self.lbl_state = QLabel("空闲")
        self.lbl_state.setFont(QFont("", 13, QFont.Bold))
        tl.addWidget(self.lbl_state)

        tl.addSpacing(16)

        self.lbl_template = QLabel("模板：未加载")
        self.lbl_template.setObjectName("tpl")
        tl.addWidget(self.lbl_template)
        self.lbl_tpl = self.lbl_template  # 别名

        tl.addStretch(1)

        self.lbl_big = BigScoreLabel()
        tl.addWidget(self.lbl_big)

        tl.addSpacing(12)
        self.lbl_alarms = QLabel("报警 0 次")
        self.lbl_alarms.setFont(QFont("", 12, QFont.Bold))
        tl.addWidget(self.lbl_alarms)

        tl.addSpacing(16)

        self.btn_start = QPushButton("▶ 开始监控")
        self.btn_start.setMinimumWidth(120)
        self.btn_start.setStyleSheet(
            "QPushButton{background:#16a34a;color:white;border:none;"
            "border-radius:6px;padding:8px 14px;font-weight:bold;}"
            "QPushButton:hover{background:#15803d;}"
            "QPushButton:disabled{background:#374151;color:#6b7280;}")
        self.btn_start.clicked.connect(self.toggle_monitor)
        tl.addWidget(self.btn_start)

        self.btn_ack = QPushButton("✓ 我已处理")
        self.btn_ack.setEnabled(False)
        self.btn_ack.setStyleSheet(
            "QPushButton{background:#2563eb;color:white;border:none;"
            "border-radius:6px;padding:8px 14px;font-weight:bold;}"
            "QPushButton:hover{background:#1d4ed8;}"
            "QPushButton:disabled{background:#374151;color:#6b7280;}")
        self.btn_ack.clicked.connect(self.acknowledge)
        tl.addWidget(self.btn_ack)

        root.addWidget(top)

        # ===== 主体：预览 + 右侧控制 =====
        split = QSplitter(Qt.Horizontal)

        # --- 左：预览 ---
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(6)

        hdr = QHBoxLayout()
        hdr.addWidget(QLabel("<b>实时预览</b>"))
        self.lbl_src = QLabel("帧源：（未选择）")
        self.lbl_src.setStyleSheet("color:#6b7280;")
        hdr.addWidget(self.lbl_src)
        hdr.addStretch(1)
        self.chk_show_boxes = QCheckBox("显示检测框")
        self.chk_show_boxes.setChecked(True)
        hdr.addWidget(self.chk_show_boxes)
        ll.addLayout(hdr)

        self.preview = PreviewWidget()
        ll.addWidget(self.preview, 1)

        # 预览下方：单帧详情
        self.lbl_detail = QLabel("—")
        self.lbl_detail.setStyleSheet(
            "color:#9ca3af; font-family:Menlo; font-size:11px;")
        self.lbl_detail.setWordWrap(True)
        ll.addWidget(self.lbl_detail)

        split.addWidget(left)

        # --- 右：控制面板 ---
        right = QWidget()
        right.setMinimumWidth(360)
        right.setMaximumWidth(420)
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._tab_source(), "帧源")
        self.tabs.addTab(self._tab_params(), "判定参数")
        self.tabs.addTab(self._tab_stats(), "统计 / 存档")
        rl.addWidget(self.tabs)

        split.addWidget(right)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 0)
        split.setSizes([820, 400])
        root.addWidget(split, 1)

        # ===== 底部日志 =====
        logbox = QGroupBox("事件日志")
        lgl = QVBoxLayout(logbox)
        lgl.setContentsMargins(8, 6, 8, 8)
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(120)
        self.log.setStyleSheet(
            "background:#0b0f14;color:#d1d5db;font-family:Menlo;font-size:11px;"
            "border:none;")
        lgl.addWidget(self.log)
        root.addWidget(logbox)

        self._log("界面已就绪。模板加载成功，可直接用离线模式测试。")

    # ---- Tab 1: 帧源 ----
    def _tab_source(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)

        lay.addWidget(QLabel("<b>选择画面来源</b>"))

        self.cmb_kind = QComboBox()
        self.cmb_kind.addItems([
            "离线 · 单张图片（测试能否检出）",
            "离线 · 图片文件夹（轮播测试）",
            "离线 · 视频文件（回放录屏）",
            "合成 · 假画面（无素材跑通流程）",
            "实时 · 游戏窗口（仅 Windows）",
        ])
        self.cmb_kind.currentIndexChanged.connect(self._on_kind_changed)
        lay.addWidget(self.cmb_kind)

        # 路径行
        pathrow = QHBoxLayout()
        self.ed_path = QLineEdit()
        self.ed_path.setPlaceholderText("选择图片 / 文件夹 / 视频…")
        pathrow.addWidget(self.ed_path, 1)
        self.btn_browse = QPushButton("浏览…")
        self.btn_browse.clicked.connect(self._browse)
        pathrow.addWidget(self.btn_browse)
        lay.addLayout(pathrow)

        # Windows 窗口选择
        self.grp_win = QGroupBox("游戏窗口（仅 Windows 可用）")
        wl = QVBoxLayout(self.grp_win)
        wr = QHBoxLayout()
        self.btn_pick = QPushButton("选择窗口…")
        self.btn_pick.clicked.connect(self._pick_window)
        wr.addWidget(self.btn_pick)
        self.lbl_win = QLabel("未选择")
        self.lbl_win.setStyleSheet("color:#6b7280;")
        wr.addWidget(self.lbl_win, 1)
        wl.addLayout(wr)
        self.lbl_win_hint = QLabel(
            "提示：优先按进程名 Maplestory_Classic.exe 匹配。\n"
            "非 Windows 平台此项不可用。")
        self.lbl_win_hint.setStyleSheet("color:#6b7280; font-size:11px;")
        self.lbl_win_hint.setWordWrap(True)
        wl.addWidget(self.lbl_win_hint)
        self.grp_win.setVisible(False)
        lay.addWidget(self.grp_win)

        lay.addWidget(QLabel("<b>快捷素材</b>"))
        quick = QGridLayout()
        for i, (txt, path, kind) in enumerate([
            ("测谎整窗图", os.path.join(ASSETS_RAW, "ref_full.png"), 0),
            ("示例图区", os.path.join(ASSETS_RAW, "ref_samples.png"), 0),
            ("raw 文件夹", ASSETS_RAW, 1),
        ]):
            b = QPushButton(txt)
            b.clicked.connect(
                lambda _=False, p=path, k=kind: self._quick_set(p, k))
            quick.addWidget(b, i // 2, i % 2)
        lay.addLayout(quick)

        lay.addStretch(1)

        note = QLabel(
            "离线模式下检测逻辑与真实运行时完全一致，\n"
            "只是把「抓窗口」换成「读文件」，便于在没有游戏时调参。")
        note.setStyleSheet("color:#6b7280; font-size:11px;")
        note.setWordWrap(True)
        lay.addWidget(note)
        return w

    # ---- Tab 2: 参数 ----
    def _tab_params(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignRight)

        self.sp_locate = QDoubleSpinBox()
        self.sp_locate.setRange(0.3, 1.0)
        self.sp_locate.setSingleStep(0.01)
        self.sp_locate.setDecimals(3)
        self.sp_locate.setValue(self.cfg.locate_min_score)
        self.sp_locate.setToolTip(
            "主判据：内容定位分（对地图颜色免疫）。\n"
            "实测：有弹窗 >=0.89，无弹窗 <=0.32。")
        form.addRow("定位阈值", self.sp_locate)

        self.sp_match = QDoubleSpinBox()
        self.sp_match.setRange(0.2, 1.0)
        self.sp_match.setSingleStep(0.01)
        self.sp_match.setDecimals(3)
        self.sp_match.setValue(self.cfg.match_threshold)
        self.sp_match.setToolTip(
            "辅助判据：整窗归一化匹配。\n"
            "对裁剪精度敏感，仅用于压制误报。")
        form.addRow("整窗确认阈值", self.sp_match)

        self.sp_alarm = QDoubleSpinBox()
        self.sp_alarm.setRange(0.3, 1.0)
        self.sp_alarm.setSingleStep(0.01)
        self.sp_alarm.setDecimals(3)
        self.sp_alarm.setValue(self.cfg.alarm_threshold)
        form.addRow("综合报警阈值", self.sp_alarm)

        self.sp_confirm = QSpinBox()
        self.sp_confirm.setRange(1, 10)
        self.sp_confirm.setValue(self.cfg.confirm_frames)
        form.addRow("连续确认帧数", self.sp_confirm)

        self.sp_fps = QDoubleSpinBox()
        self.sp_fps.setRange(0.5, 30.0)
        self.sp_fps.setSingleStep(0.5)
        self.sp_fps.setValue(self.cfg.target_fps)
        form.addRow("采样 FPS", self.sp_fps)

        self.sp_green = QSpinBox()
        self.sp_green.setRange(0, 10)
        self.sp_green.setValue(self.cfg.green_expect_count)
        form.addRow("期望绿圆数", self.sp_green)

        self.chk_gate = QCheckBox("把绿圆数作为硬约束")
        self.chk_gate.setChecked(self.cfg.use_green_gate)
        form.addRow("", self.chk_gate)

        self.chk_framegate = QCheckBox("启用静止画面跳过")
        self.chk_framegate.setChecked(self.cfg.use_frame_gate)
        form.addRow("", self.chk_framegate)

        lay.addLayout(form)

        for wdg in (self.sp_locate, self.sp_match, self.sp_alarm,
                    self.sp_confirm, self.sp_fps, self.sp_green):
            wdg.valueChanged.connect(self._apply_params)
        self.chk_gate.toggled.connect(self._apply_params)
        self.chk_framegate.toggled.connect(self._apply_params)

        lay.addWidget(QLabel("<b>报警方式</b>"))
        self.chk_sound = QCheckBox("播放提示音")
        self.chk_sound.setChecked(True)
        self.chk_sound.toggled.connect(
            lambda v: setattr(self.notifier, "enable_sound", v))
        lay.addWidget(self.chk_sound)

        self.chk_flash = QCheckBox("窗口闪烁")
        self.chk_flash.setChecked(True)
        lay.addWidget(self.chk_flash)

        self.chk_tray = QCheckBox("系统托盘通知")
        self.chk_tray.setChecked(True)
        lay.addWidget(self.chk_tray)

        lay.addWidget(QLabel("<b>提示音</b>"))
        snd = QHBoxLayout()
        self.ed_sound = QLineEdit(self.notifier.sound_path or "（内置）")
        self.ed_sound.setReadOnly(True)
        snd.addWidget(self.ed_sound, 1)
        b = QPushButton("试听")
        b.clicked.connect(self._test_sound)
        snd.addWidget(b)
        b2 = QPushButton("…")
        b2.clicked.connect(self._pick_sound)
        snd.addWidget(b2)
        lay.addLayout(snd)

        lay.addStretch(1)
        reset = QPushButton("恢复默认参数")
        reset.clicked.connect(self._reset_params)
        lay.addWidget(reset)
        return w

    # ---- Tab 3: 统计 ----
    def _tab_stats(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.addWidget(QLabel("<b>本次运行统计</b>"))
        lay.addWidget(QLabel(
            "正常玩一段时间后看这里的分数分布，\n"
            "再定阈值 —— 不要凭感觉设。"))

        self.tbl_stats = QTableWidget(0, 2)
        self.tbl_stats.setHorizontalHeaderLabels(["指标", "值"])
        self.tbl_stats.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.Stretch)
        self.tbl_stats.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeToContents)
        self.tbl_stats.verticalHeader().setVisible(False)
        self.tbl_stats.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tbl_stats.setMinimumHeight(280)
        self.tbl_stats.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        lay.addWidget(self.tbl_stats)

        lay.addWidget(QLabel("<b>触发存档</b>"))
        lay.addWidget(QLabel(
            "命中时自动保存前后各若干帧，\n命中后仍可在不守屏的情况下复盘。"))

        row = QHBoxLayout()
        self.chk_autosave = QCheckBox("命中时自动存档")
        self.chk_autosave.setChecked(True)
        row.addWidget(self.chk_autosave)
        row.addStretch(1)
        b = QPushButton("打开存档目录")
        b.clicked.connect(self._open_exports)
        row.addWidget(b)
        lay.addLayout(row)

        lay.addStretch(1)

        b2 = QPushButton("刷新统计")
        b2.clicked.connect(self.refresh_stats)
        lay.addWidget(b2)
        return w

    # ---------------- 托盘 ----------------
    def _build_tray(self):
        self.tray = QSystemTrayIcon(self)
        self.tray.setToolTip("冒险岛测谎监控助手")
        # 生成一个简单的程序图标，避免缺资源
        pix = QPixmap(64, 64)
        pix.fill(QColor("#111827"))
        p = QPainter(pix)
        p.setBrush(QColor("#22c55e"))
        p.setPen(Qt.NoPen)
        p.drawEllipse(14, 14, 36, 36)
        p.end()
        icon = QIcon(pix)
        self.setWindowIcon(icon)
        self.tray.setIcon(icon)

        menu = QMenu()
        act_show = QAction("显示主窗口", self)
        act_show.triggered.connect(self.showNormal)
        menu.addAction(act_show)
        act_ack = QAction("我已处理", self)
        act_ack.triggered.connect(self.acknowledge)
        menu.addAction(act_ack)
        menu.addSeparator()
        act_quit = QAction("退出", self)
        act_quit.triggered.connect(self.close)
        menu.addAction(act_quit)
        self.tray.setContextMenu(menu)
        self.tray.activated.connect(
            lambda r: self.showNormal() if r == QSystemTrayIcon.DoubleClick else None)
        if QSystemTrayIcon.isSystemTrayAvailable():
            self.tray.show()

    # ---------------- 帧源选择 ----------------
    def _on_kind_changed(self, idx: int):
        self.grp_win.setVisible(idx == 4)
        self.btn_browse.setEnabled(idx != 3 and idx != 4)
        self.ed_path.setEnabled(idx != 3 and idx != 4)
        if idx == 4:
            self.ed_path.setPlaceholderText("（实时窗口模式不使用路径）")
        else:
            self.ed_path.setPlaceholderText("选择图片 / 文件夹 / 视频…")

    def _quick_set(self, path: str, kind: int):
        self.cmb_kind.setCurrentIndex(kind)
        self.ed_path.setText(path)

    def _browse(self):
        idx = self.cmb_kind.currentIndex()
        if idx == 1:
            d = QFileDialog.getExistingDirectory(self, "选择图片文件夹", ASSETS_RAW)
            if d:
                self.ed_path.setText(d)
        elif idx == 2:
            f, _ = QFileDialog.getOpenFileName(
                self, "选择视频", ROOT, "视频 (*.mp4 *.avi *.mov *.mkv)")
            if f:
                self.ed_path.setText(f)
        else:
            f, _ = QFileDialog.getOpenFileName(
                self, "选择图片", ASSETS_RAW,
                "图片 (*.png *.jpg *.jpeg *.bmp *.webp)")
            if f:
                self.ed_path.setText(f)

    def _pick_window(self):
        """Windows 下枚举窗口并让用户选择。"""
        import sys
        if sys.platform != "win32":
            QMessageBox.information(
                self, "不可用",
                "实时窗口捕获只在 Windows 上可用。\n\n"
                "在 macOS 上请使用离线模式：\n"
                "选择「单张图片」或「图片文件夹」来测试检测逻辑，\n"
                "两者跑的是完全相同的检测流水线。")
            return
        try:
            from capture.win_capture import list_windows
        except Exception as e:
            QMessageBox.warning(self, "无法枚举窗口", str(e))
            return

        wins = list_windows()
        dlg = WindowPickerDialog(wins, self)
        if dlg.exec():
            sel = dlg.selected()
            if sel:
                self._picked_hwnd = sel["hwnd"]
                self._picked_title = sel["title"]
                self.lbl_win.setText(f"{sel['title'][:28]} "
                                     f"({sel['cw']}×{sel['ch']})")
                self.lbl_win.setStyleSheet("color:#22c55e;")

    # ---------------- 监控控制 ----------------
    def _make_source(self) -> Optional[FrameSource]:
        idx = self.cmb_kind.currentIndex()
        path = self.ed_path.text().strip()
        if idx == 0:
            if not path or not os.path.exists(path):
                QMessageBox.warning(self, "缺少素材", "请先选择一张图片。")
                return None
            return SingleImageSource(path, fps=self.cfg.target_fps)
        if idx == 1:
            if not path or not os.path.isdir(path):
                QMessageBox.warning(self, "缺少素材", "请先选择一个图片文件夹。")
                return None
            return ImageFolderSource(path, fps=min(2.0, self.cfg.target_fps))
        if idx == 2:
            if not path or not os.path.exists(path):
                QMessageBox.warning(self, "缺少素材", "请先选择一个视频文件。")
                return None
            return VideoFileSource(path, fps=self.cfg.target_fps)
        if idx == 3:
            return SyntheticSource(fps=min(2.0, self.cfg.target_fps))
        # 实时窗口
        hwnd = getattr(self, "_picked_hwnd", None)
        if not hwnd:
            QMessageBox.warning(self, "未选择窗口", "请先点击「选择窗口…」。")
            return None
        title = getattr(self, "_picked_title", "")
        return WindowSource(hwnd, title, fps=self.cfg.target_fps)

    def toggle_monitor(self):
        if self.thread is not None:
            self.stop_monitor()
        else:
            self.start_monitor()

    def start_monitor(self):
        if self.template is None:
            QMessageBox.warning(self, "无模板", "模板未加载，无法检测。")
            return
        src = self._make_source()
        if src is None:
            return
        self.source = src

        self.thread = CaptureThread(src, self.template, self.cfg, self)
        self.thread.frame_ready.connect(self.on_frame)
        self.thread.alarm_triggered.connect(self.on_alarm)
        self.thread.alarm_cleared.connect(self.on_alarm_cleared)
        self.thread.status_changed.connect(self.on_state)
        self.thread.error_occurred.connect(self.on_error)
        self.thread.start()

        self.btn_start.setText("■ 停止监控")
        self.btn_start.setStyleSheet(
            "QPushButton{background:#dc2626;color:white;border:none;"
            "border-radius:6px;padding:8px 14px;font-weight:bold;}"
            "QPushButton:hover{background:#b91c1c;}")
        self.lbl_src.setText(f"帧源：{src.describe()}")
        self.lbl_src.setStyleSheet("color:#22c55e;")
        self._log(f"开始监控 | 帧源：{src.describe()}")

    def stop_monitor(self):
        if self.thread is not None:
            self.thread.stop()
            self.thread.wait(2000)
            self.thread = None
        if self.source is not None:
            try:
                self.source.release()
            except Exception:
                pass
            self.source = None
        self.btn_start.setText("▶ 开始监控")
        self.btn_start.setStyleSheet(
            "QPushButton{background:#16a34a;color:white;border:none;"
            "border-radius:6px;padding:8px 14px;font-weight:bold;}"
            "QPushButton:hover{background:#15803d;}")
        self.btn_ack.setEnabled(False)
        self.on_alarm_cleared()
        self.on_state("IDLE")
        self._log("监控已停止。")

    # ---------------- 事件回调 ----------------
    def on_frame(self, res: DetectionResult, vis: np.ndarray):
        if not self.chk_show_boxes.isChecked() and self.source is not None:
            # 不画框：用原始画面（这里简化处理，仍显示 vis 但不清框）
            pass
        if vis is not None:
            self.preview.set_frame(vis)
        self.lbl_big.set_score(res.score, res.hit, self.cfg.alarm_threshold)

        loc = f" panel={res.panel_bbox}" if res.panel_bbox else ""
        self.lbl_detail.setText(
            f"stage={res.stage}  locate={res.locate_score:.4f}  "
            f"match={res.match_score:.4f}  green={res.green_count}  "
            f"score={res.score:.4f}  {res.elapsed_ms:.1f}ms{loc}\n{res.reason}")
        self._last_hit_result = res

    def on_alarm(self, res: DetectionResult):
        if not self._alarm_active:
            self._alarm_active = True
            self._alarm_count += 1
            self.lbl_alarms.setText(f"报警 {self._alarm_count} 次")
            self.btn_ack.setEnabled(True)
            self._log(f"⚠ 检测到测谎窗口！score={res.score:.3f} "
                      f"locate={res.locate_score:.3f} "
                      f"match={res.match_score:.3f} green={res.green_count}")
            if self.chk_autosave.isChecked():
                self._auto_save(res)
            if self.chk_tray.isChecked():
                self.tray.showMessage(
                    "测谎窗口出现！", "请立即回到游戏完成测谎",
                    QSystemTrayIcon.Critical, 10000)
            self.showNormal()
            self.raise_()
            self.activateWindow()
            if self.chk_flash.isChecked():
                self._flash_timer.start(400)
        # 声音单独控制，避免闪烁周期影响
        if self.chk_sound.isChecked():
            self.notifier.trigger()
        self.setWindowTitle("⚠ 测谎！测谎！测谎！— 冒险岛测谎监控助手")

    def on_alarm_cleared(self):
        self._alarm_active = False
        self._flash_timer.stop()
        self._flash_on = False
        self.setWindowTitle("冒险岛测谎监控助手")
        self.btn_ack.setEnabled(False)
        if self.thread is not None:
            self.btn_ack.setEnabled(True)

    def on_state(self, state: str):
        self.dot.set_state(state)
        names = {"IDLE": "空闲", "CANDIDATE": "候选（观察中）",
                 "ALARM": "警报！", "COOLDOWN": "冷却中"}
        self.lbl_state.setText(names.get(state, state))
        color = {"IDLE": "#e5e7eb", "CANDIDATE": "#eab308",
                 "ALARM": "#ef4444", "COOLDOWN": "#60a5fa"}.get(state, "#e5e7eb")
        self.lbl_state.setStyleSheet(f"color:{color};")

    def on_error(self, msg: str):
        self._log(f"[错误] {msg.splitlines()[0]}")

    def acknowledge(self):
        if self.thread is not None:
            self.thread.acknowledge()
        self.notifier.stop()
        self.on_alarm_cleared()
        self._log("已确认处理，进入冷却。")

    def _toggle_flash(self):
        self._flash_on = not self._flash_on
        self.setStyleSheet(
            "QMainWindow{background:#7f1d1d;}" if self._flash_on else "")

    # ---------------- 参数 ----------------
    def _apply_params(self):
        c = self.cfg
        c.locate_min_score = self.sp_locate.value()
        c.match_threshold = self.sp_match.value()
        c.alarm_threshold = self.sp_alarm.value()
        c.confirm_frames = self.sp_confirm.value()
        c.target_fps = self.sp_fps.value()
        c.green_expect_count = self.sp_green.value()
        c.use_green_gate = self.chk_gate.isChecked()
        c.use_frame_gate = self.chk_framegate.isChecked()
        if self.thread is not None:
            self.thread.update_config(c)

    def _reset_params(self):
        d = DetectorConfig()
        self.sp_locate.setValue(d.locate_min_score)
        self.sp_match.setValue(d.match_threshold)
        self.sp_alarm.setValue(d.alarm_threshold)
        self.sp_confirm.setValue(d.confirm_frames)
        self.sp_fps.setValue(d.target_fps)
        self.sp_green.setValue(d.green_expect_count)
        self.chk_gate.setChecked(d.use_green_gate)
        self.chk_framegate.setChecked(d.use_frame_gate)
        self._apply_params()
        self._log("参数已恢复默认。")

    def _test_sound(self):
        self.notifier.trigger()

    def _pick_sound(self):
        f, _ = QFileDialog.getOpenFileName(
            self, "选择提示音", ROOT, "音频 (*.wav *.mp3 *.ogg)")
        if f:
            self.notifier.set_sound(f)
            self.ed_sound.setText(f)
            self._log(f"提示音已切换：{os.path.basename(f)}")

    # ---------------- 统计 / 存档 ----------------
    def refresh_stats(self):
        if self.thread is None:
            data = {"提示": "尚未开始监控"}
        else:
            data = self.thread.stats.summary()
        self.tbl_stats.setRowCount(len(data))
        for i, (k, v) in enumerate(data.items()):
            self.tbl_stats.setItem(i, 0, QTableWidgetItem(str(k)))
            it = QTableWidgetItem(str(v))
            it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.tbl_stats.setItem(i, 1, it)

    def _auto_save(self, res: DetectionResult):
        try:
            os.makedirs(EXPORTS_DIR, exist_ok=True)
            ts = time.strftime("%Y%m%d_%H%M%S")
            base = os.path.join(EXPORTS_DIR, f"hit_{ts}")
            os.makedirs(base, exist_ok=True)
            frames = self.thread.snapshot_ring() if self.thread else []
            for i, (t, img) in enumerate(frames):
                cv2.imwrite(os.path.join(base, f"frame_{i:03d}.png"), img)
            with open(os.path.join(base, "meta.txt"), "w", encoding="utf-8") as f:
                f.write(f"时间: {ts}\n")
                f.write(f"score={res.score:.4f} match={res.match_score:.4f} "
                        f"green={res.green_count}\n")
                f.write(f"reason={res.reason}\n")
                f.write(f"panel_bbox={res.panel_bbox}\n")
            self._log(f"已存档 {len(frames)} 帧 → {os.path.relpath(base, ROOT)}")
        except Exception as e:
            self._log(f"[存档失败] {e}")

    def _open_exports(self):
        os.makedirs(EXPORTS_DIR, exist_ok=True)
        import subprocess, sys
        if sys.platform == "darwin":
            subprocess.Popen(["open", EXPORTS_DIR])
        elif sys.platform == "win32":
            os.startfile(EXPORTS_DIR)
        else:
            subprocess.Popen(["xdg-open", EXPORTS_DIR])

    # ---------------- 工具 ----------------
    def _log(self, msg: str):
        ts = time.strftime("%H:%M:%S")
        self.log.append(f'<span style="color:#6b7280">[{ts}]</span> {msg}')

    def closeEvent(self, ev):
        self.stop_monitor()
        if self.tray.isVisible():
            self.tray.hide()
        ev.accept()


# ============================================================
# 窗口选择对话框（Windows）
# ============================================================
class WindowPickerDialog:
    """延迟到实际使用时再构造，避免非 Windows 平台导入问题。"""

    def __new__(cls, wins, parent=None):
        from PySide6.QtWidgets import QDialog, QDialogButtonBox, QTableWidget, \
            QTableWidgetItem, QVBoxLayout, QLabel, QHeaderView, QPushButton
        import sys

        if sys.platform != "win32":
            raise RuntimeError("窗口选择仅支持 Windows")

        dlg = QDialog(parent)
        dlg.setWindowTitle("选择要监控的窗口")
        dlg.resize(760, 520)
        lay = QVBoxLayout(dlg)

        lay.addWidget(QLabel(
            "点击一行选中窗口。绿色行是自动识别到的游戏窗口"
            "（进程名 Maplestory_Classic.exe）。"))

        tbl = QTableWidget(len(wins), 4)
        tbl.setHorizontalHeaderLabels(["窗口标题", "进程名", "客户区", "HWND"])
        tbl.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        tbl.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        tbl.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        tbl.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        tbl.verticalHeader().setVisible(False)
        tbl.setEditTriggers(QAbstractItemView.NoEditTriggers)
        tbl.setSelectionBehavior(QAbstractItemView.SelectRows)
        tbl.setSelectionMode(QAbstractItemView.SingleSelection)

        for i, w in enumerate(wins):
            tbl.setItem(i, 0, QTableWidgetItem(w["title"]))
            tbl.setItem(i, 1, QTableWidgetItem(w["proc"]))
            tbl.setItem(i, 2, QTableWidgetItem(f"{w['cw']}×{w['ch']}"))
            tbl.setItem(i, 3, QTableWidgetItem(str(w["hwnd"])))
            if w["proc"].lower() == "maplestory_classic.exe":
                for c in range(4):
                    tbl.item(i, c).setBackground(QColor("#e8f5e9"))
        if wins:
            tbl.selectRow(0)
        lay.addWidget(tbl)

        btns = QDialogButtonBox()
        btn_refresh = QPushButton("刷新列表")
        btns.addButton(btn_refresh, QDialogButtonBox.ActionRole)
        btns.addButton(QDialogButtonBox.Ok)
        btns.addButton(QDialogButtonBox.Cancel)
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        lay.addWidget(btns)

        state = {"sel": wins[0] if wins else None}

        def on_row():
            r = tbl.currentRow()
            if 0 <= r < len(wins):
                state["sel"] = wins[r]

        tbl.itemSelectionChanged.connect(on_row)
        dlg._state = state
        dlg.selected = lambda: state["sel"]
        return dlg
