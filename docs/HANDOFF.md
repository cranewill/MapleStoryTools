# 换机接手 / 交接说明

> 目标：换一台电脑（或几个月后回来）能在 **10 分钟内**恢复完整开发环境，并知道第一件事做什么。
> 完整背景见 [README.md](../README.md)。

---

## 一、恢复环境

### macOS（主开发机）

```bash
git clone <repo> && cd MapleStoryTools

# ⚠️ 必须用 python3.9(Homebrew)，本机默认 python3 无 pip，建 venv 会失败
/opt/homebrew/bin/python3.9 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

### Windows（目标平台 / 调参机）

```powershell
git clone <repo>; cd MapleStoryTools

# 建议 3.11 或 3.12，安装时勾选 Add to PATH
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

> Windows 上 `requirements.txt` 里的 `pywin32` / `windows-capture` / `dxcam` 才会真正安装，
> macOS 上会自动跳过（用了环境标记隔离），不会报错。

---

## 二、验证环境是否正常

```bash
# 跑探针，确认 OpenCV 工作正常
.venv/bin/python scripts/probe_match_r2.py

# 应看到：归一化方案在 0.40x~2.50x 全范围 match >= 0.97
```

再跑可视化，确认能复现结论：

```bash
.venv/bin/python scripts/make_overlay.py
# 输出 assets/debug/overlay_*.png
```

打开 `overlay_1p0x.png` 检查三项是否都正确：

- 红框圈住整排示例图 → 模板匹配命中
- 3 个绿框落在绿色圆形图标上 → 颜色特征命中
- 左上角显示 `green=3 round=3 match=1.000`

**这三项都对，说明环境和结论都完好，可以继续开发。**

---

## 三、第一件事做什么

### 如果在 macOS 上 → 做 M1

按 README §6，M1 是 **UI 骨架 + 离线模式**。核心是让工具能加载图片文件夹当"假游戏画面"，跑完整流水线。
**不需要真实游戏截图就能开工**，这是 M1 设计的初衷。

### 如果在 Windows 上 → 做 M0-W

**先写 `scripts/probe_capture.py`，验证哪种捕获方式能拿到真实画面。**

做这个之前不要写任何检测代码 —— 捕获层是最大技术风险，如果拿不到画面，整个方案要换路子。

需要验证的四种方式（按优先级）：

1. **WGC**（Windows Graphics Capture）—— 首选
2. **DDA / dxcam** —— 次选
3. **PrintWindow(PW\_RENDERFULLCONTENT)** —— D3D 窗口常黑屏
4. **BitBlt** —— 兜底

具体做法见 README §4「必须做的第一个工具」。

---

## 四、需要补充的素材

见 README §7 的完整清单。**最低限度**先拿到这 4 样，就能继续推进：

1. 测谎窗口真实截图 3\~5 张（不同地图背景）
2. **至少 1 张普通游戏画面**（负样本，测误报必用）
3. 测谎小游戏**开始后**的实际画面（现在只有准备页）
4. Windows 上的：游戏进程名、窗口标题、分辨率、是否窗口化

快捷采集方式：游戏里按 `Win + Shift + S` 截图，直接扔进 `assets/raw/`，文件名带日期，例如 `real_2025-12-16_dark_map.png`。

> ⚠️ 不要用微信/QQ 转发截图，压缩会糊掉模板细节。要原始 PNG。

---

## 五、几个容易踩的坑（已踩过，别再踩）


| 坑                             | 说明                                                             |
| ----------------------------- | -------------------------------------------------------------- |
| 用默认 `python3` 建 venv          | 本机 3.9.7 无 pip，`ensurepip` 会失败。用 `/opt/homebrew/bin/python3.9` |
| 用 `$DSH_OFFICE_PYTHON` 建 venv | 同样建不出可用 venv，只能当临时脚本解释器                                        |
| 以为模板匹配抗缩放                     | **完全不耐**，差 25% 就失效。必须走归一化（README §2.2/2.3）                     |
| 用固定步长暴力多尺度扫                   | 0.1 步长在 31 个比例点上漏检 48%。要用归一化，别硬扫                               |
| 只缩放模板不缩放候选                    | 这是 R1 犯过的实验设计错误，会得出"多尺度无效"的假结论                                 |
| 用同图空白区当负样本                    | 得分最高才 0.18，过于理想。真实误报率必须用普通游戏画面测                                |
| 想加自动点击完成测谎                    | **不要**。违反 §1 边界，会落进官方「按键工具」的禁止定义                               |


---

## 六、文档维护

- 里程碑有进展 → 更新 README §6 的表格状态列
- 有新的实验结论 → 更新 README §2，并把原始脚本留在 `scripts/`
- 有新的风险或坑 → 更新本文件第五节 + README §9

**原则**：结论要跟着数据走。任何"我觉得应该能行"的推断，都要补一个可复现的探针脚本再写进文档。

