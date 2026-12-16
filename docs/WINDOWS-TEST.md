# Windows 实机测试指南

> 目标：在 Windows 上打包并验证完整功能。
> 预计耗时：打包 3 分钟，测试 15 分钟。

---

## 一、准备工作

### 1. 把项目复制到 Windows

把整个 `MapleStoryTools` 文件夹拷到 Windows，例如 `D:\MapleStoryTools`。

**不要拷 `.venv` 目录**（那是 macOS 的，Windows 用不了）。其余都可以拷。

如果通过 git：
```powershell
git clone <仓库地址> D:\MapleStoryTools
```

### 2. 确认已装 Python

打开 PowerShell 或 CMD：

```powershell
py -3 --version
```

应输出 `Python 3.9.x` ~ `3.12.x`。

如果提示找不到命令，去 https://www.python.org/downloads/ 安装，
**安装时务必勾选 "Add Python to PATH"**。

> ⚠️ 建议用 3.11 或 3.12。3.13 部分依赖尚未适配。

---

## 二、打包

双击项目根目录的 **`build_windows.bat`**。

它会自动完成：

```
[1/5] 检查 Python
[2/5] 创建虚拟环境 .venv
[3/5] 安装依赖（首次 2-5 分钟）
[4/5] 运行自检（38 + 46 项测试）
[5/5] PyInstaller 打包
```

成功后得到：

```
dist\MapleStoryDetector.exe   约 70-90 MB
```

**这个 exe 可以单独拷走**，目标机器不需要装 Python。

### 打包失败怎么办

把控制台输出完整发我。常见原因：

| 报错 | 原因 | 处理 |
|---|---|---|
| `No module named pip` | Python 安装不完整 | 重装 Python，勾选 pip |
| `Microsoft Visual C++ 14.0 required` | 缺编译环境 | 装 [VC++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) |
| `Permission denied` | 目录被占用 | 关掉正在运行的程序，或换个目录 |
| 下载慢 / 超时 | 网络问题 | 换国内镜像：`pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple` |

---

## 三、测试清单（按顺序做）

### ✅ 测试 1：程序能启动

双击 `dist\MapleStoryDetector.exe`。

- 首次启动 **3-8 秒**是正常的（单文件要解压）
- 应出现深色界面，标题「冒险岛测谎监控助手」
- 右上角显示「模板：已加载 782×684 ref_full.png」

**如果窗口闪一下就没了**：在 CMD 里运行 `dist\MapleStoryDetector.exe` 看报错信息。

---

### ✅ 测试 2：离线检测能报警（验证核心逻辑）

这是最重要的一步，确认打包后识别功能正常。

1. 「帧源」页 → 选「离线 · 单张图片」
2. 点「测谎整窗图」快捷按钮（会自动填入内置模板路径）
3. 点「开始监控」

**预期**：1 秒内

- 顶部变红，显示「警报！」
- 大字分数显示 `≥0.9`
- 播放警报音
- 窗口闪烁
- 右下角弹出系统通知
- 日志出现「⚠ 检测到测谎窗口」

4. 点「我已处理」→ 应变为「冷却中」，警报音停止

**如果没声音**：检查系统音量、以及「判定参数」页的「播放提示音」是否勾选。

---

### ✅ 测试 3：选择窗口（验证 Windows 捕获能力）

**这一步是整个项目最大的未知数。**

1. 「帧源」页 → 选「实时 · 游戏窗口」
2. 点「选择窗口…」

**预期**：弹出窗口列表，其中 `Maplestory_Classic.exe` / 「冒险岛怀旧服」那一行**绿色高亮并排在最前**。

3. 选中它，点确定

**预期**：右侧显示「冒险岛怀旧服 (1280×720)」之类的尺寸

4. 点「开始监控」

**关键观察**：预览区能不能看到**真实游戏画面**？

| 现象 | 含义 | 下一步 |
|---|---|---|
| 能看到游戏画面 | 🎉 捕获成功 | 继续测 4 |
| 一片黑 | 捕获方式不兼容 | 见下方「黑屏排查」 |
| 一片灰/白 | 可能抓到了子窗口问题 | 见下方「黑屏排查」 |

---

### ✅ 测试 4：真实场景识别（最终验证）

游戏里跑到**雪原、冰原、白色建筑**这类亮色地图（这是我测出的最容易漏报的场景），然后正常玩。

- 观察到测谎窗口弹出时，是否 3 秒内报警
- 平时是否频繁误报

同时切到「统计 / 存档」页，记下：
- **最高分**（正常游玩时的峰值）
- **P99 分数**

> 这两个数字是调阈值的关键依据。**最高分越低，说明阈值可以定得越安全。**

---

## 四、黑屏排查

如果测试 3 预览是黑屏，按顺序试：

### 1. 确认游戏窗口化

改游戏设置为「窗口化」或「无边框窗口化」，**不要用独占全屏**。
窗口化能让所有捕获方式都变可靠。

### 2. 确认权限一致

如果游戏以管理员身份运行（右键 → 以管理员身份运行），
那么本工具也要**右键 → 以管理员身份运行**。

这是最常见的原因：权限不一致时，低权限进程抓不到高权限窗口。

### 3. 运行诊断脚本

在项目目录打开 CMD：

```powershell
.venv\Scripts\python scripts\probe_capture.py
```

它会把**7 种捕获方式各抓一帧**，输出每种的：

- 平均亮度 / 非黑像素比例 / 标准差
- 判定「可用」还是「不可用」
- 保存 PNG 到 `assets\debug\capture\`

**把 `assets\debug\capture\` 整个文件夹发我**，我看完就知道该换哪种方式。

### 4. 窗口没被遮挡

有些捕获方式（BitBlt、Dxcam）要求窗口在屏幕上真实可见。
把其他窗口最小化再试。

---

## 五、需要反馈给我的信息

测完请告诉我：

### 必给

1. **测试 2 结果**：离线检测能不能报警（截图或描述）
2. **测试 3 结果**：预览能不能看到游戏画面
3. 如果黑屏：`assets\debug\capture\` 里的 `report.txt` + 所有 PNG

### 有则更好

4. 游戏窗口的实际分辨率（在「选择窗口」列表里能看到客户区尺寸）
5. 测试 4 的最高分 / P99 分数
6. 任何报错信息（CMD 里运行可以看到详细信息）

---

## 六、注意事项

| 事项 | 说明 |
|---|---|
| **杀毒软件** | 首次启动 Windows Defender 可能扫描较慢，等一会。若被误杀，加白名单（本项目不开源混淆、不联网） |
| **打包体积** | 约 70-90 MB，属正常（PySide6 + OpenCV 本身就大） |
| **启动速度** | 单文件每次启动都要解压，3-8 秒。嫌慢可以改成 `--onedir` 模式 |
| **只读游戏** | 本工具只读屏幕像素，不注入进程、不发送按键、不读写游戏内存 |
| **不要加自动点击** | 即使技术上很简单，那会落进官方「按键工具」的禁止定义，风险不值得 |

---

## 附：手动打包（不用 bat 脚本）

如果想自己控制每一步：

```powershell
# 1. 建虚拟环境
py -3.11 -m venv .venv

# 2. 激活
.venv\Scripts\activate

# 3. 装依赖
pip install -r requirements.txt
pip install pyinstaller

# 4. 自检
python tests\test_detector_offline.py
python tests\test_resolution.py

# 5. 打包
pyinstaller build.spec --noconfirm

# 6. 运行
dist\MapleStoryDetector.exe
```

<!-- seaharness:AIGC {"Label":"1","ContentProducer":"001191510100MACGYX578B00000","ProduceID":"seabrains_2b4450d7-cd7e-4876-8055-815f02745b34","ReservedCode1":"","ContentPropagator":"001191510100MACGYX578B00000","PropagateID":"seabrains_2b4450d7-cd7e-4876-8055-815f02745b34","ReservedCode2":""} -->
