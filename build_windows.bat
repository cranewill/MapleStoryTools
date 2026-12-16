@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

echo ============================================================
echo   冒险岛测谎监控助手 - Windows 打包脚本
echo ============================================================
echo.

cd /d "%~dp0"

REM ---------- 1. 检查 Python ----------
echo [1/5] 检查 Python...
set PY=
where py >nul 2>&1
if %errorlevel%==0 (
    for /f "delims=" %%i in ('py -3 --version 2^>^&1') do set PYVER=%%i
    set PY=py -3
    echo     找到: !PYVER!  ^(通过 py 启动器^)
) else (
    where python >nul 2>&1
    if !errorlevel!==0 (
        for /f "delims=" %%i in ('python --version 2^>^&1') do set PYVER=%%i
        set PY=python
        echo     找到: !PYVER!
    )
)

if "!PY!"=="" (
    echo.
    echo [错误] 没有找到 Python。
    echo        请先安装 Python 3.9 ~ 3.12: https://www.python.org/downloads/
    echo        安装时务必勾选 "Add Python to PATH"。
    echo.
    pause
    exit /b 1
)

REM ---------- 2. 创建虚拟环境 ----------
echo.
echo [2/5] 准备虚拟环境...
if exist ".venv\Scripts\python.exe" (
    echo     已存在 .venv，跳过创建
) else (
    if exist ".venv" rmdir /s /q ".venv"
    !PY! -m venv .venv
    if !errorlevel! neq 0 (
        echo [错误] 创建虚拟环境失败
        pause
        exit /b 1
    )
    echo     已创建 .venv
)
set VPY=.venv\Scripts\python.exe

REM ---------- 3. 安装依赖 ----------
echo.
echo [3/5] 安装依赖（首次需要几分钟）...
"%VPY%" -m pip install --upgrade pip -q
"%VPY%" -m pip install -r requirements.txt -q
if %errorlevel% neq 0 (
    echo.
    echo [错误] 依赖安装失败。请把上面的报错信息发给我。
    pause
    exit /b 1
)
"%VPY%" -m pip install pyinstaller -q
if %errorlevel% neq 0 (
    echo [错误] 安装 pyinstaller 失败
    pause
    exit /b 1
)
echo     依赖安装完成

REM ---------- 4. 自检 ----------
echo.
echo [4/5] 运行自检...
"%VPY%" tests\test_detector_offline.py >nul 2>&1
if %errorlevel% neq 0 (
    echo     [警告] 离线测试未全部通过，但仍继续打包
    echo     建议先排查：tests\test_detector_offline.py
) else (
    echo     离线测试通过
)
"%VPY%" tests\test_resolution.py >nul 2>&1
if %errorlevel% neq 0 (
    echo     [警告] 分辨率测试未全部通过
) else (
    echo     分辨率测试通过
)

REM ---------- 5. 打包 ----------
echo.
echo [5/5] 开始打包（约 1-3 分钟）...
if exist "dist" rmdir /s /q "dist"
if exist "build" rmdir /s /q "build"
"%VPY%" -m PyInstaller build.spec --noconfirm
if %errorlevel% neq 0 (
    echo.
    echo [错误] 打包失败。请把上面的报错发给我。
    pause
    exit /b 1
)

echo.
echo ============================================================
if exist "dist\MapleStoryDetector.exe" (
    for %%A in ("dist\MapleStoryDetector.exe") do set SIZE=%%~zA
    set /a SIZEMB=!SIZE!/1048576
    echo   打包成功！
    echo.
    echo   产物: dist\MapleStoryDetector.exe  ^(!SIZEMB! MB^)
    echo.
    echo   直接双击即可运行，无需安装 Python。
    echo   首次启动约 3-8 秒（单文件需要解压）。
    echo.
    echo   注意：
    echo     - 若游戏以管理员权限运行，本程序也需右键"以管理员身份运行"
    echo     - 首次启动 Windows Defender 可能扫描较慢，请耐心等待
    echo ============================================================
    echo.
    choice /c YN /m "现在启动程序看看吗"
    if !errorlevel!==1 start "" "dist\MapleStoryDetector.exe"
) else (
    echo   打包似乎未生成 exe，请检查 dist 目录
)
echo.
pause
