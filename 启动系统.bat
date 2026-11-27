@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "KMP_DUPLICATE_LIB_OK=TRUE"

if not exist "%~dp0src\gui.py" (
    echo.
    echo   未找到界面程序：src\gui.py
    echo   请把本文件放在项目根目录 D:\yolo_traffic_monitor 下再双击。
    echo.
    pause
    exit /b 1
)

if exist "%~dp0runtime\pythonw.exe" (
    start "" "%~dp0runtime\pythonw.exe" -m src.gui %*
    exit /b 0
)

if exist "C:\Users\xinyu\Anaconda3\envs\anq\pythonw.exe" (
    start "" "C:\Users\xinyu\Anaconda3\envs\anq\pythonw.exe" -m src.gui %*
    exit /b 0
)

if exist "C:\Users\xinyu\Anaconda3\envs\anq\python.exe" (
    "C:\Users\xinyu\Anaconda3\envs\anq\python.exe" -m src.gui %*
    if errorlevel 1 pause
    exit /b 0
)

echo.
echo   启动失败：未找到运行环境。
echo   请确认已安装 Anaconda 环境 anq（C:\Users\xinyu\Anaconda3\envs\anq）。
echo.
pause
exit /b 1
