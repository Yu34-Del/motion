@echo off
chcp 936 >nul
setlocal
cd /d "%~dp0"

rem ============================================================
rem  YOLOv8 人流/车流监控统计 —— 摄像头模式启动
rem  以 --source 0 打开本机默认摄像头（0 为第一个摄像头，多摄像头可改 1、2）
rem  前提是本机确有可用摄像头；无摄像头请改用「启动系统.bat」处理视频文件
rem  可附加参数，如  启动系统-摄像头.bat --no-alert --conf 0.4
rem ============================================================

rem 规避 Intel / LLVM OpenMP 重复加载导致的 OMP: Error #15
set "KMP_DUPLICATE_LIB_OK=TRUE"

set "PYTHON_EXE=C:\Users\xinyu\Anaconda3\envs\anq\python.exe"
set "ROOT=%~dp0"
set "CAMERA_INDEX=0"

if not exist "%PYTHON_EXE%" (
    echo [错误] 未找到 Python 解释器：%PYTHON_EXE%
    echo        请用记事本打开本文件，把 PYTHON_EXE 改成已装好依赖的 python.exe 绝对路径。
    echo.
    pause
    exit /b 1
)

if not exist "%ROOT%main.py" (
    echo [错误] 未找到主程序：%ROOT%main.py
    echo        请确认本 bat 与 main.py 放在同一目录下。
    echo.
    pause
    exit /b 1
)

echo ============================================================
echo  YOLOv8 人流/车流监控统计 —— 摄像头模式
echo  输入源  ：摄像头 %CAMERA_INDEX%
echo  解释器  ：%PYTHON_EXE%
echo  附加参数：%*
echo  提示    ：预览窗口按 q 或 Esc 结束统计，结果写入 output 下的 run_时间戳 目录
echo ============================================================
echo.

"%PYTHON_EXE%" "%ROOT%main.py" --source %CAMERA_INDEX% %*
set "EXIT_CODE=%ERRORLEVEL%"

echo.
if "%EXIT_CODE%"=="0" (
    echo [完成] 统计正常结束，结果已保存到：%ROOT%output
) else (
    echo [失败] 程序退出码 %EXIT_CODE%，请查看上方日志定位原因。
    echo        若提示无法打开输入源 0，说明本机无可用摄像头或设备被占用，
    echo        请改用「启动系统.bat」处理视频文件。
)
echo.
pause
exit /b %EXIT_CODE%
