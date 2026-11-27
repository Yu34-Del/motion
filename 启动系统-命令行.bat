@echo off
chcp 936 >nul
setlocal
cd /d "%~dp0"

rem ============================================================
rem  YOLOv8 人流/车流监控统计 —— 命令行模式启动（保留原有用法）
rem
rem  用法一：直接双击，处理项目自带的 samples\demo_traffic.mp4（带预览窗口，按 q 退出）
rem  用法二：把任意视频文件拖到本 bat 图标上，用该视频作为输入源
rem  用法三：命令行附加参数，如  启动系统-命令行.bat --no-show --max-frames 60
rem          参数与 main.py 完全一致，可加 --help 查看全部
rem  用法四：摄像头模式      启动系统-命令行.bat --source 0
rem          若本机无摄像头会提示「无法打开输入源 0」，请改用视频文件
rem          （等同原「启动系统-摄像头.bat」，该文件仍保留可直接双击）
rem
rem  图形界面版本请使用同目录下的「启动系统.bat」
rem ============================================================

rem 规避 Intel / LLVM OpenMP 重复加载导致的 OMP: Error #15
set "KMP_DUPLICATE_LIB_OK=TRUE"

rem 已安装 ultralytics / opencv / pyyaml 等依赖的 Python 环境
set "PYTHON_EXE=C:\Users\xinyu\Anaconda3\envs\anq\python.exe"
set "ROOT=%~dp0"
set "DEFAULT_SOURCE=%ROOT%samples\demo_traffic.mp4"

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

rem ---- 第一个参数若是已存在的文件，则视为拖入的视频 ----
set "SOURCE="
set "EXTRA_ARGS="
if "%~1"=="" goto collect_args
if exist "%~f1" (
    set "SOURCE=%~f1"
    shift
) else (
    echo [提示] 参数 "%~1" 不是已存在的文件，将作为附加参数传给 main.py
)

rem ---- 其余参数原样透传（参数本身含空格时请自带双引号）----
:collect_args
if "%~1"=="" goto pick_source
set "EXTRA_ARGS=%EXTRA_ARGS% %1"
shift
goto collect_args

:pick_source
if not defined SOURCE set "SOURCE=%DEFAULT_SOURCE%"

if not exist "%SOURCE%" (
    echo [错误] 找不到输入源：%SOURCE%
    echo        请把视频文件直接拖到本 bat 图标上运行，或先准备 samples\demo_traffic.mp4
    echo.
    pause
    exit /b 2
)

echo ============================================================
echo  YOLOv8 人流/车流监控统计 —— 命令行模式
echo  输入源  ：%SOURCE%
echo  解释器  ：%PYTHON_EXE%
echo  附加参数：%EXTRA_ARGS%
echo  提示    ：预览窗口按 q 或 Esc 结束统计，结果写入 output 下的 run_时间戳 目录
echo ============================================================
echo.

"%PYTHON_EXE%" "%ROOT%main.py" --source "%SOURCE%"%EXTRA_ARGS%
set "EXIT_CODE=%ERRORLEVEL%"

echo.
if "%EXIT_CODE%"=="0" (
    echo [完成] 统计正常结束，结果已保存到：%ROOT%output
    echo        子目录 run_时间戳 内含 summary.json、events.csv、frame_stats.csv 与截图。
) else (
    echo [失败] 程序退出码 %EXIT_CODE%，请查看上方日志定位原因。
    echo        常见原因：输入源打不开 / 依赖缺失 / 显存不足。
    echo        本机无摄像头时请勿使用 --source 0 摄像头模式。
)
echo.
pause
exit /b %EXIT_CODE%
