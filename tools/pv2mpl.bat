@echo off
rem ============================================================
rem  pv2mpl.bat — ParaView 状态文件 -> matplotlib 矢量图 一键执行
rem
rem  用法:
rem    pv2mpl.bat 状态文件.py [输出前缀] [绘图端额外参数...]
rem
rem  例:
rem    pv2mpl.bat D:\cases\phd_ch4_01\view.py D:\cases\phd_ch4_01\fig_slice
rem    pv2mpl.bat view.py fig_out --no-edges
rem
rem  输出: 输出前缀_mpl.pdf / .svg / .png(600dpi)
rem ============================================================
setlocal

rem ---------- 可按本机情况修改的两个路径 ----------
set "PVPYTHON=C:\Program Files\ParaView 6.0.1\bin\pvpython.exe"
set "PYTHON=C:\miniConda3\python.exe"
rem ------------------------------------------------

set "TOOLS=%~dp0"

if "%~1"=="" goto :usage
set "STATE=%~1"
set "OUT=%~2"
if "%OUT%"=="" set "OUT=%~n1_fig"

echo [1/2] pvpython 导出: %STATE%
"%PVPYTHON%" "%TOOLS%pv2mpl_export.py" "%STATE%" "%OUT%"
if errorlevel 1 goto :fail

echo [2/2] matplotlib 绘图: %OUT%
"%PYTHON%" "%TOOLS%pv2mpl_plot.py" "%OUT%" %3 %4 %5
if errorlevel 1 goto :fail

echo.
echo 完成: %OUT%_mpl.pdf / %OUT%_mpl.svg / %OUT%_mpl.png
exit /b 0

:usage
echo 用法: %~nx0 状态文件.py [输出前缀] [绘图端额外参数...]
exit /b 1

:fail
echo.
echo 失败，请检查上面的报错信息。
exit /b 1
