@REM # 1. 在 ParaView GUI 调好切片和色标后，File → Save State… → 存为 .py
@REM # 2. 导出
@REM & "c:\Program Files\ParaView 6.0.1\bin\pvpython.exe" D:\Documents\PhDMine\codes\VFEM\tools\pv2mpl_export.py 你的状态.py fig_out
@REM # 3. 绘图
@REM python D:\Documents\PhDMine\codes\VFEM\tools\pv2mpl_plot.py fig_out


echo 开始生成数据...
call &"c:\\Program Files\\ParaView 6.0.1\\bin\\pvpython.exe" D:\Documents\PhDMine\codes\VFEM\tools\pv2mpl_export.py D:\Documents\PhDMine\codes\VFEM\tests\workspace\phd_ch01\grid\pyView.py pv2mpl_export
echo 开始绘图
call python D:\Documents\PhDMine\codes\VFEM\tools\pv2mpl_plot.py pv2mpl_export [--no-edges] [--fig-w 6.4]