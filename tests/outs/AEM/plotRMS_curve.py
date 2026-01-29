import numpy as np
import matplotlib as mpl
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.collections as mcol
from matplotlib.legend_handler import HandlerLineCollection, HandlerTuple
from matplotlib.lines import Line2D
import matplotlib.ticker as ticker
from typing import List, Tuple, Optional, Dict, Any # typing
import os,sys
import pandas as pd
import scienceplots

plt.rc('font', family='Times New Roman')
plt.rcParams['font.family'] = 'Times New Roman' # 选择一个支持中文的字体 Microsoft YaHei， 绘图标准 Times New Roman
# plt.rcParams['font.family'] = ['SimHei']  # 使用黑体
plt.rcParams['axes.unicode_minus'] = False#支持负数显示
# from mplfonts import use_font
# use_font('Noto Serif CJK SC')
plt.rcParams['axes.unicode_minus'] = False
mpl.rcParams['mathtext.fontset'] = 'cm' # 使用 Computer Modern 字体集
mpl.rcParams['mathtext.rm'] = 'Times New Roman' # 正常字体
mpl.rcParams['mathtext.it'] = 'Times New Roman:italic' # 斜体
mpl.rcParams['mathtext.bf'] = 'Times New Roman:bold' # 粗体
mpl.rcParams['mathtext.sf'] = 'Times New Roman'  # 数学符号





if __name__ == '__main__':
    #暂时没有数据，从log中获取吧。
    texts_from_log = """
        [2026-01-14 20:56:01.975] [ info] [ 10620]  iter: 0, Fx:2.287488e+09, phiD:1.6033e+09, phiM:6.8418e+08, RMS: 1.3483e+03
        [2026-01-14 20:56:01.975] [ info] [ 10620]  iter: 1, Fx:3.963427e+08, phiD:3.9433e+08, phiM:2.0140e+06, RMS: 6.6864e+02
        [2026-01-14 20:56:01.975] [ info] [ 10620]  iter: 2, Fx:6.436288e+06, phiD:6.3138e+06, phiM:1.2250e+05, RMS: 8.4608e+01
        [2026-01-14 20:56:01.975] [ info] [ 10620]  iter: 3, Fx:3.794623e+05, phiD:3.7285e+05, phiM:6.6074e+03, RMS: 2.0561e+01
        [2026-01-14 20:56:01.975] [ info] [ 10620]  iter: 4, Fx:2.593233e+04, phiD:2.5338e+04, phiM:5.9451e+02, RMS: 5.3598e+00
        [2026-01-14 20:56:01.975] [ info] [ 10620]  iter: 5, Fx:8.759639e+03, phiD:8.6490e+03, phiM:1.1068e+02, RMS: 3.1315e+00
        [2026-01-14 20:56:01.975] [ info] [ 10620]  iter: 6, Fx:3.745691e+03, phiD:3.7233e+03, phiM:2.2432e+01, RMS: 2.0546e+00
        [2026-01-14 20:56:01.975] [ info] [ 10620]  iter: 7, Fx:3.380111e+03, phiD:3.3755e+03, phiM:4.6516e+00, RMS: 1.9563e+00
        [2026-01-14 20:56:01.975] [ info] [ 10620]  iter: 8, Fx:1.649817e+03, phiD:1.6489e+03, phiM:9.0570e-01, RMS: 1.3673e+00
        [2026-01-14 20:56:01.975] [ info] [ 10620]  iter: 9, Fx:8.931195e+02, phiD:8.9294e+02, phiM:1.8037e-01, RMS: 1.0062e+00
        [2026-01-14 20:56:01.975] [ info] [ 10620]  iter:10, Fx:6.116831e+02, phiD:6.1165e+02, phiM:3.4780e-02, RMS: 8.3275e-01
        """
    text_WFEM_tunnel="""
        [2026-01-29 12:45:28.523] [ info] [31716]  iter: 0, Fx:7.816598e+06, phiD:7.8144e+06, phiM:2.2155e+03, RMS: 6.5027e+01
        [2026-01-29 12:45:28.523] [ info] [31716]  iter: 1, Fx:1.091897e+05, phiD:7.0477e+04, phiM:3.8712e+04, RMS: 6.1755e+00
        [2026-01-29 12:45:28.523] [ info] [31716]  iter: 2, Fx:8.797866e+04, phiD:5.0894e+04, phiM:3.7084e+04, RMS: 5.2479e+00
        [2026-01-29 12:45:28.523] [ info] [31716]  iter: 3, Fx:7.111869e+04, phiD:3.7731e+04, phiM:3.3388e+04, RMS: 4.5185e+00
        [2026-01-29 12:45:28.523] [ info] [31716]  iter: 4, Fx:5.660274e+04, phiD:2.7314e+04, phiM:2.9289e+04, RMS: 3.8445e+00
        [2026-01-29 12:45:28.523] [ info] [31716]  iter: 5, Fx:4.436875e+04, phiD:1.9338e+04, phiM:2.5031e+04, RMS: 3.2348e+00
        [2026-01-29 12:45:28.523] [ info] [31716]  iter: 6, Fx:3.434122e+04, phiD:1.3520e+04, phiM:2.0822e+04, RMS: 2.7048e+00
        [2026-01-29 12:45:28.523] [ info] [31716]  iter: 7, Fx:2.633717e+04, phiD:9.4629e+03, phiM:1.6874e+04, RMS: 2.2629e+00
        [2026-01-29 12:45:28.523] [ info] [31716]  iter: 8, Fx:2.009163e+04, phiD:6.7326e+03, phiM:1.3359e+04, RMS: 1.9087e+00
        [2026-01-29 12:45:28.523] [ info] [31716]  iter: 9, Fx:1.530314e+04, phiD:4.9302e+03, phiM:1.0373e+04, RMS: 1.6334e+00
        [2026-01-29 12:45:28.523] [ info] [31716]  iter:10, Fx:1.167502e+04, phiD:3.7373e+03, phiM:7.9377e+03, RMS: 1.4221e+00
        [2026-01-29 12:45:28.523] [ info] [31716]  iter:11, Fx:8.942704e+03, phiD:2.9250e+03, phiM:6.0177e+03, RMS: 1.2581e+00
        [2026-01-29 12:45:28.523] [ info] [31716]  iter:12, Fx:6.886769e+03, phiD:2.3441e+03, phiM:4.5427e+03, RMS: 1.1263e+00
        [2026-01-29 12:45:28.523] [ info] [31716]  iter:13, Fx:5.335061e+03, phiD:1.9060e+03, phiM:3.4290e+03, RMS: 1.0156e+00
        [2026-01-29 12:45:28.523] [ info] [31716]  iter:14, Fx:4.158467e+03, phiD:1.5632e+03, phiM:2.5953e+03, RMS: 9.1973e-01
        """


    lines = texts_from_log.split('\n')
    iter_list = []
    rms_list = []
    print(f"lines: {lines}")
    for line in lines:
        #去掉空格
        line = line.strip()
        if line.startswith('[2026-01-14'):
            iter_list.append(int(line.split(',')[0].split('iter:')[1]))
            rms_list.append(float(line.split(',')[4].split('RMS:')[1]))
    print(iter_list)
    print(rms_list)

    #绘制曲线
    savePath = os.path.join(os.path.dirname(__file__), 'RMS_curve.png')
    fig,ax = plt.subplots(figsize=(4, 3))
    with plt.style.context(['science', 'no-latex']):
        ax.plot(iter_list, rms_list, 'ks-',markersize=4, linewidth=1.5, label='RMS')
        ax.scatter(10, rms_list[-1], s=180, c='r', marker='*', label='Converged Point', alpha=1.0)
        ax.hlines(1, -10, 20, colors='lightblue', linestyles='--', linewidth=1.5)
        ax.set_xlabel('Iteration indice', fontsize=12)
        ax.set_ylabel('RMS', fontsize=12)
        # ax.set_title('RMS curve', fontsize=12)
        ax.text(0.05, 0.95, '(c)', transform=ax.transAxes, fontsize=12, va='top')
        ax.set_yscale('log')
        ax.set_ylim([1e-1, 4e3])
        ax.set_xlim([0, 11])
        ax.legend(loc='upper right', fontsize=12)
        ax.grid(True, which='both', linestyle='--', linewidth=0.5,alpha=0.5)
        plt.savefig(savePath, dpi=1200, bbox_inches='tight')
        print(f"save to {savePath}")