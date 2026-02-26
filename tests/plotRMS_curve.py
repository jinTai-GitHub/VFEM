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
    rms_dict = {}
    rms_dict["AEM"] = [7.081734464943219,1.890459958650459, 1.6489117027452163,1.4474875040402986,1.262361886387029,1.0916701859814104,0.9344585690503016]
    rms_dict["AEM_WFEM"] = [51.1162452748535,10.640121245621325,7.990800394360767,6.625745594218153,5.488808068185682,4.530752905206545,3.7271173364766055,3.0550619465958526,2.4949703300369857,2.030422676810048,1.64768405308342,1.3349362441208938,1.0815803896056586,0.8779052653846037]
    rms_dict["WFEM"] = [61.98262293338941,12.55034917549465,9.607518617997432,7.96073414498089,6.56494479818271,5.3755473983600375,4.372864722653318,3.5367601990229467,2.847238937518915,2.284542663749608,1.8297270555997776,1.4651756039513395,1.1748369754972479,0.9443941136386561]
    #绘制曲线
    savePath = os.path.join(os.path.dirname(__file__), 'figures/RMS_curve.png')
    fig,ax = plt.subplots(figsize=(9*0.5, 4*0.5))
    with plt.style.context(['science', 'no-latex']):
        ax.plot(rms_dict["AEM"], 'ko-',markersize=4, linewidth=1.5, label='AEM')
        ax.plot(rms_dict["WFEM"], 'rs-',markersize=4, linewidth=1.5, label='WFEM')
        ax.plot(rms_dict["AEM_WFEM"], 'bD-',markersize=4, linewidth=1.5, label='AEM+WFEM')
        # ax.plot(iter_list, rms_list, 'ks-',markersize=4, linewidth=1.5, label='RMS')
        # ax.scatter(10, rms_list[-1], s=180, c='r', marker='*', label='Converged Point', alpha=1.0)
        ax.hlines(1, -10, 20, colors='lightblue', linestyles='--', linewidth=1.5)
        ax.set_xlabel('Iteration indice', fontsize=12)
        ax.set_ylabel('RMS', fontsize=12)
        # ax.set_title('RMS curve', fontsize=12)
        ax.text(0.05, 0.95, '(d)', transform=ax.transAxes, fontsize=12, va='top', fontfamily='Times New Roman')
        ax.set_yscale('log')
        ax.set_ylim([2e-1, 1e2])
        ax.set_xlim([0, 13])
        ax.legend(loc='upper right', fontsize=12)
        ax.grid(True, which='both', linestyle='--', linewidth=0.5,alpha=0.5)
        plt.savefig(savePath, dpi=1200, bbox_inches='tight')
        print(f"save to {savePath}")