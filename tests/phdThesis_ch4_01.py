import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import empymod
import os,sys

#plot figure
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.collections as mcol
from matplotlib.legend_handler import HandlerLineCollection, HandlerTuple
from matplotlib.lines import Line2D
import matplotlib.ticker as ticker
import scienceplots # 科研绘图风格包

plt.rc('font', family='Times New Roman')
# plt.rcParams['font.family'] = 'Microsoft YaHei' # 选择一个支持中文的字体
plt.rcParams['axes.unicode_minus'] = False#支持负数显示
# pip install mplfonts 后执行 mplfonts init 可以快速解决无法显示亚洲字体的问题
from mplfonts import use_font
use_font('Noto Serif CJK SC')
plt.rcParams['axes.unicode_minus'] = False
mpl.rcParams['mathtext.fontset'] = 'cm' # 使用 Computer Modern 字体集
mpl.rcParams['mathtext.rm'] = 'Times New Roman' # 正常字体
mpl.rcParams['mathtext.it'] = 'Times New Roman:italic' # 斜体
mpl.rcParams['mathtext.bf'] = 'Times New Roman:bold' # 粗体
mpl.rcParams['mathtext.sf'] = 'Times New Roman'  # 数学符号

def GmeAndGem(sLoc, rLoc, freq, sigma=1e-20, moment=1, isMSrc=False):
    """
    磁场格林函数(电偶极子源)/电场格林函数(磁偶极子源，磁流源), 反对称张量形式
    # 互易关系: G^me_ab(s, r, e, z) = -G^em_ba(r, s, e, z)
    #   张量反对称: 交换s/r自带一个负号, 互易中的转置再带一个负号,
    #   故只需交换s/r即可, 不能再对moment取负(否则多一个负号)
    """
    mu = 4*np.pi*1e-7
    epsilon = 8.854e-12
    omega = 2*np.pi*freq
    if isMSrc=='b':#环流磁偶极矩（A·m²）,需要转换为磁流源
        sLoc,rLoc = rLoc, sLoc
        moment *= 1j*omega*mu
    elif isMSrc==True:#磁偶极矩（ I^m·ds），直接应用互易定理
        sLoc,rLoc = rLoc, sLoc

    sLoc = np.asarray(sLoc)
    rLoc = np.asarray(rLoc)
    x1,y1,z1 = sLoc[0], sLoc[1], sLoc[2]
    x,y,z    = rLoc[0], rLoc[1], rLoc[2]
    R = np.linalg.norm(np.array([x,y,z]) - np.array([x1,y1,z1]))
    eta  = sigma + 1j*omega*epsilon
    zeta = 1j*omega*mu
    k = np.sqrt(-zeta*eta)
    fact= (1j*k*R+1)/(4*np.pi*R**3)*np.exp(-1j*k*R)
    tensor = np.array([[0, z-z1, y1-y], 
                       [z1-z,0, x-x1], 
                       [y-y1, x1-x, 0]])
    return moment*fact*tensor

def GeeAndGmm(sLoc, rLoc, freq, sigma=1e-20, moment=1, isMSrc=False):
    """
    电场格林函数(电偶极子源)/磁场格林函数(磁偶极子源), 对称张量形式
    # 对偶原理: G^mm_ab(s, r, e, z) = -G^ee_ab(s, r, -z, -e)
    #   eta,zeta 交换并取负后, k=sqrt(-zeta*eta) 不变, 故 beta1/beta2/tensor 都不变;
    #   只有系数 1/eta 变为 -1/zeta, 乘整体负号后为 1/zeta;
    #   而磁流矩 = zeta*磁偶极矩, zeta 恰好抵消, 故磁偶极子情形系数为 1(不含介质参数)
    """
    sLoc = np.asarray(sLoc)
    rLoc = np.asarray(rLoc)
    x1,y1,z1 = sLoc[0], sLoc[1], sLoc[2]
    x,y,z    = rLoc[0], rLoc[1], rLoc[2]
    omega = 2*np.pi*freq
    R = np.linalg.norm(np.array([x,y,z]) - np.array([x1,y1,z1]))
    mu = 4*np.pi*1e-7
    epsilon = 8.854e-12
    eta  = sigma + 1j*omega*epsilon
    zeta = 1j*omega*mu
    k = np.sqrt(-zeta*eta)
    fact= 1/(4*np.pi*R**3)*np.exp(-1j*k*R)
    if not isMSrc:
        fact*=1/sigma   # 电偶极子源: 系数1/eta(拟静态近似为1/sigma); 磁偶极子源对偶后系数为1
    beta1 = -k**2 * R**2 + 3j*k*R +3
    beta2 = k**2 * R**2 - 1j*k*R -1

    xxTerm = (x-x1)**2/R**2*beta1 +beta2
    xyTerm = (x-x1)*(y-y1)/R**2*beta1
    xzTerm = (x-x1)*(z-z1)/R**2*beta1
    yyTerm = (y-y1)**2/R**2*beta1 +beta2
    yzTerm = (y-y1)*(z-z1)/R**2*beta1
    zzTerm = (z-z1)**2/R**2*beta1 +beta2
    tensor = np.array([[xxTerm,xyTerm,xzTerm],
                       [xyTerm,yyTerm,yzTerm],
                       [xzTerm,yzTerm,zzTerm]])
    return moment*fact*tensor


if __name__ == '__main__':
    cur_dir  = os.path.dirname(os.path.abspath(__file__))
    filepath = os.path.join(cur_dir, 'workspace', 'phd_ch4_01', 'survey', 'AEM001_obsData.csv')
    print(f"读取文件路径: {filepath}")
    pdFrame  = pd.read_csv(filepath)
    # 去除columns的空格
    pdFrame.columns = pdFrame.columns.str.strip()
    #找出sFreq列的三组
    sFreq_uniqe = pdFrame['sFreq'].unique()
    print(f"sFreq_uniqe: {sFreq_uniqe}")

    pdF0 = pdFrame[pdFrame['sFreq'] == sFreq_uniqe[0]]
    pdF1 = pdFrame[pdFrame['sFreq'] == sFreq_uniqe[1]]
    pdF2 = pdFrame[pdFrame['sFreq'] == sFreq_uniqe[2]]

    pdF0_real = pdF0['obsHs(A/m)real'].values
    pdF0_imag = pdF0['obsHs(A/m)imag'].values
    pdF0_xArr = pdF0['IE_XMax'].values

    pdF1_real = pdF1['obsHs(A/m)real'].values
    pdF1_imag = pdF1['obsHs(A/m)imag'].values
    pdF1_xArr = pdF1['IE_XMax'].values

    pdF2_real = pdF2['obsHs(A/m)real'].values
    pdF2_imag = pdF2['obsHs(A/m)imag'].values
    pdF2_xArr = pdF2['IE_XMax'].values

    #用empymod计算一些参考值出来
    mu0 = 4*np.pi*1e-7
    Hs_empy = empymod.bipole(src=[0, 0, -50, 0,90], rec=[10, 0, -50,0,90],depth=[0], res=[1e20, 100], freqtime=[100, 1000, 10000], signal=None, aniso=[1,1], epermH=[0,1], epermV=[0,1], mpermH=[1,1], mpermV=[1,1], msrc='b', mrec=True, strength=1.0, verb=0, ab=66)
    Hp = empymod.bipole(src=[0, 0, -50, 0,90], rec=[10, 0, -50,0,90],depth=[0], res=[1e20, 1e20], freqtime=[100, 1000, 10000], signal=None, aniso=[1,1], epermH=[0,0], epermV=[0,0], mpermH=[1,1], mpermV=[1,1], msrc='b', mrec=True, strength=1.0, verb=0, ab=66)
    Gmm100 = GeeAndGmm(sLoc=[0, 0, -50], rLoc=[10, 0, -50], freq=100, moment=1, isMSrc=True)
    Gmm1000= GeeAndGmm(sLoc=[0, 0, -50], rLoc=[10, 0, -50], freq=1000, moment=1, isMSrc=True)
    Gmm10000= GeeAndGmm(sLoc=[0, 0, -50], rLoc=[10, 0, -50], freq=10000, moment=1, isMSrc=True)
    print(f"Gmm100.shape:\n\t{Gmm100.shape}")
    sDir = np.array([0, 0, 1])
    Hp1 = np.array([
        (Gmm100@sDir)[2],
        (Gmm1000@sDir)[2],
        (Gmm10000@sDir)[2],
    ])
    Hs_empy = Hs_empy-Hp
    print(f"Hp:\n\t{Hp.real}")
    print(f"Hp1:\n\t{Hp1.real}")
    print(f"Hs_empy:\n\t{Hs_empy.real}")
    print(f"Hs_IE:\n\t{[pdF0_real[-1], pdF1_real[-1], pdF2_real[-1]]}")
    print(f"Hs_IE:\n\t{[pdF0_imag[-1], pdF1_imag[-1], pdF2_imag[-1]]}")

    #计算出地下某一个点的二次电场分布情况
    loc = np.array([50, 50, 50])
    Es_empy = empymod.bipole(src=[0, 0, -50, 0, 90], rec=[50, 50, 50, 0, 0], depth=[0], res=[1e20, 100], freqtime=[ 1000], signal=None, aniso=[1,1], epermH=[0,1], epermV=[0,1], mpermH=[1,1], mpermV=[1,1], msrc='b', mrec=False, strength=1.0, verb=0)
    Ep2     = empymod.bipole(src=[0, 0, -50, 0, 90], rec=[50, 50, 50, 0, 0], depth=[0], res=[1e20, 1e20], freqtime=[ 1000, ], signal=None, aniso=[1,1], epermH=[0,0], epermV=[0,0], mpermH=[1,1], mpermV=[1,1], msrc='b', mrec=False, strength=1.0, verb=0)
    Gme     = GmeAndGem(sLoc=[0, 0, -50], rLoc=[50, 50, 50], sigma=1e-6, freq=1000, moment=1, isMSrc='b')
    aimDir  = np.array([1.0, 0.0, 0.0])
    aimDir  /= np.linalg.norm(aimDir)
    EpGreen = aimDir.T@Gme@sDir
    print(f"地下一次场:{EpGreen} V.S. {Ep2}")
    print(f"Es_empy地下:\n\t{(Es_empy-Ep2).real}, {(Es_empy-Ep2).imag}")

    string = f"""
[2026-08-18 03:44:34.301] [trac] [39312]  计算地下某个点的二次场看看有没有算对:freq:1000,loc  :[50, 50, 50], dir:[1, 0, 0]
[2026-08-18 03:44:34.301] [trac] [39312]  计算地下某个点的二次场看看有没有算对:Es  :[2.998955316152507e-09],[-1.052178472977683e-09]
[2026-08-18 03:44:34.301] [trac] [39312]  计算地下某个点的一次场看看有没有算对:Ep  :[9.64063892250367e-17],[1.6583461050079816e-08]
[2026-08-18 03:44:34.301] [trac] [39312]  计算地下某个点的一次场看看有没有算对:Ep(Ge):[9.640639162677006e-17],[1.710072073891771e-08]

[2026-08-18 03:28:36.599] [trac] [37904]  计算地下某个点的二次场看看有没有算对:freq:1000,loc  :[50, 50, 50], dir:[1, 0, 0]
[2026-08-18 03:28:36.599] [trac] [37904]  计算地下某个点的二次场看看有没有算对:Es  :[2.3379093338491073e-10],[-1.9546618691629526e-09]
[2026-08-18 03:28:36.599] [trac] [37904]  计算地下某个点的一次场看看有没有算对:Ep  :[3.6115104734591106e-08],[-1.137251040470415e-22]
[2026-08-18 03:28:36.599] [trac] [37904]  计算地下某个点的一次场看看有没有算对:Ep(Ge):[9.640639162677006e-17],[1.710072073891771e-08]
"""
    # print(f"string:\n\t{string}")
    # # exit()
    fig, axs = plt.subplots(1, 2, figsize=(7, 3), 
                            dpi=150, gridspec_kw={'width_ratios': [1, 1], 'wspace': 0.3})
    fig.subplots_adjust(left=0.1, bottom=0.1, right=0.98, top=0.9, wspace=0.1, hspace=0.01)
    with plt.style.context(['science', 'no-latex']):
        axs[0].semilogy(pdF0_xArr, pdF0_real, color='#0D47A1', marker='o', linestyle='-', markersize=4, lw=1.3, markevery=1, markerfacecolor='none', markeredgewidth=1.0, label=f'f={sFreq_uniqe[0]} Hz')
        axs[0].semilogy(pdF1_xArr, pdF1_real, color='#117A65', marker='s', markersize=4, lw=1.3, markevery=1, markerfacecolor='none', markeredgewidth=1.0, label=f'f={sFreq_uniqe[1]} Hz')
        axs[0].semilogy(pdF2_xArr, pdF2_real, color='#B71C1C', marker='D', linestyle='-', markersize=4, lw=1.3, markevery=1, markerfacecolor='none', markeredgewidth=1.0, label=f'f={sFreq_uniqe[2]} Hz')

        axs[1].plot(pdF0_xArr, 100*pdF0_real/np.abs(Hs_empy[0].real), color='#0D47A1', marker='o', linestyle='-', markersize=4, lw=1.3, markevery=1, markerfacecolor='none', markeredgewidth=1.0)
        axs[1].plot(pdF1_xArr, 100*pdF1_real/np.abs(Hs_empy[1].real), color='#117A65', marker='s', linestyle='-', markersize=4, lw=1.3, markevery=1, markerfacecolor='none', markeredgewidth=1.0)
        axs[1].plot(pdF2_xArr, 100*pdF2_real/np.abs(Hs_empy[2].real), color='#B71C1C',  marker='D', linestyle='-', markersize=4, lw=1.3, markevery=1, markerfacecolor='none', markeredgewidth=1.0)

        axs[0].hlines(np.abs(Hs_empy[0].real), -100,2000, colors='k', linestyles='-', linewidth=1.)
        axs[0].hlines(np.abs(Hs_empy[2].real), -100,2000, colors='k', linestyles='-', linewidth=1.)
        axs[0].hlines(np.abs(Hs_empy[1].real), -100,2000, colors='k', linestyles='-', linewidth=1., label='Analysis result')
        axs[1].hlines(90, -100,2000, colors='k', linestyles='--', linewidth=1.5,label=f'90% (Footprint)')
        axs[1].hlines(95, -100,2000, colors='k', linestyles=':', linewidth=1.5,label=f'95%')

    axs[0].set_ylim([1e-12, 1e-7])
    axs[0].set_xlim([50,1000])
    axs[0].set_xlabel('Half-width (m)',fontsize=12, fontfamily='Times New Roman')
    axs[0].set_ylabel('Hs (A/m)', fontsize=12, fontfamily='Times New Roman')
    axs[0].grid(True, which='both', linestyle='--', linewidth=0.2,alpha=0.5)

    axs[1].set_xlim([50,1000])
    axs[1].set_xlabel('Half-width (m)',fontsize=12, fontfamily='Times New Roman')
    axs[1].set_ylabel('Relative proportion (%) ', fontsize=12, fontfamily='Times New Roman')
    axs[1].grid(True, which='both', linestyle='--', linewidth=0.2,alpha=0.5)
    # 两个子图的标签合并显示在子图2的图例中（频率标签沿用子图1的，避免重复）
    handles0, labels0 = axs[0].get_legend_handles_labels()
    handles1, labels1 = axs[1].get_legend_handles_labels()

    handls_forax0 = handles0[:-1]
    labels_forax0 = labels0[:-1]
    handles_forax1 = [handles0[-1]] + handles1
    labels_forax1 = [labels0[-1]] + labels1

    axs[0].legend(handls_forax0, labels_forax0, fontsize=12, loc='best', frameon=False)
    axs[1].legend(handles_forax1, labels_forax1, fontsize=12, loc='best', frameon=False)

    axs[0].text(0.02, 0.98, "(a)", transform=axs[0].transAxes, fontsize=12, fontfamily='Times New Roman', va='top', ha='left')
    axs[1].text(0.02, 0.98, "(b)", transform=axs[1].transAxes, fontsize=12, fontfamily='Times New Roman', va='top', ha='left')
    plt.show()

    # pyPath   = os.path.dirname(os.path.abspath(__file__))
    # projDir  = os.path.dirname(pyPath)
    # savePath = os.path.join(projDir,'images')
    # pngPath  = os.path.join(savePath,'png/chapter4_积分区域大小.png')
    # pdfPath  = os.path.join(savePath,'pdf/chapter4_积分区域大小.pdf')
    # fig.savefig(pngPath, transparent=True,  dpi=1200, bbox_inches='tight')
    # fig.savefig(pdfPath, transparent=True,  dpi=1200, bbox_inches='tight')
    # print(f"{__file__} 运行结束:\n\t保存到{pngPath}")
    # print(f"\t保存到{pdfPath}")