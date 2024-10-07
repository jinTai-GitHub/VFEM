from tkinter import font
import matplotlib.pyplot as plt
plt.rc('font', family='Times New Roman')
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
import pandas as pd

if __name__ == '__main__':
    figureFileName1 = "E:/Documents/Auther_JintaiPhD/code/VFEM/tests/outs/test_Octree_obj001.png"
    data = pd.read_csv('E:/Documents/Auther_JintaiPhD/code/VFEM/tests/outs/obj001.csv')
    xCoord = data['x']
    yCoord_Real = data['real(Hz)(ppm)'].to_numpy()
    yCoord_Imag = data['imag(Hz)(ppm)'].to_numpy()
    fig = plt.figure(figsize=(6,4),dpi=600)
    ax1 = fig.add_subplot(111)
    plt.rcParams['font.sans-serif']=['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    #字体字体大小参数，要引用才有用
    fontLegend = {'family' : 'Times New Roman','weight' : 'normal','size'   : 14}# xy 轴
    fontLabel = {'family' : 'Times New Roman','weight' : 'normal','size'   : 14}# xy label 字体
    marksList10 =['^-', 'v-','*-', 'o-','x-','+-', 's-', '>-','<-', 'D-']
    #1坐标轴刻度字体.他参数颜色设置
    y1_label = ax1.get_yticklabels() 
    [y1_label_temp.set_fontname('Times New Roman') for y1_label_temp in y1_label]
    ax1.tick_params(axis='y',
                    labelsize=10, # y轴字体大小设置
                    color='k',    # y轴标签颜色设置  
                    labelcolor='k', # y轴字体颜色设置
                    direction='in' # y轴标签方向设置
                    )
    x1_label = ax1.get_xticklabels() 
    [x1_label_temp.set_fontname('Times New Roman') for x1_label_temp in x1_label]
    ax1.tick_params(axis='x',
                    labelsize=10, # x轴字体大小设置
                    color='k',    # x轴标签颜色设置  
                    labelcolor='k', # x轴字体颜色设置
                    direction='in' # x轴标签方向设置
                    )
    ##############################################

    ax1.plot(xCoord,  yCoord_Real, 'k-',marker='|', label='Real(Hsz)')
    ax1.plot(xCoord,  yCoord_Imag, 'k--',marker='|', label='Imag(Hsz)')
    ax1.legend(frameon=False)
    ax1.set_xlabel(r'X(m)',fontdict=fontLegend)
    ax1.set_ylabel("Hsz(ppm)",fontdict=fontLabel)
    ax1.grid() 
    # ax1.set_ylim([30,420])
    # plt.show()
    plt.savefig(figureFileName1,bbox_inches = 'tight')
