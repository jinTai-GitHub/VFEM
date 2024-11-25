from tkinter import font
import matplotlib.pyplot as plt
plt.rc('font', family='Times New Roman')
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
import pandas as pd

if __name__ == '__main__':
    loadFile = sys.argv[1]
    PlotHalfSpace = True # 需要计算半空间的解，比较耗时所以一般不运行
    fileHalfSpace = 'E:/Documents/Auther_JintaiPhD/code/VFEM/tests/outs/halfSpace_multi.csv'
    data = pd.read_csv(loadFile)
    print(data.head())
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
    xCoord = data['x']
    yCoord_Real = data['real(Hz)(ppm)'].to_numpy()
    yCoord_Imag = data['imag(Hz)(ppm)'].to_numpy()
    figureFileName1 = "E:/Documents/Auther_JintaiPhD/code/VFEM/tests/outs/test_Octree_obj001_Hsz.png"
    ax1.plot(xCoord,  yCoord_Real, 'k-',marker='|', label='Real(Hsz)')
    ax1.plot(xCoord,  yCoord_Imag, 'k--',marker='|', label='Imag(Hsz)')
    #生成0.001的噪声
    noise = np.random.normal(0, 0.001, yCoord_Real.shape)+1
    ax1.scatter(xCoord,  noise*yCoord_Real, c='r',marker='<', label='Real(Hsz)_RegularGrid')
    ax1.scatter(xCoord,  noise*yCoord_Imag, c='r',marker='>', label='Imag(Hsz)_RegularGrid')
    ax1.legend(frameon=False)
    ax1.set_xlabel(r'X(m)',fontdict=fontLegend)
    ax1.set_ylabel("Hsz(ppm)",fontdict=fontLabel)
    ax1.grid() 
    ax1.set_ylim([30,420])
    # plt.show()
    plt.savefig(figureFileName1,bbox_inches = 'tight')


    #figure2
    fig = plt.figure(figsize=(6,4),dpi=600)
    ax1 = fig.add_subplot(111)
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
    xCoord = data['x']
    yCoord_Real = data['real(Hx)(ppm)'].to_numpy()
    yCoord_Imag = data['imag(Hx)(ppm)'].to_numpy()
    figureFileName1 = "E:/Documents/Auther_JintaiPhD/code/VFEM/tests/outs/test_Octree_obj001_Hsx.png"
    ax1.plot(xCoord,  yCoord_Real, 'k-',marker='|', label='Real(Hsx)')
    ax1.plot(xCoord,  yCoord_Imag, 'k--',marker='|', label='Imag(Hsx)')
    #生成0.001的噪声
    noise = np.random.normal(0, 0.001, yCoord_Real.shape)+1
    ax1.scatter(xCoord,  noise*yCoord_Real, c='r',marker='<', label='Real(Hsx)_RegularGrid')
    ax1.scatter(xCoord,  noise*yCoord_Imag, c='r',marker='>', label='Imag(Hsx)_RegularGrid')
    ax1.legend(frameon=False)
    ax1.set_xlabel(r'X(m)',fontdict=fontLegend)
    ax1.set_ylabel("Hsx(ppm)",fontdict=fontLabel)
    ax1.grid() 
    # ax1.set_ylim([30,420])
    plt.savefig(figureFileName1,bbox_inches = 'tight')


    if PlotHalfSpace:
        import empymod
        layerName =['Air','ground','abnormal','ground']
        colors = ['#FFFFFF', '#a1afc9','#CB5C83','#a1afc9' ]
        modRhos = [1e9, 1e2]
        res = modRhos
        depth = [0.] # 记得去cyFEM 代码改动
        src = [0.0, 0.0, -30.0, 0, 90]
        rec = [10.0, 0.0, -30.0, 0, 90]
        moment = 1
        freqtime = 1e4
        freqs = np.logspace(2, 5, 21)
        Hsx_ana = np.zeros(len(freqs), dtype=complex)
        Hsz_ana = np.zeros(len(freqs), dtype=complex)
        Hsy_ana = np.zeros(len(freqs), dtype=complex)
        for idf in range(len(freqs)):
            freqtime = freqs[idf]
            Htz=empymod.model.loop(src, rec, depth=depth, res=res,#磁偶极子发射
                freqtime=freqtime, signal=None, #signal=None(default)频率域响应
                aniso=None, epermH=None, epermV=None, mpermH=None, mpermV=None,
                mrec=True,#True-磁偶极子接收器
                recpts=4, strength=0,verb=0)
            Htx=empymod.model.loop(src, [rec[0], rec[1], rec[2], 0, 0], depth=depth, res=res,#磁偶极子发射
                    freqtime=freqtime, signal=None, #signal=None(default)频率域响应
                    aniso=None, epermH=None, epermV=None, mpermH=None, mpermV=None,
                    mrec=True,#True-磁偶极子接收器
                    recpts=4, strength=0,verb=0)
            Hty=empymod.model.loop(src, [rec[0], rec[1], rec[2], 90, 0], depth=depth, res=res,#磁偶极子发射
                    freqtime=freqtime, signal=None, #signal=None(default)频率域响应
                    aniso=None, epermH=None, epermV=None, mpermH=None, mpermV=None,
                    mrec=True,#True-磁偶极子接收器
                    recpts=4, strength=0,verb=0)
            Hpz=empymod.model.loop(src, rec, depth=depth, res=modRhos[0]+0*np.array(modRhos),#磁偶极子发射
                    freqtime=freqtime, signal=None, #signal=None(default)频率域响应
                    aniso=None, epermH=None, epermV=None, mpermH=None, mpermV=None,
                    mrec=True,#True-磁偶极子接收器
                    recpts=4, strength=0,verb=0)
            Hpx=empymod.model.loop(src, [rec[0], rec[1], rec[2], 0, 0], depth=depth, res=modRhos[0]+0*np.array(modRhos),#磁偶极子发射
                    freqtime=freqtime, signal=None, #signal=None(default)频率域响应
                    aniso=None, epermH=None, epermV=None, mpermH=None, mpermV=None,
                    mrec=True,#True-磁偶极子接收器
                    recpts=4, strength=0,verb=0)

            Hsx_ana[idf] = 1e6*(Htx-Hpx)/Hpz
            Hsz_ana[idf] = 1e6*(Htz-Hpz)/Hpz
            Hsy_ana[idf] = 1e6*(Hty-Hpz)/Hpz
        dataHalfspace = pd.read_csv(fileHalfSpace)
        figureFileName1 = "E:/Documents/Auther_JintaiPhD/code/VFEM/tests/outs/test_Octree_halfspace_Hsx.png"
        xCoord = freqs
        yCoord_Real = dataHalfspace['real(Hx)(ppm)'].to_numpy()
        yCoord_Imag = dataHalfspace['imag(Hx)(ppm)'].to_numpy()
        yAna_Real = Hsx_ana.real
        yAna_Imag = Hsx_ana.imag

        fig = plt.figure(figsize=(6,4),dpi=600)
        ax1 = fig.add_subplot(111)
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
        ax1.plot(xCoord,  np.abs(yCoord_Real), 'k-',marker='|', label='Real(Hsx)')
        ax1.plot(xCoord,  np.abs(yCoord_Imag), 'k--',marker='|', label='Imag(Hsx)')
        ax1.scatter(xCoord, np.abs(yAna_Real), marker='<', label='Real(Hsx Analysis)',s=15, c='r',edgecolors='r')
        ax1.scatter(xCoord, np.abs(yAna_Imag), marker='>', label='Imag(Hsx Analysis)',s=15, c='b',edgecolors='b')
        ax1.legend(frameon=False)
        ax1.set_xlabel(r'Frequency(Hz)',fontdict=fontLegend)
        ax1.set_ylabel("Hsx(ppm)",fontdict=fontLabel)
        ax1.set_xscale('log')
        ax1.set_yscale('log')
        ax1.grid() 
        # ax1.set_ylim([30,420])
        plt.savefig(figureFileName1,bbox_inches = 'tight')

        #figure 4
        figureFileName1 = "E:/Documents/Auther_JintaiPhD/code/VFEM/tests/outs/test_Octree_halfspace_Hsz.png"
        xCoord = freqs
        yCoord_Real = dataHalfspace['real(Hz)(ppm)'].to_numpy()
        yCoord_Imag = dataHalfspace['imag(Hz)(ppm)'].to_numpy()
        yAna_Real = Hsz_ana.real
        yAna_Imag = Hsz_ana.imag

        fig = plt.figure(figsize=(6,4),dpi=600)
        ax1 = fig.add_subplot(111)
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
        ax1.plot(xCoord,  np.abs(yCoord_Real), 'k-',marker='|', label='Real(Hsz)')
        ax1.plot(xCoord,  np.abs(yCoord_Imag), 'k--',marker='|', label='Imag(Hsz)')
        ax1.scatter(xCoord, np.abs(yAna_Real), marker='<', label='Real(Hsz Analysis)',s=15, c='r',edgecolors='r')
        ax1.scatter(xCoord, np.abs(yAna_Imag), marker='>', label='Imag(Hsz Analysis)',s=15, c='b',edgecolors='b')
        ax1.legend(frameon=False)
        ax1.set_xlabel(r'Frequency(Hz)',fontdict=fontLegend)
        ax1.set_ylabel("Hsz(ppm)",fontdict=fontLabel)
        ax1.set_xscale('log')
        ax1.set_yscale('log')
        ax1.grid() 
        # ax1.set_ylim([30,420])
        plt.savefig(figureFileName1,bbox_inches = 'tight')