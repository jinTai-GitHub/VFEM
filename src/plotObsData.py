import numpy as np
import pandas as pd
import sys, os
import matplotlib as mpl
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
plt.rc('font', family='Times New Roman')
from argparse import ArgumentParser

def readSimulationObsData(filename):
    # 打开文件
    with open(filename, 'r') as f:
        # 读取文件内容
        lines = f.readlines()
        # 获取基本的信息，从第二行
        baseInfo = lines[1].split(',')
        sourceNum = int(baseInfo[0]) # 转换为整数
        freqsNum = int(baseInfo[1])
        rowsNum = int(baseInfo[2])
        colsNum = int(baseInfo[3])
        print(f"sourceNum: {sourceNum}, freqsNum: {freqsNum}, rowsNum: {rowsNum}, colsNum: {colsNum}")
        # 创建一个空的pd列表来存储数据
        header = lines[2].split(',')
        header[-1] = header[-1].split('\n')[0]
        data = []
        # 读取数据
        for line in lines[3:]:
            data.append(line.split(','))
        # 将数据转换为numpy数组
        data = np.array(data, dtype=np.float64)
        # 将数据转换为pd数据框
        df = pd.DataFrame(data, columns=header)
    return df,(sourceNum, freqsNum, rowsNum, colsNum)
def extractObsData(dataFrame, sourceNum, freqsNum, rowsNum, colsNum):
    target=["obsHs(A/m)real","obsHs(A/m)imag"]
    HpPPM =["Hsz(PPM)real","Hsz(PPM)imag"]
    outData = np.zeros((freqsNum, sourceNum), dtype=np.complex128)
    for idFreq in range(freqsNum):
        freqDataFrame = dataFrame[dataFrame['idFreq'] == idFreq]
        print(f"freqDataFrame shape: {freqDataFrame.shape}")
        # outData[idFreq] = freqDataFrame[HpPPM[0]].values + 1j*freqDataFrame[HpPPM[1]].values
        outData[idFreq] = freqDataFrame[target[0]].values + 1j*freqDataFrame[target[1]].values
    return outData
if __name__ == "__main__":
    # Read the data
    src_dir = os.path.dirname(os.path.abspath(__file__))
    proj_dir = os.path.dirname(src_dir)
    obsData_default = os.path.join(proj_dir, "tests", "outs", "AEM", "obj002_multi_obsData.csv")
    obsData_recon = os.path.join(proj_dir, "tests", "outs", "AEM", "reConstructedData", "reconData_010.csv")
    saveFile_default = os.path.join(proj_dir, "tests", "outs", "AEM", "obj002_multi_obsData.png")
    parser = ArgumentParser(description="Plot the observation data")
    parser.add_argument('--plot', action='store_true', help='plot the data')
    parser.add_argument('--filename', type=str, default=obsData_default, help='the filename of the data')
    parser.add_argument('--saveFile',type=str, default=saveFile_default, help='save file name')
    parser.add_argument('--plotContrast', action='store_true', help='plot the compared data')
    parser.add_argument('--filenameContrast', type=str, default=obsData_recon, help='the filename of the data')
    args = parser.parse_args()
    #解析参数
    filename = args.filename
    saveFile = args.saveFile
    save_obsDataFile = args.saveFile.replace('.png', '_obs.png')
    fileContrast = args.filenameContrast
    plotContrast = args.plotContrast
    print(f"filename    : {filename}")
    print(f"saveFile    : {saveFile}")
    print(f"fileContrast: {fileContrast}")
    print(f"plotContrast: {plotContrast}")


    dataFrame, (sourceNum, freqsNum, rowsNum, colsNum) = readSimulationObsData(filename)
    dataFrameContrast, (sourceNumC, freqsNumC, rowsNumC, colsNumC) = readSimulationObsData(fileContrast)
    obsData = extractObsData(dataFrame, sourceNum, freqsNum, rowsNum, colsNum)
    obsDataContrast = extractObsData(dataFrameContrast, sourceNumC, freqsNumC, rowsNumC, colsNumC)
    print(f"obsData shape: {obsData.shape}")
    xSize = 21
    ySize = 21
    gridData = obsData.reshape((freqsNum, xSize, ySize))
    print(f"gridData shape: {gridData.shape}")
    # plot the data

    # arrayOriData = np.concatenate([gridData.flatten().real, gridData.flatten().imag])
    # arrayContrastData = np.concatenate([gridDataContrast.flatten().real, gridDataContrast.flatten().imag])
    # weights = 100/ np.abs(arrayOriData)
    # RMS = np.linalg.norm(weights*(arrayOriData - arrayContrastData)) / arrayOriData.size
    # remainErr = weights*(arrayOriData - arrayContrastData)
    # print(f"RMS: {RMS}")
    # print((weights*arrayOriData)[0:10])
    # print((weights*arrayContrastData)[0:10])
    # print((weights*(arrayOriData-arrayContrastData))[0:10])
    # print(f"maxErr: {np.max(remainErr)}")
    # print(f"minErr: {np.min(remainErr)}")
    # print(f"mean: {np.mean(remainErr)}")
    # print(f"stdErr: {np.std(remainErr)}")
    # print(f"normErr: {np.sqrt(np.sum(remainErr*remainErr))}")
    # print(f"RMS_me: {np.sum(remainErr*remainErr)/remainErr.size}")
    # oneErr = np.ones_like(remainErr)
    # print(np.sum(oneErr*oneErr)/oneErr.size)

    if True:
        # plt.figure()
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7, 3), num='obsData', sharex=True, sharey=True)
        fig.set_dpi(300)
        fig.subplots_adjust(right=0.9, hspace=0.3, wspace=0.3)
        # 调整子图之间的间距
        coutourLevel=50
        cmap = cm.get_cmap('RdBu_r',coutourLevel)
        newCmap = cmap(np.linspace(0,1,256))#色标分片
        cmap = mcolors.ListedColormap(newCmap[5:250])#截取(去掉太红太蓝的)
        xArr = np.linspace(-2000,2000,xSize)
        yArr = np.linspace(-2000,2000,ySize)
        xGrid,yGrid = np.meshgrid(xArr, yArr)
        xGridArr = xGrid.flatten()
        yGridArr = yGrid.flatten()
        plotFreqID = 0
        plotVal1 = np.real(gridData[plotFreqID, :, :])
        plotVal2 = np.imag(gridData[plotFreqID, :, :])
        im1 = ax1.contourf(xArr, yArr, plotVal1, cmap=cmap, levels=coutourLevel)
        im2 = ax2.contourf(xArr, yArr, plotVal2, cmap=cmap, levels=coutourLevel)
        ax1.plot(xGridArr, yGridArr, 'o', markersize=1, color='grey')
        ax2.plot(xGridArr, yGridArr, 'o', markersize=1, color='grey')
        ax1.set_title("Hs real")
        ax2.set_title("Hs imag")
        fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
        fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
        save_obsDataFile = save_obsDataFile.replace('.png', f'_freq{plotFreqID}.png')
        # plt.show()
        fig.savefig(save_obsDataFile, dpi=300)

    if False:
        gridDataContrast = obsDataContrast.reshape((freqsNum, xSize, ySize))
        # plt.figure()
        fig, ((ax1, ax2),(ax3, ax4), (ax5, ax6)) = plt.subplots(3, 2, figsize=(7, 10), num='obsData', sharex=True, sharey=True,                                        # constrained_layout=False,
                                        )
        fig.set_dpi(300)
        fig.subplots_adjust(right=0.9, hspace=0.3, wspace=0.3)
        # 调整子图之间的间距
        coutourLevel=50
        cmap = cm.get_cmap('RdBu_r',coutourLevel)
        newCmap = cmap(np.linspace(0,1,256))#色标分片
        cmap = mcolors.ListedColormap(newCmap[5:250])#截取(去掉太红太蓝的)
        xArr = np.linspace(-200,200,xSize)
        yArr = np.linspace(-200,200,ySize)
        xGrid,yGrid = np.meshgrid(xArr, yArr)
        xGridArr = xGrid.flatten()
        yGridArr = yGrid.flatten()
        plotFreqID = 0
        plotVal1 = np.real(gridData[plotFreqID, :, :])
        plotVal2 = np.imag(gridData[plotFreqID, :, :])
        plotVal3 = np.real(gridDataContrast[plotFreqID, :, :])
        plotVal4 = np.imag(gridDataContrast[plotFreqID, :, :])
        plotVal5 = np.abs(plotVal1/(plotVal3+1e-10*np.max(plotVal3))-1)*100
        plotVal6 = np.abs(plotVal2/(plotVal4+1e-10*np.max(plotVal4))-1)*100
        # ax1.tripcolor(x, y, vDict[usedKey], cmap='jet')

        im1 = ax1.contourf(xArr, yArr, plotVal1, cmap=cmap, levels=coutourLevel)
        im2 = ax2.contourf(xArr, yArr, plotVal2, cmap=cmap, levels=coutourLevel)
        im3 = ax3.contourf(xArr, yArr, plotVal3, cmap=cmap, levels=coutourLevel)
        im4 = ax4.contourf(xArr, yArr, plotVal4, cmap=cmap, levels=coutourLevel)
        im5 = ax5.contourf(xArr, yArr, plotVal5, cmap=cmap, levels=coutourLevel)
        im6 = ax6.contourf(xArr, yArr, plotVal6, cmap=cmap, levels=coutourLevel)

        ax1.plot(xGridArr, yGridArr, 'o', markersize=1, color='grey')
        ax2.plot(xGridArr, yGridArr, 'o', markersize=1, color='grey')
        ax1.set_title("Hs real")
        ax2.set_title("Hs imag")
        ax3.set_title("Hs_compare real")
        ax4.set_title("Hs_compare imag")
        ax5.set_title("Hs real/Hs_compare real (%)")
        ax6.set_title("Hs imag/Hs_compare imag (%)")
        fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
        fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
        fig.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04)
        fig.colorbar(im4, ax=ax4, fraction=0.046, pad=0.04)
        fig.colorbar(im5, ax=ax5, fraction=0.046, pad=0.04)
        fig.colorbar(im6, ax=ax6, fraction=0.046, pad=0.04)
        fig.savefig(saveFile, dpi=300)
        plt.show()
    # else:
        # fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7, 3), num='obsData', sharex=True, sharey=True,
        #                                 # constrained_layout=False,
        #                                 )
        # fig.set_dpi(300)
        # fig.subplots_adjust(right=0.9)
        # skipLen=5
        # coutourLevel=100
        # cmap = cm.get_cmap('RdBu_r',coutourLevel)
        # newCmap = cmap(np.linspace(0,1,256))#色标分片
        # cmap = mcolors.ListedColormap(newCmap[5:250])#截取(去掉太红太蓝的)
        # xArr = np.linspace(-200,200,xSize)
        # yArr = np.linspace(-200,200,ySize)
        # plotVal1 = np.real(gridData[0, :, :])
        # plotVal2 = np.imag(gridData[0, :, :])
        # im1 = ax1.contourf(xArr, yArr, plotVal1, cmap=cmap, levels=coutourLevel)
        # im2 = ax2.contourf(xArr, yArr, plotVal2, cmap=cmap, levels=coutourLevel)
        # fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
        # fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
        # fig.savefig(saveFile, dpi=300)