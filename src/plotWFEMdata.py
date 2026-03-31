import numpy as np
import pandas as pd
import sys, os
import matplotlib as mpl
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import tqdm
plt.rc('font', family='Times New Roman')

def readSimulationObsData(filename):
    # 打开文件
    with open(filename, 'r') as f:
        # 读取文件内容
        lines = f.readlines()
        # 获取基本的信息，从第二行
        baseInfo = lines[1].split(',')
# freqNum,LocNum,isContainEx,isContainEy,isContainEz,isContainHx,isContainHy,isContainHz
# 2,961,1,1,0,0,0,0
        print(f"lines 1:{lines[1]}")
        print(f"baseInfo:{baseInfo}")
        freqNum = int(baseInfo[0])
        LocNum = int(baseInfo[1])
        isContainField = [int(i) for i in baseInfo[2:]]
        print(f"freqNum:{freqNum}, LocNum:{LocNum}, isContainField:{isContainField}")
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
    return df, freqNum, LocNum, isContainField
    # 设置输入输出文件路径 end

def analysisData(obsDataFile, reconsDataFile):
        obsDataFrame, freqNum, LocNum, isContainField = readSimulationObsData(obsDataFile)
        recDataFrame, freqNum, LocNum, isContainField = readSimulationObsData(reconsDataFile)
        freqs = [ obsDataFrame['freq'][i*LocNum] for i in range(freqNum)]
        obsLocs = obsDataFrame[['locx','locy','locz']][:LocNum].values
        obsDatas = obsDataFrame.iloc[:, 4:].values
        recDatas = recDataFrame.iloc[:, 4:].values
        obsDataVec = obsDatas.flatten()
        recDataVec = recDatas.flatten()
        resDataVec = recDataVec-obsDataVec
        Wy = 100.0/(np.abs(obsDataVec))
        obsNormalized = obsDataVec * Wy
        recNormalized = recDataVec * Wy
        resNormalized = resDataVec * Wy
        RMS = np.linalg.norm(resNormalized)/resNormalized.size
        print(f"RMS:{RMS}")

if __name__ == '__main__':
    from argparse import ArgumentParser
    parser = ArgumentParser(description="Plot the observation WFEM data")
    parser.add_argument('--filename', type=str, help='the filename of the data')
    parser.add_argument('--figname',type=str, help='save file name')
    parser.add_argument('--key', type=str, default="real", help='the key for the field to plot')
    args = parser.parse_args()
    #必须有两个输入
    if args.filename is None or args.figname is None:
        print("Please input the filename and figname")
        sys.exit(1)
    filename = args.filename
    figname = args.figname
    usedKey = args.key
    #限制只能是real, imag, abs, angle
    if usedKey not in ["real", "imag", "abs", "angle"]:
        print(f"The key must be one of real, imag, abs, angle, but got {usedKey}")
        sys.exit(1)
    #去掉输出文件后缀
    figname = os.path.splitext(figname)[0]

    inFileDir = os.path.dirname(os.path.abspath(filename))
    outPutDir = os.path.join(inFileDir, 'figures')
    if not os.path.exists(outPutDir):
        os.makedirs(outPutDir)
    print(f"读取文件：{filename}")
    obsDataFrame, freqNum, LocNum, isContainField = readSimulationObsData(filename)
    totalFieldName = ['Ex', 'Ey', 'Ez', 'Hx', 'Hy', 'Hz']
    containFields_indices = [i for i in range(len(isContainField)) if isContainField[i] == 1]
    print(f"包含哪些场:{[totalFieldName[i] for i in containFields_indices]}")
    freqs = [ obsDataFrame['freq'][i*LocNum] for i in range(freqNum)]
    print(f"有哪些频率:{freqs}")
    obsLocs = obsDataFrame[['locx','locy','locz']][:LocNum].values
    obsDatas_real_imag = obsDataFrame.iloc[:, 4:]
    print(f"原始数据形状:{obsDatas_real_imag.shape}")
    obsDatas = obsDatas_real_imag.iloc[:, ::2].values + 1j*obsDatas_real_imag.iloc[:,1::2].values
    obsDatas = obsDatas.reshape(freqNum, LocNum, len(containFields_indices))
    print(f"三维张量形状(频率数量，点数量，场数量): {obsDatas.shape}")
    print(f"绘制分量: {usedKey}")
    # oriDataFrame, _, _, _ = readSimulationObsData(oriFile)
    # oriData = obsDataFrame.iloc[:, 4::2].values+1j*obsDataFrame.iloc[:, 5::2].values
    # oriData = oriData.reshape(freqNum, LocNum, len(containFields_indices))
    # sigmaData = 100.0/oriData
    
    # 绘制数据
    dataGroup = [obsDatas]
    outPrefixs=[figname]
    plt.style.use('_mpl-gallery-nogrid')
    for idData, plotData in enumerate(dataGroup):
        used_outPrefix = outPrefixs[idData]
        for i, freq in enumerate(freqs):
            for idfield, field in enumerate(containFields_indices):
                x = obsLocs[:,0]
                y = obsLocs[:,1]
                vDict= {'real': plotData[i, :, idfield].real,#*np.abs(sigmaData[i, :, idfield].real),
                        'imag': plotData[i, :, idfield].imag,#*np.abs(sigmaData[i,:, idfield].imag),
                        'abs': np.abs(plotData[i, :, idfield]),#*np.abs(sigmaData[i,:, idfield]),
                        'angle': np.angle(plotData[i, :, idfield])}
                fig, ax = plt.subplots(figsize=(8, 6))
                ax.plot(x, y, 'o', markersize=1, color='grey')
                clb = ax.tripcolor(x, y, vDict[usedKey], cmap='jet')
                fig.colorbar(clb, ax=ax)
                ax.set_title(f"{usedKey} of {totalFieldName[field]} at {freq}Hz")
                ax.set_xlabel("x (m)")
                ax.set_ylabel("y (m)")
                ax.set_xlim((np.min(x), np.max(x)))
                ax.set_ylim((np.min(y), np.max(y)))
                savePath = os.path.join(outPutDir, f"{used_outPrefix}_{totalFieldName[field]}_{usedKey}_{freq:.0f}Hz.png")
                fig.savefig(savePath, dpi=300, bbox_inches='tight')
                print(f"保存文件至: {savePath}")
    
    print("绘制场值的差")
    # 绘制差值
    #无场源
    # 200,-450,0,0.11,8.6684e-08,-2.25334e-07
    # 200,450,0,0.11,-9.78517e-08,1.87634e-07

    # 200,-450,0,0.11,5.25708e-07,-1.0234e-06
    # 200,450,0,0.11,3.03008e-07,-6.60789e-07

    # d1 = 8.6684e-08-9.78517e-08
    # d2 = -2.25334e-07-1.87634e-07
    # d3 = 5.25708e-07-3.03008e-07
    # d4 = -1.0234e-06-6.60789e-07
    # print(f"差值: {(d1-d3)/d1}")
    # print(f"差值: {(d2-d4)/d2}")
