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

    curPath = os.path.abspath(os.path.dirname(__file__))
    filesInDir = os.listdir(curPath)

    outPutDir = os.path.join(curPath, 'figures')
    if not os.path.exists(outPutDir):
        os.makedirs(outPutDir)
    
    obsDataFile = os.path.join(curPath, 'obsData.csv')
    reconstructFilePrefix = 'reConstructData_'
    constructfiles = [os.path.join(curPath, f) for f in filesInDir if f.startswith(reconstructFilePrefix)]
    
    # 读取文件，跳过前几行然后读取到csv
    # 设置输入输出文件路径 start
    if len(constructfiles) == 0:
        print("No construct files found")
        usedConstructfile = None
    else:
        usedConstructfile = constructfiles[-1]
        print(f"constructfiles:{usedConstructfile}")
    config = [(obsDataFile, os.path.join(outPutDir,'obsDataFig')),
              (usedConstructfile, os.path.join(outPutDir, 'reConstructDataFig'))]
    
    usedKey = 'imag' #['real','imag','abs','angle']
    if usedConstructfile is not None:
        analysisData(obsDataFile, usedConstructfile)
        plotFile, outFigPrefix = config[1]
        oriFile, oriFigPrefix = config[0]
    else:
        plotFile, outFigPrefix = config[0]
        oriFile, oriFigPrefix = config[0]
    print(f"使用的原始数据文件： {oriFile}, \n使用的重构数据文件：{plotFile}")
    print(f"plotFile:{plotFile}, fieldView:{usedKey}")
    obsDataFrame, freqNum, LocNum, isContainField = readSimulationObsData(plotFile)
    totalFieldName = ['Ex', 'Ey', 'Ez', 'Hx', 'Hy', 'Hz']
    containFields_indices = [i for i in range(len(isContainField)) if isContainField[i] == 1]
    print(f"containFields:{[totalFieldName[i] for i in containFields_indices]}")
    freqs = [ obsDataFrame['freq'][i*LocNum] for i in range(freqNum)]
    obsLocs = obsDataFrame[['locx','locy','locz']][:LocNum].values
    obsDatas_real_imag = obsDataFrame.iloc[:, 4:]
    print(f"obsDatas_real_imag:{obsDatas_real_imag.shape}")
    obsDatas = obsDatas_real_imag.iloc[:, ::2].values + 1j*obsDatas_real_imag.iloc[:,1::2].values
    obsDatas = obsDatas.reshape(freqNum, LocNum, len(containFields_indices))

    oriDataFrame, _, _, _ = readSimulationObsData(oriFile)
    oriData = obsDataFrame.iloc[:, 4::2].values+1j*obsDataFrame.iloc[:, 5::2].values
    oriData = oriData.reshape(freqNum, LocNum, len(containFields_indices))
    sigmaData = 100.0/oriData
    
    # 绘制数据
    dataGroup = [oriData, obsDatas]
    infos=[f"data from {oriFile}...", f"data from {plotFile}..."]
    outPrefixs=[oriFigPrefix,outFigPrefix]
    plt.style.use('_mpl-gallery-nogrid')
    for idData, plotData in enumerate(dataGroup):
        print(f"{infos[idData]}")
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
                fig.savefig(f"{used_outPrefix}_{usedKey}_{totalFieldName[field]}_{freq}Hz.png", dpi=300, bbox_inches='tight')
                print(f"save to {used_outPrefix}_{usedKey}_{totalFieldName[field]}_{freq}Hz.png")
