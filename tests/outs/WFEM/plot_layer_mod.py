import numpy as np
import pandas as pd
import sys, os
import matplotlib as mpl
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import empymod
import tqdm
def readWFEMObsData(filename):
    # 打开文件
    with open(filename, 'r') as f:
        # 读取文件内容
        lines = f.readlines()
        # 获取基本的信息，从第二行
        baseInfo = lines[1].split(',')
        freqsNum = int(baseInfo[0])
        locNum = int(baseInfo[1])
        isContainE = [int(baseInfo[i]) for i in range(2, 5)]
        isContainH = [int(baseInfo[i]) for i in range(5, 8)]
        print(f"freqsNum: {freqsNum}, locNum: {locNum}, isContainE: {isContainE}, isContainH: {isContainH}")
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
    return df,(freqsNum, locNum, isContainE, isContainH)



if __name__ == '__main__':
    # read data
    cwd = os.path.dirname(os.path.abspath(__file__))
    dataFile = os.path.join(cwd, 'obsData.csv')
    df,(freqsNum, locNum, isContainE, isContainH) = readWFEMObsData(dataFile)
    EandH = np.array(isContainE + isContainH, dtype=np.int32)
    # python E:\code_jintai\VFEM\src\evalWFEM_primaryField.py -locFile E:\code_jintai\VFEM\tests\outs\WFEM\primaryFields_LayerMod01_write.csv -freq 1.0 -depth 0 1000 1500 -res 1e20 100 10 100 -src -500 500 -3000 -3000 0 0 1
    src = [-0.5 , 0.5, 0, 0 , 968.5, 968.5]
    mom_src = 100.0
    freq = 0.5
    depth = [0, 1024, 1408, 1536]
    res = [1e6, 0.30303, 1.0, 100, 1.0]
    resBg = [1e6, 0.30303, 1.0, 1.0, 1.0]
    anistropy = [1,1,1,1,1]
# python E:\code_jintai\VFEM\src\evalWFEM_primaryField.py -locFile E:\code_jintai\VFEM\tests\outs\WFEM\primaryFields_LayerMod01_write.csv -freq 0.5 -depth 0 1000 1400 1500 -res 1e6 0.30303 1.0 1.0 1.0 -src -0.5 0.5 0 0 950 950 100
    totalField_empy = np.zeros((df.shape[0], EandH.sum()), dtype=np.complex128)
    primaryField = np.zeros((df.shape[0], EandH.sum()), dtype=np.complex128)
    secondaryField_empy = np.zeros((df.shape[0], EandH.sum()), dtype=np.complex128)
    secondaryField_vfem = np.zeros((df.shape[0], EandH.sum()), dtype=np.complex128)
    secondaryField_vfem_ReAndIm = df.iloc[:, 4:].values.astype(np.float64)
    secondaryField_vfem = secondaryField_vfem_ReAndIm[:, ::2] + 1j * secondaryField_vfem_ReAndIm[:, 1::2]
    print(f"secondaryField_vfem.shape: {secondaryField_vfem.shape}")
    print(f"semiAna_empy.shape: {totalField_empy.shape}")
    evalCol=0
    recs_mrec_azimuth_dip = [
        (r'E$_x$(V/m)', 'Ex'    ,False, 0, 0),
        (r'E$_y$(V/m)', 'Ey'    ,False, 90, 0),
        (r'E$_z$(V/m)', 'Ez'    ,False, 0, 90),
        (r'H$_x$(A/m)', 'Hx'    ,True, 0, 0),
        (r'H$_y$(A/m)', 'Hy'    ,True, 90, 0),
        (r'H$_z$(A/m)', 'Hz'    ,True, 0, 90),
    ]
    rec_Y_loc = [-50, -50, -50, -50, -50, -50]
    # rec_Y_loc = [0, 0, 0, 0, 0, 0]

    for idEH, isEH in enumerate(tqdm.tqdm(EandH)):
        if isEH == 1:
            (_,_, mrec, azimuth, dip) = recs_mrec_azimuth_dip[idEH]
            for i in range(df.shape[0]):
                rec = [df.iloc[i, 1], df.iloc[i, 2], df.iloc[i, 3], azimuth, dip]
                # rec[1] = -50
                inpdat = {
                    'src': src,
                    'rec': rec,
                    'res': resBg,
                    'depth': depth,
                    'freqtime': freq,
                    'aniso': anistropy,
                    'verb': 0,
                    'msrc': False,
                    'mrec': mrec,
                    'strength': mom_src,
                }
                primaryField[i, evalCol] = empymod.bipole(**inpdat)
                inpdat['res'] = res
                totalField_empy[i, evalCol] = empymod.bipole(**inpdat)
                secondaryField_empy[i, evalCol] = totalField_empy[i, evalCol] - primaryField[i, evalCol]
            evalCol += 1
    figNum = EandH.sum()
    plotX = df.iloc[:, 1].values
    plotCol = 0
    for idEH, isEH in enumerate(tqdm.tqdm(EandH)):
        if isEH != 1:
            continue
        fig, ax = plt.subplots(1, 1, figsize=(6, 2), dpi=600)
        yLabel, figName, _, _,_ = recs_mrec_azimuth_dip[idEH]
        saveFigName = os.path.join(cwd, f'layerMod_{figName}.png')
        ax.plot(plotX, np.real(secondaryField_vfem[:, plotCol]), 'k', label='VFEM(Re)')
        ax.plot(plotX, np.imag(secondaryField_vfem[:, plotCol]), 'k--', label='VFEM(Im)')
        ax.scatter(plotX, np.real(secondaryField_empy[:, plotCol]),s=5, c='none',marker='o',edgecolors='r', label='Analystic(Re)')
        ax.scatter(plotX, np.imag(secondaryField_empy[:, plotCol]),s=5, c='none',marker='o',edgecolors='g', label='Analystic(Im)')
        # ax.plot(plotX, -1+np.real(secondaryField_empy[:, plotCol])/np.real(secondaryField_vfem[:, plotCol]), 'ro-', label='Analystic(Re)')
        # ax.plot(plotX, -1+np.imag(secondaryField_empy[:, plotCol])/np.imag(secondaryField_vfem[:, plotCol]), 'go-', label='Analystic(Im)')
        ax.set_xlabel('X(m)')
        ax.set_ylabel(yLabel)
        ax.legend(frameon=False)
        plt.savefig(saveFigName, dpi=600, bbox_inches='tight')
        print(f"save {saveFigName}")
        plotCol += 1