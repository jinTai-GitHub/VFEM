import pandas as pd
import numpy as np
import sys,os
import time
import matplotlib as mpl
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
plt.rc('font', family='Times New Roman')

def obsFigure(fig, ax1, xGrid, yGrid, vals, SubFigName):
    levelsN  =50
    cmap = cm.get_cmap('RdBu_r',levelsN)
    newCmap = cmap(np.linspace(0, 1, 256))#色标分片
    cmap = mcolors.ListedColormap(newCmap[10:240])#截取(去掉太红太蓝的)
    acf1 = ax1.contourf(xGrid, yGrid, vals, levels=levelsN, cmap=cmap,)#图
    clb =fig.colorbar(acf1, ax=ax1)
    clb.ax.set_title(r'OP (ppm)',fontdict={'fontsize': 10})
    ax1.set_xlabel(r"X(m)", labelpad = -1.)
    ax1.invert_yaxis()
    ax1.set_ylabel(r"$\phi$($\circ$)", labelpad = -1.)
    ax1.set_xlim([np.min(xGrid),np.max(xGrid)])

if __name__ == "__main__":
    # 判断是否有输入文件
    path = os.path.dirname(os.path.abspath(__file__))
    if len(sys.argv) >= 2:
        loadFile = sys.argv[1]
    else:
        dataTypeList = ['outs/geophysicsExample/footprint_5m',
                        'outs/geophysicsExample/footprint_50m',
                        'outs/geophysicsExample/linear']
        dataType = dataTypeList[2]
        loadFile = os.path.join(path,dataType, 'geophysicsExample001_config_3.csv')
        # loadFile = os.path.join(path,'outs/geophysicsExample/footprint_5m/geophysicsExample001_config_1.csv')
    savedFig = loadFile.replace('.csv', '.png')
    df = pd.read_csv(loadFile)
    # 二次场
    Hsdf = df[['Hsx(A/m)real','Hsx(A/m)imag','Hsy(A/m)real','Hsy(A/m)imag','Hsz(A/m)real','Hsz(A/m)imag']]
    Hs = np.zeros((Hsdf.shape[0],3),dtype=np.complex128)
    Hs[:,0] = Hsdf['Hsx(A/m)real'].values[:] + 1j*Hsdf['Hsx(A/m)imag'].values[:]
    Hs[:,1] = Hsdf['Hsy(A/m)real'].values[:] + 1j*Hsdf['Hsy(A/m)imag'].values[:]
    Hs[:,2] = Hsdf['Hsz(A/m)real'].values[:] + 1j*Hsdf['Hsz(A/m)imag'].values[:]
    receiverDir = df[['rDirX','rDirY','rDirZ']]
    HsObs = (Hs*receiverDir).sum(axis=1)
    #一次场
    Hp = np.zeros((Hsdf.shape[0]),dtype=np.complex128)
    Hp = df['Hp(A/m)real'].values[:] + 1j*df['Hp(A/m)imag'].values[:]
    #二次场ppm
    Hsppm = np.zeros((df.shape[0],3),dtype=np.complex128)
    Hsppm[:,0] = df['Hsx(PPM)real'].values[:] + 1j*df['Hsx(PPM)imag'].values[:]
    Hsppm[:,1] = df['Hsy(PPM)real'].values[:] + 1j*df['Hsy(PPM)imag'].values[:]
    Hsppm[:,2] = df['Hsz(PPM)real'].values[:] + 1j*df['Hsz(PPM)imag'].values[:]
    HsppmObs = (Hsppm*receiverDir).sum(axis=1).to_numpy()
    #网格
    phiArr = np.linspace(0,360,121)[0:-1]
    zArrNode = np.linspace(-20,20,201)
    zArr = (zArrNode[0:-1]+zArrNode[1:])/2.0
    print(phiArr.shape,zArr.shape,HsObs.shape)
    HsppmObsGrid = HsppmObs.reshape((120,200), order='F')
    zGrid,phiGrid= np.meshgrid(zArr, phiArr)
    print(phiGrid.shape,zGrid.shape,HsppmObsGrid.shape)
    # 绘制
    fig = plt.figure(figsize=(4, 3), dpi=200)
    coutourLevel=50
    xGrid, yGrid = np.meshgrid(zArr, phiArr)
    vals = HsppmObsGrid.imag
    cmap = cm.get_cmap('RdBu_r',coutourLevel)
    newCmap = cmap(np.linspace(0,1,256))
    cmap = mcolors.ListedColormap(newCmap[50:200])
    ax1 = plt.subplot2grid(shape=(1,1),
                            loc=(0,0), 
                            rowspan=1, 
                            colspan=1,)
    obsFigure(fig, ax1, xGrid, yGrid, vals, None)
    plt.show()