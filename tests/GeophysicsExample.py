import pandas as pd
import numpy as np
import sys,os
import time
import matplotlib as mpl
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
plt.rc('font', family='Times New Roman')

def obsFigure(fig, ax1, xGrid, yGrid, vals, ColorBarName='OP (ppm)', withXlable=True, withYlable=True, withColorBar=True):
    levelsN  =50
    cmap = cm.get_cmap('RdBu_r',levelsN)
    newCmap = cmap(np.linspace(0, 1, 256))#色标分片
    cmap = mcolors.ListedColormap(newCmap[10:240])#截取(去掉太红太蓝的)
    acf1 = ax1.contourf(xGrid, yGrid, vals, levels=levelsN, cmap=cmap,)#图
    clb =fig.colorbar(acf1, ax=ax1)
    if withColorBar:
        clb.ax.set_title(ColorBarName, fontdict={'fontsize': 10})
    if withXlable:
        ax1.set_xlabel(r"Z (m)", labelpad = -1.)
    ax1.invert_yaxis()
    if withYlable:
        ax1.set_ylabel(r"$\phi$ ($\circ$)", labelpad = -1.)
    ax1.set_xlim([np.min(xGrid),np.max(xGrid)])

def getObsData_FEIE(loadFile, stZ=-15, edZ=15):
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
    phiArr = np.linspace(0,360,61)[0:-1]
    zArrNode = np.linspace(-15,15,151)
    HsppmObsGrid = HsppmObs.reshape((60,-1), order='F')
    # zGrid,phiGrid= np.meshgrid(zArr, phiArr)
    # print(phiGrid.shape,zGrid.shape,HsppmObsGrid.shape)
    stID = np.where(zArrNode>stZ)[0][0]-1
    edID = np.where(zArrNode>edZ)[0][0]
    print(f"cut stID: {stID}, edID: {edID}, maxID:{zArrNode.shape[0]-1}")
    zArrNode = zArrNode[stID:edID].copy()
    zArr = (zArrNode[0:-1]+zArrNode[1:])/2.0
    HsppmObsGrid = HsppmObsGrid[:, stID:edID-1].copy()
    HsObs = HsObs[stID:edID-1].copy()
    print(f"zArr:size: {zArr.shape}, phiArrSize:{phiArr.shape}, HsppmObsGrid:size: {HsppmObsGrid.shape}, HsObs:size: {HsObs.shape}")
    return HsObs,HsppmObsGrid,phiArr,zArr

def getObsData_Linear(loadDataFiles, stZ=-15, edZ=15):
    dataLoaded = np.load(loadDataFiles, allow_pickle=True)
    rhoNodeArray = dataLoaded['rhoNodeArray']
    phiNodeArray = dataLoaded['phiNodeArray']
    depthNodeArray = dataLoaded['depthNodeArray']
    configNUm = dataLoaded['configNUm']
    configOffset = dataLoaded['configOffset']
    configEmit = dataLoaded['configEmit']
    configRece = dataLoaded['configRece']
    isIP = dataLoaded['isIP']
    cylinMod3d = dataLoaded['model']
    HField_func = dataLoaded['HField_func']
    secHField_func =dataLoaded['secHField_func']
    obsIPOP = dataLoaded['obsIPOP']
    freq =dataLoaded['freq']
    stID = np.where(depthNodeArray>stZ)[0][0]-1
    edID = np.where(depthNodeArray>edZ)[0][0]
    print(f"cut stID: {stID}, edID: {edID}, maxID:{depthNodeArray.shape[0]-1}")
    depthNodeArray = depthNodeArray[stID:edID].copy()
    obsIPOP = obsIPOP[:, :, stID:edID-1].copy()
    HField_func = HField_func[:, :, stID:edID-1].copy()
    secHField_func = secHField_func[:, :, stID:edID-1].copy()
    rhoCellArray = 0.5*(rhoNodeArray[:-1]+rhoNodeArray[1:])
    phiCellArray = 0.5*(phiNodeArray[:-1]+phiNodeArray[1:])*180/np.pi
    depthCellArray = 0.5*(depthNodeArray[:-1]+depthNodeArray[1:])
    print(f"zArr:size: {depthCellArray.shape}, phiArrSize:{phiCellArray.shape}, obsOP:size: {obsIPOP.shape}")
    # return, xArr, yArr, vals_4_config
    return depthCellArray, phiCellArray, obsIPOP

if __name__ == "__main__":
    # 判断是否有输入文件
    path = os.path.dirname(os.path.abspath(__file__))
    if len(sys.argv) >= 2:
        loadFile = sys.argv[1]
    else:
        dataTypeList = ['outs/geophysicsExample/footprint_5m',
                        'outs/geophysicsExample/footprint_50m',
                        'outs/geophysicsExample/linear',
                        'outs/geophysicsExample/newMod',
                        'outs/geophysicsExample/newModLinear',
                        'outs/geophysicsExample/0128_solution',
                        ]
        dataType = dataTypeList[-1]
    ## load linear solution
    stZ = -14
    edZ = 14
    shift = 0
    stZ += shift
    edZ += shift
    linearSolutionPath = r"\\wsl$/Ubuntu/home/jintai/proj/tunnelSigma/experiment_05_revised01/data"
    linearDataPath = os.path.join(linearSolutionPath, 'mod_cubesData_20m.npz')
    zArrEMI, phiArrEMI, obsOP_linear = getObsData_Linear(linearDataPath,stZ,edZ)
    obsOP_linear = obsOP_linear.copy()[:,::2,:]
    # obsOP_linear*=0.4
    # [global_logger] [2025-01-28 02:00:58.555] [info] [21436]  runTotalSimulation time cost: 763.853 s
    # [global_logger] [2025-01-25 19:46:59.009] [info] [19792]  runTotalSimulation time cost: 4081.080 s
    # FE-IE solution
    # preprocess take imag-component
    obsOP_FEIE = np.zeros(np.shape(obsOP_linear), dtype=np.complex128)
    error = np.zeros(np.shape(obsOP_linear), dtype=np.complex128)
    relativeError = np.zeros(np.shape(obsOP_linear), dtype=np.complex128)
    configureName = ["HCP1.0", "PERPx1.1", "HCP2.0", "PERPx2.1"]
    configureNumber = len(configureName)
    for configureID in range(configureNumber):
        FEIEfilename = "geophysicsExample001_config_"+str(configureID)+".csv"
        loadFile = os.path.join(path,dataType, FEIEfilename)
        saveFigure = loadFile.replace('.csv', '.png')
        HsObs, HsppmObsGrid, phiArrFEIE, zArrFEIE = getObsData_FEIE(loadFile,stZ,edZ)
        print(f"phiArrFEIE:{phiArrFEIE.shape},zArrFEIE:{zArrFEIE.shape} HsppmObsGridSize:{HsppmObsGrid.shape}")
        interpolation = np.zeros(np.shape(HsppmObsGrid), dtype=np.complex128)
        interpolation[-1,:] = 0.5*HsppmObsGrid[0,:]+0.5*HsppmObsGrid[-1,:]
        interpolation[:-1,:] = 0.5*HsppmObsGrid[:-1,:]+0.5*HsppmObsGrid[1:,:]
        obsOP_FEIE[configureID,:,:] = interpolation.imag
        error[configureID,:,:] = np.abs(obsOP_FEIE[configureID,:,:]-obsOP_linear[configureID,:,:])
        relativeError[configureID,:,:] = 100*error[configureID,:,:]/(np.abs(obsOP_FEIE[configureID,:,:])+20)
        print(f"configure:{configureName[configureID]}, relativeError_max: {relativeError.max()}")
    # plot
    fig = plt.figure(figsize=(14, 14), dpi=100)
    coutourLevel=50
    phiArrFEIE -=180
    xGrid, yGrid = np.meshgrid(zArrFEIE, phiArrFEIE)
    cmap = cm.get_cmap('RdBu_r',coutourLevel)
    newCmap = cmap(np.linspace(0,1,256))
    cmap = mcolors.ListedColormap(newCmap[50:200])
    yColName = ["OP FE-IE(PPM)", "OP Linear(PPM)", "Error (PPM)", "relative Error(%)"]
    colSize = len(yColName)
    for configureID in range(configureNumber):
        for colID in range(colSize):
            ax1 = plt.subplot2grid(shape=(configureNumber,4),
                                    loc=(configureID,colID), 
                                    rowspan=1, 
                                    colspan=1,)
            withColorBar=withXlable=withYlable=False
            if configureID==0:
                withColorBar=True
            if configureID==configureNumber-1:
                withXlable=True
            if colID==0:
                withYlable=True
            if colID == 0:
                obsFigure(fig, ax1, xGrid, yGrid, obsOP_FEIE[configureID,:,:], yColName[colID], withXlable, withYlable, withColorBar)
            elif colID == 1:
                obsFigure(fig, ax1, xGrid, yGrid, obsOP_linear[configureID,:,:], yColName[colID], withXlable, withYlable, withColorBar)
            elif colID == 2:
                obsFigure(fig, ax1, xGrid, yGrid, error[configureID,:,:], yColName[colID], withXlable, withYlable, withColorBar)
            elif colID == 3:
                obsFigure(fig, ax1, xGrid, yGrid, relativeError[configureID,:,:], yColName[colID], withXlable, withYlable, withColorBar)
            # 关闭x,y 轴刻度
            if colID != 0:
                ax1.set_yticks([])
            if configureID!=configureNumber-1:
                ax1.set_xticks([])
            #最左边设置y轴
            if colID == 0:
                ax1.text(-30, 0, configureName[configureID], fontdict={'size':14,'color':'k'}, ha='center', va='center', rotation=90)
    plt.savefig(saveFigure, dpi=300)
    plt.show()