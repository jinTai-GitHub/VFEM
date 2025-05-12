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
        clb.ax.set_title(ColorBarName, fontdict={'fontsize': 10},loc='left')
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
                        'outs/geophysicsExample/0129_solution',
                        ]
        dataType = dataTypeList[-2]
    ## load linear solution
    stZ = -14
    edZ = 14
    shift = 0
    stZ += shift
    edZ += shift
    linearSolutionPath = r"\\wsl$/Ubuntu/home/jintai/proj/tunnelSigma/experiment_05_revised01/data"
    linearDataPath = os.path.join(linearSolutionPath, 'mod_cubesData_20m.npz')
    
    zArrEMI, phiArrEMI, obsOP_linear = getObsData_Linear(linearDataPath,stZ,edZ)
    obsOP_linear = obsOP_linear.copy()[:,1::2,:] # 插值有一点问题就是了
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
    # cube A
    cubeA_RangeXYZ = np.array([[-1, 1], [-3, -1], [-6, -4]])
    cubeB_RangeXYZ = np.array([[-1, 1], [1, 3], [4, 6]])
    cubeAx = [-6, -4, -4, -6, -6]
    cubeBx = [4, 6, 6, 4, 4]
    # print(np.arctan(2), np.tan(0.4636476090008061))
    cubeAphi=[-180+np.arctan(2)*180/np.pi, -180+np.arctan(2)*180/np.pi,
            -np.arctan(2)*180/np.pi, -np.arctan(2)*180/np.pi,
                -180+np.arctan(2)*180/np.pi]
    cubeBphi=[np.arctan(2)*180/np.pi, np.arctan(2)*180/np.pi,
            180-np.arctan(2)*180/np.pi, 180-np.arctan(2)*180/np.pi,
                np.arctan(2)*180/np.pi]
    # plot
    fig = plt.figure(figsize=(12, 6), dpi=100)
    coutourLevel=50
    phiArrFEIE -=180
    xGrid, yGrid = np.meshgrid(zArrFEIE, phiArrFEIE)
    cmap = cm.get_cmap('RdBu_r',coutourLevel)
    newCmap = cmap(np.linspace(0,1,256))
    cmap = mcolors.ListedColormap(newCmap[50:200])
    yColName = ["OP (ppm)", "OP (ppm)", "Error (PPM)", "relative Error(%)"]
    colSize = len(yColName)-2
    for configureID in range(configureNumber):
        for colID in range(colSize):
            figID = colID*configureNumber+configureID+1
            ax1 = plt.subplot2grid(shape=(2, configureNumber),
                                    loc=(colID, configureID), 
                                    rowspan=1, 
                                    colspan=1,)
            withColorBar=withXlable=withYlable=False
            withColorBar=True
            if colID==colSize-1:
                withXlable=True
            if configureID==0:
                withYlable=True
            if colID == 1:
                obsFigure(fig, ax1, xGrid, yGrid, obsOP_FEIE[configureID,:,:], yColName[colID], withXlable, withYlable, withColorBar)
            elif colID == 0:
                obsFigure(fig, ax1, xGrid, yGrid, obsOP_linear[configureID,:,:], yColName[colID], withXlable, withYlable, withColorBar)
            # elif colID == 2:
            #     obsFigure(fig, ax1, xGrid, yGrid, error[configureID,:,:], yColName[colID], withXlable, withYlable, withColorBar)
            # elif colID == 3:
            #     obsFigure(fig, ax1, xGrid, yGrid, relativeError[configureID,:,:], yColName[colID], withXlable, withYlable, withColorBar)
            # 关闭x,y 轴刻度
            if configureID!= 0:
                ax1.set_yticks([])
            else:
                ax1.set_yticks([-180, -90, 0, 90, 180])  # 设置刻度位置
            if colID!=colSize-1:
                ax1.set_xticks([])
            else:
                ax1.set_xticks([-14,-10, -5,0, 5,10, 14])  # 设置刻度位置
            #最左边设置y轴
            # if colID == 0:
                # ax1.text(-30, 0, configureName[configureID], fontdict={'size':14,'color':'k'}, ha='center', va='center', rotation=90)
            figTitle = ['HCP1.0 Linear', 'PERPx1.1 Linear','HCP2.0 Linear', 'PERPx2.1 Linear', 'HCP1.0 FE-IE', 'PERPx1.1 FE-IE','HCP2.0 FE-IE', 'PERPx2.1 FE-IE',]
            ax1.set_title(figTitle[figID-1], fontdict={'size':14,'color':'k'}, loc='center')
            if colID ==0 or colID == 1:
                ax1.plot(cubeAx, cubeAphi, color='red', linestyle='-', linewidth=2)
                ax1.plot(cubeBx, cubeBphi, color='orange', linestyle='-',linewidth=2)
            ax1.invert_yaxis()
            figName = ['(a)', '(b)', '(c)', '(d)', '(e)', '(f)', '(g)', '(h)']
            colorfigName = ['w', 'k', 'k', 'k', 'w', 'k', 'k', 'k']
            ax1.text(-11, 150, figName[figID-1], fontdict={'size':16,'color':'k'}, ha='center', va='center', rotation=0, color=colorfigName[figID-1])
    plt.savefig(saveFigure, dpi=300)
    # plt.show()

    def pos(data):
        """Return positive data; set negative data to NaN."""
        return np.where(data > 0, data, np.nan)
    def neg(data):
        """Return positive data; invert negatative data to postivem, set positive data to NaN."""
        return data
        # data = -1.0*data
        # return np.where(data > 0, data, np.nan)
    # 绘制某一个曲线图
    saveFigure = loadFile.replace('.csv', '_line_phi.png')

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4), num='E field', sharex=False, sharey=False)
    fig.set_dpi(300)
    xCoord = zArrFEIE.copy()
    zID = np.where(zArrFEIE>-5.0)[0][0]-1
    print(f"find zID:{zID}, at {zArrFEIE[zID]}")
    yCoord_emi = obsOP_FEIE[:,:,zID]
    yCoord_linear = obsOP_linear[:,:,zID]
    xCoord = phiArrFEIE.copy()
    skipPt = 1
    configID0=0
    configID1=1
    ax1.scatter(xCoord[::skipPt], pos(yCoord_emi[configID0,::skipPt]),  marker='o', s=6, c='C0', zorder=-10, label='HCP1.0 FE-IE')
    ax1.scatter(xCoord[::skipPt], neg(yCoord_emi[configID0,::skipPt]),  marker='o', s=6, c='C0', zorder=-10,)
    ax1.scatter(xCoord[::skipPt], pos(yCoord_emi[configID1,::skipPt]),  marker='^', s=6, c='C1',  zorder=-10, label='PERPx1.1 FE-IE')
    ax1.scatter(xCoord[::skipPt], neg(yCoord_emi[configID1,::skipPt]),  marker='^', s=6, c='C1',  zorder=-10)
    
    ax1.plot(xCoord, pos(yCoord_linear[configID0,:]), color='C0', linestyle='-', linewidth=2, label='HCP1.0 3D fast')
    ax1.plot(xCoord, neg(yCoord_linear[configID0,:]), color='C0', linestyle='-', linewidth=2)
    ax1.plot(xCoord, pos(yCoord_linear[configID1,:]), color='C1', linestyle='-',linewidth=2, label='PERPx1.1 3D fast')
    ax1.plot(xCoord, neg(yCoord_linear[configID1,:]), color='C1', linestyle='-',linewidth=2)
    ax1.set_xlabel(r'$\phi$ ($^\circ$)')
    ax1.set_ylabel('OP (ppm)')
    # ax1.legend(frameon=False)
    # ax1.set_yscale('log')
    ax1.grid()
    # plt.savefig(saveFigure, dpi=300)
    # plt.show()


    def pos(data):
        """Return positive data; set negative data to NaN."""
        return np.where(data > 0, data, np.nan)
    def neg(data):
        """Return positive data; invert negatative data to postivem, set positive data to NaN."""
        # return data
        data = -1.0*data
        return np.where(data > 0, data, np.nan)
    saveFigure = loadFile.replace('.csv', '_line_z.png')
    xCoord = zArrFEIE.copy()
    phiVal = 0
    phiID = np.where(phiArrFEIE>phiVal)[0][0]-1
    print(f"find phiID:{phiID}, at {phiArrFEIE[phiID]}")
    yCoord_emi = obsOP_FEIE[:,phiID,:]
    yCoord_linear = np.real(obsOP_linear[:,phiID,:])
    
    print(f"yCoord_emi.shape: {np.shape(yCoord_emi)}")
    print(f"yCoord_linear.shape: {np.shape(yCoord_linear)}")
    print(f"xCoord.shape: {np.shape(xCoord)}")
    skipPt = 1
    configID0=0
    configID1=1
    ax2.scatter(xCoord[::skipPt], pos(yCoord_emi[configID0,::skipPt]),  marker='o', s=6, c='C0', zorder=-10, label='HCP1.0 FE-IE')
    ax2.scatter(xCoord[::skipPt], neg(yCoord_emi[configID0,::skipPt]),  marker='o', s=6, c='C0', zorder=-10,)
    ax2.scatter(xCoord[::skipPt], pos(yCoord_emi[configID1,::skipPt]),  marker='^', s=6, c='C1',  zorder=-10, label='PERPx1.1 FE-IE')
    ax2.scatter(xCoord[::skipPt], neg(yCoord_emi[configID1,::skipPt]),  marker='^', s=6, c='C1',  zorder=-10)
    
    ax2.plot(xCoord, pos(yCoord_linear[configID0,:]), color='C0', linestyle='-', linewidth=2, label='HCP1.0 3D fast')
    ax2.plot(xCoord, neg(yCoord_linear[configID0,:]), color='C0', linestyle='--', linewidth=2)
    ax2.plot(xCoord, pos(yCoord_linear[configID1,:]), color='C1', linestyle='-',linewidth=2, label='PERPx1.1 3D fast')
    ax2.plot(xCoord, neg(yCoord_linear[configID1,:]), color='C1', linestyle='--',linewidth=2)
    ax2.set_xlabel('Z (m)')
    ax2.set_ylabel('OP (ppm)')
    ax2.legend(frameon=False)
    ax2.set_yscale('log')
    ax2.grid()
    ax1.text(-170, 2000, '(b)', fontsize=14)
    ax2.text(-14, 1000, '(c)', fontsize=14)
    ax1.set_xlim(-180, 180)
    ax1.set_xticks([-180, -90,0, 90, 180])  # 设置刻度位置
    ax2.set_xlim(-15, 15)

    plt.savefig(saveFigure, dpi=300)
