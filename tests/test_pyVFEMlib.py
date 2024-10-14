import numpy as np
import sys,os
sys.path.append(os.path.dirname(__file__)+'/../src/lib')
import cSolve as cSolve
sys.path.append(os.path.dirname(__file__)+'/../python')
import cEdgeFEM as cyfem

#必须开启线程数量才可以多线程运行
print(os.getenv('OMP_NUM_THREADS'))
os.environ['OMP_NUM_THREADS']='4'
print(f"set OMP_NUM_THREADS:{os.getenv('OMP_NUM_THREADS')}")

import time
#####################################################################
### 参数设置 part1
#####################################################################
f=open("E:/Documents/Auther_JintaiPhD/code/VFEM/tests/test_pyVFEMlib_logs.txt","w+")
figureFileName = 'tests/test_pyVFEMlib_1D_cyFEMmodel.png'

layerName =['Air','ground','abnormal','ground']
colors = ['#FFFFFF', '#a1afc9','#CB5C83','#a1afc9' ]
modRhos = [1e9, 1e2, 1e2,1e2]
depth = [0., 40, 44] # 记得去cyFEM 代码改动
sourceLoc = [0.0, 0.0, -30.0, 0, 90]
receLoc = [10.0, 0.0, -30.0, 0, 90]
moment = 1
freqtime = 1e4
sourcePt = np.array([sourceLoc[0], sourceLoc[1], sourceLoc[2]], dtype=np.double)
aimPt = np.array([receLoc[0], receLoc[1], receLoc[2]],dtype=np.double)

RUNSMALL=False

print(f'model Rhos: {modRhos}',file=f,flush=True)
print(f'model depth: {depth}',file=f,flush=True)
print(f'model sourceLoc: {sourceLoc}',file=f,flush=True)
print(f'model receLoc: {receLoc}',file=f,flush=True)
print(f'model moment: {moment}',file=f,flush=True)
print(f'model freqtime: {freqtime}',file=f,flush=True)

#####################################################################
### plotModel
#####################################################################
# import numpy as np
# yLim = [-40, 60]
# xLim = [-20, 20]
# textShiftX = -10
# textShiftY = 2
# xCoord = np.linspace(xLim[0], xLim[1], 1001)
# # yCoord = np.linspace(yLim[0], yLim[1], 1001)

# levelsN= 100
# import matplotlib.pyplot as plt
# import matplotlib.cm as cm
# import matplotlib.colors as mcolors
# plt.rc('font', family='Times New Roman')
# fig = plt.figure(figsize=(6,2.8),dpi=600)
# cmap = cm.get_cmap('RdBu',levelsN)
# newCmap = cmap(np.linspace(0,1,256))#色标分片
# cmap = mcolors.ListedColormap(newCmap[60:190])#截取(去掉太红太蓝的)
# ax1 = fig.add_subplot(1,1,1)

# plotLine = np.insert(np.array(depth),0,yLim[0])
# plotLine = np.append(plotLine,yLim[1])
# #点
# ax1.scatter(sourceLoc[0], sourceLoc[1], marker='o', s=15, c='none',edgecolors='r')
# ax1.scatter(sourceLoc[0], sourceLoc[1], marker='o', s=15, c='none',edgecolors='k')
# #线
# ax1.fill_between(xCoord, y1=plotLine[0], y2=plotLine[1], color=colors[0])
# ax1.text(xLim[1]+textShiftX, 0.5*plotLine[0]+0.5*plotLine[1], fr'$\sigma$ = {str(1/modRhos[0])} S/m')
# for idLine in range(np.size(depth)):
#     ax1.plot(xCoord, xCoord*0+plotLine[idLine+1],'k-',linewidth = 1, label =None)
#     ax1.fill_between(xCoord,y1=plotLine[idLine+1],y2=plotLine[idLine+2], color=colors[idLine+1])
#     ax1.text(xLim[1]+textShiftX, 0.5*plotLine[idLine+1]+0.5*plotLine[idLine+2], fr'$\sigma$ = {str(1/modRhos[idLine+1])} S/m')


# ax1.set_title('1D imput models')
# ax1.set_xlim(xLim)
# ax1.set_ylim(yLim)
# ax1.set_xlabel("X(m)")
# ax1.set_ylabel('Depth(m)')
# ax1.invert_yaxis()
# plt.savefig(figureFileName,bbox_inches = 'tight')
# # plt.show()#

#####################################################################
### empymod 参数设置
#####################################################################
import numpy as np
import empymod
print(f'moment = {moment}')# 磁矩
src = sourceLoc
rec = receLoc
depth1D = depth
res = modRhos
print(src)
print(rec)
Ht=empymod.model.loop(src, rec, depth=depth1D, res=res,#磁偶极子发射
        freqtime=freqtime, signal=None, #signal=None(default)频率域响应
        aniso=None, epermH=None, epermV=None, mpermH=None, mpermV=None,
        mrec=True,#True-磁偶极子接收器
        recpts=4, strength=0,verb=0)
Htx=empymod.model.loop(src, [rec[0], rec[1], rec[2], 0, 90], depth=depth1D, res=res,#磁偶极子发射
        freqtime=freqtime, signal=None, #signal=None(default)频率域响应
        aniso=None, epermH=None, epermV=None, mpermH=None, mpermV=None,
        mrec=True,#True-磁偶极子接收器
        recpts=4, strength=0,verb=0)
Hty=empymod.model.loop(src, [rec[0], rec[1], rec[2], 0, 90], depth=depth1D, res=res,#磁偶极子发射
        freqtime=freqtime, signal=None, #signal=None(default)频率域响应
        aniso=None, epermH=None, epermV=None, mpermH=None, mpermV=None,
        mrec=True,#True-磁偶极子接收器
        recpts=4, strength=0,verb=0)
Hp=empymod.model.loop(src, rec, depth=depth1D, res=modRhos[0]+0*np.array(modRhos),#磁偶极子发射
        freqtime=freqtime, signal=None, #signal=None(default)频率域响应
        aniso=None, epermH=None, epermV=None, mpermH=None, mpermV=None,
        mrec=True,#True-磁偶极子接收器
        recpts=4, strength=0,verb=0)
print(f'总场：{Ht}',file=f,flush=True)
print(f'一次场：{Hp}',file=f,flush=True)
print(f'二次场：{Ht-Hp}',file=f,flush=True)
print(f'二次场：{Ht-Hp}')
#####################################################################
### cyFEM 参数设置
#####################################################################
xyCoord0 = np.linspace(-12,12,13)
xyCoord1 = np.linspace(12,44,9)
xyCoord2 = np.logspace(np.log10(44),np.log10(1500),15)
xyCoord = np.concatenate((-1*xyCoord2[::-1][:-1],-1*xyCoord1[::-1][:-1],xyCoord0,
                        xyCoord1[1:],xyCoord2[1:]))
zCoord =xyCoord.copy()
np.set_printoptions(formatter={'float': '{: 6.2f}'.format})
print(f'xyzCoord: \n    {xyCoord}',file=f,flush=True)

print(f'xyzCoordLen:{np.shape(xyCoord)}',file=f,flush=True)
print(f'xyzCoordLen:{np.shape(xyCoord)}')
np.set_printoptions(formatter={'float': '{: 6.2f}'.format})
print(f'xyzCoord: \n    {xyCoord}')
FEMairSigma = 1/modRhos[0]
FEMgroundSigma = 1/modRhos[1]
abnormalTop = depth[1]
abnormalBottom =depth[2]
abnormalSigma = 1/modRhos[2]
filePrint = f
# print(xyCoord[14],xyCoord[15])
# print(xyCoord[41],xyCoord[42])
#####################################################################
### cyFEM
#####################################################################
print("cyFEMsystem Info:",file=filePrint,flush=True)
#产生系统
print(f"    产生系统...",file=filePrint,flush=True)
t1 = time.time()
if RUNSMALL:
    xyCoord = np.linspace(-2,2,5)
    zCoord = np.linspace(-2,2,5)
print(f"xyzCoord{xyCoord}",file=f,flush=True)
sys_cy = cyfem.cySystem(xyCoord,xyCoord,zCoord,
                        sourcePt,
                        1.0,moment,
                        freqtime,
                        FEMairSigma,FEMgroundSigma)
t2 = time.time()
print(f'    产生系统 耗时: %.4f ms' % ((t2-t1)*1000),file=filePrint,flush=True)

# 层状异常赋值
# sys_cy.assignSigma(abnormalSigma,
#         xyCoord[0], xyCoord[-1],
#         xyCoord[0], xyCoord[-1],
#         zCoord[41], zCoord[42])

# 组装系统矩阵
print(f"    组装矩阵...",file=filePrint,flush=True)
t1 = time.time()
sys_cy.clac_system_matrix_VMD()
t2 = time.time()
print(f'    计算 系统矩阵以及右端项 耗时: {(t2-t1): 6.3f} s',file=filePrint,flush=True)


#####################################################################
### 检验一次场是否吻合
#####################################################################
#电场
recTemp =[receLoc[0],receLoc[1],receLoc[2], 90, 0]
direct = 1
aimTemp = np.array([receLoc[0],receLoc[1],receLoc[2]],dtype=np.double)
Ep=empymod.model.loop(src, recTemp, depth=depth1D, res=modRhos[0]+0*np.array(modRhos),#磁偶发射
        freqtime=freqtime, signal=None, #signal=None(default)频率域响应
        aniso=None, epermH=None, epermV=None, mpermH=None, mpermV=None,
        mrec=False,#True-磁偶极子接收器
        recpts=4, strength=0,verb=0)
print(f'empymod一次场E: {Ep}',file=f,flush=True)
print(f'  cyFEM一次场E: {sys_cy.getField_Ep(aimTemp)[direct]}',file=f,flush=True)
print(f'empymod一次场E: {Ep}')
print(f'  cyFEM一次场E: {sys_cy.getField_Ep(aimTemp)[direct]}')
Hp_print=empymod.model.loop(src, recTemp, depth=depth1D, res=modRhos[0]+0*np.array(modRhos),#磁偶发射
        freqtime=freqtime, signal=None, #signal=None(default)频率域响应
        aniso=None, epermH=None, epermV=None, mpermH=None, mpermV=None,
        mrec=True,#True-磁偶极子接收器
        recpts=4, strength=0,verb=0)
print(f'empymod一次场H: {Hp_print}',file=f,flush=True)
print(f'  cyFEM一次场H: {sys_cy.getField_Hp(aimTemp)[direct]}',file=f,flush=True)
print(f'empymod一次场H: {Hp_print}')
print(f'  cyFEM一次场H: {sys_cy.getField_Hp(aimTemp)[direct]}')

#####################################################################
###  方程求解
#####################################################################
print(f"    MUMPS求解...",file=filePrint,flush=True)
t1 = time.time()
triplet__rows,triplet__cols,triplet_elemsReal,triplet_elemsImag = sys_cy.get_UpperMatrix_triplet()
rhs_elemsReal,rhs_elemsImag = sys_cy.get_rhs_values()
if False:
    print(f'    triplet__rows _10000:{triplet__rows[10000]}, dtype:{type(triplet__rows[10000])}',file=filePrint,flush=True)
    print(f'    triplet__cols _10000:{triplet__cols[10000]}, dtype:{type(triplet__cols[10000])}',file=filePrint,flush=True)
    print(f'    triplet_elemsReal _10000:{triplet_elemsReal[10000]}, dtype:{type(triplet_elemsReal[10000])}',file=filePrint,flush=True)
    print(f'    triplet_elemsImag _10000:{triplet_elemsImag[10000]}, dtype:{type(triplet_elemsImag[10000])}',file=filePrint,flush=True)
    print(f'    rhs_elemsReal _10000:{rhs_elemsReal[10000]}, dtype:{type(rhs_elemsReal[10000])}',file=filePrint,flush=True)
    print(f'    rhs_elemsImag _10000:{rhs_elemsImag[10000]}, dtype:{type(rhs_elemsImag[10000])}',file=filePrint,flush=True)
if RUNSMALL:
    countTemp = 0
    rhs_elemsReal_copy = rhs_elemsReal.copy()
    rhs_elemsImag_copy = rhs_elemsImag.copy()
    for i in range(len(rhs_elemsReal)):
        if(rhs_elemsReal[i] >1e-30 or rhs_elemsReal[i] <-1e-30):
            print(f'{countTemp:4d}: {rhs_elemsReal[i]:.4e}, {rhs_elemsImag[i]:.4e}',file=filePrint,flush=True)
            countTemp += 1

EsData = cSolve.cSolve(triplet__rows, triplet__cols,
                        triplet_elemsReal,triplet_elemsImag,
                        rhs_elemsReal,rhs_elemsImag)
if False:
    print(f'    res_elemsReal _10000:{rhs_elemsReal[10000]}, dtype:{type(rhs_elemsReal[10000])}',file=filePrint,flush=True)
    print(f'    res_elemsImag _10000:{rhs_elemsImag[10000]}, dtype:{type(rhs_elemsImag[10000])}',file=filePrint,flush=True)
if RUNSMALL:
    for i in range(len(rhs_elemsReal)):
        print(f'idx: {i:4d},{rhs_elemsReal_copy[i]:.5e}, {rhs_elemsImag_copy[i]:.5e}: {rhs_elemsReal[i]:.4e}, {rhs_elemsImag[i]:.4e}',file=filePrint,flush=True)    

sys_cy.distributeEs_FromRhs(rhs_elemsReal,rhs_elemsImag)

t2 = time.time()
print(f'    MUMPS求解 耗时:{(t2-t1): 6.3f} s',file=filePrint,flush=True)


#####################################################################
### #地下二次电场验证：
#####################################################################
# randomPt = np.array([np.random.random()])
undergroundLoc = [7.5, 1.0, 7, 0, 0] #x:0,0; y 90,0; z: 0,90
if RUNSMALL:
    undergroundLoc = [0.5, 0.5, 0.5, 0, 0] #x:0,0; y 90,0; z: 0,90
direction = 0
aimPtUnderground = np.array([undergroundLoc[0], undergroundLoc[1], undergroundLoc[2]],dtype=np.double)
rec =undergroundLoc
isMagField=False
Et=empymod.model.loop(src, undergroundLoc, depth=depth1D, res=res,#磁偶
        freqtime=freqtime, signal=None, #signal=None(default)频率域响应
        aniso=None, epermH=None, epermV=None, mpermH=None, mpermV=None,
        mrec=isMagField,#True-磁偶极子接收器
        recpts=4, strength=0,verb=0)
Ep=empymod.model.loop(src, undergroundLoc, depth=depth1D, res=modRhos[0]+0*np.array(modRhos),#磁
        freqtime=freqtime, signal=None, #signal=None(default)频率域响应
        aniso=None, epermH=None, epermV=None, mpermH=None, mpermV=None,
        mrec=isMagField,#True-磁偶极子接收器
        recpts=4, strength=0,verb=0)
print(f'地下点: {undergroundLoc}',file=f,flush=True)
print(f'地下二次场方向(x:0, y:1, z:2): {direction}',file=f,flush=True)
print(f'地下empymod二次场E: {Et-Ep}',file=f,flush=True)
print(f'地下  cyFEM二次场Ex: {sys_cy.getField_Es(aimPtUnderground)[0]}',file=f,flush=True)
print(f'地下  cyFEM二次场Ey: {sys_cy.getField_Es(aimPtUnderground)[1]}',file=f,flush=True)
print(f'地下  cyFEM二次场Ez: {sys_cy.getField_Es(aimPtUnderground)[2]}',file=f,flush=True)
print(f'地下empymod二次场E: {Et-Ep}')
print(f'地下  cyFEM二次场E: {sys_cy.getField_Es(aimPtUnderground)[direction]}')
print(f'地下empymod一次场E: {Ep}',file=f,flush=True)
print(f'地下  cyFEM一次场E: {sys_cy.getField_Ep(aimPtUnderground)[direction]}',file=f,flush=True)
#####################################################################
####格林函数求解
#####################################################################
print(f"    格林函数积分...",file=filePrint,flush=True)
t1 = time.time()
cy_aimHs_halfspace = sys_cy.getHsField_greenIntgral(aimPt,-200,200,-200,200,0,200)
t2 = time.time()
print(f'    格林函数积分求测点场值 耗时: {(t2-t1): 6.3f} s',file=filePrint,flush=True)
print(f'    积分区域: {[-200,200,-200,200,0,200]}',file=filePrint,flush=True)
print(f'目标点empymod二次场Hz: {Ht-Hp}',file=f,flush=True)
print(f'目标点  cyFEM二次场Hz: {cy_aimHs_halfspace.flatten()[2]}',file=f,flush=True)

print(f'目标点empymod二次场Hz: {Ht-Hp}')
print(f'目标点  cyFEM二次场Hz: {cy_aimHs_halfspace.flatten()[2]}')
print(f'目标点  cyFEM二次场Hz: {cy_aimHs_halfspace.flatten()[2]}',file=filePrint,flush=True)
print(f'目标点  cyFEM二次场Hx: {cy_aimHs_halfspace.flatten()[0]}',file=filePrint,flush=True)
print(f'目标点  cyFEM二次场Hy: {cy_aimHs_halfspace.flatten()[1]}',file=filePrint,flush=True)
#####################################################################
####画图
#####################################################################
# gridNum = 51
# EsFEM = np.zeros((gridNum,gridNum,3), dtype=np.complex128)
# EsAna = np.zeros((gridNum,gridNum,3), dtype=np.complex128)
# x = np.linspace(-300,300,gridNum)
# z = np.linspace(0,-300,gridNum)
# for idx in range(gridNum):
#     for idz in range(gridNum):
#         xTemp = x[idx]
#         yTemp = 2
#         zTemp = z[idz]
#         EsFEM[idz,idx,:] = sys_cy.getField_Es(np.array([xTemp,yTemp,zTemp],dtype=np.double))

#         undergroundLoc = [xTemp,yTemp,zTemp,0,0]
#         Et=empymod.model.loop(src, undergroundLoc, depth=depth1D, res=res,#磁偶
#         freqtime=freqtime, signal=None, #signal=None(default)频率域响应
#         aniso=None, epermH=None, epermV=None, mpermH=None, mpermV=None,
#         mrec=isMagField,#True-磁偶极子接收器
#         recpts=4, strength=0,verb=0)
#         Ep=empymod.model.loop(src, undergroundLoc, depth=depth1D, res=modRhos[0]+0*np.array(modRhos),#磁
#         freqtime=freqtime, signal=None, #signal=None(default)频率域响应
#         aniso=None, epermH=None, epermV=None, mpermH=None, mpermV=None,
#         mrec=isMagField,#True-磁偶极子接收器
#         recpts=4, strength=0,verb=0)
#         EsAna[idz,idx,0] =Et-Ep

#         undergroundLoc = [xTemp,yTemp,zTemp,90,0]
#         Et=empymod.model.loop(src, undergroundLoc, depth=depth1D, res=res,#磁偶
#         freqtime=freqtime, signal=None, #signal=None(default)频率域响应
#         aniso=None, epermH=None, epermV=None, mpermH=None, mpermV=None,
#         mrec=isMagField,#True-磁偶极子接收器
#         recpts=4, strength=0,verb=0)
#         Ep=empymod.model.loop(src, undergroundLoc, depth=depth1D, res=modRhos[0]+0*np.array(modRhos),#磁
#         freqtime=freqtime, signal=None, #signal=None(default)频率域响应
#         aniso=None, epermH=None, epermV=None, mpermH=None, mpermV=None,
#         mrec=isMagField,#True-磁偶极子接收器
#         recpts=4, strength=0,verb=0)
#         EsAna[idz,idx,1] =Et-Ep

#         undergroundLoc = [xTemp,yTemp,zTemp,0,90]
#         Et=empymod.model.loop(src, undergroundLoc, depth=depth1D, res=res,#磁偶
#         freqtime=freqtime, signal=None, #signal=None(default)频率域响应
#         aniso=None, epermH=None, epermV=None, mpermH=None, mpermV=None,
#         mrec=isMagField,#True-磁偶极子接收器
#         recpts=4, strength=0,verb=0)
#         Ep=empymod.model.loop(src, undergroundLoc, depth=depth1D, res=modRhos[0]+0*np.array(modRhos),#磁
#         freqtime=freqtime, signal=None, #signal=None(default)频率域响应
#         aniso=None, epermH=None, epermV=None, mpermH=None, mpermV=None,
#         mrec=isMagField,#True-磁偶极子接收器
#         recpts=4, strength=0,verb=0)
#         EsAna[idz,idx,2] =Et-Ep 

# addText = f'y={yTemp}(m)'
# #---------------------------------------------------------------------
# import matplotlib.pyplot as plt
# labels = ['x', 'y', 'z']
# for directions in range(3):
#     labelNow = labels[directions]
#     X,Z=np.meshgrid(x,z)
#     fig = plt.figure(figsize=(16,12), dpi= 600)

#     ax1 = fig.add_subplot(221)
#     logEs = np.zeros((gridNum,gridNum), dtype=np.double)
#     for idx in range(gridNum):
#         for idz in range(gridNum):
#             E =np.real(EsFEM[idz,idx,directions])
#             logEs[idz,idx] = np.log10(np.abs(E))*np.sign(E)
#     acf1 = ax1.contourf(X,Z,logEs,16) #颜色
#     fig.colorbar(acf1, ax=ax1,label=f'log10(Es{labelNow})(V/m)')
#     ax1.set_title(rf"cyVFEM_Real(Es{labelNow}) {addText}")

#     ax1 = fig.add_subplot(223)
#     logEs = np.zeros((gridNum,gridNum), dtype=np.double)
#     for idx in range(gridNum):
#         for idz in range(gridNum):
#             E =np.imag(EsFEM[idz,idx,directions])
#             logEs[idz,idx] = np.log10(np.abs(E))*np.sign(E)
#     acf1 = ax1.contourf(X,Z,logEs,16)
#     fig.colorbar(acf1, ax=ax1,label=f'log10(Es{labelNow}) (V/m)')
#     ax1.set_title(rf"cyVFEM_Imag(Es{labelNow}) {addText}")

#     ax1 = fig.add_subplot(222)
#     logEs = np.zeros((gridNum,gridNum), dtype=np.double)
#     for idx in range(gridNum):
#         for idz in range(gridNum):
#             E =np.real(EsAna[idz,idx,directions])
#             logEs[idz,idx] = np.log10(np.abs(E))*np.sign(E)
#     acf1 = ax1.contourf(X,Z,logEs,16) #颜色
#     fig.colorbar(acf1, ax=ax1,label=f'log10(Es{labelNow})(V/m)')
#     ax1.set_title(rf"empymod_Real(Es{labelNow}) {addText}")


#     logEs = np.zeros((gridNum,gridNum), dtype=np.double)
#     for idx in range(gridNum):
#         for idz in range(gridNum):
#             E =np.imag(EsAna[idz,idx,directions])
#             logEs[idz,idx] = np.log10(np.abs(E))*np.sign(E)
#     ax1 = fig.add_subplot(224)
#     acf1 = ax1.contourf(X,Z,logEs,16)
#     fig.colorbar(acf1, ax=ax1,label=f'log10(Es{labelNow}) (V/m)')
#     ax1.set_title(rf"empymod_Imag(Es{labelNow}) {addText}")

#     plt.savefig(f'tests/test_pyVFEMlib_{labelNow}Cross.png',bbox_inches = 'tight')
#     # plt.show()