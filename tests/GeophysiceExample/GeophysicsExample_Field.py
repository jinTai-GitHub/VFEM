import pandas as pd
import numpy as np
import sys,os
import time
import matplotlib as mpl
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
plt.rc('font', family='Times New Roman')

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
    dataPath = r"E:\Documents\Auther_JintaiPhD\code\VFEM\tests\outs\geophysicsExample001_field_0.csv"
    linearData = pd.read_csv(dataPath)
    fields = linearData[['Exs.r', 'Exs.i', 'Eys.r', 'Eys.i', 'Ezs.r', 'Ezs.i',
       'Exp.r', 'Exp.i', 'Eyp.r', 'Eyp.i', 'Ezp.r', 'Ezp.i']]
    fields = np.zeros([2, fields.shape[0], 3], dtype=np.complex128)
    fields[0,:,0] = linearData['Exs.r'].values+1j*linearData['Exs.i'].values
    fields[0,:,1] = linearData['Eys.r'].values+1j*linearData['Eys.i'].values
    fields[0,:,2] = linearData['Ezs.r'].values+1j*linearData['Ezs.i'].values
    fields[1,:,0] = linearData['Exp.r'].values+1j*linearData['Exp.i'].values
    fields[1,:,1] = linearData['Eyp.r'].values+1j*linearData['Eyp.i'].values
    fields[1,:,2] = linearData['Ezp.r'].values+1j*linearData['Ezp.i'].values

    zSize=301
    ySize=101
    data_zArr = np.linspace(-15,15,zSize)
    data_yArr = np.linspace(-5,5,ySize)
    field_Es_y = fields[1,:,1].reshape(zSize, ySize).transpose()
    field_Es_z = fields[1,:,2].reshape(zSize, ySize).transpose()
    field_Es_y_ang = np.arctan2(np.real(field_Es_y), np.imag(field_Es_y))
    field_Es_z_ang = np.arctan2(np.real(field_Es_z), np.imag(field_Es_z))
    field_Es_y_amp = np.log10(np.abs(field_Es_y))*np.sign(field_Es_y_ang)
    field_Es_z_amp = np.log10(np.abs(field_Es_z))*np.sign(field_Es_z_ang)
    field_total_amp = np.log10(np.sqrt(np.abs(field_Es_y)**2+np.abs(field_Es_z)**2))
    # dx, dy = np.gradient(field_total_amp)
    print(f"np.shape: {np.shape(field_total_amp)}")
    # 绘制流线场图 field_Es_yz
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(9.8, 3), num='6. Anisotropy', constrained_layout=True, sharex=True, sharey=False)
    # fig.suptitle(f'Effect of anisotropy, {configNames[idConfig]} configuration', fontsize=16)
    fig.set_dpi(300)
    fig = plt.figure(figsize=(9, 3))
    ax = fig.add_subplot(111)
    # ax.set_aspect('equal')
    # ax.set_xlim([-15, 15])
    # ax.set_ylim([-10, 10])
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    ax.set_title('Electric Field')
    # 等值线图
    X,Y = np.meshgrid(data_zArr, data_yArr)
    U = field_Es_z_amp
    V = field_Es_y_amp
    M = np.hypot(U, V)
    ax.contourf(data_zArr, data_yArr,  field_total_amp, cmap='coolwarm', levels=50, extend='both')
    skipLen=5
    Q = ax.quiver(X[::skipLen,::skipLen], Y[::skipLen,::skipLen], U[::skipLen,::skipLen], V[::skipLen,::skipLen], M[::skipLen,::skipLen], units='x', pivot='tip', width=0.022, scale=1 / 0.15)
    # qk = ax.quiverkey(Q[::5,::5], 0.9, 0.9, 1, r'$1 \frac{m}{s}$', labelpos='E',
    #                 coordinates='figure')
    # ax.streamplot(data_zArr, data_yArr,  field_Es_y_ang, field_Es_z_ang, color='blue')
    # ax.quiver(data_zArr[::5], data_yArr[::5], field_Es_z_amp[::5,::5], field_Es_y_amp[::5,::5])

    ax.plot([-6, -4, -4, -6, -6], [-1, -1, -3,-3,-1], color='red', linewidth=2)
    ax.plot([6, 4, 4, 6, 6], [1, 1, 3, 3, 1], color='yellow', linewidth=2)
    ax.invert_yaxis()
    plt.show()