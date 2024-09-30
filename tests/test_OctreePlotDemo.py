#pandas 读取数据
import pandas as pd
import numpy as np
import sys
import matplotlib.pyplot as plt
from matplotlib import colors
plt.rcParams['font.sans-serif']=['Times New Roman']#设置字体

def plotHexahedron(x,y,z,halfSize,ax,zorder=0):
    #绘制三维六面体素
    #xy面
    ax.plot([x-halfSize, x+halfSize, x+halfSize, x-halfSize, x-halfSize],
            [y-halfSize, y-halfSize, y+halfSize, y+halfSize, y-halfSize],
            [z-halfSize, z-halfSize, z-halfSize, z-halfSize, z-halfSize], color='k',zorder=zorder)
    #上面
    ax.plot([x-halfSize, x+halfSize, x+halfSize, x-halfSize, x-halfSize],
            [y-halfSize, y-halfSize, y+halfSize, y+halfSize, y-halfSize],
            [z+halfSize, z+halfSize, z+halfSize, z+halfSize, z+halfSize], color='k',zorder=zorder)
    #xz面
    ax.plot([x-halfSize, x+halfSize, x+halfSize, x-halfSize, x-halfSize],
            [y-halfSize, y-halfSize, y-halfSize, y-halfSize, y-halfSize],
            [z-halfSize, z-halfSize, z+halfSize, z+halfSize, z-halfSize], color='k',zorder=zorder)
    ax.plot([x-halfSize, x+halfSize, x+halfSize, x-halfSize, x-halfSize],
            [y+halfSize, y+halfSize, y+halfSize, y+halfSize, y+halfSize],
            [z-halfSize, z-halfSize, z+halfSize, z+halfSize, z-halfSize], color='k',zorder=zorder)
    #yz面
    ax.plot([x-halfSize, x-halfSize, x-halfSize, x-halfSize, x-halfSize],
            [y-halfSize, y-halfSize, y+halfSize, y+halfSize, y-halfSize],
            [z-halfSize, z+halfSize, z+halfSize, z-halfSize, z-halfSize], color='k',zorder=zorder)
    ax.plot([x+halfSize, x+halfSize, x+halfSize, x+halfSize, x+halfSize],
            [y-halfSize, y-halfSize, y+halfSize, y+halfSize, y-halfSize],
            [z-halfSize, z+halfSize, z+halfSize, z-halfSize, z-halfSize], color='k',zorder=zorder)

if __name__ == '__main__':
    #读取数据
    #如果有输入参数，则使用输入参数，否则使用默认路径
    if(len(sys.argv)>1):
        filePath=sys.argv[1]
    else:
        filePath="E:/Documents/Auther_JintaiPhD/code/VFEM/tests/outs/test_Octree_div03.csv"
    print(f"loadFile: {filePath}")
    sys.stdout.flush()
    data = pd.read_csv(filePath)
    #转化为numpy数组
    pointNum = np.sum(data[['pointsLen']].to_numpy())
    data = data[['x', 'y', 'z', 'depth',]].to_numpy()
    Len = np.max(data[:,0])-np.min(data[:,0])
    print(f"Len: {Len}")
    print(f"pointNum: {pointNum}")
    maxDepth=6
    print(f"baseNum: {2**(maxDepth*3)}")
    color = data[:,-1].copy()
    data[:,-1] = 64/np.power(2.0, data[:,-1]) # 转化为halfSize
    #绘制三维图
    fig = plt.figure(dpi=200,figsize=(4,3))
    ax = fig.add_subplot(111, projection='3d')
    mngr = plt.get_current_fig_manager()
    plt.subplots_adjust(left=0.1, right=0.9, bottom=0.15, top=0.9, wspace=0.2, hspace=0.3)
    mngr.window.wm_geometry("+1580+210")  # 调整窗口在屏幕上弹出的位置
    #调整图幅窗口位置
    #绘制三维散点图
    #生成7个渐变的颜色
    #给出7个渐变颜色
    blue_to_red_gradient = [
        "#0000FF",  # 蓝色
        "#000080",  # 深蓝色
        "#4B0082",  # 靛蓝色
        "#00416A",  # 钴蓝色
        "#007FFF",  # 深天蓝色
        "#00BFFF",  # 天蓝色
        "#ADD8E6",  # 浅蓝色
        "#87CEFA",  # 浅天蓝色
        "#B0E0E6",  # 浅蓝色
        "#E0FFFF"   # 浅蓝色
        ]
    cmap = colors.ListedColormap(blue_to_red_gradient)
    norm = colors.BoundaryNorm([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], cmap.N)
    if True:
        # s3d=ax.scatter(data[:,0], data[:,1], data[:,2], s=20*Len*data[:,-1], c=color, cmap=cmap, norm=norm,marker='o')
        s3d=ax.scatter(data[::4,0], data[::4,1], data[::4,2], c=color[::4], cmap=cmap, norm=norm,marker='o')
        # 绘制colorbar
        plt.title('Octree Plot', fontsize=12)
        plt.colorbar(s3d,ticks=range(10), label='Depth', cmap=cmap, norm=norm)
    else:
        for i in range(data.shape[0]):
            plotHexahedron(data[i,0], data[i,1], data[i,2], data[i,3], ax, zorder=data[i,3])
        ax.plot([64, 64], [0, 64], [64, 64], color='r',zorder=10)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    plt.show()