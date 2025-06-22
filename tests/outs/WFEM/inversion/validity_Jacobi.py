import numpy as np
import pandas as pd
import sys, os
import matplotlib as mpl
import matplotlib.pyplot as plt

if __name__ == '__main__':

    if False:
        # logXinit.size(): 700, logXinit[500]: -3.9431135925e+00, xInit[500]: 2.0000000000e-02
        # 数据拟合项函数值：4.066306855609145e+10,目对500号单元的梯度: -8.474357e+09, 单元X=-3.943114e+00
        # logXinit.size(): 700, logXinit[500]: -3.9431028622e+00, xInit[500]: 2.0000200000e-02
        # 数据拟合项函数值：4.066306686817239e+10,目对500号单元的梯度: -8.474175e+09, 单元X=-3.943103e+00
        # logXinit.size(): 700, logXinit[500]: -3.9431243230e+00, xInit[500]: 1.9999800000e-02
        # 数据拟合项函数值：4.066307025775583e+10,目对500号单元的梯度: -8.474540e+09, 单元X=-3.943124e+00
        x=[2.0000000000e-02, 2.0000200000e-02, 1.9999800000e-02]
        fx=[4.066306855609145e+10, 4.066306686817239e+10, 4.066307025775583e+10]
        dg_jacobi = [-8.474357e+09, -8.474175e+09, -8.474540e+09]
        # dgfd     :-8.439595e+09, -8.473959e+09, -8.508322e+09
        # dg_jacobi:-8.474357e+09, -8.474175e+09, -8.474540e+09
    elif False:
        # logXinit.size(): 13072, logXinit[500]: -3.9431135925e+00, xInit[500]: 2.0000000000e-02
        # 数据拟合项函数值：1.739868916072741e+13,目对500号单元的梯度: 5.905955e+10, 单元X=-3.943114e+00
        # logXinit.size(): 13072, logXinit[500]: -3.9431028622e+00, xInit[500]: 2.0000200000e-02
        # 数据拟合项函数值：1.739868917254024e+13,目对500号单元的梯度: 5.905937e+10, 单元X=-3.943103e+00
        # logXinit.size(): 13072, logXinit[500]: -3.9431243230e+00, xInit[500]: 1.9999800000e-02
        # 数据拟合项函数值：1.739868914892014e+13,目对500号单元的梯度: 5.905973e+10, 单元X=-3.943124e+00
        x=[2.0000000000e-02, 2.0000200000e-02, 1.9999800000e-02]
        fx=[1.739868916072741e+13, 1.739868917254024e+13, 1.739868914892014e+13]
        dg_jacobi = [5.905955e+10, 5.905937e+10, 5.905973e+10]
        # dgfd     :5.906415e+10, 5.905025e+10, 5.903635e+10
        # dg_jacobi:5.905955e+10, 5.905937e+10, 5.905973e+10
    else:
# logXinit.size(): 7488, logXinit[500]: -3.9431243230e+00, xInit[500]: 1.9999800000e-02
# 数据拟合项函数值：8.343813771385552e+11,目对500号单元的梯度: 1.240984e+08, 单元X=-3.943124e+00
# logXinit.size(): 7488, logXinit[500]: -3.9431135925e+00, xInit[500]: 2.0000000000e-02
# 数据拟合项函数值：8.343814091588656e+11,目对500号单元的梯度: 1.240975e+08, 单元X=-3.943114e+00
# logXinit.size(): 7488, logXinit[500]: -3.9431028622e+00, xInit[500]: 2.0000200000e-02
# 数据拟合项函数值：8.343814411792881e+11,目对500号单元的梯度: 1.240967e+08, 单元X=-3.943103e+00

# logXinit.size(): 13072, logXinit[500]: -3.9431028622e+00, xInit[500]: 2.0000200000e-02
# 数据拟合项函数值：7.014639513644113e+12,目对500号单元的梯度: 2.427414e+07, 单元X=-3.943103e+00
# logXinit.size(): 13072, logXinit[500]: -3.9431135925e+00, xInit[500]: 2.0000000000e-02
# 数据拟合项函数值：7.014639514688598e+12,目对500号单元的梯度: 2.430781e+07, 单元X=-3.943114e+00
# logXinit.size(): 13072, logXinit[500]: -3.9431243230e+00, xInit[500]: 1.9999800000e-02
# 数据拟合项函数值：7.014639515735173e+12,目对500号单元的梯度: 2.434148e+07, 单元X=-3.943124e+00
        x= [2.0000200000e-02,2.0000000000e-02,1.9999800000e-02]
        fx=[7.014639513644113e+12, 7.014639514688598e+12, 7.014639515735173e+12]
        dg_jacobi = [2.427414e+07, 2.430781e+07, 2.434148e+07]
    dgfd=[]
    dgfd.append((fx[1]-fx[0])/(x[1]-x[0]))
    dgfd.append((fx[2]-fx[1])/(x[2]-x[1]))
    dgfd.append((fx[2]-fx[0])/(x[2]-x[0]))
    # print(f"dgfd:{dgfd:.6e}")
    print(f"dgfd     :{dgfd[0]:.6e}, {dgfd[1]:.6e}, {dgfd[2]:.6e}")
    print(f"dg_jacobi:{dg_jacobi[0]:.6e}, {dg_jacobi[1]:.6e}, {dg_jacobi[2]:.6e}")
    div = np.array(dg_jacobi) / np.array(dgfd) 
    print(f"div:{div[0]:.6e}, {div[1]:.6e}, {div[2]:.6e}")

    filePath = os.path.abspath(os.path.dirname(__file__))
    ECsersFile = os.path.join(filePath,'jacobiTest', 'EcSers.txt')
    ECsers = np.loadtxt(ECsersFile, dtype=np.float64)
    def ec2LnEC(Ec):
        a = 0.001
        b = 1.0
        return np.log(Ec-a) - np.log(b-Ec)
    def lnEC2Ec(lnEc):
        a = 0.001
        b = 1.0
        return b * np.exp(lnEc) / (1 + np.exp(lnEc)) + a / (1 + np.exp(-lnEc))
    def EC_partial_lnEc(lnEc):
        a = 0.001
        b = 1.0
        return  (b-a)* np.exp(lnEc) / (1 + np.exp(lnEc))**2
    ec_txt = ECsers[:,0]
    lnEc_txt = ECsers[:,1]
    ec_p_lnec_txt = ECsers[:,2]

    lnEC = ec2LnEC(ECsers[:,0])
    ec_p_lnec = EC_partial_lnEc(lnEC)

    print(f"lnec:{lnEC[0:5]}, \nlnec:{lnEc_txt[-5:]}")
    print(f"ec_p_lnec:{ec_p_lnec[0:5]}, \nec_p_lnec:{ec_p_lnec_txt[-5:]}")
    # 绘制图形
    # fig,ax = plt.subplots(figsize=(4, 3))
    # plotx = np.arange(0, len(ECsers), 1)
    # # ax.plot(plotx, lnEc_txt, 'o', markersize=2, color='grey', label='Ec')
    # ax.scatter(plotx, lnEC, s=2, color='black', label='lnEc')
    # ax.scatter(plotx, lnEc_txt, s=2, color='red', label='lnEc_txt')
    # # ax.plot(plotx, ec_p_lnec_txt, 'o', markersize=2, color='red', label='Ec_partial_lnEc')
    # # ax.plot(plotx, ec_p_lnec, 'o', markersize=2, color='green', label='ec_partial_lnEc')
    # ax.set_xlabel('index')
    # ax.set_ylabel('value')
    # ax.legend()
    plt.show()