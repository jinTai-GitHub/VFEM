import numpy as np
import matplotlib.pyplot as plt 
from scipy.special import sici
from empymod.filters import key_201_CosSin_2012 as key201Filt
from scipy import interpolate
import scienceplots


def plotMat(mat):
    fig,axes = plt.subplots(1,1,figsize=(3,3),dpi=300)
    axes.matshow(mat)
    plt.tight_layout()
def invFromSVDdecompose(matA):
    # SVD分解，返回 u,s,vt 
    u,s,vt = np.linalg.svd(matA,full_matrices=1,compute_uv=1)
    M = np.size(u,1)
    N = np.size(vt,0)
    S1 = np.zeros((M, N))# s^-1
    S1[:N, :N] = np.diag(1/s)
    invA = np.dot(np.dot(vt.transpose(), S1.transpose()), u.transpose())
    return invA

def SternbergRelation_F2T(freqs):
    return 0.194/freqs
def SternbergRelation_T2F(times):
    return 0.194/times

def AngleOf(Xjkl, Yjkl):
    vecJK = np.array([Xjkl[1]-Xjkl[0], Yjkl[1]-Yjkl[0]])
    vecJK = vecJK/np.linalg.norm(vecJK)
    vecKL = np.array([Xjkl[2]-Xjkl[1], Yjkl[2]-Yjkl[1]])
    vecKL = vecKL/np.linalg.norm(vecKL)
    theta = np.arccos(np.dot(vecJK, vecKL))
    s = np.sign( np.arcsin(np.cross(vecJK, vecKL)) ) #角度=s*abs(theta)
#     w = np.cross(vecJK, vecKL)
    return s*np.abs(theta)

def SlopeOf(Xjkl, Yjkl):
    vecJK = np.array([Xjkl[1]-Xjkl[0], Yjkl[1]-Yjkl[0]])
    vecJK = vecJK/np.linalg.norm(vecJK)
    vecKL = np.array([Xjkl[2]-Xjkl[1], Yjkl[2]-Yjkl[1]])
    vecKL = vecKL/np.linalg.norm(vecKL)
    theta = np.arccos(np.dot(vecJK, vecKL))
    s = np.sign( np.arcsin(np.cross(vecJK, vecKL)) ) #角度=s*abs(theta)
    return np.abs(theta)

def LocateBaseAngle(AxminsbNorm, xNorm):
    logx = np.log10(AxminsbNorm)
    logy = np.log10(xNorm)
    cornerSize = np.size(logx)-2
    corners = np.zeros(cornerSize)
    for kID in range(cornerSize):
        corners[kID] = AngleOf(logx[kID:kID+3], logy[kID:kID+3])#k是拐角ID，所以不-1
    chooseValue = np.abs(corners+0.5*np.pi)
    cornerIDs = chooseValue.argsort()[:2]
    return cornerIDs[np.where(corners[cornerIDs]<0)]+1#返回角度为负数的那些

def pos(data):
    """Return positive data; set negative data to NaN."""
    return np.where(data > 0, data, np.nan)
def hz(t, res, r, m=1.):#均匀半空间时间域响应
    r"""Return equation 4.69a, Ward and Hohmann, 1988.
    Switch-off response (i.e., Hz(t)) of a homogeneous isotropic half-space,
    where the vertical magnetic source and receiver are at the interface.
    Parameters
    ----------
    t : array
        Times (t)
    res : float
        Halfspace resistivity (Ohm.m)
    r : float
        Offset (m)
    m : float, optional
        Magnetic moment, default is 1.

    Returns
    -------
    hz : array
        Vertical magnetic field (A/m)

    """
    theta = np.sqrt(mu_0/(4*res*t))
    theta_r = theta*r

    s = 9/(2*theta_r**2)*erf(theta_r) - erf(theta_r)
    s -= (9/theta_r+4*theta_r)*np.exp(-theta_r**2)/np.sqrt(np.pi)
    s *= m/(4*np.pi*r**3)
    return s
def dhzdt(t, res, r, m=1.):
    r"""Return equation 4.70, Ward and Hohmann, 1988.

    Impulse response (i.e., dHz(t)/dt) of a homogeneous isotropic half-space,
    where the vertical magnetic source and receiver are at the interface.

    Parameters
    ----------
    t : array
        Times (t)
    res : float
        Halfspace resistivity (Ohm.m)
    r : float
        Offset (m)
    m : float, optional
        Magnetic moment, default is 1.

    Returns
    -------
    dhz : array
        Time-derivative of the vertical magnetic field (A/m/s)

    """
    theta = np.sqrt(mu_0/(4*res*t))
    theta_r = theta*r

    s = (9 + 6 * theta_r**2 + 4 * theta_r**4) * np.exp(-theta_r**2)
    s *= -2 * theta_r / np.sqrt(np.pi)
    s += 9 * erf(theta_r)
    s *= -(m*res)/(2*np.pi*mu_0*r**5)

    return s

def TSVD(A, y, L=None):
    m, n = np.shape(A) #m>n, 不然没解
    y.reshape((m,1))
    u, s, vt = np.linalg.svd(A, full_matrices=1, compute_uv=1)
    v = np.transpose(vt)
    ut = np.transpose(u)
    # kvalue = np.arange(freq.size-1)+1 #k<n
    xMat = np.zeros((n,m))
    p = np.linalg.matrix_rank(A) #p<n
    xNorm2 = np.zeros(p)
    #转化到对数
    for idk in range(p):
        for i in range(idk):
            xMat[:,idk] += np.dot(np.dot(u[:,i].T, y)/s[i], v[:,i])
            xNorm2[idk]+= (np.dot(u[:,i].T, y)/s[i])**2 
    Ax_mins_y_Norm2 = np.zeros(p)
    for k in range(p):
        for i in range(k+1, n):
            Ax_mins_y_Norm2[k] += np.dot(u[:,i].T, y)**2
    if L:
        for k in range(p):
            xNorm2[k] = np.dot(xMat[:,k].T @ L.transpose(), L @ xMat[:,k])

    return xMat, xNorm2, Ax_mins_y_Norm2 

def AdaptLcurve(xMat, xNorm2, Ax_mins_y_Norm2):
    p = np.size(xNorm2)
    pList = []
    pHat = min(5, p-1)
    while pHat<2*(p-1):
        pHat = min(pHat, p-1)
        pID = np.linspace(0,p-1,pHat+1).astype(int)
        pList.extend(LocateBaseAngle(Ax_mins_y_Norm2[pID], xNorm2[pID]))
        tempSet = set(pList) #去重
        pList = list(tempSet)
        pList.sort(reverse = False)#从小到大排序
        pHat *=2
    print(pList)

    #step2 
    if len(pList)==1:
        pkID = pList[0]
    else:
        slopes = np.zeros(len(pList))
        for index, pID in enumerate(pList):
            tempX = np.log10(Ax_mins_y_Norm2[pID])-np.log10(Ax_mins_y_Norm2[pID-1])
            tempY = np.log10(xNorm2[pID])-np.log10(xNorm2[pID-1])
            slopes[index] = SlopeOf([1, 0, tempX] ,[0, 0, tempY] )
        del tempX, tempY

    if max(slopes)<np.pi/4:
    #     A= np.where(slopes==max(slopes))
        finalPintID = pList[-1]
    else:
        angles = np.zeros(len(pList))
        tempLogx = np.log10(Ax_mins_y_Norm2)
        tempLogy = np.log10(xNorm2)
        for index, pID in enumerate(pList):
            angles[index] = AngleOf(tempLogx[pID-1:pID+2], tempLogy[pID-1:pID+2])#计算第pID点的拐角
            if angles[index]<0:
                angles[index]+np.pi         
        parray = np.array(pList)
        PointID = parray[np.intersect1d(
                                np.where(slopes>np.pi/4),
                                np.where(angles<0 ))]
        finalPintID = min(PointID)#为啥？？？？？？？？？？
        # finalPintID = PointID[-1]
    print(r'$\lambda$ =kOptmized =', finalPintID)
    # fig,ax = plt.subplots(1,1,figsize=(4,3),dpi=150)
    # with plt.style.context(['science','no-latex']):
    #     ax.loglog(Ax_mins_y_Norm2, xNorm2,'ko-',markersize=1, label='L-curve')
    #     ax.scatter(Ax_mins_y_Norm2[pList], xNorm2[pList], c ='g',s=10, label = 'corners')
    #     # for textID in range(len(pList) ):
    #     #     ax.text(Ax_mins_y_Norm2[pList[textID]], xNorm2[pList[textID]], str(pList[textID]), c ='g')
    #     ax.scatter(Ax_mins_y_Norm2[finalPintID], xNorm2[finalPintID], c ='r',s=20, label = 'choosed corners')
    #     ax.set_title('L-curve')
    #     ax.set_ylabel(r'$|x|_2$')
    #     ax.set_xlabel(r'$|Ax-b|_2$')
    #     ax.legend(loc = 'best',frameon=False)
    #     ax.annotate("(a)", xy=(0.05, 0.9), xycoords='axes fraction', fontsize=14)
    # fig.savefig('Lcurve.png', dpi=300, bbox_inches='tight')

    # fig=plt.figure(figsize=(4,3), dpi=150)
    # plt.loglog(Ax_mins_y_Norm2, xNorm2,'ko-',markersize=1, label='L-curve')
    # plt.scatter(Ax_mins_y_Norm2[pList], xNorm2[pList], c ='g',s=10, label = 'corners')
    # for textID in range(len(pList) ):
    #     plt.text(Ax_mins_y_Norm2[pList[textID]], xNorm2[pList[textID]], str(pList[textID]), c ='g')
    # plt.scatter(Ax_mins_y_Norm2[finalPintID], xNorm2[finalPintID], c ='r',s=20, label = 'choosed corners')
    # plt.title('L-curve')
    # plt.ylabel(r'$|x|_2$')
    # plt.xlabel(r'$|Ax-b|_2$')
    # plt.legend(loc = 'best',frameon=False)
    # plt.savefig('Lcurve.png', dpi=300, bbox_inches='tight')



    return xMat[:,finalPintID]

def calA_poly(time,freq):
    #polynomial approximation method
    freqDataLen = np.size(freq,0)
    omega = np.pi*2*freq
    timeDataLen = np.size(time,0)
    w = np.zeros((timeDataLen, freqDataLen))
    M = np.zeros((timeDataLen, freqDataLen))

    freqCal = np.append(freq, freq[-1]*(freq[-1]/freq[-2]) )
    omegaCal = 2*np.pi*freqCal
    # 计算wij
    for i in range(timeDataLen):
        for j in range(freqDataLen):
            w[i,j] = 2/np.pi*( (np.cos(omegaCal[j+1]*time[i])-np.cos(omegaCal[j]*time[i]))
                                    /(omegaCal[j+1]-omegaCal[j])
                            )
    #计算M
    for i in range(timeDataLen):
        for j in range(freqDataLen):
            if j==0:
                M[i,j] = 0-w[i,0]
            elif j==(freqDataLen-1):
                M[i,j] = w[i,-1]-0
            else:
                M[i,j] = w[i,j-1]-w[i,j]
    #计算L矩阵
    Lleft = np.diag(1/time**2)
    Lright = np.diag(1/omega)
    L =np.dot( np.dot(Lleft,M), Lright)
    return L

def calA_spec(time,freq):
    m = np.size(time)
    omega = np.zeros(np.size(freq)+1) #假设第一个频率为0
    omega[1:] = 2*np.pi*freq
    n = np.size(omega)
    M = n
    A = np.zeros((m, M))
    for idt in range(m):
        t = time[idt]
        A[idt,1] += (-2/np.pi)*np.sin(omega[1]*t)/(omega[1]*t)
        for idj in range(1, M-2):
            deltaOmegaJ = omega[idj+1]-omega[idj]
            _,CiTop = sici(omega[idj+1]*t)
            _,CiBot = sici(omega[idj]*t)
            A[idt,idj] += (-2/np.pi)*omega[idj+1]/deltaOmegaJ*(CiTop-CiBot)
            
            A[idt,idj] += -(-2/np.pi)*(np.sin(omega[idj+1]*t)- np.sin(omega[idj]*t))/(deltaOmegaJ*t)
            # print(A[idt,idj])
            A[idt,idj+1] += -(-2/np.pi)*omega[idj]/deltaOmegaJ*(CiTop-CiBot)
            A[idt,idj+1] += (-2/np.pi)*(np.sin(omega[idj+1]*t)- np.sin(omega[idj]*t))/(deltaOmegaJ*t)
            # print(A[idt,idj+1])
    outA = A[:,1:]#第0列没有值，而且对应的频率域也没有值，还要减去1后长度才符合标准
    return outA

def genWmat(freqDataLen):
    WDataFreq = np.zeros((freqDataLen-1, freqDataLen)) 
    for idW in range(freqDataLen-1):
        WDataFreq[idW][idW] = -1
        WDataFreq[idW][idW+1] = 1
    return WDataFreq
def timeToFreqData(time, timeData, freq):
    freqDataLen = np.size(freq,0)
    AA = calA_spec(time, freq)
    # xMat, LxNorm2, Ax_mins_y_Norm2 = TSVD(AA, timeData)

    # #求模型光滑矩阵W
    WDataFreq =genWmat(freqDataLen)
    lams = np.logspace(-5, -1, 101)
    xMat = np.zeros((len(freq), len(lams)))
    LxNorm2 = np.zeros(len(lams))
    Ax_mins_y_Norm2 = np.zeros(len(lams))
    for idx,lam_L in enumerate(lams):
        xMat[:,idx]= np.linalg.pinv(AA.T @ AA +lam_L*WDataFreq.T@WDataFreq)@AA.T@timeData
        LxNorm2[idx] = np.dot(xMat[:,idx].T @ WDataFreq.transpose(), WDataFreq @ xMat[:,idx])
        Ax_mins_y_Norm2[idx] = np.linalg.norm(AA@xMat[:,idx]-timeData, ord=2)
    
    freqData = AdaptLcurve(xMat[:,::-1], LxNorm2[::-1], Ax_mins_y_Norm2[::-1])
    # lam_L = 1e-3
    # lam_L = 9.82e-1
    # freqData = np.linalg.pinv(AA.T @ AA + lam_L*WDataFreq.T@WDataFreq)@AA.T@timeData  
    return freqData

def timeToFreqData_lams(time, timeData, freq, lams):
    freqDataLen = np.size(freq,0)
    AA = calA_poly(time, freq)
    # #求模型光滑矩阵W
    WDataFreq =genWmat(freqDataLen)
    out_fHz_num =[]
    for idx, lam_L in enumerate(lams):
        out_fHz_num.append(np.linalg.pinv(AA.T @ AA +lam_L*WDataFreq.T@WDataFreq)@AA.T@timeData)
    return out_fHz_num

#定义综合频率结果计算函数
def Imf(omega, freq, ImFreq,ipo3):
    if omega>2*np.pi*max(freq):
        return ImFreq[-1]*1
    if omega<2*np.pi*min(freq):
        return omega/2/np.pi * np.mean(ImFreq[0:1]/freq[0:1])
#       return interpolate.splev(omega/2/np.pi,ipo3)
    else:
        return interpolate.splev(omega/2/np.pi,ipo3)
def freqToTimeData_FCT(freq, fhz_num, time):
    dlf = key201Filt()# dlf.base dlf.cos dlf.sin
    #时间域响应可以用频率响应的虚部或者实部去计算，这里公式用的虚部
    freqImag = fhz_num.imag
    # #构建样条插值函数
    ipo = interpolate.splrep(freq, freqImag, k=3)
    tHz_num = np.zeros(np.size(time))
    alpha = -2/np.pi
    for ID in range(np.size(time)):
        omegas = dlf.base/time[ID]
        ImFIPValues = np.zeros(np.size(omegas))
        for IDf in range(np.size(dlf.base)):
            ImFIPValues[IDf]= Imf(omegas[IDf], freq, freqImag, ipo)
        tHz_num[ID]= np.sum(np.dot(ImFIPValues/omegas, dlf.cos))/time[ID]*alpha
    return tHz_num

def freqToTimeData(freq, fhz_num, time):
    freqDataLen = np.size(freq,0)
    timeDataLen = np.size(time,0)
    freqImag = fhz_num.imag
    omega = np.pi*2*freq
    w = np.zeros((timeDataLen, freqDataLen))
    M = np.zeros((timeDataLen, freqDataLen))
    freqCal = np.append(freq, freq[-1]*(freq[-1]/freq[-2]) )
    omegaCal = 2*np.pi*freqCal
    # 计算wij
    for i in range(timeDataLen):
        for j in range(freqDataLen):
            w[i,j] = 2/np.pi*( (np.cos(omegaCal[j+1]*time[i])-np.cos(omegaCal[j]*time[i]))
                                    /(omegaCal[j+1]-omegaCal[j]) )
    #计算M
    for i in range(timeDataLen):
        for j in range(freqDataLen):
            if j==0:
                M[i,j] = 0-w[i,0]
            elif j==(freqDataLen-1):
                M[i,j] = w[i,-1]-0
            else:
                M[i,j] = w[i,j-1]-w[i,j]
    del freqCal, omegaCal
    Lleft = np.diag(1/time**2)
    Lright = np.diag(1/omega)
    L = np.dot( np.dot(Lleft,M), Lright)
    tHz_num = np.dot(L, freqImag).flatten()
    return tHz_num

if __name__=="__main__":
    import empymod
    import numpy as np
    from scipy.special import erf
    import matplotlib.pyplot as plt
    from scipy.constants import mu_0
    plt.rc('font', family='Times New Roman')

    time = np.logspace(-4, -2, 21)
    freq_0 = SternbergRelation_T2F(time[-1])/10
    freq_max = SternbergRelation_T2F(time[0])*2
    freq = np.logspace(np.log10(freq_0), np.log10(freq_max), 21)

    # Survey parameters
    radius = 50
    area = radius**2*np.pi
    # freq = np.logspace(-1, np.log10(2e5), 101)
    src = [radius, 0, 0, 90, 0]
    rec = [0, 0, 0, 0, 90]
    depth = 0
    res = [2e14, 100]
    strength = area/(radius/2)
    mrec = True
    # Computation
    inp = {'src': src, 'rec': rec, 'depth': depth, 'res': res,
        'freqtime': freq, 'strength': strength, 'mrec': mrec,
        'verb': 1}
    #频率域响应
    fhz_num = empymod.bipole(**inp)

    ######################################################
    # Survey parameters
    radius = 50
    area = radius**2*np.pi
    # time = np.logspace(-8, 0, 101)
    src = [radius, 0, 0, 90, 0]
    rec = [0, 0, 0, 0, 90]
    depth = 0
    res = [2e14, 100]
    strength = area/(radius/2)
    mrec = True
    eperm =[1,1]
    # Computation
    inp = {'src': src, 'rec': rec, 'depth': depth, 'res': res,
        'freqtime': time, 'strength': strength, 'mrec': mrec,
        'epermH': eperm, 'verb': 1}

    hz_num = empymod.bipole(signal=-1, **inp)
    dhz_num = empymod.bipole(signal=0, **inp)

    if True:
        imagHz0 = timeToFreqData(time, hz_num, freq)
        fig,ax = plt.subplots(1,1,figsize=(4,3),dpi=150)
        with plt.style.context(['science','no-latex']):
            ax.loglog(freq, pos(fhz_num.imag), 'k-', label='$H_z$(F-domain)')
            ax.loglog(freq, pos(-fhz_num.imag), 'k--', )
            ax.scatter(freq, pos(imagHz0), c='r', s=2, label='Transformed HzImag')
            ax.scatter(freq, pos(-imagHz0), c='r', s=2)
            ax.set_title('$H_z$ field')
            ax.set_xlabel('freq(Hz)')
            ax.set_ylabel('$H_z$ field'+'(A/m)')
            ax.legend(loc = 'best',frameon=False)
            plt.show()
        ax.annotate("(b)", xy=(0.05, 0.9), xycoords='axes fraction', fontsize=14)
        # fig.savefig('HzImag.png', dpi=300, bbox_inches='tight')


    if False:
        lams =[1e-3]
        fHzdatas = timeToFreqData_lams(time, hz_num, freq, lams)
        fig=plt.figure(figsize=(4,3), dpi=300)
        ax1= fig.subplots()
        ax1.loglog(freq, pos(fhz_num.imag), 'k-', label='$H_z$(F-domain)')
        ax1.loglog(freq, pos(-fhz_num.imag), 'k--', )
        ax2=ax1.twinx()
        for idx,fdata in enumerate(fHzdatas):
            ax2.loglog(freq, pos(fdata), 'ro-',markersize=2, label='Transformed HzImag')
            ax2.loglog(freq, pos(-fdata), 'ro--',markersize=2, )
        ax1.set_title('$H_z$ field  (time domain)')
        ax1.set_xlabel('freq(Hz)')
        ax1.set_ylabel('$H_z$ field'+'(A/m)')
        ax1.legend(loc = 'best')
        plt.show()

    if False:
        tHz_num = freqToTimeData(freq, fhz_num, time)
        tHz_numFCT = freqToTimeData_FCT(freq, fhz_num, time)
        fig=plt.figure(figsize=(4,3), dpi=300)
        ax1= fig.subplots()
        ax1.loglog(time, pos(hz_num), 'k-', label='$H_z$(T-domain)')
        ax1.loglog(time, pos(-hz_num), 'k--', )
        ax1.loglog(time, pos(tHz_num), 'ro-', markersize=1, label='Transformed HzImag')
        ax1.loglog(time, pos(-tHz_num), 'ro--', markersize=1, )
        ax1.loglog(time, pos(tHz_numFCT), 'bo-', markersize=1, label='Transformed HzImag')
        ax1.loglog(time, pos(-tHz_numFCT), 'bo--', markersize=1, )
        ax1.set_title('频率域转时间域测试')
        ax1.set_xlabel('time(s)')
        ax1.set_ylabel('$H_z$ field'+'(A/m)')
        ax1.legend(loc = 'best')
        plt.show()
