# cython: language_level=3
import numpy as np
cimport numpy as np #include_dirs=[numpy.get_include()],
np.import_array()#应该是说只要cimport numpy ,就加上这句
from libc.Addcomplex cimport cexp, cpow, csqrt
ctypedef double complex COMPLEX128_t

def elecField_VMD_dirZ(np.ndarray[double] sourceGLocVec, np.ndarray[double] targetGLocVec,
                        double sigma0, double iSource,
                        double sSource, double freqSource):
    cdef double r =np.linalg.norm(sourceGLocVec-targetGLocVec) #2范数
    if np.isclose(r,0.):
        r = 1e-15
    cdef double magMom = iSource*sSource
    cdef double omega = 2*np.pi*freqSource
    cdef double mu0 = 4*np.pi*1e-7
    cdef double mur = 1
    cdef double mu = mu0*mur
    cdef double epsilon0 = 8.854187816292039e-12 
    cdef COMPLEX128_t k = np.sqrt(-1j*omega*mu*sigma0+omega**2 *mu *epsilon0)#E = E eiwt
    cdef double rela_y = targetGLocVec[1]-sourceGLocVec[1]
    cdef double rela_x = targetGLocVec[0]-sourceGLocVec[0]
    cdef double rela_z = targetGLocVec[2]-sourceGLocVec[2]
    cdef np.ndarray[np.complex128_t, ndim=1] Ep = np.zeros(3, dtype = np.complex128)
    cdef COMPLEX128_t para_expikrE = (1j*omega*mu*magMom/(4*np.pi*r**2))*(1j*k*r+1)*np.exp(-1j*k*r)

    Ep[0] = para_expikrE*rela_y/r
    Ep[1] = -para_expikrE*rela_x/r
    Ep[2] = 0.0
    return Ep

def elecField_HMD_dirX(np.ndarray[double] sourceGLocVec, np.ndarray[double] targetGLocVec,
                        double sigma0, double iSource,
                        double sSource, double freqSource):
    cdef double r =np.linalg.norm(sourceGLocVec-targetGLocVec) #2范数
    if np.isclose(r,0.):
        r = 1e-15
    cdef double magMom = iSource*sSource
    cdef double omega = 2*np.pi*freqSource
    cdef double mu0 = 4*np.pi*1e-7
    cdef double mur = 1
    cdef double mu = mu0*mur
    cdef double epsilon0 = 8.854187816292039e-12 
    cdef COMPLEX128_t k = np.sqrt(-1j*omega*mu*sigma0+omega**2 *mu *epsilon0)#E = E eiwt
    cdef double rela_y = targetGLocVec[1]-sourceGLocVec[1]
    cdef double rela_x = targetGLocVec[0]-sourceGLocVec[0]
    cdef double rela_z = targetGLocVec[2]-sourceGLocVec[2]
    cdef np.ndarray[np.complex128_t, ndim=1] Ep = np.zeros(3, dtype = np.complex128)
    cdef np.ndarray[np.complex128_t, ndim=1] Hp = np.zeros(3, dtype = np.complex128)
    cdef COMPLEX128_t para_expikrE =(1j*omega*mu*magMom/(4*np.pi*r**2)) *(1j*k*r+1)*np.exp(-1j*k*r)

    Ep[0] = 0
    Ep[1] =  para_expikrE*rela_z/r
    Ep[2] = -para_expikrE*rela_y/r
    return Ep

def magField_VMD_dirZ(np.ndarray[double] sourceGLocVec, np.ndarray[double] targetGLocVec,
                        double sigma0, double iSource,
                        double sSource, double freqSource):
    cdef double r =np.linalg.norm(sourceGLocVec-targetGLocVec) #2范数
    if np.isclose(r,0.):
        r = 1e-15
    cdef double magMom = iSource*sSource
    cdef double omega = 2*np.pi*freqSource
    cdef double mu0 = 4*np.pi*1e-7
    cdef double mur = 1
    cdef double mu = mu0*mur
    cdef double epsilon0 = 8.854187816292039e-12 
    cdef COMPLEX128_t k = np.sqrt(-1j*omega*mu*sigma0+omega**2 *mu *epsilon0)#E = E eiwt
    cdef double rela_y = targetGLocVec[1]-sourceGLocVec[1]
    cdef double rela_x = targetGLocVec[0]-sourceGLocVec[0]
    cdef double rela_z = targetGLocVec[2]-sourceGLocVec[2]

    cdef np.ndarray[np.complex128_t, ndim=1] Hp = np.zeros(3, dtype = np.complex128)
    cdef COMPLEX128_t para_expikrH =(magMom/(4*np.pi*r**3))*np.exp(-1j*k*r)
    cdef COMPLEX128_t para_addH =(-(k**2) *(r**2) +3j*k*r+3)
    Hp[0] = para_expikrH*((rela_x*rela_z/r**2)*para_addH)
    Hp[1] = para_expikrH*((rela_y*rela_z/r**2)*para_addH)
    Hp[2] = para_expikrH*((rela_z*rela_z/r**2)*para_addH +((k**2) *(r**2) -1j*k*r-1))
    return Hp

def magField_HMD_dirX(np.ndarray[double] sourceGLocVec, np.ndarray[double] targetGLocVec,
                        double sigma0, double iSource,
                        double sSource, double freqSource):
    cdef double r =np.linalg.norm(sourceGLocVec-targetGLocVec) #2范数
    if np.isclose(r,0.):
        r = 1e-15
    cdef double magMom = iSource*sSource
    cdef double omega = 2*np.pi*freqSource
    cdef double mu0 = 4*np.pi*1e-7
    cdef double mur = 1
    cdef double mu = mu0*mur
    cdef double epsilon0 = 8.854187816292039e-12 
    cdef COMPLEX128_t k = np.sqrt(-1j*omega*mu*sigma0+omega**2 *mu *epsilon0)#E = E eiwt
    cdef double rela_y = targetGLocVec[1]-sourceGLocVec[1]
    cdef double rela_x = targetGLocVec[0]-sourceGLocVec[0]
    cdef double rela_z = targetGLocVec[2]-sourceGLocVec[2]
    cdef np.ndarray[np.complex128_t, ndim=1] Ep = np.zeros(3, dtype = np.complex128)
    cdef np.ndarray[np.complex128_t, ndim=1] Hp = np.zeros(3, dtype = np.complex128)

    cdef COMPLEX128_t para_expikrH =(magMom/(4*np.pi*r**3))*np.exp(-1j*k*r)
    cdef COMPLEX128_t para_addH =(-k**2 *r**2 +3*1j*k*r+3)
    Hp[0] = para_expikrH*((rela_x**2/r**2)*para_addH +(k**2 *r**2 -1j*k*r-1) )
    Hp[1] = para_expikrH*((rela_x*rela_y/r**2)*para_addH)
    Hp[2] = para_expikrH*((rela_x*rela_z/r**2)*para_addH)
    return Hp