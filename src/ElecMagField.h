#ifndef magDipole_FullSpace_H
#define magDipole_FullSpace_H

#if defined(_MSVC_)// 特定于 MSVC 的代码
    #define _USE_MATH_DEFINES
    #include <math.h>
#elif defined(__INTEL_COMPILER)// 特定于 Intel 编译器的代码
    #define _USE_MATH_DEFINES
    #include <math.h>
#elif defined(__GNUC__)// 特定于 g++ 编译器的代码
    #define _USE_MATH_DEFINES
    #include <math.h>
#else
    #define _USE_MATH_DEFINES
    #include <math.h>
#endif
#include "base.h"

#include <stdio.h>
#include <complex>
using namespace std::complex_literals;// i defination of pure representing pure imaginary number(function)
typedef std::complex<double> COMPLEX128_t;

const double M_mu0 = 4*M_PI*1e-7;// M_PI 
const double M_epsilon0 = 8.854187816292039e-12;

void elecField_VMD_dirZ(double *sourceLocPtr, size_t  sourceLocLen,
                        double *targetLocPtr, size_t  targetLocLen,
                        COMPLEX128_t *outFieldPtr_Ep, size_t  outFieldLen,
                        double sigma0, double iSource,
                        double sSource, double freqSource){
    double rela_y = targetLocPtr[1]-sourceLocPtr[1];
    double rela_x = targetLocPtr[0]-sourceLocPtr[0];
    double rela_z = targetLocPtr[2]-sourceLocPtr[2];
    double r = sqrt(rela_x*rela_x +rela_y*rela_y+rela_z*rela_z);
    if (r<1e-15){
        r = 1e-15;
    }
    double magMom = iSource*sSource;
    double omega = 2.0*M_PI*freqSource;
    double mur = 1.0;
    double mu = M_mu0*mur;

    COMPLEX128_t k = sqrt(-1i*omega*mu*sigma0 +omega*omega *mu *M_epsilon0);//E = E eiwt
    COMPLEX128_t para_expikrE = ( 1i*omega*mu*magMom/(4.0*M_PI*r*r))*( 1i*k*r+1.0)*exp(-1i*k*r);

    outFieldPtr_Ep[0] = para_expikrE*rela_y/r;
    outFieldPtr_Ep[1] = -para_expikrE*rela_x/r;
    outFieldPtr_Ep[2] = 0.0;

    }
void elecField_HMD_dirX(double *sourceLocPtr, size_t  sourceLocLen,
                        double *targetLocPtr, size_t  targetLocLen,
                        COMPLEX128_t *outFieldPtr_Ep, size_t  outFieldLen,
                        double sigma0, double iSource,
                        double sSource, double freqSource){
    double rela_y = targetLocPtr[1]-sourceLocPtr[1];
    double rela_x = targetLocPtr[0]-sourceLocPtr[0];
    double rela_z = targetLocPtr[2]-sourceLocPtr[2];
    double r = sqrt(rela_x*rela_x +rela_y*rela_y+rela_z*rela_z);
    if (r<1e-15){
        r = 1e-15;
    }
    double magMom = iSource*sSource;
    double omega = 2.0*M_PI*freqSource;
    double mur = 1.0;
    double mu = M_mu0*mur;

    COMPLEX128_t k = sqrt(-1i*omega*mu*sigma0 +omega*omega *mu *M_epsilon0);//E = E eiwt
    COMPLEX128_t para_expikrE = (1i*omega*mu*magMom/(4.0*M_PI*r*r)) *(1i*k*r+1.0)*exp(-1i*k*r);

    outFieldPtr_Ep[0] = 0.0;
    outFieldPtr_Ep[1] =  para_expikrE*rela_z/r;
    outFieldPtr_Ep[2] = -para_expikrE*rela_y/r;

    }
    void magField_VMD_dirZ(double *sourceLocPtr, size_t  sourceLocLen,
                        double *targetLocPtr, size_t  targetLocLen,
                        COMPLEX128_t *outFieldPtr_Hp, size_t  outFieldLen,
                        double sigma0, double iSource,
                        double sSource, double freqSource){
    double rela_y = targetLocPtr[1]-sourceLocPtr[1];
    double rela_x = targetLocPtr[0]-sourceLocPtr[0];
    double rela_z = targetLocPtr[2]-sourceLocPtr[2];
    double r = sqrt(rela_x*rela_x +rela_y*rela_y+rela_z*rela_z);
    if (r<1e-15){
        r = 1e-15;
    }
    double magMom = iSource*sSource;
    double omega = 2.0*M_PI*freqSource;
    double mur = 1.0;
    double mu = M_mu0*mur;
    COMPLEX128_t k = sqrt(-1i*omega*mu*sigma0 +omega*omega *mu *M_epsilon0);//E = E eiwt

    COMPLEX128_t para_expikrH =(magMom/(4.0*M_PI*pow(r,3.0)))*exp(-1i*k*r);
    COMPLEX128_t para_addH =(-(k*k)*(r*r) +3.0i*k*r+3.0);
    outFieldPtr_Hp[0] = para_expikrH*((rela_x*rela_z/(r*r))*para_addH);
    outFieldPtr_Hp[1] = para_expikrH*((rela_y*rela_z/(r*r))*para_addH);
    outFieldPtr_Hp[2] = para_expikrH*((rela_z*rela_z/(r*r))*para_addH +((k*k) *(r*r) -1i*k*r-1.0));
    }


    void magField_HMD_dirX(double *sourceLocPtr, size_t  sourceLocLen,
                        double *targetLocPtr, size_t  targetLocLen,
                        COMPLEX128_t *outFieldPtr_Hp, size_t  outFieldLen,
                        double sigma0, double iSource,
                        double sSource, double freqSource){
    double rela_y = targetLocPtr[1]-sourceLocPtr[1];
    double rela_x = targetLocPtr[0]-sourceLocPtr[0];
    double rela_z = targetLocPtr[2]-sourceLocPtr[2];
    double r = sqrt(rela_x*rela_x +rela_y*rela_y+rela_z*rela_z);
    if (r<1e-15){
        r = 1e-15;
    }
    double magMom = iSource*sSource;
    double omega = 2.0*M_PI*freqSource;
    double mur = 1.0;
    double mu = M_mu0*mur;
    COMPLEX128_t k = sqrt(-1i*omega*mu*sigma0 +omega*omega *mu *M_epsilon0);//E = E eiwt

    COMPLEX128_t para_expikrH =(magMom/(4.0*M_PI*pow(r,3.0)))*exp(-1i*k*r);
    COMPLEX128_t para_addH =(-k*k *r*r +3.0*1i*k*r+3.0);
    outFieldPtr_Hp[0] = para_expikrH*((rela_x*rela_x/(r*r))*para_addH +(k*k *r*r -1i*k*r-1.0) );
    outFieldPtr_Hp[1] = para_expikrH*((rela_x*rela_y/(r*r))*para_addH);
    outFieldPtr_Hp[2] = para_expikrH*((rela_x*rela_z/(r*r))*para_addH);
    }
#endif