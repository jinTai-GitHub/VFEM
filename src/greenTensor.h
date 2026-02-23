#ifndef greenTensor_H
#define greenTensor_H
#if defined(_MSVC_LANG)// 特定于 MSVC 的代码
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
// #include <complex.h>//c99 not used here
#include <complex>
#include <cmath>//sqrt()
#include <stdio.h>
#include <iostream>
using namespace std::complex_literals;// i defination of pure representing pure imaginary number(function)
typedef std::complex<double> COMPLEX128_t;

/// @brief 磁格林函数
/// @param p_source_1d3  地下点，积分点
/// @param psLen_3 
/// @param p_target_1d3 目标点
/// @param ptLen_3 
/// @param outTensor_2d33 输出矩阵
/// @param outLen_9 
/// @param sigma0 空气电导率
/// @param freqSource 
void greenTensorH(double *p_source_1d3, size_t psLen_3,
    double *p_target_1d3, size_t ptLen_3,
    COMPLEX128_t *outTensor_2d33, size_t outLen_9,
    COMPLEX128_t sigma0, double freqSource){
    const double mu0 = 4.0*M_PI*1e-7;
    const double epsilon0 = 8.854187816292039e-12;

    double rela_x = p_target_1d3[0]-p_source_1d3[0];
    double rela_y = p_target_1d3[1]-p_source_1d3[1];
    double rela_z = p_target_1d3[2]-p_source_1d3[2];

    double R = std::sqrt(rela_x*rela_x+rela_y*rela_y+rela_z*rela_z);
    double omega = 2.0*M_PI*freqSource;

    double mur = 1.0;
    double mu = mu0*mur;

    COMPLEX128_t k  = sqrt(omega*omega*mu*epsilon0 -1.0i*omega*mu*sigma0);
    COMPLEX128_t ikr = 1.0i*k*R;
    COMPLEX128_t paraA =(1.0+ikr)*exp(-ikr)/(4.0*M_PI*R*R*R);
    
    outTensor_2d33[0*3+0] = 0.0;
    outTensor_2d33[0*3+1] = paraA*rela_z;
    outTensor_2d33[0*3+2] = paraA*-1.0*rela_y;

    outTensor_2d33[1*3+0] = paraA*-1.0*rela_z;
    outTensor_2d33[1*3+1] = 0.0;
    outTensor_2d33[1*3+2] = paraA*rela_x;

    outTensor_2d33[2*3+0] = paraA*rela_y;
    outTensor_2d33[2*3+1] = paraA*-1.0*rela_x;
    outTensor_2d33[2*3+2] = 0.0;
    }

#endif