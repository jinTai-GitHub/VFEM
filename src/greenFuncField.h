#ifndef greenFuncField_H
#define greenFuncField_H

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

#include <iostream>
#include "include/eigen3/Eigen/Dense"  /*线性代数库，编译参数：   -I /usr/include/eigen3/    */
#include "include/eigen3/Eigen/Core"
#include "include/eigen3/Eigen/Geometry"
#include "include/eigen3/Eigen/Sparse"
#include "include/eigen3/unsupported/Eigen/Polynomials" //多项式求解
#include <complex>    /* Standard Library of Complex Numbers */
#include <random>
typedef std::complex<double> COMPLEX128_t;
using namespace std::complex_literals;
const double M_mu0 = 4*M_PI*1e-7; //真空磁导率
const double M_epsilon0 = 8.854187816292039e-12;
/// @brief 使用格林函数计算任意方向的偶极子源的电磁场，时谐因子exp(iwt)
/// 电场格林函数是奇函数(磁偶极子源)
/// 磁场格林函数是偶函数(磁偶极子源)
void greenFuncField(const Eigen::Map<Eigen::Vector3d> sourceDirection,
                        const Eigen::Map<Eigen::Vector3d> receiverXYZ,
                        Eigen::Map<Eigen::Vector3cd> outFieldXYZ,
                        const double &sigmaFullSpace,
                        const double &frequency,
                        const double &magMomnent,
                        const bool &outMagField){
    double omega = 2.0*M_PI*frequency;
    double mur = 1.0;
    double mu = M_mu0*mur;
    double r = receiverXYZ.norm();//2范数，平方和开根号 .lpNorm<2>()
    if (r<1e-10){
        r = 1e-10;
    }
    COMPLEX128_t k = sqrt(-1.0i*omega*mu*sigmaFullSpace +omega*omega *mu *M_epsilon0);
    COMPLEX128_t kr = k*r;
    COMPLEX128_t ikr = 1.0i*kr;
    const Eigen::Vector3d m_hat = sourceDirection.normalized();

    double x = receiverXYZ[0];
    double y = receiverXYZ[1];
    double z = receiverXYZ[2];
    double r2 = r*r;
    double r3 = r2*r;
    Eigen::Matrix3cd outGreenFunc;
    if (outMagField){/*true outField is magnetic field*/
        COMPLEX128_t subA = magMomnent/(4.0*M_PI*r3)*exp(-1.0i*kr);
        COMPLEX128_t sumA = -1.0*kr*kr+3.0*ikr+3.0;
        COMPLEX128_t sumB = kr*kr-ikr-1.0;
        outGreenFunc(0, 0) = subA*(sumA*(x*x/r2) +sumB);
        outGreenFunc(1, 0) = subA*sumA*(y*x/r2);
        outGreenFunc(2, 0) = subA*sumA*(z*x/r2);

        outGreenFunc(0, 1) = subA*sumA*(x*y/r/r);
        outGreenFunc(1, 1) = subA*(sumA*(y*y/r/r) +sumB);
        outGreenFunc(2, 1) = subA*sumA*(z*y/r/r);

        outGreenFunc(0, 2) = subA*sumA*(x*z/r2);
        outGreenFunc(1, 2) = subA*sumA*(y*z/r2);
        outGreenFunc(2, 2) = subA*(sumA*(z*z/r2) +sumB);

        outFieldXYZ = outGreenFunc*m_hat;
    }else{/*false outField is electric field*/
        COMPLEX128_t subA = 1.0i*omega*mu*magMomnent/(4.0*M_PI*r*r)*exp(-1.0i*kr)*(ikr+1.0);
        const double rx = x/r, ry = y/r, rz = z/r;
        // 直接计算 r̂ × m_hat（叉乘）
        outFieldXYZ <<  subA*(ry * m_hat[2] - rz * m_hat[1]),
                        subA*(rz * m_hat[0] - rx * m_hat[2]),
                        subA*(rx * m_hat[1] - ry * m_hat[0]);

        // outGreenFunc<< 0.0,         subA*z/r,       -1.0*subA*y/r, /*第一列*/
        //             -1.0*subA*z/r,  0.0,            subA*x/r, /*第二列*/
        //             subA*y/r,       -1.0*subA*x/r,  0.0;    /*第三列*/
        // outFieldXYZ = outGreenFunc*(sourceDirection.normalized());
        // outGreenFunc(0, 0) = 0.0;
        // outGreenFunc(1, 0) = subA*z/r;
        // outGreenFunc(2, 0) = -1.0*subA*y/r;

        // outGreenFunc(0, 1) = -1.0*subA*z/r;
        // outGreenFunc(1, 1) = 0.0;
        // outGreenFunc(2, 1) = subA*x/r;

        // outGreenFunc(0, 2) = subA*y/r;
        // outGreenFunc(1, 2) = -1.0*subA*x/r;
        // outGreenFunc(2, 2) = 0.0;
    }//endif
    
    }//endFunc
#endif