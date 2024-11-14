#ifndef inversion_hpp
#define inversion_hpp
#include "base.h"
#include <stdlib.h>//库函数itoa
#include <stdio.h> //fopen函数
#include <iostream>//标准输入输出流
#include <cstdint>//use type uint32_t
#include <complex>// Standard Library of Complex Numbers for C++
#include <vector>//动态数组
#include <cmath>//c标准库
#include <algorithm> //找最大值和最小值
#include "include/eigen3/Eigen/Dense"//Eigen库
#include "include/eigen3/Eigen/Core"
#include "include/eigen3/Eigen/Geometry"
#include "include/eigen3/Eigen/Sparse"
#include "LBFGS.hpp" //LBFGS库 /EHsc启用异常处理
#include "E:/Documents/Auther_JintaiPhD/code/VFEM/src/include/libSolverMUMPS/solverMUMPS.cpp"
#include "E:/Documents/Auther_JintaiPhD/code/VFEM/src/include/csrch/dcsrch.h"
typedef std::complex<double> COMPLEX128_t;

//牛顿反演, 
/// @brief 牛顿迭代一次：全部牛顿类反演方法的基础，因为每一步迭代需要计算的海瑟矩阵比较复杂，因此放在外部。
/// @brief 其实就是调用求解器，这个函数不要调用，直接调用MUMPSEigen3
/// @param matHessien 输入海瑟矩阵 H
/// @param vecNegativeGrad 输入右端项梯度向量与-1的乘积 -g
/// @param vecUpdateDx_k 输出 delta_x_k, x_k+1 = x_k + alpha_k *delta_x_k
inline void NewtonInvOnce(Eigen::SparseMatrix<COMPLEX128_t> &matHessien, Eigen::VectorXcd &vecNegativeGrad, Eigen::VectorXcd &vecUpdateDx_k, bool IsSymmetric = true, bool showInfo = false){
    MUMPSEigen3(Eigen::Map<Eigen::SparseMatrix<COMPLEX128_t>>(matHessien.rows(),matHessien.cols(), matHessien.nonZeros(), matHessien.outerIndexPtr(), matHessien.innerIndexPtr(), matHessien.valuePtr()),
                Eigen::Map<Eigen::VectorXcd>(vecUpdateDx_k.data(), vecUpdateDx_k.size()),
                Eigen::Map<Eigen::VectorXcd>(vecNegativeGrad.data(), vecNegativeGrad.size()),
                IsSymmetric,
                showInfo);
}

/// @brief 高斯牛顿反演一次,高斯牛顿反演 其实就是 使用jacobi矩阵近似海瑟矩阵
/// @param matJacobi 雅可比矩阵
/// @param vecR 数据残差 r = M(x)-d, 仿真数据-观测数据
/// @param vecUpdateDx_k （输出）模型更新方向，与步长相乘为模型更新量
void GaussNewtonInvOnce(Eigen::SparseMatrix<COMPLEX128_t> &matJacobi, Eigen::VectorXcd &vecR, Eigen::VectorXcd &vecUpdateDx_k){
    Eigen::SparseMatrix<COMPLEX128_t> matHessien_UPVIEW = (matJacobi.transpose() * matJacobi).triangularView<Eigen::Upper>(); //取上半，带对角线
    matHessien_UPVIEW.makeCompressed();
    Eigen::VectorXcd vecNegativeGrad = -1 * matJacobi.transpose() * vecR;
    NewtonInvOnce(matHessien_UPVIEW, vecNegativeGrad, vecUpdateDx_k, true, false);
}

/// @brief 高斯牛顿反演一次,加入权重矩阵，加入约束
/// @param matJacobi 雅可比矩阵
/// @param vecR  数据残差 r = M(x)-d, 仿真数据-观测数据
/// @param vecUpdateDx_k （输出）模型更新方向，与步长相乘为模型更新量
/// @param matWyTWy 数据噪声矩阵WyTWy，权重矩阵, 直接在这里乘，免得重复计算
/// @param listMatWxTWx 模型约束矩阵WxTWx，直接在这里乘，免得重复计算，权重矩阵
/// @param listVec_xk_xRef 模型向量与参考模型向量之差， 模型最小项的话就用x_k, 有参考就输入x_k-x_ref
/// @param listLambda 模型约束项每个的lambda
void GaussNewtonInvOnce(Eigen::SparseMatrix<COMPLEX128_t> &matJacobi, Eigen::VectorXcd &vecR, Eigen::VectorXcd &vecUpdateDx_k,Eigen::SparseMatrix<COMPLEX128_t> &matWyTWy, std::vector<Eigen::SparseMatrix<COMPLEX128_t>> &listMatWxTWx, std::vector<Eigen::VectorXcd> &listVec_xk_xRef, std::vector<double> listLambda)
{
    Eigen::SparseMatrix<COMPLEX128_t> matHessien = matJacobi.transpose()*matWyTWy*matJacobi;
    Eigen::VectorXcd vecNegativeGrad = -1 * matJacobi.transpose()*matWyTWy* vecR;
    //有输入约束，加入
    for (int i = 0; i < listLambda.size(); i++){
        matHessien += listLambda[i] * listMatWxTWx[i];
        vecNegativeGrad -= listLambda[i] *listMatWxTWx[i]*listVec_xk_xRef[i];
    }
    Eigen::SparseMatrix<COMPLEX128_t> matHessienUPVIEW = matHessien.triangularView<Eigen::Upper>();
    matHessienUPVIEW.makeCompressed();
    NewtonInvOnce(matHessienUPVIEW, vecNegativeGrad, vecUpdateDx_k, true, false);
}

//拟牛顿法 LBFGS_hpp中

//非线性共轭梯度反演
#endif