#ifndef inversion_hpp
#define inversion_hpp

#include "ShermanMorrisonWoodury.hpp" //同路径下的ShermanMorrisonWoodury.hpp
#include "LinearSearch.hpp" //同路径下的LinearSearch.hpp
#include "base.h"
#include "TimeCount.hpp"//时间统计
#include "spdlog/spdlog.h"//日志库
#include "spdlog/sinks/basic_file_sink.h"//文件日志
#include "spdlog/sinks/stdout_color_sinks.h"//color need 应该是指多进程多线程之类的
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
#include "include/eigen3/unsupported/Eigen/MatrixFunctions"
#include "LBFGS.hpp" //LBFGS库 /EHsc启用异常处理
#include "include/libSolverMUMPS/solverMUMPS.cpp"
#include "include/libSolverMUMPS/MUMPSEigen3.h"
#include "include/csrch/dcsrch.h"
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

void NewtonInvOnce_MPI_host(Eigen::SparseMatrix<COMPLEX128_t> &matHessien, Eigen::VectorXcd &vecNegativeGrad, Eigen::VectorXcd &vecUpdateDx_k, bool IsSymmetric = true, bool showInfo = false){
    static std::shared_ptr<spdlog::logger> _logger = spdlog::get(GLOBAL_LOGGER_JINTAI);
    int rank,size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int task = -11, root=0;
    task +=IsSymmetric;
    _logger->info("rank {} call NewtonInvOnce_MPI_local task {}...", rank, task);
    MPI_Bcast(&task, 1, MPI_INT, root, MPI_COMM_WORLD);//通知其他节点去 NewtonInvOnce_MPI_local
    _logger->info("MUMPSEigenSolver mumpsSolver INIT...");
    _logger->info("is symmetric: {}", IsSymmetric);
    MUMPSEigenSolver mumpsSolver(MPI_COMM_WORLD, IsSymmetric);//创建求解器实例//全部的processor都需要创建
    mumpsSolver._logger = _logger;
    _logger->info("let mumpsSolver.sparseMatrix = matHessien...");
    mumpsSolver.sparseMatrix = matHessien;
    _logger->info("analysisAndFactorization...");
    mumpsSolver.analysisAndFactorization();
    _logger->info("solve_host...");
    mumpsSolver.solve_host(Eigen::Map<Eigen::VectorXcd>(vecNegativeGrad.data(), vecNegativeGrad.size()));
    _logger->info("获取更新方向 getSolution vecUpdateDx_k...");
    vecUpdateDx_k = vecNegativeGrad;//求解完后在rhs中
}
void NewtonInvOnce_MPI_local(bool IsSymmetric = true){
    MUMPSEigenSolver mumpsSolver(MPI_COMM_WORLD, IsSymmetric);//创建求解器实例//全部的processor都需要创建
    mumpsSolver.analysisAndFactorization();
    mumpsSolver.solve_local();
}



/// @brief 高斯牛顿反演一次,高斯牛顿反演 其实就是 使用jacobi矩阵近似海瑟矩阵
/// @param matJacobi 雅可比矩阵
/// @param vecR 数据残差 r = M(x)-d, 仿真数据-观测数据
/// @param vecUpdateDx_k （输出）模型更新方向，与步长相乘为模型更新量
void GaussNewtonInvOnce(Eigen::SparseMatrix<COMPLEX128_t> &matJacobi, Eigen::VectorXcd &vecR, Eigen::VectorXcd &vecUpdateDx_k){
    Eigen::SparseMatrix<COMPLEX128_t> matHessien_UPVIEW = (matJacobi.adjoint() * matJacobi).triangularView<Eigen::Upper>(); //取上半，带对角线
    matHessien_UPVIEW = matHessien_UPVIEW.real().cast<COMPLEX128_t>();
    matHessien_UPVIEW.makeCompressed();
    Eigen::VectorXcd vecNegativeGrad = (-1 * matJacobi.adjoint() * vecR).real();//海瑟矩阵没有虚部，反演的结果也没有虚部，右端的梯度项这里似乎不需要保留虚部，
    NewtonInvOnce(matHessien_UPVIEW, vecNegativeGrad, vecUpdateDx_k, true, false);
}

/// @brief 高斯牛顿反演一次, 加入权重矩阵，加入约束
/// @param matJacobi 雅可比矩阵
/// @param vecR  数据残差 r = M(x)-d, 仿真数据-观测数据
/// @param vecUpdateDx_k （输出）模型更新方向，与步长相乘为模型更新量
/// @param matWy 数据噪声矩阵 matWy，权重矩阵, 直接在这里乘，免得重复计算
/// @param listMatWxTWx 模型约束矩阵WxTWx，直接在这里乘，免得重复计算，权重矩阵
/// @param listVec_xk_xRef 模型向量与参考模型向量之差， 模型最小项的话就用x_k, 有参考就输入x_k-x_ref
/// @param listLambda 模型约束项每个的lambda
void GaussNewtonInvOnce(Eigen::SparseMatrix<COMPLEX128_t> &matJacobi, Eigen::VectorXcd &vecR, Eigen::VectorXcd &vecUpdateDx_k,Eigen::SparseMatrix<double> &matWy, std::vector<Eigen::SparseMatrix<double>> &listMatWxTWx, std::vector<Eigen::VectorXcd> &listVec_xk_xRef, std::vector<double> listLambda)
{
    static std::shared_ptr<spdlog::logger> _logger = spdlog::get(GLOBAL_LOGGER_JINTAI);
    _logger->info("matJacobi.shape = {}, {}", matJacobi.rows(), matJacobi.cols());
    _logger->info("matJacobi.NonZeros = {}", matJacobi.nonZeros());
    _logger->info("matWy.shape = {}, {}", matWy.rows(), matWy.cols());
    _logger->info("matHessien is evaluating...");
    // Eigen::SparseMatrix<COMPLEX128_t> matHessien;
    // matHessien.resize(matJacobi.cols(), matJacobi.cols());
    // matHessien.setZero();
    evalTimeInfoChrono("matJacobi.t*matJacobi");
    Eigen::MatrixXcd matJacobi_Dense = matJacobi.toDense();
    Eigen::MatrixXcd matHessien_Dense = matJacobi_Dense.adjoint()*matWy.transpose()*matWy*matJacobi_Dense;
    Eigen::SparseMatrix<COMPLEX128_t> matHessien= matHessien_Dense.sparseView();
    // Eigen::SparseMatrix<COMPLEX128_t> matHessien = matJacobi.adjoint()*matWy.transpose()*matWy*matJacobi;
    _logger->info("matHessien eval time cost = {:6.3f} s", evalTimeInfoChrono("matJacobi.t*matJacobi")/1e6);
    _logger->info("JtJ.NonZeros = {}", matHessien.nonZeros());
    _logger->info("vecNegativeGrad is evaluating...");
    Eigen::VectorXcd vecNegativeGrad = (-1 * matJacobi.adjoint()*matWy.transpose()*matWy* vecR).real(); //海瑟矩阵没有虚部，反演的结果也没有虚部，右端的梯度项这里似乎不需要保留虚部，
    //有输入约束，加入
    // for (int i = 0; i < listLambda.size(); i++){
    //     _logger->info("listMatWxTWx[{:d}].shape() =  {}, {}", i, listMatWxTWx[i].rows(), listMatWxTWx[i].cols());
    //     matHessien += (listLambda[i] * listMatWxTWx[i]).cast<COMPLEX128_t>();
    //     vecNegativeGrad -= listLambda[i] *listMatWxTWx[i]*listVec_xk_xRef[i];
    // }
    Eigen::SparseMatrix<COMPLEX128_t> matHessienUPVIEW = matHessien.triangularView<Eigen::Upper>().real().cast<COMPLEX128_t>();
    matHessienUPVIEW.makeCompressed();
    _logger->info("call NewtonInvOnce_MPI_host...");
    NewtonInvOnce_MPI_host(matHessienUPVIEW, vecNegativeGrad, vecUpdateDx_k, true, false);
} 

class lsParam{
    public:
        int max_linesearch;//线搜索迭代次数
        double ftol; // 函数值收敛容差
        double gtol; // 导数值收敛容差
        double xtol; // 自变量收敛容差
        double stpmin; //最小非负步长
        double stpmax; //最大非负步长
        int isave[2]; // 保存中间变量的数组
        double dsave[13];// 保存中间变量的数组
        char task[60]; // 线搜索任务标志
        char ls_loopFG[3];// 线搜索标志
        void reset_ls(){
            strcpy(this->task, "START"); // 初始化任务标志，运行时会初始化isave，dsave
            strcpy(this->ls_loopFG, "XX");//不能等于"FG"
        }
        lsParam(){
            this->max_linesearch =10;
            this->ftol = 1e-10; 
            this->gtol = 1e-10; 
            this->xtol = 1e-10; 
            this->stpmin = 1e-20; 
            this->stpmax = 1e20;
            this->reset_ls();
        };
        bool isFG_DCSRCH(){
            strncpy_s(this->ls_loopFG, sizeof(this->ls_loopFG), this->task, _TRUNCATE);//_TRUNCATE用来截断
            if (strcmp(this->ls_loopFG, "FG") == 0){
                return true;
            }else{
                return false;
            }
        }
};

/// @brief 
/// @tparam Foo 函数返回值类型，与Scalar一致，默认为double
/// @tparam Scalar 目标函数返回值类型，默认为double
/// @param objFunc 目标函数f = objFunc(x, yPred, yRes, matJacobi, grad_x), 根据
/// @param fx f(x) = objFunc(x, yPred, yRes, matJacobi, grad_x)
/// @param x Eigen::VectorXcd 模型参数
/// @param yObs y观测值
/// @param yPred y在x模型处的预测值
/// @param yRes 残差
/// @return 反演迭代次数
template <typename Foo, typename Scalar=double>
int GaussNewtonInv(Foo &objFunc, Scalar &fx, Eigen::VectorXcd& x, Eigen::VectorXcd& yObs, Eigen::VectorXcd& yPred, Eigen::VectorXcd& yRes){
    Eigen::SparseMatrix<COMPLEX128_t> matJacobi(yObs.size(), x.size()); //雅可比矩阵
    Eigen::VectorXcd updateDx_k(x.size());//更新方向
    Eigen::VectorXcd grad_x(x.size()); //初始点f对x的导数值 grad_x = matJacobi.adjoint()*yRes;
    double g_step; //目标函数对步长step的导数值
    //反演迭代
    lsParam lsParam;
    double stp;//线搜索步长
    int max_iterations = 100;
    //CONV test    
    int fpast = 2; //记录前past次迭代的目标函数值
    std::vector<Scalar> m_fx;//记录前past次迭代的目标函数值
    m_fx.reserve(fpast);
    Scalar m_gnorm; //梯度模长
    Scalar epsilon = 1e-5; //CONV test 梯度
    Scalar epsilon_rel = 1e-5;//CONV test 梯度
    Scalar delta = 1e-5;//CONV test 函数值
    //start Loop
    for (int k=1; k<=max_iterations; k++){
        //Func函数根据x计算 f 和 yPred, yRes, matJacobi, grad_x
        fx = objFunc(x, yPred, yRes, matJacobi, grad_x);
        GaussNewtonInvOnce(matJacobi, yRes, updateDx_k);
        //初始点的导数值, 注意每一步必须为负的，要求必须是下降方向
        //正常情况下g^T*p < 0是必定满足的，这里需要注意是因为用解析表达式计算了
        g_step = grad_x.adjoint().dot(updateDx_k).real(); //g_step must < 0
        //寻找步长stp
        lsParam.reset_ls();
        stp= 1.0;
        for (int idx=0; idx<lsParam.max_linesearch;idx++){
            //检测并更新步长
            DCSRCH(&stp, &fx, &g_step, &lsParam.ftol, &lsParam.gtol, &lsParam.xtol, lsParam.task, &lsParam.stpmin, &lsParam.stpmax, lsParam.isave, lsParam.dsave);
            //计算新步长处的目标函数值
            if(lsParam.isFG_DCSRCH()){
                fx = objFunc(x+stp*updateDx_k, yPred, yRes, matJacobi, grad_x);
                g_step = grad_x.adjoint().dot(updateDx_k).real();
            }else{
                break;
            }
        }//end DCSRCH
        x += stp*updateDx_k;
        m_gnorm = grad_x.norm();
        // Convergence test -- gradient
        if (m_gnorm <= epsilon || m_gnorm <= epsilon_rel * x.norm())
        {
            return k;
        }
        // Convergence test -- objective function value
        if (fpast > 0){
            const Scalar fxd = m_fx[k % fpast];
            if (k >= fpast && std::abs(fxd - fx) <= delta * std::max(std::max(abs(fx), abs(fxd)), Scalar(1)))
                return k;
            m_fx[k % fpast] = fx;
        }
    }//endInv
    return max_iterations;
}

bool isRightDx(Eigen::VectorXcd& updateDx_k, Eigen::VectorXcd& grad_x, double& g_stepOut, double gama_dx_grad_angle_epsilon = M_PI*0.5 - 1e-3){
    static std::shared_ptr<spdlog::logger> _logger = spdlog::get(GLOBAL_LOGGER_JINTAI);
    // 初始点的导数值, 注意每一步必须为负的，要求必须是下降方向// 正常情况下g^T*p < 0是必定满足的，这里需要注意是因为用解析表达式计算了
    g_stepOut = grad_x.dot(updateDx_k).real(); //g_step must < 0 // eigen中 vecA.dot(b)自动共轭vecA    g_step = grad_x.Hermitian().dot(updateDx_k).real();
    _logger->info("初始点 x^k 的导数值(必须小于0) g_step = {}", g_stepOut);
    _logger->info("(Zoutendijk条件推论1) 线搜索的收敛性: 下降方向不能与负梯度方向趋于正交, 否则几乎是无用更新,目标值不会下降");
    if (!(g_stepOut<0)){
        _logger->error("(Zoutendijk条件推论1) g_step >= 0, 需要重新计算更新方向");
        return false;
    }
    double angle_grad_MinusUpdateDx = std::acos(-1.0*grad_x.dot(updateDx_k).real() / (grad_x.norm()*updateDx_k.norm()));
    if(grad_x.norm()<1e-20)     _logger->info("(Zoutendijk条件推论1) gx.norm()-->0 (<1e-20), 梯度几乎为0?: {}",grad_x.norm());
    if(updateDx_k.norm()<1e-20) _logger->info("(Zoutendijk条件推论1) dx.norm()-->0 (<1e-20), 方向几乎为0?: {}",updateDx_k.norm());
    if (std::isnan(angle_grad_MinusUpdateDx)) _logger->error("(Zoutendijk条件推论1) angle_grad_MinusUpdateDx is nan, may be grad_x.norm() or updateDx_k.norm() is zero");
    if (std::isinf(angle_grad_MinusUpdateDx)) _logger->error("(Zoutendijk条件推论1) angle_grad_MinusUpdateDx is inf, may be grad_x.norm()*updateDx_k.norm() is too small");

    if (std::isnan(angle_grad_MinusUpdateDx) || std::isinf(angle_grad_MinusUpdateDx)) {
        double max = grad_x.norm()<updateDx_k.norm()?grad_x.norm():updateDx_k.norm();
        angle_grad_MinusUpdateDx = std::acos(-1.0*grad_x.dot(updateDx_k).real() / (max*1e-10+grad_x.norm()*updateDx_k.norm()));
        _logger->info("(Zoutendijk条件推论1) \\theta ={:.3f} degree, satisified? {} ", angle_grad_MinusUpdateDx/M_PI*180.0, angle_grad_MinusUpdateDx < gama_dx_grad_angle_epsilon);
    }else{
        _logger->info("(Zoutendijk条件推论1) \\theta ={:.3f} degree, satisified? {} ", angle_grad_MinusUpdateDx/M_PI*180.0, angle_grad_MinusUpdateDx < gama_dx_grad_angle_epsilon);
    }
    if(angle_grad_MinusUpdateDx > gama_dx_grad_angle_epsilon) _logger->error("(Zoutendijk条件推论1) 线搜索的收敛性: 下降方向与负梯度方向趋于正交, 可能是无用的搜索方向！");
    return true;
}

void evalInitLambda(std::vector<double> &listLambda, Eigen::SparseMatrix<COMPLEX128_t> &matJacobi, Eigen::VectorXcd& x, Eigen::VectorXcd& yRes, Eigen::SparseMatrix<double> &matWy, std::vector<Eigen::SparseMatrix<double>> &listMatWxTWx, std::shared_ptr<spdlog::logger> &_logger){
    
    _logger->info("根据雅可比矩阵和模型约束矩阵初始化正则化因子 计算雅可比矩阵的F范数...");
    Eigen::SparseMatrix<COMPLEX128_t> matCJ = matWy*matJacobi;
    double matWyJ_Fnorm =matCJ.norm();
    _logger->info("根据雅可比矩阵和模型约束矩阵初始化正则化因子 C*Jacobi 的 F范数:{:.6e}", matWyJ_Fnorm);
    _logger->info("根据雅可比矩阵和模型约束矩阵初始化正则化因子 计算模型算子WtW的迹的平方...");
    for(int i=0; i<listLambda.size();i++){
        int size = listMatWxTWx[i].rows();
        double matTrace = 0.0;
        for(int row = 0; row < size; row++){
            matTrace+= listMatWxTWx[i].coeff(row,row);
        }
        //法方程左端项目一致 //Wx 的F 范数，就是WtW的迹的根号// 10是为了使反演前几次迭代模型权重更大
        listLambda[i] = listLambda[i]*matWyJ_Fnorm/std::sqrt(matTrace); //外部设置的lambda变成一个基于F范数比值倍数的值
        _logger->info("根据雅可比矩阵和模型约束矩阵初始化正则化因子 \\lambda_{} = {:.4e}...", i, listLambda[i]);
    }
}


/// @brief 
/// @tparam Foo 函数返回值类型，与Scalar一致，默认为double
/// @tparam Scalar 目标函数返回值类型，默认为double
/// @param targetPtr 目标类定义了 double operator()(x, yPred, yRes, matJacobi, grad_x)
/// @param fx f(x) = objFunc(x, yPred, yRes, matJacobi, grad_x)
/// @param x Eigen::VectorXcd 模型参数
/// @param yObs y观测值
/// @param yPred y在x模型处的预测值
/// @param yRes 残差
/// @param matWy y的权重矩阵
/// @param listMatWxTWx x的权重矩阵
/// @param listVec_xRef x的参考值
/// @param listLambda 正则化参数
/// @param xInvLogs 反演迭代记录
/// @return 反演迭代次数
template <typename className, typename Scalar=double>
int GaussNewtonInvInClass(className *targetPtr, Scalar &fx, Eigen::VectorXcd& x, Eigen::VectorXcd& yObs, Eigen::VectorXcd& yPred, Eigen::VectorXcd& yRes, Eigen::SparseMatrix<double> &matWy, std::vector<Eigen::SparseMatrix<double>> &listMatWxTWx, std::vector<Eigen::VectorXcd> &listVec_xRef, std::vector<double> listLambda, std::vector<Eigen::VectorXcd> &xInvLogs, bool & isSaveSteps){
    static std::shared_ptr<spdlog::logger> _logger = spdlog::get(GLOBAL_LOGGER_JINTAI);
///目标函数相关参数
    Eigen::SparseMatrix<COMPLEX128_t> matJacobi(yObs.size(), x.size()); //雅可比矩阵
    Eigen::VectorXcd updateDx_k(x.size());//更新方向
    Eigen::VectorXcd grad_x(x.size()); //初始点f对x的导数值 grad_x = matJacobi.adjoint()*yRes;
    std::vector<double> phiOfEachObjFunc; //记录每个目标函数的phi值
    phiOfEachObjFunc.reserve(listLambda.size()+1);
    std::vector<Eigen::VectorXcd> grad_xOfEachObjFunc;//目标函数中每一项对模型参数的梯度向量
    grad_xOfEachObjFunc.reserve(listLambda.size()+1);
    double g_step; //目标函数对步长stp的导数值
///反演迭代以及收敛控制参数
//反演迭代
    lsParam lsParam;
    lsParam.max_linesearch =5; //线搜索最大次数
    int max_iterations = 100;
//CONV test    
    int fpast = 2; //记录前past次迭代的目标函数值
    std::vector<Scalar> m_fx;//记录前past次迭代的目标函数值
    m_fx.reserve(fpast);
    Scalar epsilon = 1e-5;//CONV test 梯度
    Scalar RMSepsilon = 1e-15;
    Scalar epsilon_rel = 1e-5;//CONV test 梯度
    Scalar delta = 1e-5;//CONV test 函数值
    Scalar gama_dx_grad_angle_epsilon = M_PI*0.5 - 1e-3; //下降方向与负梯度方向夹角不能趋于正交，即不能小于本阈值

    xInvLogs.reserve(max_iterations);
    xInvLogs.push_back(x);//初始模型参数
    std::vector<Scalar> yResNorms, yRMSs, fxHistory;//记录全部迭代的残差模长和均方根误差

/// 开始反演 inversion LOOP begin
    _logger->info("Start Inversion... x.size()={:d}", x.size());
/// k=1 part1 第一次反演的时候需要先计算初始正则化因子权重
    _logger->info("初次反演参考模型为空(避免初始模型等于参考模型导致模型拟合差失效)...");
    std::vector<Eigen::VectorXcd> listVec_xRef_Init;
    std::vector<double> listLambda_init;
    for (int i=0; i<listLambda.size(); i++){
        listVec_xRef_Init.push_back(listVec_xRef[i]*0.0);
        listLambda_init.push_back(1.0);
    }
    _logger->info("根据雅可比矩阵和模型约束矩阵初始化正则化因子 预计算...");
    fx = targetPtr[0](x, listVec_xRef, listLambda, yPred, yRes, matJacobi, grad_x, matWy, listMatWxTWx, phiOfEachObjFunc, grad_xOfEachObjFunc);
    _logger->info("根据雅可比矩阵和模型约束矩阵初始化正则化因子 修正 (modified regulazation factor \\lambda)...");
    evalInitLambda(listLambda, matJacobi, x, yRes, matWy, listMatWxTWx, _logger);
    fx = phiOfEachObjFunc[0];
    grad_x = grad_xOfEachObjFunc[0];
    for (int i=1; i<listLambda.size(); i++){
        fx += listLambda[i]*phiOfEachObjFunc[i+1];
        grad_x += listLambda[i]*grad_xOfEachObjFunc[i+1];
    }
//k=1 part2 and k>1 all 反演迭代 LOOP for k
    for (int k=1; k<=max_iterations; k++){
        _logger->info("Inversion Iteration: {0:4d}...",k);
//Func函数根据x计算 f 和 yPred, yRes, matJacobi, grad_x
        _logger->info("正演伴随正演 forward simulation...");
        if (k>1) fx = targetPtr[0](x, listVec_xRef, listLambda, yPred, yRes, matJacobi, grad_x, matWy, listMatWxTWx, phiOfEachObjFunc, grad_xOfEachObjFunc);
/// 寻找更新方向
#define USE_TRUST_REGION false
#if USE_TRUST_REGION
        _logger->info("找更新方向 trust region ...");
        double alpha_0 = 0.1, alpha_1 = 0.9;
        double phi_x = fx;
        double xi = listLambda[0];
        _logger->info("trust region set xi_0 = lambda_0 ={:.6e}...", xi);
        Eigen::VectorXcd dx_trial(x.size());
        //step 4 calculate delta_x
        SMWSOLVER::TRUST_REGION_SWMsolver(matJacobi, yRes, dx_trial, matWy, listMatWxTWx, x,
            (k==1)?listVec_xRef:listVec_xRef, listLambda, xi);
        //step 5 evaluate x_trial
        Eigen::VectorXcd x_trial = x + dx_trial;
        //step 6 evaluate test1 & test2
        /// 公式有问题，先放着！！
#else
        while(true){
            _logger->info("找更新方向 ShermanMorrisonWooduryInvOnceHost ...");
            SMWSOLVER::ShermanMorrisonWooduryInvOnceHost(matJacobi, yRes, updateDx_k, matWy, listMatWxTWx, x,
                (k==1)?listVec_xRef:listVec_xRef, listLambda); // k==1 时，x-xRef=0, 所以第一次不用xRef
            _logger->info("找更新方向 ShermanMorrisonWoodury : xnorm = {:.10e}, dir.Norm = {:.10e}...", x.norm(), updateDx_k.norm());
            //检查更新方向是否为下降方向(g_step<0)
            if(isRightDx(updateDx_k, grad_x, g_step, gama_dx_grad_angle_epsilon)) {
                updateDx_k = updateDx_k; // 模型更新// 令电导率为复电导率的绝对值
                break;
            } //g_step<0, 更新方向为下降方向,跳出循环
            _logger->warn("找更新方向失败, g_step<0, 增加模型权重重新寻找");
            double extendLambdaBy = 5.0;
            for(int i=0; i<listLambda.size(); i++){
                _logger->warn("找更新方向失败,增大到{}倍, lambda_{:2d}: {:.6e}==>{:.6e}", extendLambdaBy, i, listLambda[i], listLambda[i]*extendLambdaBy);
                listLambda[i] *= extendLambdaBy; 
            }
        }

/// 线搜索 步长
        auto objFunc = [&](Eigen::VectorXcd &xpInOut, Eigen::VectorXcd &gradInOut, const Eigen::VectorXcd &drtIn, double &dgOut)->double{
            double fx = targetPtr[0](xpInOut, listVec_xRef, listLambda, yPred, yRes, matJacobi, gradInOut, matWy, listMatWxTWx, phiOfEachObjFunc, grad_xOfEachObjFunc);
            dgOut = gradInOut.dot(drtIn).real();
            return fx;
        };
        GSpp::lsParam<double> linearSearchParam = GSpp::lsParam();// 默认 LINESEARCH_BACKTRACKING_STRONG_WOLFE
        linearSearchParam.max_linesearch =10;
        linearSearchParam.ftol = 1e-6;
        linearSearchParam.wolfe = 0.9;
        double step_max = 1e20;
        double step=1.0; //一般来说。初始步长为1总是好的。
        double step_expand = 2.0;
        Eigen::VectorXcd xOut(x.size());
        _logger->info("线搜索步长 search now fx_0: {:.6e}, step_0:{:.6f}... x.size()={:d}", fx, step, x.size());
        bool linSearchFlag = GSpp::LineSearchNocedalWright<COMPLEX128_t>::GSppLineSearch(objFunc, linearSearchParam, x, updateDx_k, step_max, step, step_expand, fx,  grad_x,  g_step,  xOut, _logger);
#endif
/// 模型更新
        if(linSearchFlag){
            _logger->info("线搜索完成   fx: {:.6e}, step: {:.6f}...", fx, step);
            _logger->info("模型更新     x+=a*dx, step:{}, gT@dx = {:10.5e}...",step, g_step);
            _logger->info("模型更新  check01   x.norm={:.10e}, dx.norm={:.10e}, step={}", x.norm(), updateDx_k.norm(), step);
            x = xOut; // 模型更新// 令电导率为复电导率的绝对值
            _logger->info("模型更新  check02   x.norm={:.10e}, dx.norm={:.10e}, step={}", x.norm(), updateDx_k.norm(), step);
        }else{
            _logger->info("线搜索失败 step=0.0");
            x = x;// 模型更新// 令电导率为复电导率的绝对值
            // 正演重置一下参数到x
            _logger->info("线搜索失败 lambda *=20.0f");
            for(int i=0; i<listLambda.size(); i++){
                _logger->info("线搜索失败 lambda 翻倍: lambda_{:2d}: {:.6e}==>{:.6e}", i, listLambda[i], listLambda[i]*20.0);
                listLambda[i] *= 20.0; 
            }
            _logger->info("模型不更新 加权重重新计算准备下一次迭代...");
            fx = targetPtr[0](x, listVec_xRef, listLambda, yPred, yRes, matJacobi, grad_x, matWy, listMatWxTWx, phiOfEachObjFunc, grad_xOfEachObjFunc);
            _logger->info("模型不更新 加权重重新计算准备下一次迭代  x.norm={:.10e}, fx={:.10e}", x.norm(), fx);
        }
        _logger->info("模型更新。对比实部虚部: k={}, Re(x).norm={:.6e}, Im(x).Norm={:.6e}",k, x.real().norm(), x.imag().norm());
        xInvLogs.push_back(x); // 记录模型参数
        if (isSaveSteps){ // 让targetPtr记录反演过程中的结果
            _logger->info("保存本次迭代 saveSteps...");
            targetPtr[0].saveSteps(xInvLogs, k);
        }
/// 测试收敛性
        fxHistory.push_back(fx);
        _logger->info("收敛性测试 数据拟合差 Convergence test -- \\phi_d function value ...");
        yResNorms.push_back(phiOfEachObjFunc[0]);
        const Scalar yRelaRMS = (yPred.array().abs()/yObs.array().abs()-1).pow(2).sum()/yObs.size();
        _logger->info("yRelaRMS before push_back: {:.6e}", yRelaRMS);
        yRMSs.push_back(yRelaRMS);
        _logger->info("yRelaRMS after push_back: {:.6e}", yRelaRMS);
        for (size_t i = 0; i < yRMSs.size(); i++)
        {
            _logger->info("收敛性测试 数据拟合差list: k:{:4d}, fx:{:.10e}, 0.5*|yRes|_2: {:.10e}, yRelaRMS: {:.6e}, ", i, fxHistory[i], yResNorms[i], yRMSs[i]);
        }
        if (std::abs(yRelaRMS)<= RMSepsilon)
        {
            _logger->info("收敛性测试 通过 数据拟合差 RMSepsilon = {}, condition:  |yRelaRMS| <= RMSepsilon:{}", RMSepsilon, std::abs(yRelaRMS) <= RMSepsilon);
            return k;
        }
///更新迭代参数
//lambda 应该逐渐变小、、暂时是这样
        _logger->info("收敛性测试 未通过 数据拟合差 RMSepsilon = {:.4e}, condition:  |yRelaRMS| <= RMSepsilon:{}", RMSepsilon, std::abs(yRelaRMS) <= RMSepsilon);
        if (k<10){//不要让模型权重一直降低，会导致海瑟矩阵太难求解了
            for (int i=0; i<listLambda.size(); i++){
                _logger->info("模型权重降低:k={}, lambda_{:2d}: {:.6e}==>{:.6e}",k, i, listLambda[i], listLambda[i]*0.1);
                listLambda[i] = listLambda[i]*0.1;
            }
        }
//如果最近两次数据拟合相对误差都很小，更新参考模型为当前模型
        if (k>2 && std::abs(1.0 -yRMSs.back()/yRMSs[k-2]) <1e-3){
            // _logger->info("最近两次数据拟合变化很小 ={:.6e},更新参考模型为当前模型", std::abs(1.0 -yRMSs.back()/yRMSs[k-1]));
            // for (int i=0; i<listVec_xRef.size(); i++){
            //     listVec_xRef[i] = x;
            // }
            _logger->info("最近两次数据拟合变化很小 ={:.6e},再减少模型权重", std::abs(1.0 -yRMSs.back()/yRMSs[k-2]));
            for (int i=0; i<listLambda.size(); i++){
                _logger->info("模型权重降低:k={}, lambda_{:2d}: {:.6e}==>{:.6e}",k, i, listLambda[i], listLambda[i]*0.1);
                listLambda[i] = listLambda[i]*0.1;
            }
        }

// 清除变量
        if (k==1) {
            listVec_xRef_Init.clear();
            listLambda_init.clear();
        }
    }//endInv LOOP for (int k = 0; k < max_iterations; k++)
    return max_iterations;
}




//拟牛顿法 LBFGS_hpp中
//非线性共轭梯度反演
#endif