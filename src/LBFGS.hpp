#ifndef LBFGS_HPP
#define LBFGS_HPP
#include <LBFGS.h>  // 编译时使用/EHsc启用throw异常处理
#include <LBFGSB.h>  // 编译时使用/EHsc启用throw异常处理
#include <Eigen/Core>
#include <iostream>

/// @brief LBFGS solver 拟牛顿法
/// @brief amijo准则 a为步长, f(x+αd)≤f(x)+a*ftol*g(x)Td
/// @brief 强wolfe准则 |g(x+ad)Td| ≤ wolfe*|g(x)Td|, 0<ftol<wolfe<1
/// @param f Foo f(Eigen::VectorXd &x, Eigen::VectorXd &grad), 这个函数需要每次调用时返回f(x)，并计算grad保存在形参中
/// @param x In: 估计x,初始模型. Out: 找到的最有解
/// @param fx out 最优化完成时，函数值fx
/// @param param LBFGSpp::LBFGSParam<Scalar> &param
/// @param param.m L-BFGS历史记录数,不建议低于3            (default)= 6;
/// @param param.epsilon 模型收敛绝对公差       (default)= Scalar(1e-5);
/// @param param.epsilon_rel 模型收敛相对公差   (default)= Scalar(1e-5);
/// @param param.max_iterations 最优化最大迭代次数，0会一直迭代直到收敛或者错误  (default)= 0;
/// @param param.linesearch 线搜索准则(默认强wolfe)= LBFGSpp::LBFGS_LINESEARCH_BACKTRACKING_STRONG_WOLFE; 
/// @param param.max_linesearch 最大线搜索次数 (default)= 20;
/// @param param.min_step 线搜索最小步长      (default)= Scalar(1e-20);
/// @param param.max_step 线搜索最大步长      (default)= Scalar(1e+20);
/// @param param.ftol (amijo) ftol >0 并且 ftol < 0.5 (default)= Scalar(1e-4);
/// @param param.wolfe (wolfe) 1>wolfe>ftol (default)= Scalar(0.9);
/// @param param.past 目标函数下降情况检验，past=d=0时，不进行检验，past>0时，检验最近past次目标函数下降情况     (default)= 0;
/// @param param.delta 目标函数收敛测试 |fk−d(x)−fk(x)|< delta*max(1,|fk(x)|,|fk−d(x)|), 和past一起使用         (default)= Scalar(0);
template <typename Foo, typename Scalar=double>
int LBFGSmin(Foo& f, Eigen::VectorXd& x, Scalar& fx, LBFGSpp::LBFGSParam<Scalar> &param){
    //线搜索方法L-BFGS:
    LBFGSpp::LBFGSSolver<Scalar, LBFGSpp::LineSearchNocedalWright> solver(param);
    int niter = solver.minimize(f, x, fx);
    return niter;
}

/// @brief LBFGS solver 拟牛顿法
/// @brief amijo准则 a为步长, f(x+αd)≤f(x)+a*ftol*g(x)Td
/// @brief 强wolfe准则 |g(x+ad)Td| ≤ wolfe*|g(x)Td|, 0<ftol<wolfe<1
/// @param f Foo f(Eigen::VectorXd &x, Eigen::VectorXd &grad), 这个函数需要每次调用时返回f(x)，并计算grad保存在形参中
/// @param x In: 估计x,初始模型. Out: 找到的最有解
/// @param fx out 最优化完成时，函数值fx
/// @param lb x下界
/// @param ub x上界
/// @param param LBFGSpp::LBFGSParam<Scalar> &param
/// @param param.m L-BFGS历史记录数,不建议低于3            (default)= 6;
/// @param param.epsilon 模型收敛绝对公差       (default)= Scalar(1e-5);
/// @param param.epsilon_rel 模型收敛相对公差   (default)= Scalar(1e-5);
/// @param param.past 目标函数下降情况检验，检验最近past次目标函数下降情况     (default)= 1;
/// @param param.delta 目标函数收敛测试 |fk−d(x)−fk(x)|< delta*max(1,|fk(x)|,|fk−d(x)|), 和past一起使用         (default)= Scalar(1e-10);
/// @param param.max_iterations 最优化最大迭代次数，0会一直迭代直到收敛或者错误  (default)= 0;
/// @param param.max_submin (L-BFGS-B)子空间最小化的最大迭代次数
/// @param param.max_linesearch 最大线搜索次数 (default)= 20;
/// @param param.min_step 线搜索最小步长      (default)= Scalar(1e-20);
/// @param param.max_step 线搜索最大步长      (default)= Scalar(1e+20);
/// @param param.ftol (amijo) ftol >0 并且 ftol < 0.5 (default)= Scalar(1e-4);
/// @param param.wolfe (wolfe) 1>wolfe>ftol (default)= Scalar(0.9);
template <typename Foo, typename Scalar=double>
int LBFGSBmin(Foo& f, Eigen::VectorXd& x, Scalar& fx,  const Eigen::VectorXd &lb, const Eigen::VectorXd &ub, LBFGSpp::LBFGSBParam<Scalar> &param){
    //LineSearchMoreThuente: 强wolfe条件用于LBFGS-B
    LBFGSpp::LBFGSBSolver<Scalar, LBFGSpp::LineSearchMoreThuente> solver(param);
    int niter = solver.minimize(f, x, fx, lb, ub);
    return niter;
}


template 



#endif