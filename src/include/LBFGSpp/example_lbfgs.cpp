#include "E:\Documents\Auther_JintaiPhD\code\VFEM\src\LBFGS.hpp"

double example_LBFGS(const Eigen::VectorXd& x, Eigen::VectorXd& grad)
{
    const int n = x.size();
    Eigen::VectorXd d(n); //d=[0,1,2,3,...n-1]
    for(int i = 0; i < n; i++)
        d[i] = i;
    double f = (x - d).squaredNorm();//eval f
    grad.noalias() = 2.0 * (x - d); //eval grad
    return f;
}

int main(){
    LBFGSpp::LBFGSParam<double> param;
    LBFGSpp::LBFGSBParam<double> param_lbfgsb;
    int n=10;
    Eigen::VectorXd x = Eigen::VectorXd::Zero(n);
    Eigen::VectorXd grad;
    double fx;
    Eigen::VectorXd x_lb = Eigen::VectorXd::Zero(n);
    Eigen::VectorXd x_ub = 20*Eigen::VectorXd::Ones(n);
    int niter = LBFGSmin(example_LBFGS, x, fx, param);
    std::cout << "L-BFGS:"<< std::endl;
    std::cout << "  x: " << x.transpose() << std::endl;
    std::cout << "  f(x): " << fx << std::endl;
    std::cout << "  iterations: " << niter << std::endl;

    x = Eigen::VectorXd::Zero(n);
    niter = LBFGSBmin(example_LBFGS, x, fx, x_lb, x_ub, param_lbfgsb);
    std::cout << "L-BFGS-B:"<< std::endl;
    std::cout << "  x: " << x.transpose() << std::endl;
    std::cout << "  f(x): " << fx << std::endl;
    std::cout << "  iterations: " << niter << std::endl;
    return 0;
}