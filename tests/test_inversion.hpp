#ifndef test_inversion_hpp
#define test_inversion_hpp
#include "../src/Inversion.hpp"

double example_GN(const Eigen::VectorXcd& x, Eigen::VectorXcd& yPred, Eigen::VectorXcd& yRes,  Eigen::SparseMatrix<COMPLEX128_t> &matJacobi, Eigen::VectorXcd &grad_x)
{
    // y = x;f = ||x - y||^2; yRes = x - y; grad_x = 2 * (x - y) = J^T *yRes
    //matJacobi = 2 * I
    const int n = x.size();
    Eigen::VectorXd y(n); //y=[0,1,2,3,...n-1]
    for(int i = 0; i < n; i++)
        y[i] = i;
    double f = (x - y).squaredNorm(); //eval f
    yPred = x;
    yRes = x - y;
    grad_x.noalias() = 2.0 * (x - y); //eval grad
    matJacobi = Eigen::SparseMatrix<COMPLEX128_t>(n,n);
    matJacobi.setIdentity();
    matJacobi *= 2.0;
    return f;
}
void test_gaussNewton(){
    int n=10;
    Eigen::VectorXcd x = Eigen::VectorXcd::Zero(n);
    Eigen::VectorXcd yObs(n);
    for(int i = 0; i < n; i++)
        yObs[i] = i;
    Eigen::VectorXcd yPred, yRes;
    double fmim;
    int niter =GaussNewtonInv(example_GN, fmim, x, yObs, yPred, yRes);
    std::cout << "Gauss-Newton:"<< std::endl;
    std::cout << "  x: " << x.real().transpose() << std::endl;
    std::cout << "  f(x): " << fmim << std::endl;
    std::cout << "  iterations: " << niter << std::endl;
};

double example_LBFGS(const Eigen::VectorXd& x, Eigen::VectorXd& grad)
{
    const int n = x.size();
    Eigen::VectorXd y(n); //y=[0,1,2,3,...n-1]
    for(int i = 0; i < n; i++)
        y[i] = i;
    double f = (x - y).squaredNorm();//eval f
    grad.noalias() = 2.0 * (x - y); //eval grad
    return f;
}

void test_LBFGS(){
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
}



#endif