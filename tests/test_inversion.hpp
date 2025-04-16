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
// void test_gaussNewton(){
//     int n=10;
//     Eigen::VectorXcd x = Eigen::VectorXcd::Zero(n);
//     Eigen::VectorXcd yObs(n);
//     for(int i = 0; i < n; i++)
//         yObs[i] = i;
//     Eigen::VectorXcd yPred, yRes;
//     double fmim;
//     int niter =GaussNewtonInv(example_GN, fmim, x, yObs, yPred, yRes);
//     std::cout << "Gauss-Newton:"<< std::endl;
//     std::cout << "  x: " << x.real().transpose() << std::endl;
//     std::cout << "  f(x): " << fmim << std::endl;
//     std::cout << "  iterations: " << niter << std::endl;
// };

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

class mpiTest{
public:
    std::string filename;
    std::shared_ptr<spdlog::logger> logger;
    mpiTest(std::string filename, std::shared_ptr<spdlog::logger> logger){
        this->filename = filename;
        this->logger = logger;
    };
    double operator()(const Eigen::VectorXcd& x, const std::vector<Eigen::VectorXcd> &xRefVec,const std::vector<double> &lambdas, Eigen::VectorXcd& yPred, Eigen::VectorXcd& yRes,  Eigen::SparseMatrix<COMPLEX128_t> &matJacobi, Eigen::VectorXcd &grad_x, Eigen::SparseMatrix<double> &matWy, std::vector<Eigen::SparseMatrix<double>> &listMatWxTWx, std::vector<double> &phiOfEachObjFunc, std::vector<Eigen::VectorXcd> &grad_xOfEachObjFunc){
        // yi =  xi^3
        // f = ||y-yObs||^2 + lambda *0.5 *||Wx(x-xRef)||^2
        // grad_x = \nabla_x f = 2 * J^T *(y - yObs) + lambda*WxT*Wx*(x-xRef)
        // matJacobi = 3 * x^2
        static Eigen::VectorXcd xSyn = Eigen::VectorXcd::Ones(x.size());
        static Eigen::VectorXcd yObs = xSyn.array()*xSyn.array()*xSyn.array();
        static Eigen::SparseMatrix<double> matWyTWy(yObs.size(),yObs.size());
        static Eigen::SparseMatrix<double> matWxTWx(x.size(),x.size());
        matWyTWy.setIdentity();
        matWxTWx.setIdentity();
        Eigen::SparseMatrix<double> matWx_diffx(x.size()-1,x.size());
        for (int idx = 0; idx< matWx_diffx.rows(); idx++){
            matWx_diffx.coeffRef(idx,idx) = -1;
            matWx_diffx.coeffRef(idx,idx+1) = 1;
        }
        Eigen::SparseMatrix<double> matWxTWx_diffx = matWx_diffx.transpose()*matWx_diffx;

        yPred = x.array()*x.array()*x.array();
        yRes  = yPred - yObs;
        Eigen::VectorXcd matJacobiVec = x.array()*x.array();
        matJacobi = 3.0*matJacobiVec.asDiagonal();
        phiOfEachObjFunc.clear();
        phiOfEachObjFunc.push_back( (0.5*(yRes).dot(matWyTWy*(yRes))).real());
        phiOfEachObjFunc.push_back( (lambdas[0] * 0.5 * (x - xRefVec[0]).dot(matWxTWx*(x - xRefVec[0]))).real() );
        phiOfEachObjFunc.push_back( (lambdas[1] * 0.5 * (x - xRefVec[1]).dot(matWxTWx_diffx*(x - xRefVec[1]))).real() );
        double fx = phiOfEachObjFunc[0] + phiOfEachObjFunc[1] + phiOfEachObjFunc[2];

        grad_xOfEachObjFunc.clear();
        grad_xOfEachObjFunc.push_back((matJacobi.adjoint()*matWyTWy*yRes).real());
        grad_xOfEachObjFunc.push_back((lambdas[0] * matWxTWx*(x - xRefVec[0])).real());
        grad_xOfEachObjFunc.push_back((lambdas[1] * matWxTWx_diffx*(x - xRefVec[1])).real());
        grad_x = grad_xOfEachObjFunc[0] + grad_xOfEachObjFunc[1] + grad_xOfEachObjFunc[2];
        return fx;
    };//endFunc
    void saveSteps(const std::vector<Eigen::VectorXcd> &xInvLogs, const int &invStps){
        assert(xInvLogs.size() > 0);
        Eigen::MatrixXcd xInvLogsReal(xInvLogs[0].size(), invStps+1);
        assert(xInvLogs.size() == xInvLogsReal.cols());
        for (int idv=0; idv<xInvLogsReal.cols(); idv++) {
            xInvLogsReal.col(idv) = xInvLogs[idv].real();
        }
        std::ofstream file(this->filename);
        if (file.is_open()) {
            file << xInvLogsReal;
            file.close();
            this->logger->info("Saved inversion models to: {}", filename);
        } else {
            this->logger->error("Failed to save inversion models to: {}", filename);
        }
    };//end Func
};//endclass


void testMPI_inversion(){
    static std::shared_ptr<spdlog::logger> logger = spdlog::get(GLOBAL_LOGGER_JINTAI);
    int n =10; // number of parameters
    double fx;
    Eigen::VectorXcd x = Eigen::VectorXcd::Ones(n)*5;
    Eigen::VectorXcd xSyn = Eigen::VectorXcd::Ones(x.size());
    Eigen::VectorXcd xRef = Eigen::VectorXcd::Ones(x.size())*0.8;
    Eigen::VectorXcd yObs = xSyn.array()*xSyn.array()*xSyn.array();
    Eigen::VectorXcd yPred, yRes;
    static Eigen::SparseMatrix<double> matWyTWy(yObs.size(),yObs.size());
    static Eigen::SparseMatrix<double> matWxTWx(x.size(),x.size());
    matWyTWy.setIdentity();
    matWxTWx.setIdentity();
    Eigen::SparseMatrix<double> matWx_diffx(x.size()-1,x.size());
    for (int idx = 0; idx< matWx_diffx.rows(); idx++){
        matWx_diffx.coeffRef(idx,idx) = -1;
        matWx_diffx.coeffRef(idx,idx+1) = 1;
    }
    Eigen::SparseMatrix<double> matWxTWx_diffx = matWx_diffx.transpose()*matWx_diffx;
    std::vector<Eigen::SparseMatrix<double>> listMatWxTWx = {matWxTWx, matWxTWx_diffx};
    std::vector<Eigen::VectorXcd> listVec_xRef = {xRef, xRef};
    std::vector<double> listLambda = {1.0, 1.0};
    std::vector<Eigen::VectorXcd> xInvLogs;
    bool isSaveSteps = true;
    logger->info("InvTest:  testing MPI inversion");
    mpiTest mpiTestObj("./outs/mpiTestObjInv.txt", logger);
    GaussNewtonInvInClass(&mpiTestObj, fx,  x,  yObs,  yPred, yRes, matWyTWy, listMatWxTWx, listVec_xRef,  listLambda, xInvLogs, isSaveSteps);
}



#endif