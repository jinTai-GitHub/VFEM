#ifndef ShermanMorrisonWoodury_hpp
#define ShermanMorrisonWoodury_hpp
#include "base.h"
#include "TimeCount.hpp"//时间统计
#include "spdlog/spdlog.h"//日志库
#include "spdlog/sinks/basic_file_sink.h"//文件日志
#include "spdlog/sinks/stdout_color_sinks.h"//color need 应该是指多进程多线程之类的
#include <iostream>//标准输入输出流
#include "include/eigen3/Eigen/Dense"//Eigen库
#include "include/eigen3/Eigen/Core"
#include "include/eigen3/Eigen/Geometry"
#include "include/eigen3/Eigen/Sparse"
#include "include/libSolverMUMPS/MUMPSEigen3.h"
#include "include/libSolverMUMPS/MUMPSpp.h"
typedef std::complex<double> COMPLEX128_t;


namespace SMWSOLVER {
    
    int MPI_TASK_SOLVE_SYM = (int)2025030700;
    int MPI_TASK_SOLVE_NOTSYM = (int)2025030701;

    bool ShermanMorrisonWooduryInvOnceHost(Eigen::SparseMatrix<COMPLEX128_t> &matJacobi, Eigen::VectorXcd &vecR, Eigen::VectorXcd &vecUpdateDx_k,Eigen::SparseMatrix<double> &matWy, std::vector<Eigen::SparseMatrix<double>> &listMatWxTWx,Eigen::VectorXcd &vecX, std::vector<Eigen::VectorXcd> &vecXrefs, std::vector<double> listLambda)
    {
        bool ifmeetError=false;
        static std::shared_ptr<spdlog::logger> _logger = spdlog::get(GLOBAL_LOGGER_JINTAI);
        _logger->info("ShermanMorrisonWooduryInvOnceHost start", matJacobi.rows(), matJacobi.cols());
        _logger->info("SWMSolver     Jacobi.shape    = {}, {}", matJacobi.rows(), matJacobi.cols());
        _logger->info("SWMSolver     Jacobi.NonZeros = {}", matJacobi.nonZeros());
        _logger->info("SWMSolver     matWy.shape     = {}, {}", matWy.rows(), matWy.cols());
        Eigen::MatrixX<COMPLEX128_t> difficultVt  = matWy*matJacobi; // matWy * matJacobi
        Eigen::MatrixX<COMPLEX128_t> difficultU  = matJacobi.adjoint()*matWy.transpose(); // matJacobi.adjoint() * matWyT
        Eigen::SparseMatrix<COMPLEX128_t> matSimpleA(matJacobi.cols(), matJacobi.cols());
        matSimpleA.setZero();
        //rhs
        Eigen::VectorXcd vecNegativeGrad = matJacobi.adjoint()*matWy.transpose()*matWy* vecR;
        for (int i = 0; i < listLambda.size(); i++){
            assert(matJacobi.cols() == listMatWxTWx[i].cols());
            assert(matJacobi.cols() == listMatWxTWx[i].rows());
            matSimpleA += (listLambda[i] * listMatWxTWx[i]).cast<COMPLEX128_t>();
            vecNegativeGrad += listLambda[i] *listMatWxTWx[i]*(vecX-vecXrefs[i]);
        } 
        vecNegativeGrad = -1*vecNegativeGrad.array(); //右端项 rhs 是 -\nabla_x f(x)

        int rank,size;
        int root=0;
        MPI_Comm comm = MPI_COMM_WORLD;
        MPI_Comm_rank(comm, &rank);
        MPI_Comm_size(comm, &size);
        int task = SMWSOLVER::MPI_TASK_SOLVE_SYM; //先这样设置吧，以后再改
        _logger->info("SWMSolver rank {}: call SWMInvOnceLocal task {}...", rank, task);
        MPI_Bcast(&task, 1, MPI_INT, root, MPI_COMM_WORLD);//通知其他节点去 NewtonInvOnce_MPI_local
        Eigen::SparseMatrix<COMPLEX128_t> matSimpleAUpper = matSimpleA.triangularView<Eigen::Upper>();
        matSimpleAUpper.makeCompressed();
        bool IsSymmetric=true; 
        MUMPSEigenSolver mumpsSolver(comm, IsSymmetric);//创建求解器实例//全部的processor都需要创建
        mumpsSolver.sparseMatrix = matSimpleAUpper;
        
        Eigen::MatrixXcd rhsMat = vecNegativeGrad.cast<COMPLEX128_t>();
        //solved deltaX saved in vecNegativeGrad
        //step01 solve eq01 && eq02: matSimpleA * vecX1 = rhs, matSimpleA * matX2 =matDifficultU
        _logger->info("SWMSolver analysisAndFactorization eq01 & eq02");
        mumpsSolver.analysisAndFactorization();//step 01 // eq01 eq02
        _logger->info("SWMSolver analysisAndFactorization eq01 & eq02 done!");
        
        int rows = rhsMat.rows();
        int cols = rhsMat.cols();
        int rowOfMatU = difficultU.rows();
        int colOfMatU = difficultU.cols();
        assert(rows == rowOfMatU);// matDifficultU的行数必须等于rhs的行数

        Eigen::MatrixXcd rhsX1andX2(rows, cols+ difficultU.cols());
        rhsX1andX2.block(0, 0, rows, cols) = rhsMat;
        rhsX1andX2.block(0, cols, rowOfMatU, colOfMatU) = difficultU;

        int groupsNum = rhsX1andX2.cols() / size + (rhsX1andX2.cols() % size == 0 ? 0 : 1);
        MPI_Bcast(&groupsNum, 1, MPI_INT, root, comm);//通知其他节点总共有多少次求解
        for (int i = 0; i < groupsNum; i++) {
            int nCols = (i<(groupsNum-1)) ? size : rhsX1andX2.cols() - i * size;
            _logger->info("SWMSolver solve eq01 & eq02,   total cols:{}, groupsNum:{}/{}, cols:{}", rhsX1andX2.cols(), i+1,  groupsNum, nCols);
            if(mumpsSolver.solve_hostMatrix(Eigen::Map<Eigen::MatrixXcd>(rhsX1andX2.data()+i*size*rhsX1andX2.rows(), rhsX1andX2.rows(), nCols))){
                if(_logger!=nullptr) {
                    _logger->error("ShermanMorrisonWoodury::solve step01: An error has occured, please check error code returned by MUMPS.");
                }else{
                    printf("ShermanMorrisonWoodury::solve step01: An error has occured, please check error code returned by MUMPS.");
                }
                ifmeetError=true;
                return ifmeetError;
            };
        }//end solveGroup
        _logger->info("SWMSolver solve eq01 & eq02,   finished total cols:{}", rhsX1andX2.cols());
        // out of mumpsSolver.solve_hostMatrix is [vecX1,matX2] saved in rhsX1andX2;

        //step02 solve eq03: matSimpleA * vecX3 = difficultVt
        //可能是第一次反演的参考模型，也可能是第一次反演的残差，也可能是第一次反演的残差减去第二次反演的残差
#define SOLVE_EQ03_BY_MUMPS false
#if !SOLVE_EQ03_BY_MUMPS 
        Eigen::MatrixXcd invertAbleEq3MatA = Eigen::MatrixXcd::Identity(colOfMatU, colOfMatU)+difficultVt*rhsX1andX2.block(0, cols, rowOfMatU, colOfMatU);
        _logger->info("SWMSolver solve by Eigen eq03, matA shape: {}x{}", invertAbleEq3MatA.rows(), invertAbleEq3MatA.cols());
        Eigen::MatrixXcd rhsX3 = invertAbleEq3MatA.inverse()*difficultVt*rhsX1andX2.block(0, 0, rows, cols) ; // rhsX3 = difficultVt * vecX1
        _logger->info("SWMSolver solve by Eigen eq03, finished");
#else //SOLVE_BY_MUMPS
        Eigen::SparseMatrix<COMPLEX128_t> eq3MatA = (Eigen::MatrixXcd::Identity(colOfMatU, colOfMatU)+difficultVt*rhsX1andX2.block(0, cols, rowOfMatU, colOfMatU)).sparseView();
        eq3MatA.makeCompressed();
        mumpsSolver.sparseMatrix = eq3MatA;
        IsSymmetric = false;
        mumpsSolver.mumpsInit(comm, IsSymmetric); //如果要在已经有实例的基础上call job=-1, 必须先call job=-2
        _logger->info("SWMSolver analysisAndFactorization eq03, matA shape: {}x{}, nnz:{}", eq3MatA.rows(), eq3MatA.cols(), eq3MatA.nonZeros());
        mumpsSolver.analysisAndFactorization();
        _logger->info("SWMSolver analysisAndFactorization eq03 done!");
        Eigen::MatrixXcd rhsX3 = difficultVt*rhsX1andX2.block(0, 0, rows, cols) ; // rhsX3 = difficultVt * vecX1

        groupsNum = rhsX3.cols() / size + (rhsX3.cols() % size == 0 ? 0 : 1);
        MPI_Bcast(&groupsNum, 1, MPI_INT, root, comm);//通知其他节点总共有多少次求解
        for (int i = 0; i < groupsNum; i++) {
            int nCols = (i<(groupsNum-1)) ? size : rhsX3.cols() - i * size;
            _logger->info("SWMSolver solve eq03,       ,   total cols:{}, groupsNum:{}/{}, cols:{}", rhsX1andX2.cols(), i+1,  groupsNum, nCols);
            if(mumpsSolver.solve_hostMatrix(Eigen::Map<Eigen::MatrixXcd>(rhsX3.data()+i*size*rhsX3.rows(), rhsX3.rows(), nCols))){
                if(_logger!=nullptr) {
                    _logger->error("ShermanMorrisonWoodury::solve step02: An error has occured, please check error code returned by MUMPS.");
                }else{
                    printf("ShermanMorrisonWoodury::solve step01: An error has occured, please check error code returned by MUMPS.");
                }
                ifmeetError=true;
                return ifmeetError;
            };
        }//end solveGroup
#endif
        vecUpdateDx_k = rhsX1andX2.block(0, 0, rows, cols) - rhsX1andX2.block(0, cols, rowOfMatU, colOfMatU)*rhsX3;
        return ifmeetError;
    }
    void ShermanMorrisonWooduryInvOnceLocal(MPI_Comm comm)
    {
        static std::shared_ptr<spdlog::logger> _logger = spdlog::get(GLOBAL_LOGGER_JINTAI);
        int rank,size;
        int root = 0;
        MPI_Comm_rank(comm, &rank);
        MPI_Comm_size(comm, &size);
        bool IsSymmetric = true;
        
        MUMPSEigenSolver mumpsSolver(comm, IsSymmetric);//创建求解器实例//全部的processor都需要创建
        mumpsSolver.analysisAndFactorization();//step 01 // eq01 eq02
        //等待任务
        int groupNum;
        MPI_Bcast(&groupNum, 1, MPI_INT, root, comm);//获取求解次数
        for (int i = 0; i < groupNum; i++) {
            mumpsSolver.solve_local();
        }
#if SOLVE_EQ03_BY_MUMPS
        IsSymmetric = false;
        mumpsSolver.mumpsInit(comm, IsSymmetric);//重启求解器实例
        mumpsSolver.analysisAndFactorization();//step 02 // eq03
        MPI_Bcast(&groupNum, 1, MPI_INT, root, comm);//获取求解次数
        for (int i = 0; i < groupNum; i++) {
            mumpsSolver.solve_local();
        }
#endif
    }
    

    bool TRUST_REGION_SWMsolver(Eigen::SparseMatrix<COMPLEX128_t> &matJacobi, Eigen::VectorXcd &vecR, Eigen::VectorXcd &vecUpdateDx_k,Eigen::SparseMatrix<double> &matWy, std::vector<Eigen::SparseMatrix<double>> &listMatWxTWx,Eigen::VectorXcd &vecX, std::vector<Eigen::VectorXcd> &vecXrefs, std::vector<double> listLambda, double xi=1.0)
    {
        static std::shared_ptr<spdlog::logger> _logger = spdlog::get(GLOBAL_LOGGER_JINTAI);
        bool ifmeetError=false;
        int rank,size;
        int root=0;
        MPI_Comm comm = MPI_COMM_WORLD;
        MPI_Comm_rank(comm, &rank);
        MPI_Comm_size(comm, &size);
        int task = SMWSOLVER::MPI_TASK_SOLVE_SYM; //先这样设置吧，以后再改

        _logger->info("TRUST_REGION_SWMsolver     xi={:.6e}", xi);
        Eigen::MatrixX<COMPLEX128_t> difficultVt  = matWy*matJacobi; // matWy * matJacobi
        Eigen::MatrixX<COMPLEX128_t> difficultU  = matJacobi.adjoint()*matWy.transpose(); // matJacobi.adjoint() * matWyT
        Eigen::SparseMatrix<COMPLEX128_t> matSimpleAOrigin(matJacobi.cols(), matJacobi.cols());
        //rhs
        Eigen::VectorXcd vecNegativeGrad = matJacobi.adjoint()*matWy.transpose()*matWy* vecR;
        for (int i = 0; i < listLambda.size(); i++){
            assert(matJacobi.cols() == listMatWxTWx[i].cols());
            assert(matJacobi.cols() == listMatWxTWx[i].rows());
            matSimpleAOrigin += (listLambda[i] * listMatWxTWx[i]).cast<COMPLEX128_t>();
            vecNegativeGrad += listLambda[i] *listMatWxTWx[i]*(vecX-vecXrefs[i]);
        } 
        vecNegativeGrad = -1*vecNegativeGrad.array(); //右端项 rhs 是 -\nabla_x f(x)

        /// trust region WtW for \delta_x
        Eigen::SparseMatrix<COMPLEX128_t> matIdentity_for_xi(matJacobi.cols(), matJacobi.cols());
        matIdentity_for_xi.setIdentity();

        /// 准备迭代中的数据
        Eigen::MatrixXcd rhsMat = vecNegativeGrad.cast<COMPLEX128_t>();
        int rows = rhsMat.rows();
        int cols = rhsMat.cols();
        int rowOfMatU = difficultU.rows();
        int colOfMatU = difficultU.cols();
        assert(rows == rowOfMatU);// matDifficultU的行数必须等于rhs的行数
        Eigen::MatrixXcd rhsX1andX2(rows, cols+ difficultU.cols());
        rhsX1andX2.block(0, 0, rows, cols) = rhsMat;
        rhsX1andX2.block(0, cols, rowOfMatU, colOfMatU) = difficultU;
        bool IsSymmetric=true; 
        int groupsNum = rhsX1andX2.cols() / size + (rhsX1andX2.cols() % size == 0 ? 0 : 1);
        Eigen::SparseMatrix<COMPLEX128_t> matSimpleA;

        //对步长的约束
        matSimpleA = matSimpleAOrigin+ matIdentity_for_xi*xi;
        matSimpleA.makeCompressed();
        _logger->info("TRUST_REGION_SWMsolver rank {}: call SWMInvOnceLocal task {}...", rank, task);
        MPI_Bcast(&task, 1, MPI_INT, root, MPI_COMM_WORLD);//通知其他节点去 NewtonInvOnce_MPI_local
        Eigen::SparseMatrix<COMPLEX128_t> matSimpleAUpper = matSimpleA.triangularView<Eigen::Upper>();
        matSimpleAUpper.makeCompressed();
        
        MUMPSEigenSolver mumpsSolver(comm, IsSymmetric);//创建求解器实例//全部的processor都需要创建
        mumpsSolver.sparseMatrix = matSimpleAUpper;
        
        //solved deltaX saved in vecNegativeGrad
        //step01 solve eq01 && eq02: matSimpleA * vecX1 = rhs, matSimpleA * matX2 =matDifficultU
        _logger->info("TRUST_REGION_SWMsolver analysisAndFactorization eq01 & eq02");
        mumpsSolver.analysisAndFactorization();//step 01 // eq01 eq02
        _logger->info("TRUST_REGION_SWMsolver analysisAndFactorization eq01 & eq02 done!");
        
        MPI_Bcast(&groupsNum, 1, MPI_INT, root, comm);//通知其他节点总共有多少次求解
        for (int i = 0; i < groupsNum; i++) {
            int nCols = (i<(groupsNum-1)) ? size : rhsX1andX2.cols() - i * size;
            _logger->info("TRUST_REGION_SWMsolver solve eq01 & eq02,   total cols:{}, groupsNum:{}/{}, cols:{}", rhsX1andX2.cols(), i+1,  groupsNum, nCols);
            if(mumpsSolver.solve_hostMatrix(Eigen::Map<Eigen::MatrixXcd>(rhsX1andX2.data()+i*size*rhsX1andX2.rows(), rhsX1andX2.rows(), nCols))){
                if(_logger!=nullptr) {
                    _logger->error("ShermanMorrisonWoodury::solve step01: An error has occured, please check error code returned by MUMPS.");
                }else{
                    printf("ShermanMorrisonWoodury::solve step01: An error has occured, please check error code returned by MUMPS.");
                }
                ifmeetError=true;
                return ifmeetError;
            };
        }//end solveGroup
        _logger->info("TRUST_REGION_SWMsolver solve eq01 & eq02,   finished total cols:{}", rhsX1andX2.cols());
        // out of mumpsSolver.solve_hostMatrix is [vecX1,matX2] saved in rhsX1andX2;

        //step02 solve eq03: matSimpleA * vecX3 = difficultVt
        //可能是第一次反演的参考模型，也可能是第一次反演的残差，也可能是第一次反演的残差减去第二次反演的残差
        Eigen::MatrixXcd invertAbleEq3MatA = Eigen::MatrixXcd::Identity(colOfMatU, colOfMatU)+difficultVt*rhsX1andX2.block(0, cols, rowOfMatU, colOfMatU);
        _logger->info("TRUST_REGION_SWMsolver solve by Eigen eq03, matA shape: {}x{}", invertAbleEq3MatA.rows(), invertAbleEq3MatA.cols());
        Eigen::MatrixXcd rhsX3 = invertAbleEq3MatA.inverse()*difficultVt*rhsX1andX2.block(0, 0, rows, cols) ; // rhsX3 = difficultVt * vecX1
        _logger->info("TRUST_REGION_SWMsolver solve by Eigen eq03, finished");

        vecUpdateDx_k = rhsX1andX2.block(0, 0, rows, cols) - rhsX1andX2.block(0, cols, rowOfMatU, colOfMatU)*rhsX3;

        return ifmeetError;
    }
}// end namespace ShermanMorrisonWoodury

#endif //ShermanMorrisonWoodury_hpp