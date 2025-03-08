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
typedef std::complex<double> COMPLEX128_t;


namespace SMWSOLVER {
    
    int MPI_TASK_SOLVE_SYM = (int)2025030700;
    int MPI_TASK_SOLVE_NOTSYM = (int)2025030701;

    template <typename matDataType>
    class ShermanMorrisonWoodury
    {
    public:
        Eigen::MatrixX<matDataType> _matDifficultU;
        Eigen::MatrixX<matDataType> _matDifficultVt;
        std::shared_ptr<spdlog::logger> _logger= nullptr;
        MUMPSEigenSolver mumpsSolver;//创建求解器实例//全部的processor都需要创建
        int rank,size;
        MPI_Comm comm;
        bool isSymmetric = true;
        ShermanMorrisonWoodury(MPI_Comm &comm){
            this->comm = comm;
            this->rank = MPI_Comm_rank(comm, &this->rank);
            this->size = MPI_Comm_size(comm, &this->size);
            this->mumpsSolver = MUMPSEigenSolver(comm, true);
        };
        ShermanMorrisonWoodury(Eigen::SparseMatrix<matDataType> &matSimpleA_UPPERVIEW,
            Eigen::MatrixX<matDataType> &matDifficultU,
            Eigen::MatrixX<matDataType> &matDifficultVt,
            MPI_Comm &comm);
        bool solveHost(Eigen::MatrixX<matDataType> &rhs);
        void solveLocal();
        ~ShermanMorrisonWoodury(){};
    };
    template<typename matDataType>
    ShermanMorrisonWoodury<matDataType>::ShermanMorrisonWoodury(Eigen::SparseMatrix<matDataType> &matSimpleA_UPPERVIEW,
        Eigen::MatrixX<matDataType> &matDifficultU,
        Eigen::MatrixX<matDataType> &matDifficultVt,
        MPI_Comm &comm){
        this->comm = comm;
        this->rank = MPI_Comm_rank(comm, &this->rank);
        this->size = MPI_Comm_size(comm, &this->size);
        this->mumpsSolver = MUMPSEigenSolver(comm, this->isSymmetric);
        if (this->rank == 0){
            this->mumpsSolver.sparseMatrix = matSimpleA_UPPERVIEW;
            this->_matDifficultU = matDifficultU;
            this->_matDifficultVt = matDifficultVt;
        }
    }
    template<typename matDataType>
    bool ShermanMorrisonWoodury<matDataType>::solveHost(Eigen::MatrixX<matDataType> &rhs){
        //全部节点同时呼叫
        //step01 solve eq01 && eq02: matSimpleA * vecX1 = rhs, matSimpleA * matX2 =matDifficultU
        bool ifmeetError=false;
        this->_logger->info("SWMSolver::analysisAndFactorization");
        this->mumpsSolver.analysisAndFactorization();
        this->_logger->info("SWMSolver::analysisAndFactorization done!");
        int rows = rhs.rows();
        int cols = rhs.cols();
        int rowOfMatU = this->_matDifficultU.rows();
        int colOfMatU = this->_matDifficultU.cols();
        assert(rows == rowOfMatU);// matDifficultU的行数必须等于rhs的行数
        Eigen::MatrixXcd rhsX1andX2(rows, cols+ this->_matDifficultU.cols());
        rhsX1andX2.block(0, 0, rows, cols) = rhs;
        rhsX1andX2.block(0, cols, rowOfMatU, colOfMatU) = this->_matDifficultU;
        //哎，这里数据类型还是限制了必须为complex128t
        this->_logger->info("SWMSolver::solve solve eq01 && eq02, total cols:{}", rhsX1andX2.cols());
        if(this->mumpsSolver.solve_hostMatrix(Eigen::Map<Eigen::MatrixXcd>(rhsX1andX2.data(), rhsX1andX2.rows(), rhsX1andX2.cols()))){
            if(this->_logger!=nullptr) {
                this->_logger->error("ShermanMorrisonWoodury::solve step01: An error has occured, please check error code returned by MUMPS.");
            }else{
                printf("ShermanMorrisonWoodury::solve step01: An error has occured, please check error code returned by MUMPS.");
            }
            ifmeetError=true;
            return ifmeetError;
        };
        // out is [vecX1,matX2] saved in rhsX1andX2;
        //step02 solve eq03: matSimpleA * vecX3 = matDifficultVt
    
        // this->mumpsSolver.mumpsInit(this->comm, this->isSymmetric); //如果要在已经有实例的基础上call job=-1, 必须先call job=-2
        Eigen::SparseMatrix<COMPLEX128_t> eq3MatA = (Eigen::MatrixXd::Identity(colOfMatU, colOfMatU)+this->_matDifficultVt*rhsX1andX2.block(0, cols, rowOfMatU, colOfMatU)).sparseView();
        eq3MatA.makeCompressed();
        this->mumpsSolver.sparseMatrix = eq3MatA.triangularView<Eigen::Upper>().cast<COMPLEX128_t>();
        this->mumpsSolver.analysisAndFactorization();
        Eigen::MatrixXcd rhsX3 = this->_matDifficultVt*rhsX1andX2.block(0, 0, rows, cols) ; // rhsX3 = matDifficultVt * vecX1
        //solve MPI
        if(this->mumpsSolver.solve_hostMatrix(Eigen::Map<Eigen::MatrixXcd>(rhsX3.data(), rhsX3.rows(), rhsX3.cols()))){
            if(this->_logger!=nullptr) {
                this->_logger->error("ShermanMorrisonWoodury::solve step02: An error has occured, please check error code returned by MUMPS.");
            }else{
                printf("ShermanMorrisonWoodury::solve step02: An error has occured, please check error code returned by MUMPS.");
            }
            ifmeetError=true;
            return ifmeetError;
        };
        return ifmeetError;
    }
    
    template <typename matDataType>
    inline void ShermanMorrisonWoodury<matDataType>::solveLocal()
    {
        this->mumpsSolver.analysisAndFactorization(); //step01
        this->mumpsSolver.solve_local();

        this->mumpsSolver.analysisAndFactorization(); //step02
        this->mumpsSolver.solve_local();
    }
    
    void ShermanMorrisonWooduryInvOnceHost(Eigen::SparseMatrix<COMPLEX128_t> &matJacobi, Eigen::VectorXcd &vecR, Eigen::VectorXcd &vecUpdateDx_k,Eigen::SparseMatrix<double> &matWy, std::vector<Eigen::SparseMatrix<double>> &listMatWxTWx, std::vector<Eigen::VectorXcd> &listVec_xk_xRef, std::vector<double> listLambda)
    {
        static std::shared_ptr<spdlog::logger> _logger = spdlog::get(GLOBAL_LOGGER_JINTAI);
        _logger->info("ShermanMorrisonWooduryInvOnceHost start", matJacobi.rows(), matJacobi.cols());
        _logger->info("     matJacobi.shape = {}, {}", matJacobi.rows(), matJacobi.cols());
        _logger->info("     matJacobi.NonZeros = {}", matJacobi.nonZeros());
        _logger->info("     matWy.shape = {}, {}", matWy.rows(), matWy.cols());
        Eigen::MatrixX<COMPLEX128_t> difficultVt  = matWy*matJacobi; // matWy * matJacobi
        Eigen::MatrixX<COMPLEX128_t> difficultU  = matJacobi.adjoint()*matWy.transpose(); // matJacobi.adjoint() * matWyT
        Eigen::SparseMatrix<COMPLEX128_t> matSimpleA(matJacobi.cols(), matJacobi.cols());
        Eigen::VectorXcd vecNegativeGrad = (-1 * matJacobi.adjoint()*matWy.transpose()*matWy* vecR).real(); //rhs //海瑟矩阵没有虚部，反演的结果也没有虚部，右端的梯度项这里似乎不需要保留虚部
        for (int i = 0; i < listLambda.size(); i++){
            assert(matJacobi.cols() == listMatWxTWx[i].cols());
            assert(matJacobi.cols() == listMatWxTWx[i].rows());
            matSimpleA += (listLambda[i] * listMatWxTWx[i]).cast<COMPLEX128_t>();
            vecNegativeGrad -= listLambda[i] *listMatWxTWx[i]*listVec_xk_xRef[i];
        } 
        int rank,size;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &size);
        int task = SMWSOLVER::MPI_TASK_SOLVE_SYM; //先这样设置吧，以后再改
        int root=0;
        _logger->info("rank {} call ShermanMorrisonWooduryInvOnceLocal task {}...", rank, task);
        MPI_Bcast(&task, 1, MPI_INT, root, MPI_COMM_WORLD);//通知其他节点去 NewtonInvOnce_MPI_local
    
        Eigen::SparseMatrix<COMPLEX128_t> matSimpleAUpper = matSimpleA.triangularView<Eigen::Upper>();
        matSimpleAUpper.makeCompressed();
        MPI_Comm comm = MPI_COMM_WORLD;
        ShermanMorrisonWoodury<COMPLEX128_t> SMWsolver(matSimpleAUpper, difficultU, difficultVt, comm);
        _logger->info("rank {} init SMWsolver done", rank);
        Eigen::MatrixXcd rhsMat = vecNegativeGrad.cast<COMPLEX128_t>();
        MPI_Barrier(comm);
        SMWsolver.solveHost(rhsMat); //solved deltaX saved in vecNegativeGrad
        vecUpdateDx_k = rhsMat;
    }
    void ShermanMorrisonWooduryInvOnceLocal(MPI_Comm comm)
    {
        static std::shared_ptr<spdlog::logger> _logger = spdlog::get(GLOBAL_LOGGER_JINTAI);
        int rank,size;
        MPI_Comm_rank(comm, &rank);
        MPI_Comm_size(comm, &size);
        bool IsSymmetric = true;
        MUMPSEigenSolver mumpsSolver(comm, IsSymmetric);//创建求解器实例//全部的processor都需要创建
        mumpsSolver.analysisAndFactorization();//step 01 // eq01 eq02
        mumpsSolver.solve_local();
        mumpsSolver.analysisAndFactorization();//step 02 // eq03
        mumpsSolver.solve_local();
        // ShermanMorrisonWoodury<COMPLEX128_t> SMWsolver(comm); //local solver
        // _logger->info("rank {} init SMWsolver done", rank);
        // MPI_Barrier(comm);
        // SMWsolver.solveLocal(); //solved deltaX saved in vecNegativeGrad
    }
    
}// end namespace ShermanMorrisonWoodury

#endif //ShermanMorrisonWoodury_hpp