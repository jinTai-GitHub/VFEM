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

template <typename matDataType>
class ShermanMorrisonWoodury
{
public:
    Eigen::SparseMatrix<matDataType> _matDifficultU;
    Eigen::SparseMatrix<matDataType> _matDifficultVt;
    std::shared_ptr<spdlog::logger> _logger= nullptr;
    MUMPSEigenSolver mumpsSolver;//创建求解器实例//全部的processor都需要创建
    int rank,size;
    MPI_Comm comm;
    bool isSymmetric = true;
    ShermanMorrisonWoodury(MPI_Comm &comm){
        this->comm = comm;
        this->rank = MPI_Comm_rank(comm, &this->rank);
        this->size = MPI_Comm_size(comm, &this->size);
    };
    ShermanMorrisonWoodury(Eigen::SparseMatrix<matDataType> &matSimpleA,
        Eigen::SparseMatrix<matDataType> &matDifficultU,
        Eigen::SparseMatrix<matDataType> &matDifficultVt,
        MPI_Comm &comm);
    bool solve(Eigen::MatrixX<matDataType> &rhs);
    ~ShermanMorrisonWoodury(){};
};
template<typename matDataType>
ShermanMorrisonWoodury<matDataType>::ShermanMorrisonWoodury(Eigen::SparseMatrix<matDataType> &matSimpleA,
    Eigen::SparseMatrix<matDataType> &matDifficultU,
    Eigen::SparseMatrix<matDataType> &matDifficultVt,
    MPI_Comm &comm){
    this->comm = comm;
    this->rank = MPI_Comm_rank(comm, &this->rank);
    this->size = MPI_Comm_size(comm, &this->size);
    this->mumpsSolver = MUMPSEigenSolver(comm, this->isSymmetric);
    if (this->rank == 0){
        this->mumpsSolver.sparseMatrix = matSimpleA;
        this->matDifficultU = matDifficultU;
        this->matDifficultVt = matDifficultVt;
    }
}
template<typename matDataType>
bool ShermanMorrisonWoodury<matDataType>::solve(Eigen::MatrixX<matDataType> &rhs){
    //全部节点同时呼叫
    //step01 solve eq01 && eq02: matSimpleA * vecX1 = rhs, matSimpleA * matX2 =matDifficultU
    ifmeetError=false;
    this->mumpsSolver.analysisAndFactorization();
    this->mumpsSolver.solve(rhs);
    int rows = rhs.rows();
    int cols = rhs.cols();
    int rowOfMatU = this->matDifficultU.rows();
    int colOfMatU = this->matDifficultU.cols();
    assert(rows == rowOfMatU);// matDifficultU的行数必须等于rhs的行数
    Eigen::MatrixXcd rhsX1andX2(rows, cols+ this->matDifficultU.cols());
    rhsX1andX2.block(0, 0, rows, cols) = rhs;
    rhsX1andX2.block(0, cols, rowOfMatU, colOfMatU) = this->matDifficultU;
    if (this->rank == 0){
        //哎，这里数据类型还是限制了必须为complex128t
        if(this->mumpsSolver.solve_hostMatrix(Eigen::Map<Eigen::MatrixXcd>(rhsX1andX2.data(), rhsX1andX2.rows(), rhsX1andX2.cols()))){
            if(this->_logger!=nullptr) {
                this->_logger->error("ShermanMorrisonWoodury::solve step01: An error has occured, please check error code returned by MUMPS.");
            }else{
                printf("ShermanMorrisonWoodury::solve step01: An error has occured, please check error code returned by MUMPS.");
            }
            ifmeetError=true;
            return ifmeetError;
        };
    }else{
        this->mumpsSolver.solve_local();
    }
    // out is [vecX1,matX2] saved in rhsX1andX2;
    //step02 solve eq03: matSimpleA * vecX3 = matDifficultVt
    Eigen::MatrixXcd sysMatOfeq3 = Eigen::MatrixXd::Identity(colOfMatU, colOfMatU); //colOfMatU 往往远远小于 rowOfMatU
    sysMatOfeq3 = sysMatOfeq3 + this->matDifficultVt*rhsX1andX2.block(0, cols, rowOfMatU, colOfMatU); // new matA = Imat + matDifficultVt * matX2
    this->mumpsSolver.mumpsInit(this->Comm, this->isSymmetric);
    this->mumpsSolver.sparseMatrix = sysMatOfeq3.sparseView();
    this->mumpsSolver.analysisAndFactorization();

    Eigen::MatrixXcd rhsX3 = this->matDifficultVt*rhsX1andX2.block(0, 0, rows, cols) ; // rhsX3 = matDifficultVt * vecX1
    //solve MPI
    if (this->rank == 0){
        if(this->mumpsSolver.solve_hostMatrix(Eigen::Map<Eigen::MatrixXcd>(rhsX3.data(), rhsX3.rows(), rhsX3.cols()))){
            if(this->_logger!=nullptr) {
                this->_logger->error("ShermanMorrisonWoodury::solve step02: An error has occured, please check error code returned by MUMPS.");
            }else{
                printf("ShermanMorrisonWoodury::solve step02: An error has occured, please check error code returned by MUMPS.");
            }
            ifmeetError=true;
            return ifmeetError;
        };
    }else{
        this->mumpsSolver.solve_local();
    }
    return ifmeetError;
}

#endif //ShermanMorrisonWoodury_hpp