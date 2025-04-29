#ifndef SMWPP_H
#define SMWPP_H
#include <cstddef>
#include <concepts>

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <mpi.h>

#include <vector>
#include <complex>
#include "MUMPSpp.h"
#include "LoggerSpdlog.h"

namespace SMWpp {
    // cpp20 基于 concept 的约束 (C++20)
    template <typename Scaler>
    concept SupportedScalar = requires {
        requires std::is_same_v<Scaler, float> ||
                std::is_same_v<Scaler, double> ||
                std::is_same_v<Scaler, std::complex<float>> ||
                std::is_same_v<Scaler, std::complex<double>>;
    };

    int MPI_TASK_SHIFT = (int)2025041900;
    int MPI_TASK_TYPE_NUM = (int)4;
    enum class ScalarType :int{Float = 0, Double=1, ComplexFloat=2, ComplexDouble=3};
    // 通用类型映射接口
    template <SupportedScalar Scaler>
    struct TypeMapper {
        static constexpr int id = []{
            if constexpr (std::is_same_v<Scaler, float>)          return SMWpp::ScalarType::Float;
            else if constexpr (std::is_same_v<Scaler, double>)     return SMWpp::ScalarType::Double;
            else if constexpr (std::is_same_v<Scaler, std::complex<float>>) return SMWpp::ScalarType::ComplexFloat;
            else if constexpr (std::is_same_v<Scaler, std::complex<double>>) return SMWpp::ScalarType::ComplexDouble;
            else {
                static_assert(sizeof(Scaler) == 0, "Unsupported type");
                return -1;
            }
        }();
    };

    /// @brief (A + U*Vt )−1 = A−1 − A−1U (I + Vt A−1U )−1V T A−1.
    /// @tparam Scalar 
    template<SupportedScalar Scalar>
    class ShermanMorrisonWoodburySolver: public logsNS::Logger {
    public:
        using EigenDenseMatrix  = typename Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
        using EigenDenseVector  = typename Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;
        using EigenSparseMatrix = typename Eigen::SparseMatrix<Scalar>;
        using EigenSparseVector = typename Eigen::SparseVector<Scalar>;
    
        ShermanMorrisonWoodburySolver(MPI_Comm comm);
        ~ShermanMorrisonWoodburySolver();
        //主节点
        void setMatA(const EigenSparseMatrix& simpleMatA);
        void setMatU(const EigenDenseMatrix& diffcultMatU);
        void setMatVt(const EigenDenseMatrix& difficultMatVt);
        void setRhs(const EigenDenseMatrix& rhs);
        void setRhs(const EigenDenseVector& rhs);
        void getSolution(EigenDenseMatrix& solution);
        void getSolution(EigenDenseVector& solution);
        void solveHost(); // 求解方程组,主机端
        //工作端节点
        void solveWorkerInit(); // 求解方程组,工作端
        void solveWorker(); // 求解方程组,工作端
    private:
        MPI_Comm comm_;
        int rank_, size_, MUMPS_PAR_ = 1, MUMPS_SYM_=2;
        EigenSparseMatrix matA_;
        EigenDenseMatrix matU_, matVt_, rhs_, solution_;
        MUMPSpp::ParallelMumpsSolver<Scalar> mumpsSolver_;
    };

void SMWpp_task_for_locals(MPI_Comm comm, int dataType){
    //接收任务
    //根据任务类型生成不同的对象
    switch (dataType){
    case static_cast<int>(SMWpp::ScalarType::Float):{
        SMWpp::ShermanMorrisonWoodburySolver<float> smw(comm);break;
    }
    case static_cast<int>(SMWpp::ScalarType::Double):{
        SMWpp::ShermanMorrisonWoodburySolver<double> smw(comm);break;
    }
    case static_cast<int>(SMWpp::ScalarType::ComplexFloat):{
        SMWpp::ShermanMorrisonWoodburySolver<std::complex<float>> smw(comm);break;
    }
    case static_cast<int>(SMWpp::ScalarType::ComplexDouble):{
        SMWpp::ShermanMorrisonWoodburySolver<std::complex<double>> smw(comm);break;
    }
    default:{
        assert(false && "dataType 不合法");
    }
    }
}

//实现
template<SupportedScalar Scalar>
inline ShermanMorrisonWoodburySolver<Scalar>::ShermanMorrisonWoodburySolver(MPI_Comm comm) : comm_(comm) {
    MPI_Comm_rank(comm_, &rank_);
    MPI_Comm_size(comm_, &size_);
    mumpsSolver_ = MUMPSpp::ParallelMumpsSolver<Scalar>(comm_, MUMPS_PAR_, MUMPS_SYM_);//移动语义
}

template<SupportedScalar Scalar> inline ShermanMorrisonWoodburySolver<Scalar>::~ShermanMorrisonWoodburySolver() {}

template<SupportedScalar Scalar> inline void ShermanMorrisonWoodburySolver<Scalar>::setMatA(const ShermanMorrisonWoodburySolver<Scalar>::EigenSparseMatrix& simpleMatA) {
    matA_ = simpleMatA;
}

template<SupportedScalar Scalar> inline void ShermanMorrisonWoodburySolver<Scalar>::setMatU(const ShermanMorrisonWoodburySolver<Scalar>::EigenDenseMatrix& diffcultMatU) {
    matU_ = diffcultMatU;
}

template<SupportedScalar Scalar> inline void ShermanMorrisonWoodburySolver<Scalar>::setMatVt(const ShermanMorrisonWoodburySolver<Scalar>::EigenDenseMatrix& difficultMatVt) {
    matVt_ = difficultMatVt;
}

template<SupportedScalar Scalar> inline void ShermanMorrisonWoodburySolver<Scalar>::setRhs(const ShermanMorrisonWoodburySolver<Scalar>::EigenDenseMatrix& rhs) {
    rhs_ = rhs;
}

template <SupportedScalar Scalar>
inline void ShermanMorrisonWoodburySolver<Scalar>::setRhs(const ShermanMorrisonWoodburySolver<Scalar>::EigenDenseVector &rhs){
    //正在重写
    rhs_.resize(rhs.rows(), 1);
    rhs_ << rhs;
}

template<SupportedScalar Scalar> inline void ShermanMorrisonWoodburySolver<Scalar>::getSolution(ShermanMorrisonWoodburySolver<Scalar>::EigenDenseMatrix& solution) {
    solution = solution_;
}

template <SupportedScalar Scalar>
inline void ShermanMorrisonWoodburySolver<Scalar>::getSolution(EigenDenseVector &solution)
{
    solution = solution_.col(0);
}

template<SupportedScalar Scalar> inline void ShermanMorrisonWoodburySolver<Scalar>::solveHost() {
    assert(rank_ == 0 && "rank_ != 0 为主机节点, 不能调用solveHost, 而应该调用 solveWorker");
    assert(matU_.rows() == rhs_.rows() && "matU_.rows() != rhs_.rows()");
    assert(matU_.cols() == matVt_.rows() && "matU_.cols() != matVt_.rows()");
    log(spdlog::level::info, "smwpp: 开始计算 init locals...");
    constexpr int task_data_type = TypeMapper<Scalar>::id;
    int task = SMWpp::MPI_TASK_SHIFT + task_data_type;
    //广播任务
    MPI_Bcast(&task, 1, MPI_INT, 0, comm_); //通知其他节点开始计算
    //广播MUMPS参数
    MPI_Bcast(&MUMPS_PAR_, 1, MPI_INT, 0, comm_);//通知其他节点 MUMPS_PAR_
    MPI_Bcast(&MUMPS_SYM_, 1, MPI_INT, 0, comm_);//通知其他节点 MUMPS_SYM_
    //eq01 and eq02
    ShermanMorrisonWoodburySolver<Scalar>::EigenDenseMatrix rhsAndU = ShermanMorrisonWoodburySolver<Scalar>::EigenDenseMatrix(rhs_.rows(), rhs_.cols() + matU_.cols());
    rhsAndU << rhs_, matU_;
    mumpsSolver_.setMatrix(matA_);
    mumpsSolver_.analyzeAndFactorize();
    int groupsNum = rhsAndU.cols() / size_ + (rhsAndU.cols() % size_ == 0 ? 0 : 1);
    int nCols;//每次求解多少列
    //通知其他节点总共有多少次求解
    MPI_Bcast(&groupsNum, 1, MPI_INT, 0, comm_);
    for (int i = 0; i < groupsNum; i++) {//求解
        nCols = (i<(groupsNum-1)) ? size_ : rhsAndU.cols() - i * size_;
        log(spdlog::level::info,"smwpp: solve eq01 & eq02,   total cols:{}, groupsNum:{}/{}, cols:{}", rhsAndU.cols(), i+1,  groupsNum, nCols);
        mumpsSolver_.setRhs(Eigen::Map<ShermanMorrisonWoodburySolver<Scalar>::EigenDenseMatrix>(rhsAndU.data()+i*size_*rhsAndU.rows(), rhsAndU.rows(), nCols));
        bool isAllRight = mumpsSolver_.solve();
        if(!isAllRight) log(spdlog::level::err, "smwpp: solve step01: An error has occured, please check error code returned by MUMPS.");
        assert(isAllRight && "smwpp: solve step01: An error has occured, please check error code returned by MUMPS.");
    }
    //eq03
    log(spdlog::level::info, "smwpp: 开始计算 eq03 invertAbleEq3MatA by Eigen...");
    ShermanMorrisonWoodburySolver<Scalar>::EigenDenseMatrix invertAbleEq3MatA = ShermanMorrisonWoodburySolver<Scalar>::EigenDenseMatrix::Identity(matU_.cols(), matU_.cols())+matVt_*rhsAndU.block(0, rhs_.cols(), matU_.rows(), matU_.cols());
    Eigen::PartialPivLU<ShermanMorrisonWoodburySolver<Scalar>::EigenDenseMatrix> lu(invertAbleEq3MatA);
    ShermanMorrisonWoodburySolver<Scalar>::EigenDenseMatrix rhsX3 = lu.solve(matVt_*rhsAndU.block(0, 0, rhs_.rows(), rhs_.cols()));
    log(spdlog::level::info, "smwpp: finished solve eq03 by Eigen.");
    // solution = vecX1 - matX2*vecX3
    solution_ = rhsAndU.block(0, 0, rhs_.rows(), rhs_.cols()) - rhsAndU.block(0, rhs_.cols(), matU_.rows(), matU_.cols())*rhsX3;
}

template<SupportedScalar Scalar> inline void ShermanMorrisonWoodburySolver<Scalar>::solveWorkerInit() {
    //初始化MUMPS// 从MPI接收  MUMPS_PAR_, MUMPS_SYM_
    MPI_Bcast(&MUMPS_PAR_, 1, MPI_INT, 0, comm_);
    MPI_Bcast(&MUMPS_SYM_, 1, MPI_INT, 0, comm_);
    //初始化MUMPS
    mumpsSolver_ = MUMPSpp::ParallelMumpsSolver<Scalar>(comm_, MUMPS_PAR_, MUMPS_SYM_);//移动语义
}

template<SupportedScalar Scalar> inline void ShermanMorrisonWoodburySolver<Scalar>::solveWorker() {
    assert(rank_ != 0 && "rank_ == 0 为主机节点, 不能调用solveWorker, 而应该调用 solveHost");
    mumpsSolver_.analyzeAndFactorize();//分析矩阵, 预处理矩阵
    int groupNum;//等待任务
    MPI_Bcast(&groupNum, 1, MPI_INT, 0, comm_);//获取求解次数
    for (int i = 0; i < groupNum; i++) {
        mumpsSolver_.solve();
    }
}

template <SupportedScalar Scaler>
void handle_solver(MPI_Comm comm) {
    SMWpp::ShermanMorrisonWoodburySolver<Scaler> swmppObj(comm);
    swmppObj.solveWorkerInit();//配合主机节点, 获取基本的计算信息, 生成求解器
    swmppObj.solveWorker();//配合主机节点, 进行计算
}

/// @brief 节点调用dispatch_by_concept. 然后根据dtype调用handle_solver
/// @param dtype should be one of SMWpp::ScalarType
/// @param comm MPI Communicator
void dispatch_by_concept(int dtype, MPI_Comm comm) {
    switch (dtype) {
        case static_cast<int>(SMWpp::ScalarType::Float): 
            {handle_solver<float>(comm); break;}
        case static_cast<int>(SMWpp::ScalarType::Double):
            {handle_solver<double>(comm); break;}
        case static_cast<int>(SMWpp::ScalarType::ComplexFloat):
            {handle_solver<std::complex<float>>(comm); break;}
        case static_cast<int>(SMWpp::ScalarType::ComplexDouble):
            {handle_solver<std::complex<double>>(comm); break;}
        default:
            {
            assert(false && "Unsupported scalar type");
            return; // or throw an exception
            }

    }//end switch
}

}// namespace SMWpp

#endif SMWPP_H