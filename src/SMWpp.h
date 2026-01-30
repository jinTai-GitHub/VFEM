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
#include <Eigen/src/IterativeLinearSolvers/ConjugateGradient.h>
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
    int TypeMapper() {
        if constexpr (std::is_same_v<Scaler, float>)          return static_cast<int>(SMWpp::ScalarType::Float);
        else if constexpr (std::is_same_v<Scaler, double>)     return static_cast<int>(SMWpp::ScalarType::Double);
        else if constexpr (std::is_same_v<Scaler, std::complex<float>>) return static_cast<int>(SMWpp::ScalarType::ComplexFloat);
        else if constexpr (std::is_same_v<Scaler, std::complex<double>>) return static_cast<int>(SMWpp::ScalarType::ComplexDouble);
        else {
            static_assert(sizeof(Scaler) == 0, "Unsupported type");
            return static_cast<int>(-1);
        }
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
        void setMatA(const EigenSparseMatrix& simpleMatA, const int& MUMPS_SYM = 2);
        void setMUMPS_PAR(const int& MUMPS_PAR=1);
        void setMatU(const EigenDenseMatrix& diffcultMatU);
        void setMatVt(const EigenDenseMatrix& difficultMatVt);
        void setRhs(const EigenDenseMatrix& rhs);
        void setRhs(const EigenDenseVector& rhs);
        void setTolerance(const double& tol){ SMW_errorTol = tol; };
        void getSolution(EigenDenseMatrix& solution);
        void getSolution(EigenDenseVector& solution);
        void solveHost(); // 求解方程组,主机端
        void solveHost(const std::vector<EigenDenseMatrix> & Ulist, const std::vector<EigenDenseMatrix> & Vtlist, const EigenDenseMatrix & RHS, EigenDenseMatrix & Xout);
        void solveHostBlocked(const EigenDenseMatrix& U, const EigenDenseMatrix& V, const EigenDenseMatrix& RHS, EigenDenseMatrix & Xout, const int& blockSize=1000);
        //工作端节点
        void solveWorkerInit(); // 求解方程组,工作端
        void solveWorker(); // 求解方程组,工作端

    private:
        MPI_Comm comm_;
        int rank_, size_, MUMPS_PAR_ = 1, MUMPS_SYM_=2;
        int continueSolve_ = 2026012601, breakSolve_ = 2026012602;
        double SMW_errorTol=1e-6;
        EigenSparseMatrix matA_;
        EigenDenseMatrix matU_, matVt_, rhs_, solution_;
        std::shared_ptr<MUMPSpp::ParallelMumpsSolver<Scalar>> mumpsSolverPtr_;
    };


//实现
template<SupportedScalar Scalar>
inline ShermanMorrisonWoodburySolver<Scalar>::ShermanMorrisonWoodburySolver(MPI_Comm comm) : comm_(comm) {
    MPI_Comm_rank(comm_, &rank_);
    MPI_Comm_size(comm_, &size_);
}

template<SupportedScalar Scalar> inline ShermanMorrisonWoodburySolver<Scalar>::~ShermanMorrisonWoodburySolver() {}

template<SupportedScalar Scalar> inline void ShermanMorrisonWoodburySolver<Scalar>::setMatA(const ShermanMorrisonWoodburySolver<Scalar>::EigenSparseMatrix& simpleMatA, const int& MUMPS_SYM) {
    matA_ = simpleMatA;
    MUMPS_SYM_ = MUMPS_SYM;
}

template <SupportedScalar Scalar>
inline void ShermanMorrisonWoodburySolver<Scalar>::setMUMPS_PAR(const int &MUMPS_PAR){
    MUMPS_PAR_ = MUMPS_PAR;
}

template <SupportedScalar Scalar>
inline void ShermanMorrisonWoodburySolver<Scalar>::setMatU(const ShermanMorrisonWoodburySolver<Scalar>::EigenDenseMatrix &diffcultMatU)
{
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
inline void ShermanMorrisonWoodburySolver<Scalar>::getSolution(EigenDenseVector &solution){
    solution = solution_.col(0);
}

template<SupportedScalar Scalar> inline void ShermanMorrisonWoodburySolver<Scalar>::solveHost() {
    typedef ShermanMorrisonWoodburySolver<Scalar>::EigenDenseMatrix EigenDenseMatrix;
    typedef ShermanMorrisonWoodburySolver<Scalar>::EigenDenseVector EigenDenseVector;
    
    assert(rank_ == 0 && "rank_ != 0 为主机节点, 不能调用solveHost, 而应该调用 solveWorker");
    assert(matU_.rows() == rhs_.rows() && "matU_.rows() != rhs_.rows()");
    assert(matU_.cols() == matVt_.rows() && "matU_.cols() != matVt_.rows()");
    bool isOutPutLog=false;
    if(isOutPutLog) log(spdlog::level::info, "smwpp: 开始计算 init locals...");
    int task_data_type = SMWpp::TypeMapper<Scalar>();
    int task = SMWpp::MPI_TASK_SHIFT + task_data_type;
    //广播任务
    MPI_Bcast(&task, 1, MPI_INT, 0, comm_); //通知其他节点开始计算
    //广播MUMPS参数
    MPI_Bcast(&MUMPS_PAR_, 1, MPI_INT, 0, comm_);//通知其他节点 MUMPS_PAR_
    MPI_Bcast(&MUMPS_SYM_, 1, MPI_INT, 0, comm_);//通知其他节点 MUMPS_SYM_
    mumpsSolverPtr_ = std::make_shared<MUMPSpp::ParallelMumpsSolver<Scalar>>(comm_, MUMPS_SYM_,MUMPS_PAR_);
    mumpsSolverPtr_->setLogger(this->logger_);
    //eq01 and eq02
    EigenDenseMatrix rhsAndU = EigenDenseMatrix(rhs_.rows(), rhs_.cols() + matU_.cols());
    rhsAndU << rhs_, matU_;
    EigenDenseMatrix RHS_temp = rhsAndU;
    mumpsSolverPtr_->setMatrix(matA_);
    mumpsSolverPtr_->analyzeAndFactorize();
    int onceSolveNum = 1;//2*size_;
    int groupsNum = rhsAndU.cols() / onceSolveNum + (rhsAndU.cols() % onceSolveNum == 0 ? 0 : 1);
    
    int nCols;//每次求解多少列
    //通知其他节点总共有多少次求解
    evalTimeInfoChrono("MUMPS 求解1-2");
    MPI_Bcast(&groupsNum, 1, MPI_INT, 0, comm_);
    
    /*这一段代码用来生成完整的矩阵，用来检查结果好不好*/
    Eigen::SparseMatrix<Scalar> matAFull = matA_;
    Eigen::SparseMatrix<Scalar, Eigen::ColMajor> matA_T = matA_.transpose();
    matAFull += matA_T;  // 显式 eval
    matAFull -= matA_.diagonal().sparseView().eval();

    /*循环中多次求解需要的中间变量*/
    EigenDenseMatrix Ainv_g_U = EigenDenseMatrix::Zero(rhsAndU.rows(), rhsAndU.cols());
    EigenDenseMatrix residual;
    double rhsAndU_norm = rhsAndU.norm(),resNorm_ratio;
    int refinedTimes = 0;
    log(spdlog::level::info, "smwpp: MUMPS 求解1-2, refined 求解, tol={:.3e}", this->SMW_errorTol);
    while (true){/*这一步求解可能算不准，多求解几个循环，就会好很多*/
        refinedTimes++;
        MPI_Bcast(&this->continueSolve_, 1, MPI_INT, 0, comm_);
        EigenDenseMatrix RHS_res= rhsAndU-matAFull*Ainv_g_U;
        for (int i = 0; i < groupsNum; i++) {//求解
            int startCol = i * onceSolveNum;/*起始列*/
            int remainCols = rhsAndU.cols() - startCol;/*剩下多少列*/
            int nCols = (remainCols >= onceSolveNum) ? onceSolveNum : remainCols;
            if(isOutPutLog) log(spdlog::level::info,"smwpp: solve equation 1-2, 共 {} 列, 第{}/{}组, 本组 {} 列", 
                                                    rhsAndU.cols(), i+1,  groupsNum, nCols);
            mumpsSolverPtr_->setRhs(Eigen::Map<EigenDenseMatrix>(RHS_res.data()+startCol*RHS_res.rows(), RHS_res.rows(), nCols));
            /* 一次求解多列, MUMPS自动关闭了solveRefined, */
            bool isAllRight = mumpsSolverPtr_->solveRefined(20);
            if(!isAllRight) log(spdlog::level::err, "smwpp: solve equation 1-2: error occured, MUMPS求解错了, 请检查MUMPS输出");
            assert(isAllRight && "smwpp: solve equation 1-2: error occured, MUMPS求解错了, 请检查MUMPS输出");
        }//endfunc
        Ainv_g_U += RHS_res;
        residual = rhsAndU-matAFull*Ainv_g_U;
        resNorm_ratio = residual.norm()/rhsAndU_norm;
        log(spdlog::level::info, "smwpp: 求解RHS1和2, (AX-b).norm/b.norm()={:.3e}", resNorm_ratio);
        // if (resNorm_ratio < this->SMW_errorTol){
        //     MPI_Bcast(&this->breakSolve_, 1, MPI_INT, 0, comm_);
        //     break;
        // } 
        MPI_Bcast(&this->breakSolve_, 1, MPI_INT, 0, comm_);
        break;
    }

    log(spdlog::level::info, "smwpp: MUMPS 求解1-2, 耗时:{:.3f}, 求解次数:{}, (AX-b).norm/b.norm()={:.3e}", evalTimeInfoChrono("MUMPS 求解1-2")/1e6, refinedTimes, resNorm_ratio);
    mumpsSolverPtr_.reset();//重置指针，重要，因为别的节点计算完成就退出删除了
    rhsAndU.resize(0, 0);

    //eq03
    log(spdlog::level::info, "smwpp: 开始计算 eq03 lowRankA by Eigen...");
    evalTimeInfoChrono("smwpp: solve eq03 by Eigen.");
    /* 初始化低阶矩阵 lowRankA = I + Vt*RHS2*/
    EigenDenseMatrix lowRankA = EigenDenseMatrix::Identity(matU_.cols(), matU_.cols())
    +matVt_*Ainv_g_U.block(0, rhs_.cols(), matU_.rows(), matU_.cols());

    EigenDenseMatrix AH_RHS,rhsX3, rhs;
    rhs = matVt_*Ainv_g_U.block(0, 0, rhs_.rows(), rhs_.cols());
    if (lowRankA.rows()>=4000){
        // 条件数很大
        log(spdlog::level::info, "smwpp: lowRankA.rows()>=1000, use Eigen::ConjugateGradient 共轭梯度法 求解 问题 A = RHS");
        // 1. 首先尝试正则化改善条件数
        double lambda = 1e-6;
        // EigenDenseMatrix regularized_A = lowRankA + 
        //     lambda * Eigen::MatrixXd::Identity(lowRankA.rows(), lowRankA.cols());

        // 2. 使用带预处理的迭代法
        Eigen::DiagonalPreconditioner<Scalar> precond(lowRankA);
        Eigen::ConjugateGradient<EigenDenseMatrix, Eigen::Lower|Eigen::Upper, 
                                Eigen::DiagonalPreconditioner<Scalar>> cg;
        cg.setMaxIterations(1000);
        cg.setTolerance(1e-12);

        rhsX3 = cg.compute(lowRankA).solve(rhs);

        // 3. 检查收敛性
        if (cg.info() == Eigen::Success) {
            double residual = (lowRankA * rhsX3 - rhs).norm() / rhs.norm();
            log(spdlog::level::info, "CG converged in {} iterations, (Ax-b).norm/b.norm={:.3e}", cg.iterations(), residual);
        } else {
            log(spdlog::level::warn, "CG did not converge");
        }

    }else{
        log(spdlog::level::info, "smwpp: lowRankA.rows()<1000, use Eigen::PartialPivLU 求解 问题 A = RHS");
        Eigen::PartialPivLU<EigenDenseMatrix> lu(lowRankA);
        rhsX3 = lu.solve(rhs);
        log(spdlog::level::info, "smwpp: Eigen::PartialPivLU, (Ax-b).norm/b.norm()={:.3e}", (lowRankA*rhsX3 - rhs).norm() / rhs.norm());
    }
    log(spdlog::level::info, "smwpp: finished solve eq03 by Eigen.A.shape:({},{}), timeCost:{:.3f}", 
        lowRankA.rows(), lowRankA.cols(), evalTimeInfoChrono("smwpp: solve eq03 by Eigen.")/1e6);
    // solution = vecX1 - matX2*vecX3
    solution_ = Ainv_g_U.block(0, 0, rhs_.rows(), rhs_.cols()) - Ainv_g_U.block(0, rhs_.cols(), matU_.rows(), matU_.cols())*rhsX3;
}

template <SupportedScalar Scalar>
inline void ShermanMorrisonWoodburySolver<Scalar>::solveHost(const std::vector<EigenDenseMatrix> &Ulist, const std::vector<EigenDenseMatrix> &Vtlist, const EigenDenseMatrix &RHS, EigenDenseMatrix &Xout){
    log(spdlog::level::info, "块smwpp: 开始计算, Ulist.size={}, Vtlist.size={}, RHS.shape:({},{})", Ulist.size(), Vtlist.size(), RHS.rows(), RHS.cols());
    if (Ulist.size() != Vtlist.size()) log(spdlog::level::err, "块smwpp: Ulist.size({}) != Vtlist.size({})", Ulist.size(), Vtlist.size());
    int Urows = Ulist[0].rows(), Ucols = Ulist[0].cols(), VtRows=Vtlist[0].rows(), VtCols=Vtlist[0].cols();
    if (Ucols != VtRows) log(spdlog::level::err, "块smwpp: U.cols({}) != Vt.rows({})", Ucols, VtRows);
    if (Urows != VtCols) log(spdlog::level::err, "块smwpp: U.rows({}) != Vt.cols({})", Urows, VtCols);

    /*
    求解 (A + \sum_{i=1}^{n} U_i V_i^T) X = RHS
    其中 A 是一个简单矩阵，容易求逆的.
    步骤如下:
    下面的表述中,有 Gi = Hi^{-1}, 即Gi 是Hi的逆矩阵
    1. 令 初始化 H0 = A, (G0 = A^{-1}), i=1, 
    2. 解 G(i) = G(i-1) + G(i-1)*U(i) * [I + Vt(i)* G(i-1) * U(i)]^{-1} * Vt(i) * G(i-1)
        令 K(i) = [I + Vt(i)* G(i-1) * U(i)]^{-1}
        则 G(i) = G(i-1) + G(i-1)*U(i) * K(i) * Vt(i) * G(i-1).
    3. 计算 X = G(i)*g = G(i-1)*g + G(i-1)*U(i) * K(i) * Vt(i) * G(i-1)*g
        3.1 解 H(i-1)*X1 = g;                             即 X1 = G(i-1)*g
        3.2 解 H(i-1)*X2 = U(i);                          即 X2 = G(i-1)*U(i)
        3.3 解 [I + Vt(i)* X2 ]*X3 = Vt(i)*X1;  即 X3 = K(i)*Vt(i)*X1
        3.4 计算 X = X1 + X2*X3, 即 X = G(i)*g = G(i-1)*g + G(i-1)*U(i) * K(i) * Vt(i) * G(i-1)*g
    4. 不断循环3, 每次减少i,知道最后i=0, 即 H0*X = g,
    5. 以矩阵形式看，求解步骤 X = G(i)*g :
        5.1 解 [X1, X2] = G(i-1)*[g, U(i)],
        5.2 解 [X3] = [I + Vt(i)* X2 ]^{-1} * Vt(i)*X1,
    */

    /*找来其他节点并 初始化 MUMPS求解器 */
    bool isOutPutLog = false;
    if(isOutPutLog) log(spdlog::level::info, "smwpp: 开始计算 init locals...");
    int task_data_type = SMWpp::TypeMapper<Scalar>();
    int task = SMWpp::MPI_TASK_SHIFT + task_data_type;
    //广播任务
    MPI_Bcast(&task, 1, MPI_INT, 0, comm_); //通知其他节点开始计算
    //广播MUMPS参数
    MPI_Bcast(&MUMPS_PAR_, 1, MPI_INT, 0, comm_);//通知其他节点 MUMPS_PAR_
    MPI_Bcast(&MUMPS_SYM_, 1, MPI_INT, 0, comm_);//通知其他节点 MUMPS_SYM_
    /*初始化 MUMPS求解器*/
    mumpsSolverPtr_ = std::make_shared<MUMPSpp::ParallelMumpsSolver<Scalar>>(comm_, MUMPS_SYM_,MUMPS_PAR_);
    mumpsSolverPtr_->setLogger(this->logger_);
    mumpsSolverPtr_->setMatrix(matA_);
    mumpsSolverPtr_->analyzeAndFactorize();

    /*初始化一个用来检查的矩阵A*/
    Eigen::SparseMatrix<Scalar> matAFull = matA_;
    Eigen::SparseMatrix<Scalar, Eigen::ColMajor> matA_T = matA_.transpose();
    matAFull += matA_T;  // 显式 eval
    matAFull -= matA_.diagonal().sparseView().eval();
    matA_T.resize(0,0);

    /*增广矩阵 [RHS, U1, U2, ...] */
    EigenDenseMatrix rhsAndU = EigenDenseMatrix(RHS.rows(), RHS.cols() + Ulist.size()*Ucols);
    rhsAndU << RHS, Eigen::Map<EigenDenseMatrix>(Ulist[0].data(), Ulist[0].rows(), Ulist.size()*Ulist[0].cols());

    evalTimeInfoChrono("MUMPS 求解1-2");
    
    int onceSolveNum = 2*size_;//每次求解多少列
    int groupsNum = rhsAndU.cols() / onceSolveNum + (rhsAndU.cols() % onceSolveNum == 0 ? 0 : 1);
    MPI_Bcast(&groupsNum, 1, MPI_INT, 0, comm_);
    // MUMPS 求解 A*[X0, X1, X2, ...,Xn] = [RHS, U1, U2, ..., Un]
    /*循环中多次求解需要的中间变量*/
    EigenDenseMatrix Ainv_g_U = EigenDenseMatrix::Zero(rhsAndU.rows(), rhsAndU.cols());/*解就在这里*/
    EigenDenseMatrix residual = rhsAndU;/*迭代求解残差，初始值就是右端项*/
    double rhsAndU_norm = rhsAndU.norm(),resNorm_ratio;
    int refinedTimes = 0;
    log(spdlog::level::info, "smwpp: 求解 A*[X0, X1, X2, ...,Xn] = [RHS, U1, U2, ..., Un], tol={:.3e}", this->SMW_errorTol);
    while (true){/*这一步求解可能算不准，多求解几个循环，就会好很多*/
        refinedTimes++;
        MPI_Bcast(&this->continueSolve_, 1, MPI_INT, 0, comm_);
        for (int i = 0; i < groupsNum; i++) {//求解
            int startCol = i * onceSolveNum;/*起始列*/
            int remainCols = rhsAndU.cols() - startCol;/*剩下多少列*/
            int nCols = (remainCols >= onceSolveNum) ? onceSolveNum : remainCols;
            if(isOutPutLog) log(spdlog::level::info,"smwpp: solve equation 1-2, 共 {} 列, 第{}/{}组, 本组 {} 列", 
                                                    rhsAndU.cols(), i+1,  groupsNum, nCols);
            mumpsSolverPtr_->setRhs(Eigen::Map<EigenDenseMatrix>(residual.data()+startCol*residual.rows(), residual.rows(), nCols));
            /* 一次求解多列, MUMPS自动关闭了solveRefined, */
            bool isAllRight = mumpsSolverPtr_->solveRefined(20);
            if(!isAllRight) log(spdlog::level::err, "smwpp: solve equation 1-2: error occured, MUMPS求解错了, 请检查MUMPS输出");
            assert(isAllRight && "smwpp: solve equation 1-2: error occured, MUMPS求解错了, 请检查MUMPS输出");
        }//endfunc
        Ainv_g_U += residual;/*X=X+dx*/
        residual = rhsAndU-matAFull*Ainv_g_U;/*更新残差*/
        resNorm_ratio = residual.norm()/rhsAndU_norm;/*计算相对误差*/
        // log(spdlog::level::info, "smwpp: 求解RHS1和2, (AX-b).norm/b.norm()={:.3e}", resNorm_ratio);
        if (resNorm_ratio < this->SMW_errorTol){
            MPI_Bcast(&this->breakSolve_, 1, MPI_INT, 0, comm_);
            break;
        } 
    }
    log(spdlog::level::info, "smwpp: MUMPS 求解增广矩阵完成, 耗时:{:.3f}, 求解次数:{}, (AX-b).norm/b.norm()={:.3e}", 
        evalTimeInfoChrono("MUMPS 求解1-2")/1e6, refinedTimes, resNorm_ratio);
    mumpsSolverPtr_.reset();//重置指针，重要，因为别的节点计算完成就退出删除了
    rhsAndU.resize(0, 0);
    residual.resize(0, 0);

    /*开始回代*/
    int RHS_SIZE = RHS.rows()*RHS.cols(); int remainCols;
    EigenDenseMatrix I_lowRank = EigenDenseMatrix::Identity(Ucols, Ucols);
    for (int i = Ulist.size()-1; i >= 0; --i) {
        /* 已经有了 [X1, X2] = G(i-1)*[RHS, U(i)],
           其中 RHS = [g, U1, U2, ..., U(i-1)],
           X3 = [I + Vt(i)* X2 ]^{-1} * Vt(i)*X1,
        */
        remainCols = RHS.cols() + Ucols*i;
        Eigen::Map<EigenDenseMatrix> X2(Ainv_g_U.data()+RHS_SIZE+Urows*Ucols*i, Urows, Ucols);/*假设U中每个矩阵一样大*/
        Eigen::Map<EigenDenseMatrix> X1(Ainv_g_U.data(), Urows, remainCols);/*假设U中每个矩阵一样大*/
        EigenDenseMatrix lowRankA = Vtlist[i]*X2 + I_lowRank;/*低秩矩阵*/
        Eigen::PartialPivLU<EigenDenseMatrix> luX3(lowRankA);
        X1 = X1 +  X2 * luX3.solve(X1);
        log(spdlog::level::info, "smwpp: 回代, i={}", i);
    }
}

template<SupportedScalar Scalar>
inline void ShermanMorrisonWoodburySolver<Scalar>::solveHostBlocked(const EigenDenseMatrix& U, const EigenDenseMatrix& V, const EigenDenseMatrix& RHS, EigenDenseMatrix & Xout, const int& blockSize)
{
    /*这里V不以转置的形式输入， U,V 形状应该相同, U*/
    log(spdlog::level::info, "块smwpp: 开始计算, U.shape:({},{}), V.shape:({},{}), RHS.shape:({},{}), blockSize={}",
         U.rows(), U.cols(), V.rows(), V.cols(), RHS.rows(), RHS.cols(), blockSize);
    if (V.rows() != U.rows()) log(spdlog::level::err, "块smwpp: V.rows({}) != U.rows({})", V.rows(), U.rows());
    if (V.cols() != U.cols()) log(spdlog::level::err, "块smwpp: V.cols({}) != U.cols({})", V.cols(), U.cols());
    if (U.rows() != RHS.rows()) log(spdlog::level::err, "块smwpp: U.rows({}) != RHS.rows({})", U.rows(), RHS.rows());
    

    /*
    求解 (A + \sum_{i=1}^{n} U_i V_i^T) X = RHS
    其中 A 是一个简单矩阵，容易求逆的.
    步骤如下:
    下面的表述中,有 Gi = Hi^{-1}, 即Gi 是Hi的逆矩阵
    1. 令 初始化 H0 = A, (G0 = A^{-1}), i=1, 
    2. 解 G(i) = G(i-1) + G(i-1)*U(i) * [I + Vt(i)* G(i-1) * U(i)]^{-1} * Vt(i) * G(i-1)
        令 K(i) = [I + Vt(i)* G(i-1) * U(i)]^{-1}
        则 G(i) = G(i-1) + G(i-1)*U(i) * K(i) * Vt(i) * G(i-1).
    3. 计算 X = G(i)*g = G(i-1)*g + G(i-1)*U(i) * K(i) * Vt(i) * G(i-1)*g
        3.1 解 H(i-1)*X1 = g;                             即 X1 = G(i-1)*g
        3.2 解 H(i-1)*X2 = U(i);                          即 X2 = G(i-1)*U(i)
        3.3 解 [I + Vt(i)* X2 ]*X3 = Vt(i)*X1;  即 X3 = K(i)*Vt(i)*X1
        3.4 计算 X = X1 + X2*X3, 即 X = G(i)*g = G(i-1)*g + G(i-1)*U(i) * K(i) * Vt(i) * G(i-1)*g
    4. 不断循环3, 每次减少i,知道最后i=0, 即 H0*X = g,
    5. 以矩阵形式看，求解步骤 X = G(i)*g :
        5.1 解 [X1, X2] = G(i-1)*[g, U(i)],
        5.2 解 [X3] = [I + Vt(i)* X2 ]^{-1} * Vt(i)*X1,
    */

    /*找来其他节点并 初始化 MUMPS求解器 */
    bool isOutPutLog = false;
    if(isOutPutLog) log(spdlog::level::info, "smwpp: 开始计算 rank {} 发布任务给节点...", rank_);
    int task_data_type = SMWpp::TypeMapper<Scalar>();
    int task = SMWpp::MPI_TASK_SHIFT + task_data_type;
    //广播任务
    MPI_Bcast(&task, 1, MPI_INT, 0, comm_); //通知其他节点开始计算
    //广播MUMPS参数
    MPI_Bcast(&MUMPS_PAR_, 1, MPI_INT, 0, comm_);//通知其他节点 MUMPS_PAR_
    MPI_Bcast(&MUMPS_SYM_, 1, MPI_INT, 0, comm_);//通知其他节点 MUMPS_SYM_
    /*初始化 MUMPS求解器*/
    mumpsSolverPtr_ = std::make_shared<MUMPSpp::ParallelMumpsSolver<Scalar>>(comm_, MUMPS_SYM_,MUMPS_PAR_);
    mumpsSolverPtr_->setLogger(this->logger_);
    mumpsSolverPtr_->setMatrix(matA_);
    mumpsSolverPtr_->analyzeAndFactorize();

    /*初始化一个用来检查的矩阵A*/
    Eigen::SparseMatrix<Scalar> matAFull = matA_;
    Eigen::SparseMatrix<Scalar, Eigen::ColMajor> matA_T = matA_.transpose();
    matAFull += matA_T;  // 显式 eval
    matAFull -= matA_.diagonal().sparseView().eval();
    matA_T.resize(0,0);

    /*增广矩阵 [RHS, U1, U2, ...] */
    EigenDenseMatrix rhsAndU = EigenDenseMatrix(RHS.rows(), RHS.cols() + U.cols());
    rhsAndU << RHS, U;

    evalTimeInfoChrono("MUMPS 求解1-2");
    
    int onceSolveNum = 1;//每次求解多少列
    int groupsNum = rhsAndU.cols() / onceSolveNum + (rhsAndU.cols() % onceSolveNum == 0 ? 0 : 1);
    MPI_Bcast(&groupsNum, 1, MPI_INT, 0, comm_);
    // MUMPS 求解 A*[X0, X1, X2, ...,Xn] = [RHS, U1, U2, ..., Un]
    /*循环中多次求解需要的中间变量*/
    EigenDenseMatrix Ainv_g_U = EigenDenseMatrix::Zero(rhsAndU.rows(), rhsAndU.cols());/*解就在这里*/
    EigenDenseMatrix residual = rhsAndU;/*迭代求解残差，初始值就是右端项*/
    double rhsAndU_norm = rhsAndU.norm(), resNorm_ratio;
    int refinedTimes = 0;
    log(spdlog::level::info, "smwpp: 求解 A*[X0, X1, X2, ...,Xn] = [RHS, U1, U2, ..., Un], tol={:.3e}", this->SMW_errorTol);
    while (true){/*这一步求解可能算不准，多求解几个循环，就会好很多*/
        refinedTimes++;
        MPI_Bcast(&this->continueSolve_, 1, MPI_INT, 0, comm_);
        for (int i = 0; i < groupsNum; i++) {//求解
            int startCol = i * onceSolveNum;/*起始列*/
            int remainCols = rhsAndU.cols() - startCol;/*剩下多少列*/
            int nCols = (remainCols >= onceSolveNum) ? onceSolveNum : remainCols;
            if(isOutPutLog) log(spdlog::level::info,"smwpp: solve equation 1-2, 共 {} 列, 第{}/{}组, 本组 {} 列", 
                                                    rhsAndU.cols(), i+1,  groupsNum, nCols);
            mumpsSolverPtr_->setRhs(Eigen::Map<EigenDenseMatrix>(residual.data()+startCol*residual.rows(), residual.rows(), nCols));
            /* 一次求解多列, MUMPS自动关闭了solveRefined, */
            bool isAllRight = mumpsSolverPtr_->solveRefined(20);
            if(!isAllRight) log(spdlog::level::err, "smwpp: solve equation 1-2: error occured, MUMPS求解错了, 请检查MUMPS输出");
            assert(isAllRight && "smwpp: solve equation 1-2: error occured, MUMPS求解错了, 请检查MUMPS输出");
        }//endfunc
        Ainv_g_U += residual;/*X=X+dx*/
        residual = rhsAndU-matAFull*Ainv_g_U;/*更新残差*/
        resNorm_ratio = residual.norm()/rhsAndU_norm;/*计算相对误差*/
        // log(spdlog::level::info, "smwpp: 求解RHS1和2, (AX-b).norm/b.norm()={:.3e}", resNorm_ratio);
        MPI_Bcast(&this->breakSolve_, 1, MPI_INT, 0, comm_);
        break;
    }
    log(spdlog::level::info, "smwpp: MUMPS 求解增广矩阵完成, 耗时:{:.3f}, 求解次数:{}, (AX-b).norm/b.norm()={:.3e}", 
        evalTimeInfoChrono("MUMPS 求解1-2")/1e6, refinedTimes, resNorm_ratio);
    mumpsSolverPtr_.reset();//重置指针，重要，因为别的节点计算完成就退出删除了
    rhsAndU.resize(0, 0);
    residual.resize(0, 0);

    /*开始回代*/
    evalTimeInfoChrono("回代");
    int RHS_SIZE = RHS.rows()*RHS.cols();
    int remainCols = Ainv_g_U.cols();
    int solveNum = U.cols()/blockSize + (U.cols() % blockSize == 0 ? 0 : 1), solvedCols = 0 /*已经完成求解的列数量*/;
    EigenDenseMatrix lowRankA;
    Eigen::Map<EigenDenseMatrix> outRHS(Ainv_g_U.data(), RHS.rows(), RHS.cols()); /*假设U中每个矩阵一样大*/
    double RHSnorm, RHSprevnorm = outRHS.norm(), refinedRatio;
    for (int i = solveNum-1; i >= 0; --i) {
        /* 已经有了 [X1, X2] = G(i-1)*[RHS, U(i)],
           其中 RHS = [g, U1, U2, ..., U(i-1)],
           X3 = [I + Vt(i)* X2 ]^{-1} * Vt(i)*X1,
        */
        int remainUcols = remainCols - RHS.cols();/*RHS中U的列数量*/
        int solveCols = (blockSize >= remainUcols) ? remainUcols : blockSize;/*本次迭代求解的列数量, 即U(i)的列数量*/
        solvedCols += solveCols; /*已经求解完成的列数量*/
        int X2_startCol = Ainv_g_U.cols() - solvedCols;/*X2的起始列*/
        int Vblock_startCol = V.cols() - solvedCols;/*Vblock的起始列*/
        remainCols -= solveCols;/*RHS中减去本次求解的列数量剩下的 RHS = [g, U1, U2, ..., U(i-1)] 的列数量, 也就是X1的列数量*/
        Eigen::Map<EigenDenseMatrix> X2(Ainv_g_U.data()+U.rows()*X2_startCol, U.rows(), solveCols);/*假设U中每个矩阵一样大*/
        Eigen::Map<EigenDenseMatrix> X1(Ainv_g_U.data(), U.rows(), remainCols);/*假设U中每个矩阵一样大*/
        Eigen::Map<const EigenDenseMatrix> VBlock(V.data()+Vblock_startCol*U.rows(), U.rows(), solveCols);/*假设U中每个矩阵一样大*/
        EigenDenseMatrix VtX2 = VBlock.transpose()*X2;
        lowRankA = VtX2 + EigenDenseMatrix::Identity(solveCols, solveCols);/*低秩稠密矩阵*/
        Eigen::PartialPivLU<EigenDenseMatrix> luX3(lowRankA);
        X1 -= X2 * luX3.solve(VBlock.transpose()*X1);/* X1 假设修正量 out = X1 -X2*X3 => X1+=X2*X3 */
        /*logInfos*/
        RHSnorm = outRHS.norm();
        refinedRatio = (RHSprevnorm - RHSnorm)/(RHSprevnorm+1e-10);
        RHSprevnorm = RHSnorm;
        log(spdlog::level::info, "smwpp: 回代, i={}, RHS.norm:{:.3e}, refinedRatio:{:.3e}", i, RHSnorm, refinedRatio);
    }
    /*回代完成*/
    log(spdlog::level::info, "smwpp: 回代完成, 耗时:{:.3f}", evalTimeInfoChrono("回代")/1e6);
    /*返回结果*/
    Xout = outRHS;
}//endSolveHost


template<SupportedScalar Scalar> inline void ShermanMorrisonWoodburySolver<Scalar>::solveWorkerInit() {
    //初始化MUMPS// 从MPI接收  MUMPS_PAR_, MUMPS_SYM_
    MPI_Bcast(&MUMPS_PAR_, 1, MPI_INT, 0, comm_);
    MPI_Bcast(&MUMPS_SYM_, 1, MPI_INT, 0, comm_);
    //初始化MUMPS
    mumpsSolverPtr_ = std::make_shared<MUMPSpp::ParallelMumpsSolver<Scalar>>(comm_, MUMPS_SYM_,MUMPS_PAR_);
}

template<SupportedScalar Scalar> inline void ShermanMorrisonWoodburySolver<Scalar>::solveWorker() {
    assert(rank_ != 0 && "rank_ == 0 为主机节点, 不能调用solveWorker, 而应该调用 solveHost");
    mumpsSolverPtr_->analyzeAndFactorize();//分析矩阵, 预处理矩阵
    int groupNum, taskID;//等待任务
    MPI_Bcast(&groupNum, 1, MPI_INT, 0, comm_);//获取求解次数
    while(true){
        MPI_Bcast(&taskID, 1, MPI_INT, 0, comm_);
        if (taskID == this->breakSolve_) break;
        if (taskID == this->continueSolve_){
            for (int i = 0; i < groupNum; i++) {
                mumpsSolverPtr_->solve();
            }
        }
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
            {handle_solver<float>(comm); return;}
        case static_cast<int>(SMWpp::ScalarType::Double):
            {handle_solver<double>(comm); return;}
        case static_cast<int>(SMWpp::ScalarType::ComplexFloat):
            {handle_solver<std::complex<float>>(comm); return;}
        case static_cast<int>(SMWpp::ScalarType::ComplexDouble):
            {handle_solver<std::complex<double>>(comm); return;}
        default:
            {assert(false && "Unsupported scalar type");return;} // or throw an exception
    }//end switch
    return;
}

}// namespace SMWpp

#endif SMWPP_H