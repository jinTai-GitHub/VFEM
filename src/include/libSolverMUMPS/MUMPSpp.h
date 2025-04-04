#ifndef MUMPSPP_H
#define MUMPSPP_H

#include "mpi.h"

#include "zmumps_c.h" // std::complex<double>
#include "dmumps_c.h"// double
#include "cmumps_c.h"// std::complex<float>
#include "smumps_c.h"// float

#include "Eigen/Dense"
#include "unsupported/Eigen/MatrixFunctions"
#include "Eigen/Core"
#include "Eigen/Sparse"

#include <stdexcept>
#include <string>
#include <stdio.h>
#include <complex>

#include "spdlog/spdlog.h"//日志库
#include "spdlog/sinks/basic_file_sink.h"//文件日志
#include "spdlog/sinks/stdout_color_sinks.h"//color need 应该是指多进程多线程之类的

namespace MUMPSpp {


//--------------------------
// 类型别名（核心模板元编程）
// --------------------------
template <typename Scalar> struct MumpsTypes; // 主模板声明（不可用，强制显式特化）
template <> struct MumpsTypes<double> {using MUMPS_STRUC = DMUMPS_STRUC_C; static constexpr auto& mumps_exec = dmumps_c; static constexpr MPI_Datatype mpi_type = MPI_DOUBLE;};
template <>struct MumpsTypes<float> {using MUMPS_STRUC = SMUMPS_STRUC_C; static constexpr auto& mumps_exec = smumps_c; static constexpr MPI_Datatype mpi_type = MPI_FLOAT;};
template <> struct MumpsTypes<std::complex<double>> {using MUMPS_STRUC = ZMUMPS_STRUC_C;static constexpr auto& mumps_exec = zmumps_c; static constexpr MPI_Datatype mpi_type = MPI_DOUBLE_COMPLEX;};
template <> struct MumpsTypes<std::complex<float>> {using MUMPS_STRUC = CMUMPS_STRUC_C; static constexpr auto& mumps_exec = cmumps_c; static constexpr MPI_Datatype mpi_type = MPI_COMPLEX;};


enum class JOB : int { INIT = -1, END = -2 };// 作业指令
#define USE_COMM_WORLD -987654
#define JOB_INIT static_cast<int>(JOB::INIT) //处理遗留代码
#define JOB_END static_cast<int>(JOB::END)//处理遗留代码

template <typename Scalar>
class ParallelMumpsSolver {
public:
    // --------------------------
    // 类型别名（核心模板元编程）
    // --------------------------
    using EigenDenseMatrix = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
    using EigenDenseVector = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;
    using EigenSparseMatrix = Eigen::SparseMatrix<Scalar>;
    using EigenSparseVector = Eigen::SparseVector<Scalar>;
    using MUMPS_STRUC = typename MumpsTypes<Scalar>::MUMPS_STRUC;
    static constexpr auto& mumps_exec = MumpsTypes<Scalar>::mumps_exec;
    static constexpr MPI_Datatype mpi_type = MumpsTypes<Scalar>::mpi_type;

    
    // --------------------------
    // 构造函数与析构
    // --------------------------
    explicit ParallelMumpsSolver(MPI_Comm comm = MPI_COMM_WORLD);
    ~ParallelMumpsSolver();

    // --------------------------
    // 矩阵输入接口（支持Eigen）
    // --------------------------
    
    // 本地密集矩阵输入（自动分发到MPI进程）//MUMPS不适用于密集矩阵，所以需要将密集矩阵转换为稀疏矩阵(未测试)
    void setMatrix(const EigenDenseMatrix& mat);
    // 本地稀疏矩阵输入（COO格式转换）(未测试)
    void setMatrix(const EigenSparseMatrix& mat);
    // 分布式稀疏矩阵输入（COO格式转换）//将各个节点的matrix合并成一个(求和)//假设各个节点生成的稀疏矩阵大小相同(未测试)
    void setMatrixDistributed(const EigenSparseMatrix& mat);

    // --------------------------
    // 右端项接口（Eigen向量输入）
    // --------------------------
    // 本地稠密向量输入(未测试)
    void setRhs(const EigenDenseVector& rhs);
    // 本地稀疏向量输入(未测试)
    void setRhs(const EigenSparseVector& rhs);
    // 分布式稀疏向量输入(未测试)
    void setRhsDistributed(const EigenSparseVector& rhs);


    // --------------------------
    // 求解控制
    // --------------------------
    void analyzeAndFactorize();
    void solve();

    // --------------------------
    // 结果获取（返回Eigen对象）
    // --------------------------
    Eigen::Matrix<Scalar, Eigen::Dynamic, 1> getSolution() const;
    // 检查求解是否成功
    bool isSuccessful() const;
    // 获取错误信息（若失败）
    std::string getErrorInfo() const;

private:
    // MUMPS控制结构体
    MUMPS_STRUC mumps_struct_;
    MPI_Comm mpi_comm_;
    
    // 本地数据存储
    std::vector<int> row_indices_, col_indices_;
    std::vector<Scalar> values_, rhs_, solution_;
    void configure();
    #define ICNTL(I) icntl[(I)-1] /* macro s.t. indices match documentation */
};

//--------------------------
// 实现部分
// --------------------------

template <typename Scalar>
inline ParallelMumpsSolver<Scalar>::ParallelMumpsSolver(MPI_Comm comm)
{

}

} // namespace MUMPSpp
#endif // MUMPSPP_H
