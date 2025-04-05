```cpp
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <mpi.h>
#include <type_traits>

// MUMPS头文件选择（根据模板类型特化）
template <typename Scalar> struct MumpsHeader;
template <> struct MumpsHeader<double> { using type = DMUMPS_STRUC_C; static constexpr int mumps_id = 0; };
template <> struct MumpsHeader<float> { using type = SMUMPS_STRUC_C; static constexpr int mumps_id = 1; };
template <> struct MumpsHeader<std::complex<double>> { using type = ZMUMPS_STRUC_C; static constexpr int mumps_id = 2; };
template <> struct MumpsHeader<std::complex<float>> { using type = CMUMPS_STRUC_C; static constexpr int mumps_id = 3; };

template <typename Scalar>
class ParallelMumpsSolver {
public:
    // --------------------------
    // 类型别名（核心模板元编程）
    // --------------------------
    using EigenDenseMatrix = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
    using EigenSparseMatrix = Eigen::SparseMatrix<Scalar>;
    using MUMPS_STRUC = typename MumpsHeader<Scalar>::type;

    // --------------------------
    // 构造函数与析构
    // --------------------------
    explicit ParallelMumpsSolver(MPI_Comm comm = MPI_COMM_WORLD);
    ~ParallelMumpsSolver();

    // --------------------------
    // 矩阵输入接口（支持Eigen）
    // --------------------------
    
    // 密集矩阵输入（自动分发到MPI进程）
    template <int Rows, int Cols>
    void setMatrix(const Eigen::Matrix<Scalar, Rows, Cols>& mat);

    // 稀疏矩阵输入（COO格式转换）
    void setMatrix(const EigenSparseMatrix& mat);

    // --------------------------
    // 右端项接口（Eigen向量输入）
    // --------------------------
    template <int Size>
    void setRhs(const Eigen::Matrix<Scalar, Size, 1>& rhs);

    // --------------------------
    // 求解控制
    // --------------------------
    void analyze();
    void factorize();
    void solve();

    // --------------------------
    // 结果获取（返回Eigen对象）
    // --------------------------
    Eigen::Matrix<Scalar, Eigen::Dynamic, 1> getSolution() const;

private:
    // MUMPS控制结构体
    MUMPS_STRUC mumps_struct_;
    MPI_Comm mpi_comm_;
    
    // 本地数据存储
    std::vector<int> row_indices_, col_indices_;
    std::vector<Scalar> values_, rhs_, solution_;

    // 矩阵分发策略（根据MPI rank）
    void distributeDenseMatrix(const EigenDenseMatrix& mat);
    void convertSparseMatrix(const EigenSparseMatrix& mat);
};
```

```cpp
#ifndef MUMPSPP_PARALLEL_MUMPS_SOLVER_H
#define MUMPSPP_PARALLEL_MUMPS_SOLVER_H

#include <mpi.h>
#include <spdlog/spdlog.h>
#include <spdlog/fmt/ostr.h> // 支持Eigen类型格式化
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include "dmumps_c.h"
#include "smumps_c.h"
#include "zmumps_c.h"
#include "cmumps_c.h"

namespace MUMPSpp {

//--------------------------
// 类型别名（核心模板元编程）
// --------------------------
template <typename Scalar> struct MumpsTypes; // 主模板声明（不可用，强制显式特化）

template <> struct MumpsTypes<double> {
    using MUMPS_STRUC = DMUMPS_STRUC_C;
    static constexpr auto& mumps_exec = dmumps_c;
    static constexpr MPI_Datatype mpi_type = MPI_DOUBLE;
};

template <> struct MumpsTypes<float> {
    using MUMPS_STRUC = SMUMPS_STRUC_C;
    static constexpr auto& mumps_exec = smumps_c;
    static constexpr MPI_Datatype mpi_type = MPI_FLOAT;
};

template <> struct MumpsTypes<std::complex<double>> {
    using MUMPS_STRUC = ZMUMPS_STRUC_C;
    static constexpr auto& mumps_exec = zmumps_c;
    static constexpr MPI_Datatype mpi_type = MPI_DOUBLE_COMPLEX;
};

template <> struct MumpsTypes<std::complex<float>> {
    using MUMPS_STRUC = CMUMPS_STRUC_C;
    static constexpr auto& mumps_exec = cmumps_c;
    static constexpr MPI_Datatype mpi_type = MPI_COMPLEX;
};

enum class JOB : int { INIT = -1, END = -2 };
#define USE_COMM_WORLD -987654
#define JOB_INIT static_cast<int>(JOB::INIT)
#define JOB_END static_cast<int>(JOB::END)

class IcntlAccessor {
public:
    explicit IcntlAccessor(int* arr) : arr_(arr) {}
    int& operator[](int idx) noexcept { return arr_[idx - 1]; }
    const int& operator[](int idx) const noexcept { return arr_[idx - 1]; }
private:
    int* arr_;
};

template <typename Scalar>
class ParallelMumpsSolver {
public:
    // --------------------------
    // 类型别名
    // --------------------------
    using EigenDenseMatrix = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
    using EigenDenseVector = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;
    using EigenSparseMatrix = Eigen::SparseMatrix<Scalar>;
    using EigenSparseVector = Eigen::SparseVector<Scalar>;
    using MUMPS_STRUC = typename MumpsTypes<Scalar>::MUMPS_STRUC;
    
    // --------------------------
    // 日志配置接口
    // --------------------------
    /// @brief 设置自定义日志器
    void set_logger(std::shared_ptr<spdlog::logger> logger) noexcept {
        logger_ = std::move(logger);
    }

    /// @brief 启用/禁用控制台日志
    void enable_console_logging(bool enable) {
        if (enable && !console_sink_) {
            console_sink_ = std::make_shared<spdlog::sinks::stdout_color_sink_mt>();
            logger_->sinks().push_back(console_sink_);
        } else if (!enable && console_sink_) {
            auto it = std::find(logger_->sinks().begin(), logger_->sinks().end(), console_sink_);
            if (it != logger_->sinks().end()) logger_->sinks().erase(it);
        }
    }

    // --------------------------
    // 核心接口
    // --------------------------
    explicit ParallelMumpsSolver(const MPI_Comm &COMM = MPI_COMM_WORLD, 
                               const int &SYM = 2, 
                               const int &PAR = 1);
    ~ParallelMumpsSolver();

    void setMatrix(const EigenDenseMatrix& mat);
    void setMatrix(const EigenSparseMatrix& mat);
    void setMatrixDistributed(const EigenSparseMatrix& mat);

    void setRhs(const EigenDenseVector& rhs);
    void setRhs(const EigenSparseVector& rhs);
    void setRhsDistributed(const EigenSparseVector& rhs);

    void analyzeAndFactorize();
    void solve();

    Eigen::Matrix<Scalar, Eigen::Dynamic, 1> getSolution() const;
    bool isSuccessful() const;
    std::string getErrorInfo() const;

private:
    // --------------------------
    // 日志基础设施
    // --------------------------
    std::shared_ptr<spdlog::logger> logger_;
    std::shared_ptr<spdlog::sinks::stdout_color_sink_mt> console_sink_;
    
    template <typename... Args>
    void log(spdlog::level::level_enum lvl, const char* fmt, Args&&... args) {
        if (logger_) {
            logger_->log(spdlog::source_loc{__FILE__, __LINE__, SPDLOG_FUNCTION}, 
                        lvl, 
                        "[Rank {}] " + std::string(fmt), 
                        my_rank_, 
                        std::forward<Args>(args)...);
        }
    }

    // --------------------------
    // MUMPS 核心数据结构
    // --------------------------
    MUMPS_STRUC mumps_struct_;
    IcntlAccessor icntl;
    MPI_Comm mpi_comm_;
    int my_rank_, nprocs_;
    bool is_initialized_ = false;

    void initialize_mumps(const MPI_Comm &COMM, const int &SYM, const int &PAR);
    void configure_parameters();
    void check_error(int error_code);
};

// --------------------------
// 模板特化实现
// --------------------------
template <typename Scalar>
ParallelMumpsSolver<Scalar>::ParallelMumpsSolver(const MPI_Comm &COMM, 
                                               const int &SYM,
                                               const int &PAR) 
    : icntl(nullptr), mpi_comm_(COMM) {
    // 初始化默认日志器
    logger_ = spdlog::get("MUMPSpp");
    if (!logger_) {
        logger_ = std::make_shared<spdlog::logger>("MUMPSpp");
        spdlog::register_logger(logger_);
    }
    
    // 初始化MPI环境
    MPI_Comm_rank(mpi_comm_, &my_rank_);
    MPI_Comm_size(mpi_comm_, &nprocs_);
    
    log(spdlog::level::info, "Initializing MUMPS solver on rank {}/{}", my_rank_, nprocs_);
    
    initialize_mumps(COMM, SYM, PAR);
}

template <typename Scalar>
void ParallelMumpsSolver<Scalar>::initialize_mumps(const MPI_Comm &COMM, 
                                                  const int &SYM,
                                                  const int &PAR) {
    try {
        mumps_struct_.job = JOB_INIT;
        mumps_struct_.par = PAR;
        mumps_struct_.sym = SYM;
        MumpsTypes<Scalar>::mumps_exec(&mumps_struct_);
        
        icntl = IcntlAccessor(mumps_struct_.icntl);
        configure_parameters();
        
        log(spdlog::level::debug, "MUMPS initialized with SYM={}, PAR={}", SYM, PAR);
        is_initialized_ = true;
    } catch (const std::exception& e) {
        log(spdlog::level::critical, "MUMPS initialization failed: {}", e.what());
        throw;
    }
}

template <typename Scalar>
void ParallelMumpsSolver<Scalar>::setMatrix(const EigenSparseMatrix& mat) {
    if (!is_initialized_) {
        log(spdlog::level::err, "Solver not initialized!");
        throw std::runtime_error("Solver not initialized");
    }
    
    // 转换稀疏矩阵到COO格式
    row_indices_.clear();
    col_indices_.clear();
    values_.clear();
    
    for (int k = 0; k < mat.outerSize(); ++k) {
        for (typename EigenSparseMatrix::InnerIterator it(mat, k); it; ++it) {
            row_indices_.push_back(it.row() + 1);
            col_indices_.push_back(it.col() + 1);
            values_.push_back(it.value());
        }
    }
    
    mumps_struct_.nz = values_.size();
    mumps_struct_.irn = row_indices_.data();
    mumps_struct_.jcn = col_indices_.data();
    mumps_struct_.a = values_.data();
    
    log(spdlog::level::info, "Matrix set with {} non-zeros", values_.size());
}

template <typename Scalar>
void ParallelMumpsSolver<Scalar>::solve() {
    mumps_struct_.job = 6; // 完整求解流程
    
    try {
        MumpsTypes<Scalar>::mumps_exec(&mumps_struct_);
        log(spdlog::level::info, "Solve completed in {} sec", 
            mumps_struct_.dinfo[0]); // 实际时间字段需参考MUMPS文档
    } catch (const std::exception& e) {
        log(spdlog::level::err, "Solve failed: {}", e.what());
        throw;
    }
}

} // namespace MUMPSpp

#endif // MUMPSPP_PARALLEL_MUMPS_SOLVER_H

```