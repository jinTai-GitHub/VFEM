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