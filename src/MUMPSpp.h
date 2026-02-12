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
#include <filesystem> /*核外模式*/

#include "LoggerSpdlog.h"// 日志记录器

namespace MUMPSpp {
//--------------------------
// 类型别名（核心模板元编程）
// --------------------------
template <typename Scalar> struct MumpsTypes; // 主模板声明（不可用，强制显式特化）
template <> struct MumpsTypes<double> {
    using MUMPS_STRUC = DMUMPS_STRUC_C;
    using mumps_data_type = double;
    static constexpr auto& mumps_exec = dmumps_c; 
    static constexpr MPI_Datatype mpi_type = MPI_DOUBLE;};
template <>struct MumpsTypes<float> {
    using MUMPS_STRUC = SMUMPS_STRUC_C;
    using mumps_data_type = float;
    static constexpr auto& mumps_exec = smumps_c; 
    static constexpr MPI_Datatype mpi_type = MPI_FLOAT;};
template <> struct MumpsTypes<std::complex<double>> {
    using MUMPS_STRUC = ZMUMPS_STRUC_C;
    using mumps_data_type = ZMUMPS_COMPLEX;
    static constexpr auto& mumps_exec = zmumps_c; 
    static constexpr MPI_Datatype mpi_type = MPI_DOUBLE_COMPLEX;};
template <> struct MumpsTypes<std::complex<float>> {
    using MUMPS_STRUC = CMUMPS_STRUC_C;
    using mumps_data_type = CMUMPS_COMPLEX;
    static constexpr auto& mumps_exec = cmumps_c; 
    static constexpr MPI_Datatype mpi_type = MPI_COMPLEX;};


enum class JOB : int {INIT = -1, END = -2, ANALYSIS=1, FACTORLIZE=2, SOLVE=3, SAVE=7, RESTORE=8, REMOVE=-3};// 作业指令
// #define USE_COMM_WORLD -987654
// #define JOB_INIT static_cast<int>(JOB::INIT) //处理遗留代码
// #define JOB_END static_cast<int>(JOB::END)//处理遗留代码

// 控制参数访问器
class IcntlAccessor {
public:
    //默认构造函数
    IcntlAccessor() = default;
    explicit IcntlAccessor(int* arr) : arr_(arr) {}
    // 重载下标运算符，返回引用
    int& operator[](int idx) noexcept { 
        // 返回arr_数组中下标为idx-1的元素的引用
        return arr_[idx - 1]; 
    }
    // 返回一个常量引用，表示数组中指定索引的元素
    const int& operator[](int idx) const noexcept { 
        // 返回数组中指定索引的元素
        return arr_[idx - 1]; 
    }
private:
    int* arr_;
};


template <typename Scalar>
class ParallelMumpsSolver: public logsNS::Logger //set_logger() , log()
{
public:
    // --------------------------
    // 类型别名（核心模板元编程）
    // --------------------------
    using EigenDenseMatrix = typename Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;/*不要用mumps_data_type，这是外面的输入*/
    using EigenDenseVector = typename Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;
    using EigenSparseMatrix = typename Eigen::SparseMatrix<Scalar>;
    using EigenSparseVector = typename Eigen::SparseVector<Scalar>;
    using MUMPS_STRUC = typename MumpsTypes<Scalar>::MUMPS_STRUC;
    using mumps_data_type = typename MumpsTypes<Scalar>::mumps_data_type;
    static constexpr auto& mumps_exec = MumpsTypes<Scalar>::mumps_exec;
    static constexpr MPI_Datatype mpi_type = MumpsTypes<Scalar>::mpi_type;

    // --------------------------
    // 构造函数与析构
    // --------------------------
    /// @brief 
    /// @param COMM MPI通信域
    /// @param SYM 0: 非对称矩阵 1: 对称正定,等价于2(MUMPS当前版本) 2: 一般对称矩阵(default)
    /// @param PAR 0: host不参与求解; 1: 所有进程参与求解(default)
    explicit ParallelMumpsSolver(const MPI_Comm &COMM, const int &SYM=2, const int &PAR = 1);

    ~ParallelMumpsSolver();
    void initialize_mumps(const MPI_Comm &COMM, const int &SYM=2, const int &PAR= 1);//初始化MUMPS
    //移动语义初始化
    ParallelMumpsSolver(ParallelMumpsSolver&&) = default;
    ParallelMumpsSolver& operator=(ParallelMumpsSolver&&) = default;
    
    // --------------------------
    // 矩阵输入接口（支持Eigen）
    // --------------------------
    // 本地密集矩阵输入（自动分发到MPI进程）//MUMPS不适用于密集矩阵，所以需要将密集矩阵转换为稀疏矩阵(未测试)
    void setMatrix(const EigenDenseMatrix& mat);
    // 本地稀疏矩阵输入（COO格式转换）(未测试)
    void setMatrix(const EigenSparseMatrix& mat);
    // 分布式稀疏矩阵输入（COO格式转换）//将各个节点的matrix合并成一个(求和)//假设各个节点生成的稀疏矩阵大小相同(未测试)
    // void setMatrixDistributed(const EigenSparseMatrix& mat);

    // --------------------------
    // 右端项接口（Eigen向量输入）
    // --------------------------
    
    /// @brief 本地稠密向量输入(未测试)
    /// @param rhs in:rhs;
    void setRhs(EigenDenseMatrix& rhs);
    void setRhs(Eigen::Map<EigenDenseMatrix> rhs);
    // 本地稀疏向量输入(未测试)
    void setSpRhs(EigenSparseMatrix& rhs_in, Eigen::Map<EigenDenseMatrix> rhs_out);
    // 分布式稀疏向量输入(未测试)
    // void setRhsDistributed(EigenSparseVector& rhs);

    void saveState(const std::string &save_dir, const std::string &save_prefix);/*保存mumps状态*/
    void restoreState(const std::string &save_dir, const std::string &save_prefix); /*读取mumps状态，但是需要重新设置Matrix, rhs*/
    void removeState();/*删除save_dir/save_prefix的哪些mumps状态*/
    // --------------------------
    // 求解控制
    // --------------------------

    /// @brief 返回当前JOB状态: true: 正常; false: 异常
    bool checkJOBstate();
    void analyze(const std::string& saveStateDir="./MUMPS_OOC_TMPDIR", const std::string& saveStatePrefix="MUMPS_OOC_PREFIX", bool outLogFlag=false);
    void factorize(const std::string& oocDir="./MUMPS_OOC_TMPDIR", const std::string& oocPrefix="MUMPS_OOC_PREFIX", bool outLogFlag=false);
    void analyzeAndFactorize(const std::string& oocDir="./MUMPS_OOC_TMPDIR", const std::string& oocPrefix="MUMPS_OOC_PREFIX",
    const std::string& analyzeDir="./MUMPS_ANALYZE_TMPDIR", const std::string& analyzePrefix="MUMPS_ANALYZE_PREFIX",
    bool outLogFlag=false);
    void analyzeAndFactorizeOLD(const std::string& oocDir="./MUMPS_OOC_TMPDIR", const std::string& oocPrefix="MUMPS_OOC_PREFIX", bool outLogFlag=false);
    bool solve();
    bool solveRefined(const int& intcl_10=0);

    // --------------------------
    // 信息,结果获取
    // --------------------------


private:
    // MUMPS控制结构体
    MUMPSpp::IcntlAccessor icntl; // MUMPS控制参数访问器
    MUMPS_STRUC mumps_struct_;
    MPI_Comm mpi_comm_;
    int my_rank_, nprocs_, ierr_=0, mpiInit_=false;//MPI进程号和总进程数
    bool is_initialized_ = false, is_analyzed_ = false, is_factorized_ = false, is_solved_ = false; //是否已经初始化了MUMPS实例

    // 本地数据存储
    Eigen::Matrix<MUMPS_INT, Eigen::Dynamic, 1> row_indices_, col_indices_;
    Eigen::Vector<MUMPS_INT, Eigen::Dynamic> irhs_ptr_datas/*每列起始位置len(nrhs+1), +1*/, irhs_sparse_datas/*右端项每个元素行号len(nz_rhs), +1*/;
    EigenDenseVector values_, rhs_sparse_datas_/*右端项每个元素值len(nz_rhs)*/;
    void checkMPIInit();
    // #define ICNTL(I) MUMPSpp::IcntlAccessor(mumps_struct_.icntl)[I]
};

//--------------------------
// 实现部分
// -------------------------
template <typename Scalar>
inline void ParallelMumpsSolver<Scalar>::checkMPIInit(){
    int mpiInit_state = false, argc= NULL; char **argv= NULL;
    MPI_Initialized(&mpiInit_state);//检查MPI是否已经初始化//是否初始化//MPI不会随着c程序的终止而终止在MPI结束时调用finalized
    if (!mpiInit_state) this->ierr_ = MPI_Init(&argc, &argv); //如果没有初始化，则初始化MPI
    return;
}

template <typename Scalar>
inline void ParallelMumpsSolver<Scalar>::initialize_mumps(const MPI_Comm &COMM, const int &SYM, const int &PAR){
    if (this->is_initialized_){//如果已经初始化了MUMPS实例，则终止，然后初始化MUMPS实例
        this->mumps_struct_.job = static_cast<int>(MUMPSpp::JOB::END);
        MumpsTypes<Scalar>::mumps_exec(&this->mumps_struct_);
    }
    assert(SYM==0 || SYM==1 || SYM==2);
    assert(PAR==0 || PAR==1);
    assert(COMM == this->mpi_comm_);
    // 初始化MUMPS结构体，需要设置COMM, PAR, SYM
    this->mumps_struct_.comm_fortran=MPI_Comm_c2f(this->mpi_comm_);
    this->mumps_struct_.sym = SYM;
    this->mumps_struct_.par = PAR;
    this->mumps_struct_.job = static_cast<int>(MUMPSpp::JOB::INIT);
    MumpsTypes<Scalar>::mumps_exec(&this->mumps_struct_);
    this->icntl = IcntlAccessor(this->mumps_struct_.icntl); //设置MUMPS控制参数
    this->is_initialized_ = true;
    return;
}

template <typename Scalar>
inline ParallelMumpsSolver<Scalar>::ParallelMumpsSolver(const MPI_Comm &COMM, const int &SYM, const int &PAR){
    this->checkMPIInit();
    this->mpi_comm_ = COMM;//MPI info
    MPI_Comm_rank(this->mpi_comm_, &my_rank_);
    MPI_Comm_size(this->mpi_comm_, &nprocs_);
    this->initialize_mumps(this->mpi_comm_, SYM, PAR); //MUMPS info
}

template <typename Scalar>
inline ParallelMumpsSolver<Scalar>::~ParallelMumpsSolver(){
    if (this->is_initialized_){
        this->mumps_struct_.job = static_cast<int>(MUMPSpp::JOB::END);
        MumpsTypes<Scalar>::mumps_exec(&this->mumps_struct_);
    }
}

template <typename Scalar>
inline void ParallelMumpsSolver<Scalar>::setMatrix(const ParallelMumpsSolver<Scalar>::EigenSparseMatrix &mat){
    if(my_rank_!=0) {this->log(spdlog::level::warn, "call setMatrix in non-master process"); return;}; // 只在主进程上设置矩阵
    assert(mat.rows() == mat.cols());
    if (!this->is_initialized_) {
        this->log(spdlog::level::err, "Solver not initialized!");
        // throw std::runtime_error("Solver not initialized");
    }
    // 转换稀疏矩阵到COO格式
    row_indices_.resize(mat.nonZeros());
    col_indices_.resize(mat.nonZeros());
    values_.resize(mat.nonZeros());
    uint64_t idelem=0;
    for (int k = 0; k < mat.outerSize(); ++k) {
        for (typename ParallelMumpsSolver<Scalar>::EigenSparseMatrix::InnerIterator it(mat, k); it; ++it) {
            row_indices_.coeffRef(idelem) = it.row() + 1;
            col_indices_.coeffRef(idelem) = it.col() + 1;
            values_.coeffRef(idelem)      = it.value();
            idelem++;
        }
    }
    mumps_struct_.n = mat.cols();
    mumps_struct_.nnz = values_.size();
    mumps_struct_.irn = row_indices_.data();
    mumps_struct_.jcn = col_indices_.data();
    mumps_struct_.a = reinterpret_cast<mumps_data_type*>(values_.data()); // MUMPS需要它自己类型的指针，所以需要转换

    return;
}

template <typename Scalar>
inline void ParallelMumpsSolver<Scalar>::setMatrix(const ParallelMumpsSolver<Scalar>::EigenDenseMatrix &mat)
{
    if(my_rank_!=0) {this->log(spdlog::level::warn, "call setMatrix in non-master process"); return;}; // 只在主进程上设置矩阵
    assert(mat.rows() == mat.cols());
    if (!this->is_initialized_) {
        this->log(spdlog::level::err, "Solver not initialized!");
    }
    // 转换稠密矩阵到稀疏矩阵
    ParallelMumpsSolver<Scalar>::EigenSparseMatrix mat_sparse = mat.sparseView();
    this->setMatrix(mat_sparse);
    return;
}

template <typename Scalar>
inline void ParallelMumpsSolver<Scalar>::setRhs(ParallelMumpsSolver<Scalar>::EigenDenseMatrix &rhs){
    if(my_rank_!=0) {this->log(spdlog::level::warn, "call setRhs in non-master process"); return;}; // 只在主进程上设置矩阵
    this->icntl[20] =0; // 0: in dense format
    this->icntl[21] =0; // 0: the solution vector is assembled and stored in the structure component RHS
    mumps_struct_.nrhs = rhs.cols(); //待求解的右端向量个数
    mumps_struct_.lrhs = rhs.rows(); //每个右端向量的长度
    mumps_struct_.rhs  = reinterpret_cast<mumps_data_type*>(rhs.data()); //指向右端向量
    return;
}

template <typename Scalar>
inline void ParallelMumpsSolver<Scalar>::setRhs(Eigen::Map<ParallelMumpsSolver<Scalar>::EigenDenseMatrix> rhs)
{
    if(my_rank_!=0) {this->log(spdlog::level::warn, "call setRhs in non-master process"); return;}; // 只在主进程上设置矩阵
    this->icntl[20] =0; // 0: in dense format
    this->icntl[21] =0; // 0: the solution vector is assembled and stored in the structure component RHS
    mumps_struct_.nrhs = rhs.cols(); //待求解的右端向量个数
    mumps_struct_.lrhs = rhs.rows(); //每个右端向量的长度
    mumps_struct_.rhs  = reinterpret_cast<mumps_data_type*>(rhs.data()); //指向右端向量
    return;
}

template <typename Scalar>
inline void ParallelMumpsSolver<Scalar>::setSpRhs(EigenSparseMatrix& rhs_in, Eigen::Map<ParallelMumpsSolver<Scalar>::EigenDenseMatrix> rhs_out){
    if(my_rank_!=0) {this->log(spdlog::level::warn, "call setRhs in non-master process"); return;};
    /*因为采用icntl[21] =0, 需要主进程手动输入 输出的 X指针在哪里*/
    assert(rhs_in.rows() == rhs_out.rows() && "Error: rhs_in and rhs_out size is not correct");
    assert(rhs_in.cols() == rhs_out.cols() && "Error: rhs_in and rhs_out size is not correct");
    this->icntl[20] =3; // 1-3: in sparse format, 自动决定是否利用右端稀疏性求解 1自动，2不利用，3利用
    this->icntl[21] =0; // 0: the solution vector is assembled and stored in the structure component RHS
    rhs_in.makeCompressed(); //压缩稀疏矩阵格式，将非零元素存储在连续内存中
    irhs_ptr_datas.resize(rhs_in.outerSize() + 1); //每列起始位置len(nrhs+1), +1
    irhs_sparse_datas.resize(rhs_in.nonZeros()); //每列非零元素个数len(nz_rhs), rhs每个元素的 i值（行号，in Fortran-format）
    rhs_sparse_datas_.resize(rhs_in.nonZeros()); //每列非零元素值len(nz_rhs), rhs每个元素值

    int elemIndexCount=0/*统计全部元素个数*/;
    for (int k = 0; k < rhs_in.outerSize(); ++k) {
        irhs_ptr_datas[k] = elemIndexCount+1; //每列起始位置
        for (typename ParallelMumpsSolver<Scalar>::EigenSparseMatrix::InnerIterator it(rhs_in, k); it; ++it) {
            irhs_sparse_datas.coeffRef(elemIndexCount) = it.row() + 1; //每列非零元素行号
            rhs_sparse_datas_.coeffRef(elemIndexCount) = it.value(); //每列非零元素值
            elemIndexCount++;
        }
    }
    irhs_ptr_datas[irhs_ptr_datas.size()-1] = elemIndexCount+1; //最后一列起始位置

    /* 设置到mumps*/
    mumps_struct_.nz_rhs = rhs_in.nonZeros(); //右端向量的非零元素个数
    mumps_struct_.nrhs = rhs_in.cols(); //待求解的右端向量个数
    mumps_struct_.rhs_sparse = reinterpret_cast<mumps_data_type*>(rhs_sparse_datas_.data()); //每列非零元素值
    mumps_struct_.irhs_sparse = irhs_sparse_datas.data(); //每列非零元素行号
    mumps_struct_.irhs_ptr = irhs_ptr_datas.data(); //每列起始位置
    /*因为输出是稠密矩阵，所以需要想稠密rhs输入一样输入参数nrhs，lrhs, rhs*/
    mumps_struct_.rhs  = reinterpret_cast<mumps_data_type*>(rhs_out.data()); //指向求解后输出的向量X
    mumps_struct_.nrhs = rhs_out.cols(); //待求解的右端向量个数
    mumps_struct_.lrhs = rhs_out.rows(); //每个右端向量的长度
    return;
}

template <typename Scalar>
inline void ParallelMumpsSolver<Scalar>::saveState(const std::string &save_dir, const std::string &save_prefix){
    /*需要全部节点都call这个job*/
    if (my_rank_==0){/*只有host的文件路径靠谱，打算把他们发送到全部节点*/
        strcpy(mumps_struct_.save_prefix, save_prefix.c_str());
        strcpy(mumps_struct_.save_dir, save_dir.c_str());
    }
    MPI_Bcast(mumps_struct_.save_dir, 1024, MPI_CHAR, 0, MPI_COMM_WORLD);//广播路径
    MPI_Bcast(mumps_struct_.save_prefix, 256, MPI_CHAR, 0, MPI_COMM_WORLD);//广播路径
    /*检查文件夹是否存在并创建*/
    std::filesystem::path save_dir_path(mumps_struct_.save_dir);
    if (!std::filesystem::exists(save_dir_path)) std::filesystem::create_directories(save_dir_path);
    /*检查该文件夹下，是否已经有需要存储的文件并删除，save_prefix_myid.mumps && save_prefix_myid.info */
    std::string savePrefixStr = mumps_struct_.save_prefix;
    std::filesystem::path mumps_file = save_dir_path / ( savePrefixStr + "_"+std::to_string(my_rank_) + ".mumps");
    std::filesystem::path info_file = save_dir_path / (savePrefixStr + "_"+std::to_string(my_rank_) + ".info");
    if (std::filesystem::exists(mumps_file)) std::filesystem::remove(mumps_file);
    if (std::filesystem::exists(info_file)) std::filesystem::remove(info_file);
    
    /*检查现在是否是核外模式,留下核外模式的文件*/
    if (my_rank_ == 0 && this->icntl[22] == 1) {
        // this->log(spdlog::level::info, "MUMPS saveState: JOB 7: Out-of-core files will not be delete.");
        this->icntl[34] =1; // 1: do not delete files, default is 0, means delete files
        /*核外模型要不要考虑也检查并删除呢？*/
    }

    mumps_struct_.job = static_cast<int>(MUMPSpp::JOB::SAVE); // 7: save features to disk
    MumpsTypes<Scalar>::mumps_exec(&mumps_struct_);
    assert(checkJOBstate() && "Error: save state failed");
}

template <typename Scalar>
inline void ParallelMumpsSolver<Scalar>::restoreState(const std::string &save_dir, const std::string &save_prefix){
    /*需要全部节点都call这个job*/
    if (my_rank_==0){/*只有host的文件路径靠谱，打算把他们发送到全部节点*/
        strcpy(mumps_struct_.save_prefix, save_prefix.c_str());
        strcpy(mumps_struct_.save_dir, save_dir.c_str());
    }
    MPI_Bcast(mumps_struct_.save_dir, 1024, MPI_CHAR, 0, MPI_COMM_WORLD);//广播路径
    MPI_Bcast(mumps_struct_.save_prefix, 256, MPI_CHAR, 0, MPI_COMM_WORLD);//广播路径

    /*在读取之前没有设置信息输出状态，设置一下，忽略掉不重要的加载时信息*/
    this->icntl[1]=-1; //<=0 : no printing 6:
    this->icntl[2]=-1; //<=0 : no printing
    this->icntl[3]=-1; //<=0 : no printing
    this->icntl[4]= 1;//infomation output intel 1~4, 1:only Error, 4:all, default is 2

    mumps_struct_.job = static_cast<int>(MUMPSpp::JOB::RESTORE); // 8: restore features from disk
    MumpsTypes<Scalar>::mumps_exec(&mumps_struct_);
    assert(checkJOBstate() && "Error: restore state failed");
    /*不会读取 input matrix, right-hand-side-vectors, Scaling arrays*/
    this->is_analyzed_= true;
    this->is_factorized_ = true;
}

template <typename Scalar>
inline void ParallelMumpsSolver<Scalar>::removeState(){
    mumps_struct_.job = static_cast<int>(MUMPSpp::JOB::REMOVE); // 9: delete features from disk
    MumpsTypes<Scalar>::mumps_exec(&mumps_struct_);
    assert(checkJOBstate() && "Error: remove state failed");
}

template <typename Scalar>
inline bool ParallelMumpsSolver<Scalar>::checkJOBstate(){
    if (mumps_struct_.infog[0]<0) {
        if (my_rank_ == 0) this->log(spdlog::level::err, "MUMPS: (job {}, PROC {}) ERROR RETURN: INFOG(1)= {}, INFOG(2)= {}", mumps_struct_.job, my_rank_, mumps_struct_.infog[0], mumps_struct_.infog[1]);
        return false;//别的节点直接返回错误就行不用输出
    }else{
        return true;
    }
}

template <typename Scalar>
inline void ParallelMumpsSolver<Scalar>::analyzeAndFactorizeOLD(const std::string& oocDir="./MUMPS_OOC_TMPDIR", const std::string& oocPrefix="MUMPS_OOC_PREFIX", bool outLogFlag=false)
{
#if false
    this->analyze(oocDir, oocPrefix, outLogFlag);
    this->factorize(oocDir, oocPrefix, outLogFlag);
#else
    // 生成程序当前路径
    if (my_rank_==0) {
        std::filesystem::path oocDirPath = std::filesystem::path(oocDir);
        if( mumps_struct_.n >800000 || mumps_struct_.nnz > 10000000){
            this->icntl[22] = 1; // Out-of-core factorization and solve phases.
            if (!std::filesystem::exists(oocDirPath)) std::filesystem::create_directories(oocDirPath);
            strcpy(mumps_struct_.ooc_tmpdir, oocDirPath.string().c_str());
            strcpy(mumps_struct_.ooc_prefix, oocPrefix.c_str());
            this->log(spdlog::level::info, "n:{}, nnz:{}, 启用核外存储(OOC)模式于: {}...",mumps_struct_.n, mumps_struct_.nnz,mumps_struct_.ooc_tmpdir);
        }
        MPI_Bcast(&this->icntl[22], 1, MPI_INT, 0, MPI_COMM_WORLD);//广播，只在主进程上设置矩阵
    }else{
        MPI_Bcast(&this->icntl[22], 1, MPI_INT, 0, MPI_COMM_WORLD);//只在host 设置 icntl_22, 这里只是用它来装数值
    }
    if(this->icntl[22]==1){/*如果是核外模式，同步路径，前缀*/
        MPI_Bcast(mumps_struct_.ooc_tmpdir, 1024, MPI_CHAR, 0, MPI_COMM_WORLD);//广播，只在主进程上设置矩阵
        MPI_Bcast(mumps_struct_.ooc_prefix, 256, MPI_CHAR, 0, MPI_COMM_WORLD);//广播，只在主进程上设置矩阵
    }

    // this->icntl[1]=-1; //<=0 : no printing 6:
    // this->icntl[2]=-1; //<=0 : no printing
    // this->icntl[3]=-1; //<=0 : no printing
    // this->icntl[4]= 4;//infomation output intel 1~4, 1:only Error, 4:all, default is 2
    this->icntl[1] = 6;
    this->icntl[2] = 6;
    this->icntl[3] = 6;
    this->icntl[4] = 6;

    this->icntl[5]=0; //(default)assembled format. input Matrix is assembled
    this->icntl[18]=0; //the input matrix is centralized on the host
    /* Call the MUMPS package (analyse, factorization and solve). */
    this->icntl[28]=0;//0:auto; 1:sequential computation; 2:parallel computation
    this->icntl[29]=0;//0:auto; 1:PT-SCOTCH; 2:ParMetis
    this->icntl[16]=0;//设置线程数量，设置为0是自动设置

    // this->icntl[14]=50;/*增大内存分配,默认是35*/

    if (my_rank_==0 && outLogFlag) {this->log(spdlog::level::info, "MUMPS: Analyzing...");};
    mumps_struct_.job = static_cast<int>(MUMPSpp::JOB::ANALYSIS);
    MumpsTypes<Scalar>::mumps_exec(&mumps_struct_);
    this->is_analyzed_ = this->checkJOBstate();
    assert(this->is_analyzed_); // 分析阶段必须成功
    if (my_rank_==0 && outLogFlag) {this->log(spdlog::level::info, "MUMPS: Factorizing...");};
    mumps_struct_.job = static_cast<int>(MUMPSpp::JOB::FACTORLIZE);
    MumpsTypes<Scalar>::mumps_exec(&mumps_struct_);
    this->is_factorized_ = this->checkJOBstate();
    // 根据返回的错误进行处理 INFOG(1)=-9
    int COUNT_INFOG0_9 = 0;//INFOG(1)=-9, try to increase ICNTL(14),
    while (mumps_struct_.infog[0]==-9 && COUNT_INFOG0_9 < 5) {//通过增大ICNTL(14) (最大5次)的值可能有帮助 解决 infog[0]=-9
        this->icntl[14] = this->icntl[14] * 2;
        if (my_rank_ == 0) this->log(spdlog::level::warn, "MUMPS job=2 factorising... error: INFOG(1)=-9, try to increase ICNTL(14) to {}", this->icntl[14]);
        mumps_struct_.job = static_cast<int>(MUMPSpp::JOB::FACTORLIZE); //re-factorize-1
        MumpsTypes<Scalar>::mumps_exec(&mumps_struct_);//re-factorize-2
        this->is_factorized_ = this->checkJOBstate();//re-factorize-3
        COUNT_INFOG0_9++;
    }
    assert(this->is_factorized_); // 分解阶段必须成功

#endif
    return;
    
}

template <typename Scalar>
inline void ParallelMumpsSolver<Scalar>::analyzeAndFactorize(const std::string &oocDir, const std::string &oocPrefix, const std::string &analyzeDir, const std::string &analyzePrefix, bool outLogFlag)
{
    // this->analyzeAndFactorizeOLD(oocDir, oocPrefix, outLogFlag);


/* 尝试使用BLR特性来加速,
    1.必须在 分析阶段前设置 icntl[35]=1,2,3来准备一些数据，然后在分解阶段可以任意设置.
    2.cntl[7] 是控制BLR, 截断QR分解的误差参数。默认是: 0.0 (full precision (i.e., no approximation)). 
    3.icntl[36] 控制BLR方法, 默认0是Standard UFSC (推荐), 1是UCFS variant with low-rank updates accumulation (LUA)
    4.icntl[37] 控制BLR的是否压缩, 默认0不压缩，若内存不太够用了，可以考虑1(压缩，但是会增加分解阶段计算量)
    5.icntl[38] LU因子压缩率, 0-1000, 默认600, 1000 不压缩, 0完全压缩, 默认600意味着压缩后是满秩时60%的大小.
    6.icntl[39] contribution blocks压缩率, 0-1000, 默认500, 1000 不压缩, 0完全压缩, 默认500意味着压缩后是满秩时60%的大小.
*/
#define USE_BLR true
#if USE_BLR
    /*35 要在分析前预先设置来准备*/
    this->icntl[35]=1; //0: 不启用, 1:启用BLR特性, 自动调整, 2:启用BLR特性并在求解阶段也应用, 采用低秩存储。

    /*38,39 要在分析分解时设置*/
    this->icntl[38]=600; //LU因子压缩率, 0-1000, 默认600, 1000 不压缩, 0完全压缩, 默认600意味着压缩后是满秩时60%的大小.
    this->icntl[39]=500; //contribution blocks压缩率, 0-1000, 默认500, 1000 不压缩, 0完全压缩, 默认500意味着压缩后是满秩时60%的大小.
#endif

    if (my_rank_==0 && outLogFlag) this->log(spdlog::level::info, "MUMPS: Analyzing...Dir:{}, Prefix: {}", analyzeDir, analyzePrefix);
    this->analyze(analyzeDir, analyzePrefix, outLogFlag);
    if (my_rank_==0 && outLogFlag) this->log(spdlog::level::info, "MUMPS: Factorizing...Dir: {}, Prefix: {}", oocDir, oocPrefix);

#if USE_BLR
    /*7,36,37 在分解阶段设置*/
    this->mumps_struct_.cntl[7-1]=0.0; //BLR截断误差参数, 0.0是full precision (i.e., no approximation), 1e-10是默认值
    this->icntl[36]=0; //0: Standard UFSC (推荐), 1:UCFS variant with low-rank updates accumulation (LUA)
    this->icntl[37]=0; //0: 不压缩, 1:压缩, 但是会增加分解阶段计算量
#endif
    this->factorize(oocDir, oocPrefix, outLogFlag);
    
    return;
}

template <typename Scalar>
inline void ParallelMumpsSolver<Scalar>::analyze(const std::string &saveStateDir, const std::string &saveStatePrefix, bool outLogFlag)
{/*
    这里实现一个analysis 单独的调用，因为分析阶段只与矩阵的结构有关，所以最好是单独调用，避免每次求解都重新分析
    只要网格不更新，analysis阶段就不需要重新调用.本函数实现功能：
    1. 分析指定路径，是否有保存(saveState)的结果, 若有则直接加载.
    2. 若没有，则进行analysis，并保存(saveState)结果
    3. 如何判断加载的对不对？
    */
    bool saveStateFlag = true;
    if (my_rank_==0) {
        /*需要save analysis 的state*/
        if(outLogFlag) log(spdlog::level::info, "MUMPS: Analyzing...dir:{}, prefix:{}", saveStateDir, saveStatePrefix);
        std::filesystem::path anaSavePath = std::filesystem::path(saveStateDir);
        if (!std::filesystem::exists(anaSavePath) || !std::filesystem::is_directory(anaSavePath)) {
            /* 若不存在文件夹, 要保存，为true*/
            saveStateFlag = true;
            log(spdlog::level::info, "MUMPS: Analyzing...dir:{} not exist, create dir...", anaSavePath.string());
            std::filesystem::create_directories(anaSavePath);
        }else{
            /*若存在文件夹，检查文件夹中是否存在前缀为 saveStatePrefix 的文件,
            1. 加载全部的文件，检查前缀是否符合
            */
            int count = 0;
            for (const auto& entry : std::filesystem::directory_iterator(anaSavePath)){
                if (entry.is_regular_file() 
                && entry.path().filename().string().starts_with(saveStatePrefix) 
                && entry.path().filename().string().ends_with(".info")){
                    count++;
                }
            }
            if (count ==this->nprocs_) {
                if(outLogFlag) log(spdlog::level::info, "MUMPS: Analyzing. 找到.info文件数量{} ==size({}), 不需要分析..", count, this->nprocs_);
                saveStateFlag = false;/*需要找到数量匹配的文件*/
            }else{
                log(spdlog::level::info, "MUMPS: Analyzing. 找到.info文件数量{} !=size({}), 需要分析(删除全部文件)..", count, this->nprocs_);
                std::filesystem::remove_all(anaSavePath);
            }
        }
        MPI_Bcast(&saveStateFlag, 1, MPI_C_BOOL, 0, MPI_COMM_WORLD);//只在host 设置 icntl_22, 这里只是用它来装数值
    }else{
        MPI_Bcast(&saveStateFlag, 1, MPI_C_BOOL, 0, MPI_COMM_WORLD);//只在host 设置 icntl_22, 这里只是用它来装数值
    }

    this->icntl[1]=-1; //<=0 : no printing 6:
    this->icntl[2]=-1; //<=0 : no printing
    this->icntl[3]=-1; //<=0 : no printing
    this->icntl[4]= 4;//infomation output intel 1~4, 1:only Error, 4:all, default is 2

    this->icntl[5]=0; //(default)assembled format. input Matrix is assembled
    this->icntl[18]=0; //the input matrix is centralized on the host
    /* Call the MUMPS package (analyse, factorization and solve). */
    this->icntl[28]=0;//0:auto; 1:sequential computation; 2:parallel computation
    this->icntl[29]=0;//0:auto; 1:PT-SCOTCH; 2:ParMetis
    this->icntl[16]=0;//设置线程数量，设置为0是自动设置

    /*analyze*/
    if (!saveStateFlag){
        if (my_rank_==0 && outLogFlag) this->log(spdlog::level::info, "MUMPS: 读取分析文件, 从 {}...", saveStateDir);
        this->restoreState(saveStateDir, saveStatePrefix);
        this->is_analyzed_ = true;
        this->is_factorized_ = false;/*修正 restoreState给置为的true */
    }else{
        if (my_rank_==0 && outLogFlag) this->log(spdlog::level::info, "MUMPS: Analyzing...");
        this->icntl[8] = 0; /* 不应用缩放, 因为缩放会用到矩阵A的元素值，而不应用可以只用A的行列号, No scaling applied/computed.*/ 
        if (my_rank_==0 && outLogFlag) log(spdlog::level::info, "MUMPS: Analyzing... 开始分析...");
        mumps_struct_.job = static_cast<int>(MUMPSpp::JOB::ANALYSIS);
        MumpsTypes<Scalar>::mumps_exec(&mumps_struct_);
        this->is_analyzed_ = this->checkJOBstate();
        if (my_rank_==0 && outLogFlag) log(spdlog::level::info, "MUMPS: Analyzing... 分析结束 state:{}...", this->is_analyzed_);
        assert(this->is_analyzed_); // 分析阶段必须成功
        if (my_rank_==0 && outLogFlag) this->log(spdlog::level::info, "MUMPS:Analysis 完成, 保存到: save to: {}...", saveStateDir);
        this->saveState(saveStateDir, saveStatePrefix);
    }//if (saveStateFlag)
}

template <typename Scalar>
inline void ParallelMumpsSolver<Scalar>::factorize(const std::string &oocDir, const std::string &oocPrefix, bool outLogFlag)
{
    if (my_rank_==0) {
        std::filesystem::path oocDirPath = std::filesystem::path(oocDir);
        if( mumps_struct_.n >800000 || mumps_struct_.nnz > 10000000){
            this->icntl[22] = 1; // Out-of-core factorization and solve phases.
            if (!std::filesystem::exists(oocDirPath)) std::filesystem::create_directories(oocDirPath);
            strcpy(mumps_struct_.ooc_tmpdir, oocDirPath.string().c_str());
            strcpy(mumps_struct_.ooc_prefix, oocPrefix.c_str());
            if(outLogFlag) this->log(spdlog::level::info, "    n:{}, nnz:{}, 启用核外存储(OOC)模式于：{}...",mumps_struct_.n, mumps_struct_.nnz,mumps_struct_.ooc_tmpdir);
        }
        MPI_Bcast(&this->icntl[22], 1, MPI_INT, 0, MPI_COMM_WORLD);//广播，只在主进程上设置矩阵
    }else{
        MPI_Bcast(&this->icntl[22], 1, MPI_INT, 0, MPI_COMM_WORLD);//只在host 设置 icntl_22, 这里只是用它来装数值
    }
    if(this->icntl[22]==1){/*如果是核外模式，同步路径，前缀*/
        MPI_Bcast(mumps_struct_.ooc_tmpdir, 1024, MPI_CHAR, 0, MPI_COMM_WORLD);//广播，只在主进程上设置矩阵
        MPI_Bcast(mumps_struct_.ooc_prefix, 256, MPI_CHAR, 0, MPI_COMM_WORLD);//广播，只在主进程上设置矩阵
    }

    this->icntl[1]=-1; //<=0 : no printing 6:
    this->icntl[2]=-1; //<=0 : no printing
    this->icntl[3]=-1; //<=0 : no printing
    this->icntl[4]= 4;//infomation output intel 1~4, 1:only Error, 4:all, default is 2

    this->icntl[5]=0; //(default)assembled format. input Matrix is assembled
    this->icntl[18]=0; //the input matrix is centralized on the host
    /* Call the MUMPS package (analyse, factorization and solve). */
    this->icntl[28]=0;//0:auto; 1:sequential computation; 2:parallel computation
    this->icntl[29]=0;//0:auto; 1:PT-SCOTCH; 2:ParMetis
    this->icntl[16]=0;//设置线程数量，设置为0是自动设置


    assert(this->is_analyzed_ && "MUMPS analyze failed"); // 分析阶段必须成功
    if (my_rank_==0 && outLogFlag) {this->log(spdlog::level::info, "MUMPS: Factorizing...");};

    this->icntl[8] = 77; /* 不应用缩放, 因为缩放会用到矩阵A的元素值，而不应用可以只用A的行列号, No scaling applied/computed.*/ 

    mumps_struct_.job = static_cast<int>(MUMPSpp::JOB::FACTORLIZE);
    MumpsTypes<Scalar>::mumps_exec(&mumps_struct_);
    this->is_factorized_ = this->checkJOBstate();
    // 根据返回的错误进行处理 INFOG(1)=-9
    int COUNT_INFOG0_9 = 0;//INFOG(1)=-9, try to increase ICNTL(14),
    while (mumps_struct_.infog[0]==-9 && COUNT_INFOG0_9 < 5) {//通过增大ICNTL(14) (最大5次)的值可能有帮助 解决 infog[0]=-9
        this->icntl[14] = this->icntl[14] * 2;
        if (my_rank_ == 0) this->log(spdlog::level::warn, "MUMPS job=2 factorising... error: INFOG(1)=-9, try to increase ICNTL(14) to {}", this->icntl[14]);
        mumps_struct_.job = static_cast<int>(MUMPSpp::JOB::FACTORLIZE); //re-factorize-1
        MumpsTypes<Scalar>::mumps_exec(&mumps_struct_);//re-factorize-2
        this->is_factorized_ = this->checkJOBstate();//re-factorize-3
        COUNT_INFOG0_9++;
    }
    assert(this->is_factorized_); // 分解阶段必须成功
    return;
}

template <typename Scalar>
inline bool ParallelMumpsSolver<Scalar>::solve(){
    assert(this->is_analyzed_ && this->is_factorized_ && "MUMPS analyze or factorize failed"); // 分析、分解阶段必须成功
    this->icntl[27]=-32; /*每次求解多少列， default: -32, in-core 最大32列， out-core 最大64列 */
    mumps_struct_.job = static_cast<int>(MUMPSpp::JOB::SOLVE);
    MumpsTypes<Scalar>::mumps_exec(&mumps_struct_);
    this->is_solved_ = this->checkJOBstate();
    assert(this->is_solved_ && "MUMPS solve failed"); // 解算阶段必须成功
    return true;
}

template <typename Scalar>
inline bool ParallelMumpsSolver<Scalar>::solveRefined(const int& intcl_10)
{
    /*在求解截断增加refined, 功能.
    1. intcl_10 <0: 固定修复迭代次数, 不使用收敛条件
    2. intcl_10 ==0: 不使用修复迭代
    3. intcl_10 >0: 使用收敛条件, 最大迭代次数为intcl_10, 修复迭代次数为intcl_10
    CNTL(2) 收敛条件
    1. CNTL(2) <0: 默认,values < 0 are treated as √ε, where ε holds the machine precision and depends on the arithmetic version.
    2. CNTL(2) >=0: 使用该值作为收敛条件
    */
    this->icntl[10] = intcl_10;
    // double *cntl = this->mumps_struct_.cntl;
    // cntl[2-1] = epsilon_cntl2;
    assert(this->is_analyzed_ && this->is_factorized_ && "MUMPS analyze or factorize failed"); // 分析、分解阶段必须成功
    this->icntl[27]=-32; /*每次求解多少列， default: -32, in-core 最大32列， out-core 最大64列 */
    mumps_struct_.job = static_cast<int>(MUMPSpp::JOB::SOLVE);
    MumpsTypes<Scalar>::mumps_exec(&mumps_struct_);
    this->is_solved_ = this->checkJOBstate();
    // if(this->is_solved_ && my_rank_==0){
    //     log(spdlog::level::info, "MUMPS refined 求解, intcl[10]:{}, omega1:{:.2e}, omega2:{:.2e}, cntl[2]:{:.2e},", intcl_10, this->mumps_struct_.rinfog[7-1], this->mumps_struct_.rinfog[8-1], this->mumps_struct_.cntl[2-1]);
    // }
    assert(this->is_solved_ && "MUMPS solve failed"); // 解算阶段必须成功
    return true;
}

} // namespace MUMPSpp
#endif // MUMPSPP_H
