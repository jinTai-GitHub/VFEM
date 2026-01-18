#include "../src/MUMPSpp.h"
#include <Eigen/Dense>
#include <iostream>
#include <fstream>
#include "../src/matrix_io.hpp"
#include <chrono>/*记录时间*/
#include "spdlog/spdlog.h"//日志库
typedef std::complex<double> COMPLEX128_t;
#include <complex>
#include <vector>
#define piHere 3.14159265358979323846
/// @brief 读取文件大小,用来打印一些基本信息
/// @param filename 
/// @return 文件大小,单位字节, 1GB = 1024*1024*1024 = 2^30 字节
inline size_t getFileSize(const std::string& filename) {
    
    HANDLE hFile = CreateFileA(
        filename.c_str(),                  // 文件名
        GENERIC_READ, // 读写权限
        FILE_SHARE_READ,           // 共享模式
        NULL,                      // 安全属性
        OPEN_EXISTING,             // 打开现有文件
        FILE_ATTRIBUTE_NORMAL,     // 文件属性
        NULL                       // 模板文件句柄
    );
    if (hFile == INVALID_HANDLE_VALUE){
        std::cerr << "getFileSize CreateFileA: open file failed: " << GetLastError() << std::endl;
        return 0;
    }
    /*获取文件大小*/
    LARGE_INTEGER fileSize;
    if (!GetFileSizeEx(hFile, &fileSize)) {
        std::cerr << "getFileSize GetFileSizeEx failed: " << GetLastError() << std::endl;
        CloseHandle(hFile);
        return 0;
    }
    size_t file_size = static_cast<size_t>(fileSize.QuadPart);
    CloseHandle(hFile);
    return file_size;
}

void solveWithMUMPSpp(const Eigen::SparseMatrix<COMPLEX128_t, Eigen::ColMajor>& Aupper, Eigen::MatrixXcd& rhs, const MPI_Comm &COMM, int root, std::shared_ptr<spdlog::logger> my_logger) {
    int rank;
    MPI_Comm_rank(COMM, &rank);
    MUMPSpp::ParallelMumpsSolver<COMPLEX128_t> mumpsPPSolver(COMM); //MPi并行求解器,同时初始化
    mumpsPPSolver.set_logger(my_logger);// 设置日志记录器
    if(rank==root){
        mumpsPPSolver.setMatrix(Aupper);
        mumpsPPSolver.setRhs(Eigen::Map<MUMPSpp::ParallelMumpsSolver<COMPLEX128_t>::EigenDenseMatrix>(rhs.data(), rhs.rows(), rhs.cols()));
        my_logger->info("MUMPS 求解,rank:{}, analyzeAndFactorize...", rank);
        mumpsPPSolver.analyzeAndFactorize();
        my_logger->info("MUMPS 求解,rank:{}, solve...", rank);
        mumpsPPSolver.solve();
        my_logger->info("MUMPS 求解,rank:{}, 完成", rank);
    }else{
        mumpsPPSolver.analyzeAndFactorize();
        mumpsPPSolver.solve();
    }
}




/**
 * @brief M内积下的X矩阵的Gram-Schmidt正交化
 */
void M_orthogonalize(Eigen::MatrixXcd& outXMGS, const Eigen::MatrixXcd& X, const Eigen::SparseMatrix<COMPLEX128_t>& M, std::shared_ptr<spdlog::logger> logger) {
    typedef  Eigen::Matrix<COMPLEX128_t, Eigen::Dynamic, 1> DenseVector;
    int n = X.rows();
    int p = X.cols();
    
    outXMGS = X;
    Eigen::MatrixXcd R(p, p);
    R.setZero();
    
    for (int j = 0; j < p; ++j) {
        DenseVector v = outXMGS.col(j);
        // 与前面所有列正交
        for (int i = 0; i < j; ++i) {
            DenseVector u = outXMGS.col(i);
            COMPLEX128_t coeff = u.adjoint() * (M * v);
            R(i, j) = coeff;
            v = v - u * coeff;
        }
        
        // 归一化
        COMPLEX128_t norm_sq = v.adjoint() * (M * v);
        if (norm_sq.real() <= 0) {
            // 处理线性相关或零向量
            logger->warn("M_orthogonalize: norm_sq <= 0, 第{}列线性相关,用随机向量替代,", j);
            v = DenseVector::Random(n);
            // 重新正交化
            for (int i = 0; i < j; ++i) {
                DenseVector u = outXMGS.col(i);
                COMPLEX128_t coeff = u.adjoint() * (M * v);
                v = v - u * coeff;
            }
            norm_sq = (v.adjoint() * (M * v))(0);
        }
        
        COMPLEX128_t norm = std::sqrt(norm_sq);
        R(j, j) = norm;
        outXMGS.col(j) = v / norm;
    }
    // // 1. 正交性
    // Eigen::MatrixXcd  Ih = outXMGS.adjoint() * M * outXMGS;
    // double orth = (Ih - Eigen::MatrixXcd::Identity(p,p)).norm();
    // // 2. 归一性
    // double nrm = Ih.diagonal().real().array().abs().maxCoeff();
    // logger->info("M-orth err = {}, M-norm max deviation = {}", orth, std::abs(nrm-1));
    return;
}

/**
 * @brief M内积下的块Lanczos算法（用于构建降阶模型的基）
 * 
 * @param K 刚度矩阵（稀疏，复对称）
 * @param M 质量矩阵（稀疏，复对称）
 * @param V1 初始正交块（稠密矩阵），满足 V1^H * M * V1 = I
 * @param outVs 输出Lanczos基向量（稠密矩阵）
 * @param outTA 输出块三对角矩阵的对角线（数组 of 稠密矩阵）
 * @param outTB 输出块三对角矩阵的下对角线（数组 of 稠密矩阵）
 * @param m 迭代步数（生成的基向量块数）
 * @param refOmega 参考频率
 * @param block_size 块大小（应该等于V1的列数）
 * 
 * @note 这个函数生成M-正交基，用于后续的模型降阶
 */
void block_lanczos(
    Eigen::SparseMatrix<COMPLEX128_t, Eigen::ColMajor>& K,
    Eigen::SparseMatrix<COMPLEX128_t, Eigen::ColMajor>& M, 
    Eigen::MatrixXcd& V1,
    std::vector<Eigen::MatrixXcd>& outSP_Vs,
    std::vector<Eigen::MatrixXcd>& outTAs,
    std::vector<Eigen::MatrixXcd>& outTBs,
    int m, COMPLEX128_t refOmega,
    const MPI_Comm &COMM, int root, std::shared_ptr<spdlog::logger> logger) {
    typedef Eigen::Matrix<COMPLEX128_t, Eigen::Dynamic, Eigen::Dynamic> Matrix;
    typedef Eigen::Matrix<COMPLEX128_t, Eigen::Dynamic, 1> Vector;
    typedef Eigen::SparseMatrix<COMPLEX128_t, Eigen::ColMajor> SpMat;
    
    int rank,size, task;
    MPI_Comm_rank(COMM, &rank);
    MPI_Comm_size(COMM, &size);
    MUMPSpp::ParallelMumpsSolver<COMPLEX128_t> mumpsPPSolver(COMM); //MPi并行求解器,同时初始化

    /*子节点任务简单，先摆出来*/
    if (rank!=root){
        mumpsPPSolver.set_logger(logger);// 设置日志记录器 
        while (1){// 其他进程接收任务
            task = -1;
            MPI_Bcast(&task, 1, MPI_INT, root, COMM);/*接收任务*/
            switch (task)
            {
            case 20260118+1:
                mumpsPPSolver.analyzeAndFactorize();
                break;
            case 20260118+2:
                mumpsPPSolver.solve();
                break;
            default:
                break;
            }
            if (task == 20260118+3) {
                break;
            }
        }
        logger->info("MUMPS 求解完成,节点准备退出...");
        return;
    }

    const int n = V1.rows(), p=V1.cols();
    SpMat A_ref = K + refOmega * M;
    /* ---------- 0. 清空输出容器 ---------- */
    outSP_Vs.clear();
    outSP_Vs.reserve(m + 1);
    outSP_Vs.push_back(V1);          // V₁

    /* ---------- 1. 预分配块三对角 T ---------- */
    outTAs.clear();
    outTAs.reserve(m);
    outTBs.clear();
    outTBs.reserve(m);
    std::vector<Eigen::Triplet<COMPLEX128_t>> tripletT;
    tripletT.reserve(3*m*p*p - p*p);

    /* ---------- 2. 工作变量 ---------- */
    Matrix V_prev = Matrix(n, p);      // V_{j-1}
    Matrix V_curr = V1;               // V_j
    Matrix V_next;                    // V_{j+1}

    Matrix alpha_j(p, p);
    Matrix beta_j(p, p);
    Matrix beta_prev = Matrix::Zero(p, p);

    /* ---------- 3. 辅助：M-内积函数 ---------- */
    auto m_inner = [&](const Matrix& X, const Matrix& Y) -> Matrix {
        // return X^H * M * Y  (dense p×p)
        return X.adjoint() * M * Y;
    };
    /* ---------- 4. 辅助：M-归一化（QR） ---------- */
    auto m_normalize = [&](Matrix& X) -> Matrix {
        // 用 M-Cholesky-QR：X = Q R,  Q^H M Q = I
        Matrix XtMX = m_inner(X, X);
        Eigen::LLT<Matrix> llt(XtMX);
        Matrix R = llt.matrixU();
        Matrix Qd = R.inverse();          // 三角回代
        Matrix Q = X * Qd;                 // Q 仍稀疏
        X = Q;
        return R;                         // 返回上三角 R
    }; 

    /* ---------- 5. Lanczos 迭代 ---------- */
    SpMat Aupper = A_ref.triangularView<Eigen::Upper>();
    mumpsPPSolver.setMatrix(Aupper); // 设置矩阵
    logger->info("MUMPS 求解,rank:{}, analyzeAndFactorize...", rank);
        task=20260118+1;
        MPI_Bcast(&task, 1, MPI_INT, root, COMM);/*发广播*/    
        mumpsPPSolver.analyzeAndFactorize();
    
    for (int j = 0; j < m; ++j) { 
        /* 5.1 扩张：w = A_ref^{-1} M V_curr  (求解) */
        Matrix wStar(n,p), wStar2(n,p);
        Matrix w = M * V_curr; 
        /*求解器*/
        mumpsPPSolver.setRhs(w);
        task=20260118+2;
        MPI_Bcast(&task, 1, MPI_INT, root, COMM);/*发广播*/    
        logger->info("MUMPS 求解,j:{}/{}, solve...", j+1, m);
        mumpsPPSolver.solve();

        /* 5.2 块 Lanczos 三 term：w = w - V_curr*α - V_prev*β_prev^H */
        alpha_j = m_inner(V_curr, w);                 // α_j = V_j^H M w
        w = w - V_curr * alpha_j;
        if (j > 0) w = w.eval()- V_prev * beta_prev.adjoint();

        /* 5.3 再正交化（CGS2） */
        Matrix delta = m_inner(V_curr, w);
        alpha_j += delta;
        w = w - V_curr * delta;
        for (int k = 0; k < j; ++k)
        {
            Matrix& Vk = outSP_Vs[k];
            delta = m_inner(Vk, w);
            w = w - Vk * delta;
        }

        /* 5.4 判秩 & 随机补救 */
        Matrix wMw = m_inner(w, w);
        double det = wMw.real().determinant();
        if (det < 1e-12)
        {
            /* 线性相关：随机补 */
            w = Matrix::Random(n, p);
            /* 重新正交 */
            for (int k = 0; k <= j; ++k)
            {
                Matrix Vk = outSP_Vs[k];
                delta = m_inner(Vk, w);
                w = w - Vk * delta;
            }
        }

        /* 5.5 M-归一化得 V_{j+1} 与 β_j */
        beta_j = m_normalize(w);   // w 变成 V_{j+1}, 返回 R = β_j
        V_next = w;

        /* 5.6 填块三对角 T */
        outTAs.push_back(alpha_j);
        outTBs.push_back(beta_j);

        /* 5.7 步进 */
        V_prev = V_curr;
        V_curr = V_next;
        beta_prev = beta_j;

        outSP_Vs.push_back(V_curr);   // 保存 V_{j+1}
    }//end mainLoop
    logger->info("MUMPS 求解完成,通知其他节点退出...");
    task=20260118+3;
    MPI_Bcast(&task, 1, MPI_INT, root, COMM);/*发广播*/      
    /* ---------- 6. 返回 ---------- */
    return;
}//endFunc

void solveWithKrylov(const Eigen::SparseMatrix<COMPLEX128_t, Eigen::ColMajor>& Aupper, Eigen::MatrixXcd& rhs, const MPI_Comm &COMM, int root, std::shared_ptr<spdlog::logger> my_logger) {
    int rank,size;
    MPI_Comm_rank(COMM, &rank);
    MPI_Comm_size(COMM, &size);
}

/**
 * 解块三对角方程组 A x = b
 * 块大小任意，运行时确定，所有矩阵/向量维度一致
 * L, D, U: 长度 N 的 vector，每个元素是 B×B 复矩阵
 * b:       长度 N 的 vector，每个元素是 B×1 复向量
 * 返回:    长度 N 的 vector，每个元素是 B×1 复向量
 */
std::vector<Eigen::MatrixXcd>
solveBlockTridiagonal(const std::vector<Eigen::MatrixXcd>& L,
                      const std::vector<Eigen::MatrixXcd>& D,
                      const std::vector<Eigen::MatrixXcd>& U,
                      const std::vector<Eigen::MatrixXcd>& b)
{
    const int N = static_cast<int>(D.size());
    assert(L.size() == N && U.size() == N && b.size() == N);
    assert(N > 0);
    const int B = D[0].rows();
    assert(D[0].cols() == B);
    for (int i = 0; i < N; ++i)
    {
        assert(L[i].rows() == B && L[i].cols() == B);
        assert(D[i].rows() == B && D[i].cols() == B);
        assert(U[i].rows() == B && U[i].cols() == B);
        assert(b[i].rows() == B && b[i].cols() == 1);
    }

    /* 1. 前消：分解并前代 */
    std::vector<Eigen::MatrixXcd> alpha = D;          // 拷贝一份，就地更新
    std::vector<Eigen::MatrixXcd> gamma = b;          // 同样

    for (int i = 1; i < N; ++i)
    {
        // 解 alpha[i-1] * beta = L[i]
        Eigen::MatrixXcd beta = alpha[i-1].lu().solve(L[i]);
        // 更新对角块
        alpha[i] -= beta * U[i - 1];
        // 更新右端
        gamma[i] -= beta * gamma[i - 1];
    }

    /* 2. 回代 */
    std::vector<Eigen::MatrixXcd> x(N);
    x[N - 1] = alpha[N - 1].lu().solve(gamma[N - 1]);

    for (int i = N - 2; i >= 0; --i)
        x[i] = alpha[i].lu().solve(gamma[i] - U[i] * x[i + 1]);

    return x;
}



int main(int argc, char** argv)
{

    /*初始化 MPI 环境*/
    int rank,size, root = 0;
    MPI_Comm comm = MPI_COMM_WORLD;
    MPI_Init(&argc,&argv);
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&size);


    //初始化log
    // 创建一个控制台输出目标 #include "spdlog/sinks/stdout_color_sinks.h"
    auto file_sink = std::make_shared<spdlog::sinks::basic_file_sink_mt>("./logs/test_Krylov.log", true);
    // 创建一个控制台输出目标 #include "spdlog/sinks/stdout_color_sinks.h"
    auto console_sink = std::make_shared<spdlog::sinks::stdout_color_sink_mt>();
    // 创建一个日志记录器，将文件输出目标和控制台输出目标都传递给它
    auto my_logger = std::make_shared<spdlog::logger>("KrylovLog", spdlog::sinks_init_list{file_sink, console_sink});
    // my_logger->set_pattern("[%n] [%Y-%m-%d %H:%M:%S.%e] [%L] [%t]  %v"); // %l 是日志类型， %L是日志级别缩写
    my_logger->set_pattern("[%Y-%m-%d %H:%M:%S.%e] [%5!l] [%5!t]  %v"); //%5!l 长度5截断
    my_logger->set_level(spdlog::level::trace);
    spdlog::flush_every(std::chrono::seconds(1)); // 定期刷新日志缓冲区
    my_logger->flush_on(spdlog::level::trace); 
    spdlog::register_logger(my_logger); // 注册日志记录器


    /*初始化变量*/
    Eigen::MatrixXcd xAtFreq100, xAtFreq500, matB,rhs, xSolvewithMUMPSpp;
    Eigen::SparseMatrix<COMPLEX128_t, Eigen::ColMajor> Aupper, matK, matM, Adiag, Alower, Afull;
    std::string x100Path_mmap = "./SOLVER_TEST/x_atFreq_100.mtx",
                x500Path_mmap = "./SOLVER_TEST/x_atFreq_500.mtx",
                matBPath_mmap = "./SOLVER_TEST/matB.mtx",
                A_supperPath_mmap="./SOLVER_TEST/system_upper.spmtx",
                matKPath_mmap = "./SOLVER_TEST/matK.spmtx",
                matMPath_mmap = "./SOLVER_TEST/matM.spmtx";
    std::vector<double> frequencys = {100, 500};
    std::vector<COMPLEX128_t> omegas;
    for (auto freq : frequencys) {
        omegas.push_back(COMPLEX128_t{0.0, 2*piHere * freq});
    }

    std::chrono::time_point<std::chrono::system_clock> start, end;
    std::chrono::duration<double> elapsed_seconds;
    /*读取矩阵*/
    if (rank == root) {
        start = std::chrono::system_clock::now();
            if(!readMatrix(x100Path_mmap, xAtFreq100, true)) std::cerr << "Read failed!" << std::endl;
            if(!readMatrix(x500Path_mmap, xAtFreq500, true)) std::cerr << "Read failed!" << std::endl;
            if(!readMatrix(matBPath_mmap, matB, true)) std::cerr << "Read failed!" << std::endl;
        end = std::chrono::system_clock::now();
        elapsed_seconds = end-start;
        my_logger->info("读取完成稠密矩阵 rhs 和 x, 耗时: {:.3f} s", elapsed_seconds.count());
        my_logger->info("x.shape:({},{}), rhs.shape:({},{})", xAtFreq500.rows(), xAtFreq500.cols(), matB.rows(), matB.cols());

        start = std::chrono::system_clock::now();
            size_t file_size = getFileSize(A_supperPath_mmap);
            auto mmapSPmatrix = std::make_shared<mmapSparseMatrix<COMPLEX128_t>>(A_supperPath_mmap);/*创建 MMap 对象*/
            auto [spMatrix, spMatrix_isValid] = mmapSPmatrix->mmapMatrix();/*获取安全映射*/
            if(!spMatrix_isValid()) my_logger->error("mmapSPmatrix Aupper is not valid");
            Aupper = spMatrix;/*复制到RAM, 这一步超级耗时*/

            file_size += getFileSize(matKPath_mmap);
            mmapSPmatrix = std::make_shared<mmapSparseMatrix<COMPLEX128_t>>(matKPath_mmap);/*创建 MMap 对象*/
            auto [spMatrix1, spMatrix_isValid1] = mmapSPmatrix->mmapMatrix();/*获取安全映射*/
            if(!spMatrix_isValid1()) my_logger->error("mmapSPmatrix matK is not valid");
            matK = spMatrix1;/*复制到RAM, 这一步超级耗时*/

            file_size += getFileSize(matMPath_mmap);
            mmapSPmatrix = std::make_shared<mmapSparseMatrix<COMPLEX128_t>>(matMPath_mmap);/*创建 MMap 对象*/
            auto [spMatrix2, spMatrix_isValid2] = mmapSPmatrix->mmapMatrix();/*获取安全映射*/
            if(!spMatrix_isValid2()) my_logger->error("mmapSPmatrix matM is not valid");
            matM = spMatrix2;/*复制到RAM, 这一步超级耗时*/
        end = std::chrono::system_clock::now();
        elapsed_seconds = end-start;
        my_logger->info("finished read  spmatrix!!!, nnz:{}, fileSize:{}, timeCost: {:.3f} s, speed:{:.3f} MB/s", Aupper.nonZeros(), file_size, elapsed_seconds.count(), file_size / elapsed_seconds.count() / 1024 / 1024);

        /*验证 A@x = rhs*/
        rhs = -omegas[1]*matB;
        Alower = Aupper.transpose();
        Adiag = Aupper.diagonal().asDiagonal();
        Afull = Adiag + Alower + Aupper;
        
        my_logger->info("验证 A@x = rhs, (第一种AFull)相对误差: {:.6e}", (rhs - Afull * xAtFreq500).norm() / rhs.norm()); 
        Afull = matK + omegas[1]*matM;
        my_logger->info("验证 A@x = rhs, (第二种AFull)相对误差: {:.6e}", (rhs - Afull * xAtFreq500).norm() / rhs.norm());
    }    
    /*使用 MUMPSpp 求解线性方程组*/
#if false
    xSolvewithMUMPSpp = rhs;
    start = std::chrono::system_clock::now();
        solveWithMUMPSpp(Aupper, xSolvewithMUMPSpp, comm, root, my_logger);
    end = std::chrono::system_clock::now();
    elapsed_seconds = end-start;
    /*验证 A@x = rhs*/
    if (rank == root) {
        my_logger->info("MUMPS 求解,rank:{},完成,耗时: {:.3f} s", rank, elapsed_seconds.count());
        my_logger->info("验证 A@x = rhs, 相对误差: {:.6e}", (rhs - Afull*xSolvewithMUMPSpp).norm() / rhs.norm());
    }
#else
    if (rank == root) my_logger->info("测试中，直接跳过比较费时的 MUMPSpp 求解。");
#endif
    /*使用Krylov 方法求解*/
    Eigen::MatrixXcd RHS_MGS;
    Eigen::SparseMatrix<COMPLEX128_t, Eigen::ColMajor> outSPT;
    std::vector<Eigen::MatrixXcd> outSP_Vs;
    std::vector<Eigen::MatrixXcd> outTAs,outTBs;
    /*检查,  初始正交块（稠密矩阵），满足 V1^H * M * V1 = I*/
    if (rank == root) {
        my_logger->info("开始使用M_orthogonalize 对 B(不带-iw) 进行正交化");
        M_orthogonalize(RHS_MGS, matB, matM, my_logger);
        Eigen::MatrixXcd V0MV0 = RHS_MGS.transpose() * matM * RHS_MGS;
        my_logger->info("验证 M_orthogonalize 正确性, 相对误差: {:.6e}", (V0MV0 - Eigen::MatrixXd::Identity(V0MV0.cols(), V0MV0.cols())).norm());
    }
    int m=5;
    block_lanczos(matK, matM, RHS_MGS, outSP_Vs, outTAs, outTBs, m, std::complex<double>(0, 2.0*3.14159265358979323846*500.0), comm, root,  my_logger);
    
    
    if (rank == root) {
        int outCount=0;
        Eigen::MatrixXcd matV;
        matV.resize(outSP_Vs[0].rows(), outSP_Vs.size());
        for (int i = 0; i < outSP_Vs.size(); i++) {
            matV.col(i) = outSP_Vs[i];
        }
        COMPLEX128_t s = std::complex<double>(0, 2.0*3.14159265358979323846*500.0);
        int mp = matV.cols(), p = matB.cols(),n = matB.rows();
        Eigen::MatrixXcd Im= matV.transpose()*matM*matV;
        Eigen::MatrixXcd ZeroM= Eigen::MatrixXcd::Zero(p, p);
        std::vector<Eigen::MatrixXcd> outTBs_adjoint, RHSs;
        for (auto &tb : outTBs) outTBs_adjoint.push_back(tb.adjoint());
        RHSs.push_back(Im);
        for (int i = 1; i < m; i++) RHSs.push_back(ZeroM);
        std::vector<Eigen::MatrixXcd> Ym_blocks= solveBlockTridiagonal(outTBs, outTAs, outTBs_adjoint, RHSs);
        // X ≈ Vm * Ym
        Eigen::MatrixXcd X = Eigen::MatrixXcd::Zero(n, p);
        for (int j=0; j<m; ++j)
            X += outSP_Vs[j] * Ym_blocks[j];
        Eigen::MatrixXcd R = (matK + s*matM) * X + s*matB;
        Eigen::MatrixXcd Ytail = Ym_blocks.back();
        Eigen::MatrixXcd res = matM * outSP_Vs.back() * outTBs.back() * Ytail; // n×p
        double relRes = res.norm() / (std::abs(s)*matB.norm());
        my_logger->info("验证 A@x = rhs, 相对误差: {:.6e}", relRes);
        double relRes2 = R.norm() / (std::abs(s)*matB.norm());
        my_logger->info("验证 A@x = rhs, 相对误差: {:.6e}", relRes2);

    }

    if (rank==root) my_logger->info("rank:{},测试完成,退出程序!!!", rank);
    MPI_Finalize();
    return 0;
}