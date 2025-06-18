#include "../src/MUMPSpp.h"
#include <Eigen/Dense>
#include <iostream>
#include <fstream>
int main(int argc, char *argv[]){
    int rank,size;
    MPI_Comm comm = MPI_COMM_WORLD;
    MPI_Init(&argc,&argv);
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&size);
    MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI::ERRORS_THROW_EXCEPTIONS);

    std::string GLOBAL_LOGGER_JINTAI = "testSolver_cpp";
    auto console_sink = std::make_shared<spdlog::sinks::stdout_color_sink_mt>();
    auto my_logger = std::make_shared<spdlog::logger>(GLOBAL_LOGGER_JINTAI, spdlog::sinks_init_list{console_sink});
    my_logger->set_pattern("[%Y-%m-%d %H:%M:%S.%e] [%5!l] [%5!t]  %v"); //%5!l 长度5截断
    my_logger->set_level(spdlog::level::trace);
    spdlog::flush_every(std::chrono::seconds(1)); // 定期刷新日志缓冲区
    my_logger->flush_on(spdlog::level::trace); 
    spdlog::register_logger(my_logger); // 注册日志记录器
    
    int matSize = 3;
    Eigen::MatrixXd A(3,3);
    A << 1,3,4,
        3,5,7,
        4,7,9;
    Eigen::VectorXd x(3);
    x << 1,2,3;
    Eigen::VectorXd b = A*x;
    Eigen::MatrixXd A_upper = A.triangularView<Eigen::Upper>();
    std::filesystem::path tmpdir = "E:\\code_jintai\\VFEM\\tests\\mumps_ooc_tmpdir\\freqIndice_0";
    std::string tempdir_str = tmpdir.string();
    MUMPSpp::ParallelMumpsSolver<std::complex<double>> mumpsPPSolver(comm); //MPi并行求解器,同时初始化
    mumpsPPSolver.set_logger(my_logger);

    // Eigen::MatrixXd b_mat = Eigen::MatrixXd::Random(3,3);
    // Eigen::SparseMatrix<double> b_sp= b_mat.sparseView();
    // if(rank==0){
    //     mumpsPPSolver.setMatrix(A_upper);
    //     mumpsPPSolver.setSpRhs(b_sp, Eigen::Map<MUMPSpp::ParallelMumpsSolver<double>::EigenDenseMatrix>(b_mat.data(), 3, 3));
    //     mumpsPPSolver.analyzeAndFactorize();
    //     mumpsPPSolver.solve();
    //     std::cout<<"finished.."<<std::endl;
    // }else{
    //     mumpsPPSolver.analyzeAndFactorize();
    //     mumpsPPSolver.solve();
    // }
    int colsNum=2;
    Eigen::SparseMatrix<std::complex<double>> b_sp(285103,colsNum);
    Eigen::MatrixXcd b_sp_vec= Eigen::MatrixXcd::Random(285103,colsNum);
    b_sp = b_sp_vec.sparseView();
    mumpsPPSolver.restoreState(tempdir_str, "csave_restore");

    if (rank == 0){
        mumpsPPSolver.setSpRhs(b_sp, Eigen::Map<MUMPSpp::ParallelMumpsSolver<std::complex<double>>::EigenDenseMatrix>(b_sp_vec.data(), 285103, colsNum));
        /*稀疏输入, 稠密输出*/
        mumpsPPSolver.solve();
        std::cout<<"finished.."<<std::endl;
    }else{
        mumpsPPSolver.solve();
    }
    
    return 0;
}