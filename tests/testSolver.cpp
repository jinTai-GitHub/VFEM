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
    // MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI::ERRORS_THROW_EXCEPTIONS);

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
    std::filesystem::path tmpdir = "E:\\code_jintai\\VFEM\\tests\\mumps_ooc_tmpdir";
    std::string tempdir_str = tmpdir.string();

    for(int i=0;i<2;i++){
        
        MUMPSpp::ParallelMumpsSolver<double> mumpsPPSolver(comm); //MPi并行求解器,同时初始化
        mumpsPPSolver.set_logger(my_logger);

        if(i==0){
            if(rank==0){
                std::cout<<"b   = "<<b.transpose()<<std::endl;
                mumpsPPSolver.setMatrix(A_upper);
                mumpsPPSolver.setRhs(Eigen::Map<MUMPSpp::ParallelMumpsSolver<double>::EigenDenseMatrix>(b.data(), b.size(), 1));
                mumpsPPSolver.analyzeAndFactorize();
                mumpsPPSolver.saveState(tempdir_str, "testSolver_cpp22");
                mumpsPPSolver.solve();
                std::cout<<"MUMPSpp solver test"<<std::endl;
                std::cout<<"x   = "<<b.transpose()<<std::endl;
                std::cout<<"b   = "<<(A*b).transpose()<<std::endl;
                std::cout<<"A*x = "<<(A*x).transpose()<<std::endl;
            }else{
                mumpsPPSolver.analyzeAndFactorize();
                mumpsPPSolver.saveState(tmpdir.string(), "testSolver_cpp22");
                mumpsPPSolver.solve();
            }
        }else{
            b = 2.0*A*x;
            mumpsPPSolver.restoreState(tempdir_str, "testSolver_cpp22");
            if(rank==0){
                // mumpsPPSolver.setMatrix(A_upper);
                mumpsPPSolver.setRhs(Eigen::Map<MUMPSpp::ParallelMumpsSolver<double>::EigenDenseMatrix>(b.data(), b.size(), 1));
                // mumpsPPSolver.analyzeAndFactorize();
                mumpsPPSolver.solve();
                std::cout<<"MUMPSpp restore test"<<std::endl;
                std::cout<<"x   = "<<b.transpose()<<std::endl;
            }else{
                // mumpsPPSolver.analyzeAndFactorize();
                mumpsPPSolver.solve();
            }
            // mumpsPPSolver.removeState();
        }//end if i==0
    }//end i
    MPI_Finalize();
    return 0;
}