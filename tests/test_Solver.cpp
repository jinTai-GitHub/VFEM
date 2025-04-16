#include <iostream>
#include <fstream>
#include <cassert>
#include <cmath>
#include "../src/Octree.cpp"
#include "../src/OctreeVFEMmpi.cpp"
#include "test_inversion.hpp"

bool testSolver(){
    static std::shared_ptr<spdlog::logger> _logger = spdlog::get(GLOBAL_LOGGER_JINTAI);
    
    int rank,size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    Eigen::SparseMatrix<COMPLEX128_t> spMat(10, 10);
    spMat.reserve(Eigen::VectorXi::Constant(10, 2)); // 每行预分配2个非零元素
    spMat.coeffRef(0, 0) = 130.902;
    spMat.coeffRef(1, 1) = 186.803;
    spMat.coeffRef(2, 2) = 186.803;
    spMat.coeffRef(3, 3) = 186.803;
    spMat.coeffRef(4, 4) = 186.803;
    spMat.coeffRef(5, 5) = 186.803;
    spMat.coeffRef(6, 6) = 186.803;
    spMat.coeffRef(7, 7) = 186.803;
    spMat.coeffRef(8, 8) = 186.803;
    spMat.coeffRef(9, 9) = 130.902;
    spMat.coeffRef(0, 1) = 55.9017;
    spMat.coeffRef(1, 2) = 55.9017;
    spMat.coeffRef(2, 3) = 55.9017;
    spMat.coeffRef(3, 4) = 55.9017;
    spMat.coeffRef(4, 5) = 55.9017;
    spMat.coeffRef(5, 6) = 55.9017;
    spMat.coeffRef(6, 7) = 55.9017;
    spMat.coeffRef(7, 8) = 55.9017;
    spMat.coeffRef(8, 9) = 55.9017;


    MUMPSEigenSolver mumpsSolver(MPI_COMM_WORLD, true);//创建求解器实例//全部的processor都需要创建
    if (rank==0){
        _logger->info("testSolver...");
        mumpsSolver.sparseMatrix = spMat.triangularView<Eigen::Upper>();
        mumpsSolver.analysisAndFactorization();//step 01 // eq01 eq02
        _logger->info("testSolver... finished");
    }else{
        mumpsSolver.analysisAndFactorization();//step 01 // eq01 eq02
    }
    
    return true;
}

int main(int argc, char* argv[]) {
    // Initialize MPI
    //===============================================================
    // spd logger 创建一个文件输出目标 #include "spdlog/sinks/basic_file_sink.h"
    auto file_sink = std::make_shared<spdlog::sinks::basic_file_sink_mt>("logs/mpiOctree-log.log", true);
    // 创建一个控制台输出目标 #include "spdlog/sinks/stdout_color_sinks.h"
    auto console_sink = std::make_shared<spdlog::sinks::stdout_color_sink_mt>();
    // 创建一个日志记录器，将文件输出目标和控制台输出目标都传递给它
    auto my_logger = std::make_shared<spdlog::logger>(GLOBAL_LOGGER_JINTAI, spdlog::sinks_init_list{file_sink, console_sink});
    // my_logger->set_pattern("[%n] [%Y-%m-%d %H:%M:%S.%e] [%L] [%t]  %v"); // %l 是日志类型， %L是日志级别缩写
    my_logger->set_pattern("[%Y-%m-%d %H:%M:%S.%e] [%5!l] [%t]  %v"); //%5!l 长度5截断
    my_logger->set_level(spdlog::level::trace);
    spdlog::flush_every(std::chrono::seconds(1)); // 定期刷新日志缓冲区
    my_logger->flush_on(spdlog::level::trace); 
    spdlog::register_logger(my_logger);
    //===============================================================
    //MPI INFO
    int rank, size;
    MPI_Init(NULL, NULL);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    // 设置 MPI 错误处理程序为抛出异常
    MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI::ERRORS_THROW_EXCEPTIONS);

    testSolver();
}