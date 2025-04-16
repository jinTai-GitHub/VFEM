#include <iostream>
#include <fstream>
#include <cassert>
#include <cmath>
// #include "../src/Octree.cpp"
// #include "../src/OctreeVFEMmpi.cpp"
// #include "test_inversion.hpp"
#include "../src/include/libSolverMUMPS/MUMPSpp.h"
#include "../src/base.h"

bool testSolver(){
    static std::shared_ptr<spdlog::logger> _logger = spdlog::get(GLOBAL_LOGGER_JINTAI);
    int rank,size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    Eigen::SparseMatrix<double> spMat(10, 10);
    spMat.reserve(Eigen::VectorXi::Constant(10, 2)); // 每行预分配2个非零元素
    double valueA= -55.9017, valueB = 130.902, valueC = 186.803;
    double value_AA = -1, value_BB = 1, value_CC = 2;

    spMat.coeffRef(0, 0) = value_BB;
    spMat.coeffRef(9, 9) = value_BB;
    spMat.coeffRef(1, 1) = value_CC;
    spMat.coeffRef(2, 2) = value_CC;
    spMat.coeffRef(3, 3) = value_CC;
    spMat.coeffRef(4, 4) = value_CC;
    spMat.coeffRef(5, 5) = value_CC;
    spMat.coeffRef(6, 6) = value_CC;
    spMat.coeffRef(7, 7) = value_CC;
    spMat.coeffRef(8, 8) = value_CC;
    
    spMat.coeffRef(0, 1) = value_AA;
    spMat.coeffRef(1, 2) = value_AA;
    spMat.coeffRef(2, 3) = value_AA;
    spMat.coeffRef(3, 4) = value_AA;
    spMat.coeffRef(4, 5) = value_AA;
    spMat.coeffRef(5, 6) = value_AA;
    spMat.coeffRef(6, 7) = value_AA;
    spMat.coeffRef(7, 8) = value_AA;
    spMat.coeffRef(8, 9) = value_AA;

    Eigen::SparseMatrix<double> spMat2(10, 10);
    // spMat2 = spMat.transpose();
    // spMat2 += spMat;
    spMat2 = spMat;
    Eigen::VectorXd b(10), x(10);
    b << valueA, valueB, valueC, valueC, valueC, valueC, valueC, valueC, valueC, valueC;
    if (rank==0) _logger->info("Eigen LU...");
    Eigen::SparseLU<Eigen::SparseMatrix<double>, Eigen::COLAMDOrdering<int> >   solver;
    solver.analyzePattern(spMat2); 
    solver.factorize(spMat2); 
    x = solver.solve(b);
    if (rank==0) _logger->info("Eigen LU finished...");
    MUMPSpp::ParallelMumpsSolver<double> mumpsSolver(MPI_COMM_WORLD, 0, 1); //创建求解器实例//全部的processor都需要创建
    mumpsSolver.set_logger(_logger);
    if (rank==0){
        _logger->info("testSolver...");
        std::cout<<spMat2<<std::endl;
        mumpsSolver.setMatrix(spMat2);
        mumpsSolver.setRhs(Eigen::Map<Eigen::MatrixXd>(b.data(), b.size(), 1));
        mumpsSolver.analyzeAndFactorize();//step 01 // eq01 eq02
        mumpsSolver.solve();//step 03 // eq03
        _logger->info("testSolver... finished");
        std::cout<<x.transpose()<<std::endl;
        std::cout<<b.transpose()<<std::endl;    
    }else{
        mumpsSolver.analyzeAndFactorize();//step 01 // eq01 eq02
        mumpsSolver.solve(); //step 03 // eq03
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