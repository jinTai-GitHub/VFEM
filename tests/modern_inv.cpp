#include <iostream>
#include <fstream>
#include <cassert>
#include <cmath>
#include "../src/Octree.cpp"
#include "../src/OctreeVFEMmpi.cpp"
#include "test_inversion.hpp"
#include "./data/geoFieldMod.h" //加载地形的多项式函数
#include "../src/SMWpp.h"
#include "../src/GeophysicsInversion.h"
#include "../src/PhysicsFDEM.h"

void gen_FWD_Grid(PhysicsFDEM& physics){
    OctreeVFEMmpi& octree = physics.octreeVFEM;
    double rangeXYZ[6]    = {-360, 360, -360, 360, -50, 50};//注意对称一下 funSource用到了
    double rangeObj001[6] = {-30, 30, -30, 30, 50, 100};
    double rangeObj002[6] = {-30, 30, -30, 30, 50, 100};
    double rangeSource[6] = {-320, 320, -320, 320, -100, 0};
 
    auto funGround = [&rangeXYZ](double x,double y,double z)->double{
        if (z>-5 && z<5) return -1.0;
        return 1.0;};
    auto funObj001 = [&rangeObj001](double x,double y,double z)->double{
        if(x>rangeObj001[0] && x<rangeObj001[1]  && y>rangeObj001[2]  && y<rangeObj001[3]  && z>rangeObj001[4]  && z<rangeObj001[5] ) return -1.0;
        return 1.0;};
    auto funObj002 = [&rangeObj002](double x,double y,double z)->double{
        if(x>rangeObj002[0] && x<rangeObj002[1]  && y>rangeObj002[2]  && y<rangeObj002[3]  && z>rangeObj002[4]  && z<rangeObj002[5] ) return -1.0;
        return 1.0;};
    auto funSource = [&rangeXYZ](double x,double y,double z)->double{
        if (z>-25 && z<-15) return -1.0;
        return 1.0;};
 
    octree.subdivideWithMetralFunc((uint64_t)7, (uint64_t)7, 0.01, rangeXYZ, 6, funGround);
    octree.subdivideWithMetralFunc((uint64_t)8, (uint64_t)8, 1e-6, rangeSource, 6, funSource);
    // octree.subdivideWithMetralFunc((uint64_t)9, (uint64_t)9, 0.1, rangeObj001, 6, funObj001);
    int innerDepth = 9;
    octree.subdivideWithMetralFunc((uint64_t)9,(uint64_t)9, 0.1, rangeObj002, 6, funObj002, innerDepth);

    int64_t maxDepth=20; int64_t minDepth=4;
    octree.subdivideByECcheck(1e-2, maxDepth, minDepth);
    octree.subdivideBalanced();
    auto funObj002_cellsEC = [&rangeObj001, &rangeObj002](double x,double y,double z)->double{
        if(x>rangeObj002[0] && x<rangeObj002[1]  && y>rangeObj002[2]  && y<rangeObj002[3]  && z>rangeObj002[4]  && z<rangeObj002[5]){
            return 0.1;
        }else if(x>rangeObj001[0] && x<rangeObj001[1]  && y>rangeObj001[2]  && y<rangeObj001[3]  && z>rangeObj001[4]  && z<rangeObj001[5])
        {   
            return 0.1;
        }else if(z>0){
            return 0.01;
        }else{
            return 0.01;
        }
    };
    octree.setMetrialWithFunc(funObj002_cellsEC); 
    octree.updateIndex();
}


void gen_INV_Grid(PhysicsFDEM& physics){
    OctreeVFEMmpi& octree = physics.octreeVFEM;
    // 注意对称一下 funSource用到了
    double rangeXYZ[6]    = {-360, 360, -360, 360, -50, 50};
    double rangeObj001[6] = {-30, 30, -30, 30, 50, 100};
    double rangeObj002[6] = {-50, 50, -50, 50,  0,  30};
    double rangeSource[6] = {-320, 320, -320, 320, -100, 0};

    auto funGround = [&rangeXYZ](double x,double y,double z) -> double {
        if (z>-5 && z<5) return -1.0;
        return 1.0;};
    auto funObj001 = [&rangeObj001](double x,double y,double z) -> double {
        if(x>rangeObj001[0] && x<rangeObj001[1] && y>rangeObj001[2] && y<rangeObj001[3] && z>rangeObj001[4] && z<rangeObj001[5]) return -1.0;
        return 1.0;};
    auto funObj002 = [&rangeObj002](double x,double y,double z) -> double {
        if(x>rangeObj002[0] && x<rangeObj002[1] && y>rangeObj002[2] && y<rangeObj002[3] && z>rangeObj002[4] && z<rangeObj002[5]) return -1.0;
        return 1.0;};
    auto funSource = [&rangeXYZ](double x,double y,double z) -> double {
        if (z>-25 && z<-15) return -1.0;
        return 1.0;};
    
    octree.subdivideWithMetralFunc((uint64_t)7,(uint64_t)7, 0.01, rangeXYZ, 6, funGround);
    octree.subdivideWithMetralFunc((uint64_t)8,(uint64_t)8, 1e-6, rangeSource, 6, funSource);
    // octree.subdivideWithMetralFunc((uint64_t)9,(uint64_t)9, 0.1, rangeObj001, 6, funObj001); 
    int innerDepth = 9;
    octree.subdivideWithMetralFunc((uint64_t)8,(uint64_t)8, 0.1, rangeObj002, 6, funObj002, innerDepth);

    int64_t maxDepth=20; int64_t minDepth=4;
    octree.subdivideByECcheck(1e-2, maxDepth, minDepth);
    octree.subdivideBalanced();
    auto funObj002_cellsEC = [&rangeObj001, &rangeObj002](double x,double y,double z)->double{
        if(x>rangeObj002[0] && x<rangeObj002[1]  && y>rangeObj002[2]  && y<rangeObj002[3]  && z>rangeObj002[4]  && z<rangeObj002[5]){
            return 0.1;
        }else if(z>0){
            return 0.01;
        }else{
            return 0.01;
        }
    };
    octree.setMetrialWithFunc(funObj002_cellsEC); 
    octree.updateIndex();
}


int main(int argc, char *argv[]){
    // 初始化 MPI
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    // 设置 MPI 错误处理程序为抛出异常
    MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI::ERRORS_THROW_EXCEPTIONS);

    //初始化log
    // 创建一个控制台输出目标 #include "spdlog/sinks/stdout_color_sinks.h"
    auto file_sink = std::make_shared<spdlog::sinks::basic_file_sink_mt>("logs/mpiOctree-log.log", true);
    // 创建一个控制台输出目标 #include "spdlog/sinks/stdout_color_sinks.h"
    auto console_sink = std::make_shared<spdlog::sinks::stdout_color_sink_mt>();
    // 创建一个日志记录器，将文件输出目标和控制台输出目标都传递给它
    auto my_logger = std::make_shared<spdlog::logger>(GLOBAL_LOGGER_JINTAI, spdlog::sinks_init_list{file_sink, console_sink});
    // my_logger->set_pattern("[%n] [%Y-%m-%d %H:%M:%S.%e] [%L] [%t]  %v"); // %l 是日志类型， %L是日志级别缩写
    //%5!l 长度5截断
    my_logger->set_pattern("[%Y-%m-%d %H:%M:%S.%e] [%5!l] [%t]  %v");

    if (rank==0){
        my_logger->info("================================================================");
        my_logger->info("==========               NEW MPI RUN               =============");
        my_logger->info("================================================================");
        my_logger->info("手动设置IE高斯积分点数? MANUAL_GAUSS_INTEGRAL_PTNUM: {}", MANUAL_GAUSS_INTEGRAL_PTNUM?MANUAL_GAUSS_INTEGRAL_PTNUM:false);
        my_logger->info("模型单元只设置非空气？ MODEL_IS_ONLY_NOT_AIR: {}", MODEL_IS_ONLY_NOT_AIR);
    }//end if (rank==0)

    //解析参数
    bool mpiDebug=false;
    bool runINV =false;//是否进行反演
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--inv") {
            runINV = true;
        } else if (std::string(argv[i]) == "--debug") {
            mpiDebug = true;
        }
    }
    if(mpiDebug) {
        Sleep(30000);//等30秒,等待全部节点连接到debugger
    }

    //Grid and Physics
    double halfXYZ = 1.0*std::pow(2,10);
    vec3 halfSize(halfXYZ, halfXYZ, halfXYZ);
    vec3 center(0., 0., 0.);
    int64_t maxDepth=20;//6
    int64_t minDepth=4;
    PhysicsFDEM physics(center, 1e-6, halfSize, maxDepth, minDepth);
    physics.octreeVFEM.logger = spdlog::get(GLOBAL_LOGGER_JINTAI);
    physics.set_logger(spdlog::get(GLOBAL_LOGGER_JINTAI));
    
    //init_Grid
    char* outGrid = "./outs/testOctree.vtk";
    if (runINV){
        makeOctree_obj002_homogenious_inv(physics);
    }else{
        makeOctree_obj002_homogenious(physics);
    }
    if (rank == 0) { // output octree
        physics.octreeVFEM.toVTKFile(outGrid);
        physics.log(spdlog::level::info, "outGrid is:{}", outGrid);
    }

    if (rank == 0) {
        my_logger->info("================================================================");
        my_logger->info("==========               QUEST START               =============");
        my_logger->info("================================================================");
        my_logger->info("执行反演？ runINV: {}", runINV);
        test_Obj001_multiPtMPI_hostProcess_inversion(octree, runINV);
    }else{
        while (1){// 其他进程接收任务
            int task;
            MPI_Status status;
            int root = 0;
            int tagIcan = 0;
            //等待任务
            MPI_Bcast(&task, 1, MPI_INT, root, MPI_COMM_WORLD);
            if (task == 1 || task==2) {//run 并行任务
                octree.runPredictionParallel(true, task==2);
            }else if (task == -1) {//终止
                break;
            }else if (task == 3) {//同步仿真源和位置参数
                octree.gatherSimulationInfo();
            }else if (task == 4) {//同步模型参数
                octree.gatherModelInfo();
            }else if (task == -11 || task == -10) {//反演协同//-10对称矩阵，-11非对称矩阵
                NewtonInvOnce_MPI_local(task==-10);
            }else if (task == SMWSOLVER::MPI_TASK_SOLVE_SYM || task == SMWSOLVER::MPI_TASK_SOLVE_NOTSYM) { //反演协同// 对称矩阵，非对称矩阵
                SMWSOLVER::ShermanMorrisonWooduryInvOnceLocal(MPI_COMM_WORLD);
            }else if (task>= SMWpp::MPI_TASK_SHIFT && task < SMWpp::MPI_TASK_SHIFT + SMWpp::MPI_TASK_TYPE_NUM) { //反演协同// 对称矩阵，非对称矩阵
                SMWpp::dispatch_by_concept(task-static_cast<int>(SMWpp::MPI_TASK_SHIFT), MPI_COMM_WORLD);
            }else{
                continue;
            }//end if

        }//end while (1)
    }//endif

    if (rank == 0) {//终止其他节点的循环
        int tagForThem =0;
        int task = -1;
        MPI_Bcast(&task, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }
    
    MPI_Finalize();
    return 0;
}