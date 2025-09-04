#include <iostream>
#include <fstream>
#include <cassert>
#include <cmath>
#include "../src/Octree.cpp"
#include "../src/OctreeVFEMmpi.cpp"
#include "../src/SMWpp.h"
#include "../src/GeophysicsInversion.h"
#include "../src/PhysicsFDEM.h"
#include <cstdlib> // 包含exit函数所需的头文件

double airConductivity = 1e-6; // S/m


void genReces(Eigen::MatrixXd& locs){
    // 生成接收点位置
    int nPtx = 5, nPty = 5;
    double dx = 10.0, dy=10.0;
    locs.resize(3, nPtx*nPty);
    locs.setZero();
    for (int i = 0; i < nPtx; ++i) {
        for (int j = 0; j < nPty; ++j) {
            locs(0, i*nPty+j) = -20 + i*dx + 0.01;
            locs(1, i*nPty+j) = -20 + j*dy + 0.01;
            locs(2, i*nPty+j) = -10;
        }
    }
    return;
}


template <GeophysicsInversion::InversionScalar Scalar>
void set_FWD_Grid(std::shared_ptr<PhysicsFDEM<Scalar>> physics){
    OctreeVFEMmpi& octree = physics->octreeVFEM;
    Eigen::VectorXd bbox_terine(6), bbox_anomalies(6);
    bbox_terine << -800, 800, -800, 800, -10, 10;/*地面剖分细一些*/
    bbox_anomalies<< -300, 300, -300, 300, 0, 300;/*地下一个区域剖分细一些，方便计算出响应*/

    auto funGround = [&bbox_terine](double x,double y,double z)->double{
        if (z>-5 && z<5) return -1.0;
        return 1.0;};
    auto fun_anomalies = [&bbox_anomalies](double x,double y,double z)->double{
        if (x>bbox_anomalies[0] && x<bbox_anomalies[1]  
            && y>bbox_anomalies[2]  && y<bbox_anomalies[3]  
            && z>bbox_anomalies[4]  && z<bbox_anomalies[5]){
            return -1.0;}
        return 1.0;};
    auto fun_meterial = [&bbox_terine, &bbox_anomalies](double x,double y,double z)->double{
        if (z>0) return 0.01;
        return airConductivity;};


    int innerDepth = 8;
    octree.subdivideWithMetralFunc((uint64_t)8, (uint64_t)8, 0.01, bbox_terine.data(), bbox_terine.size(), funGround, innerDepth);
    octree.subdivideWithMetralFunc((uint64_t)8, (uint64_t)8, 0.01, bbox_anomalies.data(), bbox_anomalies.size(), fun_anomalies, 8);

    Eigen::MatrixXd locs, midPts;
    genReces(midPts);
    locs.resize(3, midPts.cols());
    locs(0, Eigen::all).setConstant(5.0);
    locs = locs + midPts;
    int recePtsDepth = 11;
    octree.subdividePoints(locs.data(), locs.cols(), recePtsDepth); //剖分接收点

    int64_t maxDepth=20; int64_t minDepth=4;
    octree.subdivideByECcheck(1e-2, maxDepth, minDepth);
    octree.subdivideBalanced();
    octree.setMetrialWithFunc(fun_meterial);/*定义全部单元的材料属性*/
    octree.updateIndex();/*更新棱边编号等信息*/
}

template <GeophysicsInversion::InversionScalar Scalar>
void set_source_state(std::shared_ptr<PhysicsFDEM<Scalar>> physics){
    OctreeVFEMmpi& octree = physics->octreeVFEM;
    Eigen::MatrixXd midPts;
    genReces(midPts);
    int nPt = midPts.cols();
    Eigen::MatrixXd multiSource_Loc(3,nPt), multiSource_Dir(3,nPt), multiTarget_Loc(3,nPt), multiTarget_Dir(3,nPt);
    Eigen::MatrixXi multiSource_IsMagDipole(1,nPt);

    multiSource_Loc.setZero();
    multiSource_Dir.setZero();
    multiTarget_Loc.setZero();
    multiTarget_Dir.setZero();
    multiSource_Loc(0, Eigen::all).setConstant(-5.0);
    multiTarget_Loc(0, Eigen::all).setConstant(5.0);
    multiSource_Loc = multiSource_Loc + midPts;
    multiTarget_Loc = multiTarget_Loc + midPts;
    multiSource_Dir(2, Eigen::all).setConstant(1.0);
    multiTarget_Dir(2, Eigen::all).setConstant(1.0);
    multiSource_IsMagDipole(0, Eigen::all).setConstant(1.0); //设置为磁偶极子

    /*freqs infomation*/
    uint64_t nFreqs = 1;
    Eigen::VectorXd multi_momentForEachSource(nFreqs), multi_freqsForEachSource(nFreqs);
    multi_momentForEachSource.setOnes();
    multi_freqsForEachSource<< 1000.0; //设置频率

    /*set source and target infomation*/
    octree.setMultiPointInfo(Eigen::Map<Eigen::MatrixXd> (multiSource_Loc.data(), 3, nPt),
                        Eigen::Map<Eigen::MatrixXd> (multiSource_Dir.data(), 3, nPt),
                        Eigen::Map<Eigen::MatrixXd> (multiTarget_Loc.data(), 3, nPt),
                        Eigen::Map<Eigen::MatrixXd> (multiTarget_Dir.data(), 3, nPt),
                        Eigen::Map<Eigen::MatrixXi> (multiSource_IsMagDipole.data(), 1, nPt));
    octree.setInfoForEachSource(Eigen::Map<Eigen::MatrixXd> (multi_momentForEachSource.data(), 1, nFreqs),
                            Eigen::Map<Eigen::MatrixXd> (multi_freqsForEachSource.data(), 1, nFreqs));
    /*设置计算中空气电导率*/
    octree.setBackgroundEC_Green(airConductivity);
    /*设置积分方程积分区域，x_min, x_max, y_min, y_max, z_min, z_max*/
    octree.setIntegralRangeForMultiPoint(-600, 600, -600, 600, 0, 600);
}

int main(int argc, char *argv[]){
    // 初始化 MPI
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    //初始化log
    // 创建一个控制台输出目标 #include "spdlog/sinks/stdout_color_sinks.h"
    auto file_sink = std::make_shared<spdlog::sinks::basic_file_sink_mt>("logs/mpiOctree-log.log", true);
    // 创建一个控制台输出目标 #include "spdlog/sinks/stdout_color_sinks.h"
    auto console_sink = std::make_shared<spdlog::sinks::stdout_color_sink_mt>();
    // 创建一个日志记录器，将文件输出目标和控制台输出目标都传递给它
    auto my_logger = std::make_shared<spdlog::logger>(GLOBAL_LOGGER_JINTAI, spdlog::sinks_init_list{file_sink, console_sink});
    // my_logger->set_pattern("[%n] [%Y-%m-%d %H:%M:%S.%e] [%L] [%t]  %v"); // %l 是日志类型， %L是日志级别缩写
    my_logger->set_pattern("[%Y-%m-%d %H:%M:%S.%e] [%5!l] [%6t]  %v"); //%5!l 长度5截断
    my_logger->set_level(spdlog::level::trace);
    spdlog::flush_every(std::chrono::seconds(1)); // 定期刷新日志缓冲区
    my_logger->flush_on(spdlog::level::trace); 
    spdlog::register_logger(my_logger); // 注册日志记录器

    // 设置 MPI 错误处理程序为抛出异常(C绑定，任何mpi实现都支持，CXX实现已经被弃用)
    int mpi_err = MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN);
    if (mpi_err != MPI_SUCCESS) {
        my_logger->error("Failed to set MPI error handler: {}!=MPI_SUCCESS:{}", mpi_err, MPI_SUCCESS);
        // 考虑更优雅的错误处理，如抛出异常或退出
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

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
    double halfXYZ = 2.0*std::pow(2,10);
    vec3 halfSize(halfXYZ, halfXYZ, halfXYZ);
    vec3 center(0., 0., 0.);
    int64_t maxDepth=20;//6
    int64_t minDepth=4;

    auto physicsPtr = std::make_shared<PhysicsFDEM<double>>(center, 1e-6, halfSize, maxDepth, minDepth);
    physicsPtr->set_logger(spdlog::get(GLOBAL_LOGGER_JINTAI));
    physicsPtr->octreeVFEM.logger = spdlog::get(GLOBAL_LOGGER_JINTAI);
    physicsPtr->setWorkType(0);//设置工作模式，0：AEM，1：WFEM

    //init_Grid
    std::string save_mmap_dir = "./tempData";
    std::string save_mmap_prefix = "mmap_files";
    std::string outGridFile = "./outs/AEM/AEM_validity_Octree.vtk";
    std::string saveObsDataPath = "./outs/AEM/AEM_validity.csv";
    std::string invVtkFile = "./outs/AEM/AEM_validity_Octree_inv.vtk";
    std::string reConsDataFile ="./outs/AEM/reConstructedData/AEM_validity_reconData.csv";

    if (runINV){
        if (rank==0) physicsPtr->log(spdlog::level::info, "set_INV_Grid...");
        set_FWD_Grid(physicsPtr);
    }else{      
        if (rank==0) physicsPtr->log(spdlog::level::info, "set_FWD_Grid...");
        set_FWD_Grid(physicsPtr);
    }

    double mayMods[6] = {-300, 300, -300, 300, 50, 200};
    auto isCellModel = [&mayMods](double x, double y, double z) -> bool {
        if(x>mayMods[0] && x<mayMods[1] && y>mayMods[2] && y<mayMods[3] && z>mayMods[4] && z<mayMods[5]) return true;
        return false;
    };
    if (rank==0) physicsPtr->octreeVFEM.logger->info("updateMaterialsMatrix, 设置背景模型参数");//测点信息同步到全部节点
    physicsPtr->octreeVFEM.updateMaterialsFromCells(isCellModel);//设置模型参数矢量
    if (rank==0) physicsPtr->octreeVFEM.logger->info("updateMaterialsFromCells: update model size: {}", physicsPtr->octreeVFEM.modelSize);

    if (rank == 0) { // output octree
        physicsPtr->octreeVFEM.toVTKFile(outGridFile.c_str());
        physicsPtr->log(spdlog::level::info, "outGrid to:{}", outGridFile);
    }

    if (rank == 0 ) {//生成数据
        physicsPtr->octreeVFEM.logger->info("========================================");
        physicsPtr->octreeVFEM.logger->info("==========!!!   Forward   !!!===========");
        physicsPtr->octreeVFEM.logger->info("========================================");
        physicsPtr->octreeVFEM.logger->info("setTotalSource_obj001_inversion");//手动设置信息
        set_source_state(physicsPtr);
        physicsPtr->octreeVFEM.logger->info("gatherSimulationInfo");//测点信息同步到全部节点
        physicsPtr->octreeVFEM.gatherSimulationInfo();
        physicsPtr->octreeVFEM.gatherModelInfo();
        physicsPtr->octreeVFEM.logger->info("runPredictionParallel");
        bool IsSymmetric =true; //是否对称
        
        std::string saveJacobi_E = "./outs/AEM/jacobi_E_planA.bin";
        std::string saveJacobi_L = "./outs/AEM/jacobi_L_planA.bin";
        std::string saveJacobi_E1 = "./outs/AEM/jacobi_E_planB.bin";
        std::string saveJacobi_L1 = "./outs/AEM/jacobi_L_planB.bin";
        size_t rows, cols;
        physicsPtr->octreeVFEM.simulation_AEM(MPI_COMM_WORLD, save_mmap_dir, save_mmap_prefix); //正演
        // physicsPtr->octreeVFEM.genJacobi_AEM(MPI_COMM_WORLD, save_mmap_dir, save_mmap_prefix); //正演
        // rows = physicsPtr->octreeVFEM.matJacobi_E.rows();
        // cols = physicsPtr->octreeVFEM.matJacobi_E.cols();
        // writeMatrix(saveJacobi_E, physicsPtr->octreeVFEM.matJacobi_E.data(), rows, cols, true);
        // writeMatrix(saveJacobi_L, physicsPtr->octreeVFEM.matJacobi_L.data(), rows, cols, true);
        // physicsPtr->octreeVFEM.runPredictionParallel(IsSymmetric, true);
        // rows = physicsPtr->octreeVFEM.matJacobi_E.rows();
        // cols = physicsPtr->octreeVFEM.matJacobi_E.cols();
        // writeMatrix(saveJacobi_E1, physicsPtr->octreeVFEM.matJacobi_E.data(), rows, cols, true);
        // writeMatrix(saveJacobi_L1, physicsPtr->octreeVFEM.matJacobi_L.data(), rows, cols, true);
        // physicsPtr->octreeVFEM.runPredictionParallel(IsSymmetric, true);
        physicsPtr->octreeVFEM.saveObsData(saveObsDataPath);
    }else{
        while (1){// 其他进程接收任务
            int task;
            MPI_Status status;
            int root = 0;
            int tagIcan = 0;
            //等待任务
            MPI_Bcast(&task, 1, MPI_INT, root, MPI_COMM_WORLD);
            if (rank == 1) my_logger->info("rank {} receive task: {}",rank, task);//输出接受到哪个任务
            
            if (task == 1 || task==2) {//run 并行任务
                physicsPtr->octreeVFEM.runPredictionParallel(true, task==2);
            }else if (task == -1) {//终止
                break;
            }else if (task == 3) {//同步仿真源和位置参数
                physicsPtr->octreeVFEM.gatherSimulationInfo();
            }else if (task == 4) {//同步模型参数
                physicsPtr->octreeVFEM.gatherModelInfo();
            }else if (task>= SMWpp::MPI_TASK_SHIFT && task < SMWpp::MPI_TASK_SHIFT + SMWpp::MPI_TASK_TYPE_NUM) { //反演协同// 对称矩阵，非对称矩阵
                SMWpp::dispatch_by_concept(task-static_cast<int>(SMWpp::MPI_TASK_SHIFT), MPI_COMM_WORLD);
            }else if(task==2025062901){//正演
                physicsPtr->octreeVFEM.simulation_AEM(MPI_COMM_WORLD, save_mmap_dir, save_mmap_prefix); //正演
            }else if(task==2025062902){
                physicsPtr->octreeVFEM.genJacobi_AEM(MPI_COMM_WORLD, save_mmap_dir, save_mmap_prefix); //正演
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