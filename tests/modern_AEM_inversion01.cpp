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

void genReces(Eigen::MatrixXd& locs){
    // 生成接收点位置
    int nPtx = 21, nPty = 21;
    double dx = 30.0, dy=30.0;
    locs.resize(3, nPtx*nPty);
    locs.setZero();
    for (int i = 0; i < nPtx; ++i) {
        for (int j = 0; j < nPty; ++j) {
            locs(0, i*nPty+j) = -300 + i*dx;
            locs(1, i*nPty+j) = -300 + j*dy;
            locs(2, i*nPty+j) = -20;
        }
    }
    return;
}


template <GeophysicsInversion::InversionScalar Scalar>
void set_FWD_Grid(std::shared_ptr<PhysicsFDEM<Scalar>> physics){
    OctreeVFEMmpi& octree = physics->octreeVFEM;
    double rangeXYZ[6]    = {-360, 360, -360, 360, -50, 50};//注意对称一下 funSource用到了
    double rangeObj001[6] = {-50, 0, -50, 50, 50, 100};
    double rangeObj002[6] = {-50, 50, -50, 50, 50, 100};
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
 
    octree.subdivideWithMetralFunc((uint64_t)8, (uint64_t)8, 0.01, rangeXYZ, 6, funGround);
    // octree.subdivideWithMetralFunc((uint64_t)8, (uint64_t)8, 1e-6, rangeSource, 6, funSource);
    // octree.subdivideWithMetralFunc((uint64_t)9, (uint64_t)9, 0.1, rangeObj001, 6, funObj001);
    int innerDepth = 9;
    octree.subdivideWithMetralFunc((uint64_t)9,(uint64_t)9, 0.1, rangeObj002, 6, funObj002, innerDepth);

    Eigen::MatrixXd locs;
    genReces(locs);
    int recePtsDepth = 10;
    octree.subdividePoints(locs.data(), locs.cols(), recePtsDepth); //剖分接收点

    int64_t maxDepth=20; int64_t minDepth=4;
    octree.subdivideByECcheck(1e-2, maxDepth, minDepth);
    octree.subdivideBalanced();
    auto funObj002_cellsEC = [&rangeObj001, &rangeObj002](double x,double y,double z)->double{
        if(x>rangeObj001[0] && x<rangeObj001[1]  && y>rangeObj001[2]  && y<rangeObj001[3]  && z>rangeObj001[4]  && z<rangeObj001[5]){   
            return 0.1;
        }else if(x>rangeObj002[0] && x<rangeObj002[1]  && y>rangeObj002[2]  && y<rangeObj002[3]  && z>rangeObj002[4]  && z<rangeObj002[5]){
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

template <GeophysicsInversion::InversionScalar Scalar>
void set_INV_Grid(std::shared_ptr<PhysicsFDEM<Scalar>> physics){
    OctreeVFEMmpi& octree = physics->octreeVFEM;
    // 注意对称一下 funSource用到了
    double rangeXYZ[6]    = {-360, 360, -360, 360, -50, 50};
    double rangeObj001[6] = {-30, 30, -30, 30, 50, 100};
    double rangeObj002[6] = {-100, 100, -100, 100,  0,  150};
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
    
    octree.subdivideWithMetralFunc((uint64_t)8, (uint64_t)8, 0.01, rangeXYZ, 6, funGround);
    int innerDepth = 7;
    octree.subdivideWithMetralFunc((uint64_t)8,(uint64_t)8, 0.1, rangeObj002, 6, funObj002, innerDepth);

    Eigen::MatrixXd locs;
    genReces(locs);
    int recePtsDepth = 7;
    octree.subdividePoints(locs.data(), locs.cols(), recePtsDepth); //剖分接收点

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

template <GeophysicsInversion::InversionScalar Scalar>
void set_source_state(std::shared_ptr<PhysicsFDEM<Scalar>> physics){
    OctreeVFEMmpi& octree = physics->octreeVFEM;
    uint64_t nPt = 1;
    uint64_t nFreqs = 1;
    bool runLoop = true;
    bool Freq_More = true;
    if (runLoop) nPt=21*21;
    if (Freq_More) nFreqs=3;
       
    double *multiSource_Loc = new double[3*nPt]{0.0};
    double *multiSource_Dir = new double[3*nPt]{0.0};
    double *multiTarget_Loc = new double[3*nPt]{0.0};
    double *multiTarget_Dir = new double[3*nPt]{0.0};
    int *multiSource_IsMagDipole = new int[nPt]{1};

    double x,y;
    for(uint64_t i=0; i<nPt; i++){
        y = ((int)(i/21))*30-300;
        x = ((int)(i%21))*30-300;

        multiSource_Loc[3*i+0] = 0.0;//x
        multiSource_Loc[3*i+1] = 0.0;//y
        multiSource_Loc[3*i+2] = -20.0;//z
        if (runLoop) multiSource_Loc[3*i+0] = x;//x
        if (runLoop) multiSource_Loc[3*i+1] = y;//y


        multiSource_Dir[3*i+0] = 0.0;//x
        multiSource_Dir[3*i+1] = 0.0;//y
        multiSource_Dir[3*i+2] = 1.0;//z

        multiTarget_Loc[3*i+0] = 10.0;//x
        multiTarget_Loc[3*i+1] = 0.0;//y
        multiTarget_Loc[3*i+2] = -20.0;//z
        if (runLoop) multiTarget_Loc[3*i+0] = x+10;//x
        if (runLoop) multiTarget_Loc[3*i+1] = y;//y

        multiTarget_Dir[3*i+0] = 0.0;//x
        multiTarget_Dir[3*i+1] = 0.0;//y
        multiTarget_Dir[3*i+2] = 1.0;//z
        multiSource_IsMagDipole[i] = (int)true;
    }
    //==========================================
    octree.setMultiPointInfo(Eigen::Map<Eigen::MatrixXd> (multiSource_Loc, 3, nPt),
                        Eigen::Map<Eigen::MatrixXd> (multiSource_Dir, 3, nPt),
                        Eigen::Map<Eigen::MatrixXd> (multiTarget_Loc, 3, nPt),
                        Eigen::Map<Eigen::MatrixXd> (multiTarget_Dir, 3, nPt),
                        Eigen::Map<Eigen::MatrixXi> (multiSource_IsMagDipole, 1, nPt));
    
    double *multi_momentForEachSource = new double[nFreqs]{1.0};
    double *multi_freqsForEachSource = new double[nFreqs]{900.0};
    if (Freq_More){
        multi_freqsForEachSource[0] = 900.0;
        multi_freqsForEachSource[1] = 2000.0;
        multi_freqsForEachSource[2] = 100.0;
        multi_momentForEachSource[0] = 1.0;
        multi_momentForEachSource[1] = 1.0;
        multi_momentForEachSource[2] = 1.0;
    }else{
        multi_freqsForEachSource[0] = 900.0;
        multi_momentForEachSource[0] = 1.0;
    }
    octree.setInfoForEachSource(Eigen::Map<Eigen::MatrixXd> (multi_momentForEachSource, 1, nFreqs),
                            Eigen::Map<Eigen::MatrixXd> (multi_freqsForEachSource, 1, nFreqs));
    octree.setBackgroundEC_Green(1e-6);
    octree.setIntegralRangeForMultiPoint(-300, 300, -300, 300, 0, 300);//x_min, x_max, y_min, y_max, z_min, z_max
    delete[] multiTarget_Dir;
    delete[] multiSource_IsMagDipole;
    delete[] multiSource_Dir;
    delete[] multiSource_Loc;
    delete[] multiTarget_Loc;
    delete[] multi_momentForEachSource;
    delete[] multi_freqsForEachSource;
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
    my_logger->set_pattern("[%Y-%m-%d %H:%M:%S.%e] [%5!l] [%t]  %v"); //%5!l 长度5截断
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
    double halfXYZ = 1.0*std::pow(2,10);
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
    std::string outGridFile = "./outs/AEM/testOctree.vtk";
    std::string saveObsDataPath = "./outs/AEM/obj002_multi_obsData.csv";
    std::string invVtkFile = "./outs/AEM/morden_inv.vtk";
    std::string reConsDataFile ="./outs/AEM/reConstructedData/reconData.csv";

    if (runINV){
        if (rank==0) physicsPtr->log(spdlog::level::info, "set_INV_Grid...");
        set_FWD_Grid(physicsPtr);
    }else{      
        if (rank==0) physicsPtr->log(spdlog::level::info, "set_FWD_Grid...");
        set_FWD_Grid(physicsPtr);
    }

    double mayMods[6] = {-150, 150, -150, 150, 30, 150};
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

    if (rank == 0 && !runINV) {//生成数据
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
    }else if (rank == 0 && runINV) {
        physicsPtr->octreeVFEM.logger->info("========================================");
        physicsPtr->octreeVFEM.logger->info("==========!!!  Inversion  !!!===========");
        physicsPtr->octreeVFEM.logger->info("========================================");

        //parameters
        double xyFootPrint=300.0;
        double background_airSigma = 1e-6;//设置背景电导率 空气
        double ECmax = 1.0, ECmin = 1e-3;

        Eigen::MatrixXcd XRef, XInit, modelComp; //设置真实模型
        Eigen::VectorXcd XReal, XOut;
        Eigen::VectorXd logXinit, logXref;
        
        //生成正则化策略
        // RegularizationFDEM<double> smoothReg = RegularizationFDEM<double>();
        auto smoothRegPtr = std::make_shared<RegularizationFDEM<double>>();
        smoothRegPtr->set_logger(spdlog::get(GLOBAL_LOGGER_JINTAI));

        //生成反演策略
        GeophysicsInversion::GaussNewtonInverter<double> GNinvter(physicsPtr, smoothRegPtr);
        GNinvter.set_logger(spdlog::get(GLOBAL_LOGGER_JINTAI));
        //读取数据
        GNinvter.log(spdlog::level::info, "readObsData and sourceInfo...");
        physicsPtr->octreeVFEM.readObsData(saveObsDataPath);

        my_logger->info("set output .vtk file name: {}", invVtkFile);
        strcpy(physicsPtr->octreeVFEM.invVtkFile, invVtkFile.c_str());
        //设置积分区间
        physicsPtr->octreeVFEM.setIntegralRangeForMultiPoint(-xyFootPrint, xyFootPrint, -xyFootPrint, xyFootPrint, 0, xyFootPrint);//设置积分区间
        physicsPtr->octreeVFEM.setBackgroundEC_Green(background_airSigma);
        //测点信息同步到全部节点
        physicsPtr->octreeVFEM.gatherSimulationInfo();

        //设置电导率变化范围（）必须首先，初始模型和参考模型会根据这两个值改变
        physicsPtr->octreeVFEM.setECrange(ECmax, ECmin);
        //根据参数调整（模型大小现在才有）
        XRef  = 1e-2*Eigen::MatrixXcd::Ones(physicsPtr->octreeVFEM.modelSize, 1); //设置参考模型,
        XInit = 0.02*Eigen::MatrixXcd::Ones(physicsPtr->octreeVFEM.modelSize, 1); //设置初始模型

        modelComp.resize(physicsPtr->octreeVFEM.modelSize, 3);
        //设置参考模型@ 第一次反演不能用
        physicsPtr->octreeVFEM.setRefModel(XRef);// 应该已经用不到了
        physicsPtr->octreeVFEM.setInvInitModel(XInit);// 应该已经用不到了
        physicsPtr->octreeVFEM.setObsDataFilename(reConsDataFile);
        logXinit = physicsPtr->octreeVFEM.EC2lnEC(XInit).real(); //这是反演中使用的模型
        logXref = physicsPtr->octreeVFEM.EC2lnEC(XRef).real(); //这是反演中使用的模型
        //设置lambda
        physicsPtr->octreeVFEM.setlambda(1.0, 1.0, 1.0, 1.0);
        physicsPtr->octreeVFEM.getModel(XReal);
        //设置反演参数
        double configModSize = physicsPtr->octreeVFEM.modelSize;// 辅助变量
        double configDataSize = physicsPtr->octreeVFEM.yObs.size();// 辅助变量
        GeophysicsInversion::InversionConfig<double> config;
        auto configPtr = std::make_shared<GeophysicsInversion::InversionConfig<double>>();

        /*观测数据*/
        configPtr->observations.resize(configDataSize*2);
        configPtr->observations.segment(0, configDataSize) = physicsPtr->octreeVFEM.yObs.real();
        configPtr->observations.segment(configDataSize, configDataSize) = physicsPtr->octreeVFEM.yObs.imag();

        configPtr->initialModel.resize(configModSize);
        configPtr->initialModel = logXinit;
        configPtr->observationWeights = (100.0/configPtr->observations.array().abs()).matrix().asDiagonal();
        configPtr->modelRefs.push_back(logXref);
        configPtr->modelRefs.push_back(logXref);
        configPtr->modelRefs.push_back(logXref);
        configPtr->modelRefs.push_back(logXref);
        configPtr->lambdas = Eigen::Vector4d(1.0, 1.0, 1.0, 1.0);
        physicsPtr->octreeVFEM.genConstraintWm(configPtr->modelConstraints);//生成约束矩阵
        // physicsPtr->octreeVFEM.genConstraintWm();//弃用
        // configPtr->modelConstraints.push_back(physicsPtr->octreeVFEM.matWm);
        // configPtr->modelConstraints.push_back(physicsPtr->octreeVFEM.matWm_diff1_x);
        // configPtr->modelConstraints.push_back(physicsPtr->octreeVFEM.matWm_diff1_y);
        // configPtr->modelConstraints.push_back(physicsPtr->octreeVFEM.matWm_diff1_z);
        
        GNinvter.setConfigure(configPtr);
        my_logger->info("iterationLoop...");
        GNinvter.iterationLoop();//反演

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