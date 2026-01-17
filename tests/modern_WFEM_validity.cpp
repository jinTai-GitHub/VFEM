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

template <GeophysicsInversion::InversionScalar Scalar>
void set_FWD_Grid(std::shared_ptr<PhysicsFDEM<Scalar>> physics){
    OctreeVFEMmpi& octree = physics->octreeVFEM;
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
    
    octree.subdivideWithMetralFunc((uint64_t)7,(uint64_t)7, 0.01, rangeXYZ, 6, funGround);
    octree.subdivideWithMetralFunc((uint64_t)8,(uint64_t)8, 1e-6, rangeSource, 6, funSource);
    // octree.subdivideWithMetralFunc((uint64_t)9,(uint64_t)9, 0.1, rangeObj001, 6, funObj001); 
    int innerDepth = 8;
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

template <GeophysicsInversion::InversionScalar Scalar>
void setWFEMReceivers(std::shared_ptr<PhysicsFDEM<Scalar>> physics){
    OctreeVFEMmpi& octree = physics->octreeVFEM;
    int nPtx = 21, nPty = 21, nFreqs = 2;
    double dx = 20.0, dy=20.0;

    Eigen::MatrixXd locs(3, nPtx*nPty);
    Eigen::VectorXd freqs(nFreqs);
    freqs<< 64, 128; // 64Hz, 128Hz
    for (int i = 0; i < nPtx; ++i) {
        for (int j = 0; j < nPty; ++j) {
            locs(0, i*nPty+j) = -200 + i*dx;
            locs(1, i*nPty+j) = -200 + j*dy;
            locs(2, i*nPty+j) = 0.2;
        }
    }
    Eigen::MatrixXi receFieldsInd(6, nPtx*nPty);
    receFieldsInd.setZero();
    receFieldsInd(Eigen::seqN(0,2), Eigen::all).setOnes();

    octree.setReceLocsWFEM(locs, receFieldsInd);
    octree.setFreqsWFEM(freqs);
    octree.setBackgroundEC_Green(1e-6);
    octree.setIntegralRangeForMultiPoint(-300, 300, -300, 300, 0, 500);//x_min, x_max, y_min, y_max, z_min, z_max
}


void set_layer_grid(std::shared_ptr<PhysicsFDEM<double>> physics){
    OctreeVFEMmpi& octree = physics->octreeVFEM;
    double seaSurface[6] = {-8000, 8000, -8000, 8000, 0, 1024};
    double seaFloor[6] = {-8000, 8000, -8000, 8000, 1024, 1024+512-128};
    double layer_a[6] = {-8000, 8000, -8000, 8000, 1024+512-128, 1024+512};
    double reces[6] = {-1700, 1700, -64, 64, 1024-64, 1024+64};
    auto funSeaSurface = [&seaSurface](double x,double y,double z) -> double {
        if (z>seaSurface[4] && z<seaSurface[5]) return -1.0;
        return 1.0;
    };
    auto funSeaFloor = [&seaFloor](double x,double y,double z) -> double {
        if (z>seaFloor[4] && z<seaFloor[5]) return -1.0;
        return 1.0;
    };
    auto funReces = [&reces](double x,double y,double z) -> double {
        if(x>reces[0] && x<reces[1] && y>reces[2] && y<reces[3] && z>reces[4] && z<reces[5]) return -1.0;
        return 1.0;
    };
    auto funLayer_a = [&layer_a](double x,double y,double z) -> double {
        if(x>layer_a[0] && x<layer_a[1] && y>layer_a[2] && y<layer_a[3] && z>layer_a[4] && z<layer_a[5]) return -1.0;
        return 1.0;
    };
    int64_t maxDepth=20; int64_t minDepth=4;

    octree.subdivideWithMetralFunc((uint64_t)7, (uint64_t)7, 0.01, seaSurface, 6, funSeaSurface);
    octree.subdivideBalanced();
    octree.subdivideWithMetralFunc((uint64_t)7, (uint64_t)7, 0.01, seaFloor, 6, funSeaFloor);
    octree.subdivideBalanced();
    octree.subdivideWithMetralFunc((uint64_t)8,(uint64_t)8, 0.01, layer_a, 6, funLayer_a, 7);
    octree.subdivideBalanced();
    octree.subdivideWithMetralFunc((uint64_t)9, (uint64_t)9, 0.01, reces, 6, funReces, 10);

    octree.subdivideByECcheck(1e-2, maxDepth, minDepth);
    octree.subdivideBalanced();
    auto layerModEC = [](double x,double y,double z)->double{
        if (z>(1024+512)) return 1.0;
        if (z>(1024+512-128)) return 0.01;
        if (z>1024) return 1.0;
        if (z>0) return 3.3;
        return 1e-6;
    };
    octree.setMetrialWithFunc(layerModEC);
    octree.updateIndex();
}

void set_layer_receivers(std::shared_ptr<PhysicsFDEM<double>> physics){
    OctreeVFEMmpi& octree = physics->octreeVFEM;
    int nPtx = 51, nPty = 1, nFreqs = 1;
    double dx = 60.0, dy=20.0;
    Eigen::MatrixXd locs(3, nPtx*nPty);
    Eigen::VectorXd freqs(nFreqs);
    Eigen::MatrixXi receFieldsInd(6, nPtx*nPty);
    double xStart = -1500;
    double yStart = -50.0;

    freqs<< 0.5; //0.5Hz
    for (int i = 0; i < nPtx; ++i) {
        for (int j = 0; j < nPty; ++j) {
            locs(0, i*nPty+j) = xStart + i*dx+0.5;
            locs(1, i*nPty+j) = yStart + j*dy+0.5;
            locs(2, i*nPty+j) = 1024.0+0.5;
        }
    }
    receFieldsInd.setOnes();
    
    octree.setReceLocsWFEM(locs, receFieldsInd);
    octree.setFreqsWFEM(freqs);
    octree.setBackgroundEC_Green(1e-6);
    auto bgModGeometry = [](double x,double y,double z)->double{
        if (z>1024) return 1.0;
        if (z>0) return 3.3;
        return 1e-6;
    };
    octree.setBackgroundEC_Geometry(bgModGeometry);
    octree.setIntegralRangeForMultiPoint(-300, 300, -300, 300, 0, 500);//x_min, x_max, y_min, y_max, z_min, z_max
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
    my_logger->set_pattern("[%Y-%m-%d %H:%M:%S.%e] [%5!l] [%5!t]  %v"); //%5!l 长度5截断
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
    double halfXYZ = 4.0*std::pow(2,10);
    vec3 halfSize(halfXYZ, halfXYZ, halfXYZ);
    vec3 center(0., 0., 0.);
    int64_t maxDepth=20;//6
    int64_t minDepth=4;
    auto physicsPtr = std::make_shared<PhysicsFDEM<double>>(center, 1e-6, halfSize, maxDepth, minDepth);
    physicsPtr->set_logger(spdlog::get(GLOBAL_LOGGER_JINTAI));
    physicsPtr->octreeVFEM.logger = spdlog::get(GLOBAL_LOGGER_JINTAI);
    physicsPtr->setWorkType(1);//设置工作模式，0：AEM，1：WFEM

    //init_Grid
    char* outGrid = "./outs/WFEM/fwdGrid_morden.vtk";
    auto isCellModel = [](double x, double y, double z) -> bool {
        if(z>0 && z<2000 && x>-800 && x<800 && y>-800 && y<800) return true;
        return false;
    };
    if (runINV){
        if (rank==0) physicsPtr->log(spdlog::level::info, "set_INV_Grid...");
        set_INV_Grid(physicsPtr);
    }else{      
        if (rank==0) physicsPtr->log(spdlog::level::info, "set_FWD_Grid...");
        set_layer_grid(physicsPtr);
        if (rank==0) physicsPtr->octreeVFEM.logger->info("updateMaterialsMatrix");//测点信息同步到全部节点
        physicsPtr->octreeVFEM.updateMaterialsFromCells(isCellModel);//设置模型参数矢量
    }

    if (rank == 0) { // output octree
        physicsPtr->octreeVFEM.toVTKFile(outGrid);
        physicsPtr->log(spdlog::level::info, "outGrid is:{}", outGrid);
    }
    if (rank == 0 && !runINV) {//生成数据
        physicsPtr->octreeVFEM.logger->info("========================================");
        physicsPtr->octreeVFEM.logger->info("==========!!!   Forward   !!!===========");
        physicsPtr->octreeVFEM.logger->info("========================================");
        physicsPtr->octreeVFEM.logger->info("setTotalSource_obj001_inversion");//手动设置信息
        set_layer_receivers(physicsPtr);
        // physicsPtr->octreeVFEM.gatherSimulationInfo();
        physicsPtr->octreeVFEM.logger->info("gatherModelInfo");//测点信息同步到全部节点
        physicsPtr->octreeVFEM.gatherModelInfo();
        physicsPtr->octreeVFEM.logger->info("write_PrimaryField_WFEM...");
        physicsPtr->octreeVFEM.write_PrimaryField_WFEM("./outs/WFEM/primaryFields_LayerMod01_write.csv");
        //暂停
        physicsPtr->octreeVFEM.logger->info("read_PrimaryField_WFEM...");
        bool ifsuccess = physicsPtr->octreeVFEM.read_PrimaryField_WFEM(physicsPtr->octreeVFEM.matPrimaryFieldWFEM, physicsPtr->octreeVFEM.matSecondaryFieldWFEM, "./outs/WFEM/primaryFields_LayerMod01_write_read.csv");
        if (!ifsuccess) {
            physicsPtr->octreeVFEM.logger->error("read_PrimaryField_WFEM failed :{}! please check the file path and file name!", "./outs/WFEM/primaryFields_LayerMod01_write_read.csv");
        }else{
            physicsPtr->octreeVFEM.simulation_WFEM(MPI_COMM_WORLD, false);
            physicsPtr->octreeVFEM.logger->info("write_yPreds_WFEM...");
            physicsPtr->octreeVFEM.write_yPreds_WFEM("./outs/WFEM/obsData.csv");
            physicsPtr->octreeVFEM.logger->info("read_yPreds_WFEM...");
            physicsPtr->octreeVFEM.read_yObs_WFEM(physicsPtr->octreeVFEM.yObs, "./outs/WFEM/obsData.csv");
        }
    }else if (rank == 0 && runINV) {
        physicsPtr->octreeVFEM.logger->info("========================================");
        physicsPtr->octreeVFEM.logger->info("==========!!!  Inversion  !!!===========");
        physicsPtr->octreeVFEM.logger->info("========================================");

        //parameters
        double xyFootPrint=300.0;
        double background_airSigma = 1e-6;//设置背景电导率 空气
        double ECmax = 0.5, ECmin = 1e-3;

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
        physicsPtr->octreeVFEM.read_yObs_WFEM(physicsPtr->octreeVFEM.yObs, "./outs/WFEM/obsData.csv");//读取一些信息
        physicsPtr->octreeVFEM.read_PrimaryField_WFEM(physicsPtr->octreeVFEM.matPrimaryFieldWFEM, physicsPtr->octreeVFEM.matSecondaryFieldWFEM, "./outs/WFEM/primaryFields_write_read.csv");//初始化场
        char* invVtkFile = "./outs/WFEM/morden_inv.vtk";
        my_logger->info("set output .vtk file name: {}", invVtkFile);
        strcpy(physicsPtr->octreeVFEM.invVtkFile, invVtkFile);
        //设置积分区间
        physicsPtr->octreeVFEM.setIntegralRangeForMultiPoint(-xyFootPrint, xyFootPrint, -xyFootPrint, xyFootPrint, 0, xyFootPrint);//设置积分区间
        physicsPtr->octreeVFEM.setBackgroundEC_Green(background_airSigma);
        //测点信息同步到全部节点
        // physicsPtr->octreeVFEM.gatherSimulationInfo();

        //设置电导率变化范围（）必须首先，初始模型和参考模型会根据这两个值改变
        physicsPtr->octreeVFEM.setECrange(ECmax, ECmin);
        //根据参数调整（模型大小现在才有）
        XRef  = 1e-2*Eigen::MatrixXcd::Ones(physicsPtr->octreeVFEM.modelSize, 1); //设置参考模型,
        XInit = 0.02*Eigen::MatrixXcd::Ones(physicsPtr->octreeVFEM.modelSize, 1); //设置初始模型

        modelComp.resize(physicsPtr->octreeVFEM.modelSize, 3);
        //设置参考模型@ 第一次反演不能用
        physicsPtr->octreeVFEM.setRefModel(XRef);// 应该已经用不到了
        physicsPtr->octreeVFEM.setInvInitModel(XInit);// 应该已经用不到了
        physicsPtr->octreeVFEM.setObsDataFilename("./outs/WFEM/reConstructedData/reconData.csv");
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
        physicsPtr->octreeVFEM.genConstraintWm();
        configPtr->modelConstraints.push_back(physicsPtr->octreeVFEM.matWm);
        configPtr->modelConstraints.push_back(physicsPtr->octreeVFEM.matWm_diff1_x);
        configPtr->modelConstraints.push_back(physicsPtr->octreeVFEM.matWm_diff1_y);
        configPtr->modelConstraints.push_back(physicsPtr->octreeVFEM.matWm_diff1_z);
        GNinvter.setConfigure(configPtr);
        GNinvter.iterationLoop();//反演

        GNinvter.log(spdlog::level::info, "outputmodel in {}...", "./outs/obj001_multi_InvRes.csv");
        physicsPtr->octreeVFEM.getModel(XOut);
        std::ofstream file2("./outs/obj001_multi_InvRes.csv");
        modelComp.col(0) = XReal;
        modelComp.col(1) = XOut;
        modelComp.col(2) = XOut-XReal;
        file2 << modelComp << std::endl;
        file2.close();
    }else{
        while (1){// 其他进程接收任务
            int task;
            MPI_Status status;
            int root = 0;
            int tagIcan = 0;
            //等待任务
            MPI_Bcast(&task, 1, MPI_INT, root, MPI_COMM_WORLD);
            if(rank==1) my_logger->info("rank {} receive task: {}", rank, task);
            if (task == 1 || task==2) {//run 并行任务
                bool isEvalAdjoint = (task == 2);
                physicsPtr->octreeVFEM.simulation_WFEM(MPI_COMM_WORLD, isEvalAdjoint);
            }else if (task == -1) {//终止
                break;
            }else if (task == 3) {//同步仿真源和位置参数
                physicsPtr->octreeVFEM.gatherSimulationInfo();
            }else if (task == 4) {//同步模型参数
                physicsPtr->octreeVFEM.gatherModelInfo();
            }else if (task>= SMWpp::MPI_TASK_SHIFT && task < SMWpp::MPI_TASK_SHIFT + SMWpp::MPI_TASK_TYPE_NUM) { //反演协同// 对称矩阵，非对称矩阵
                SMWpp::dispatch_by_concept(task-static_cast<int>(SMWpp::MPI_TASK_SHIFT), MPI_COMM_WORLD);
            }else{
                continue;
            }//end if
            if(rank==1) my_logger->info("rank {} task: {}, finished.", rank, task);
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

// mpiexec.exe -n 63 .\modern_WFEM_validity.exe
// python E:\code_jintai\VFEM\src\evalWFEM_primaryField.py -locFile E:\code_jintai\VFEM\tests\outs\WFEM\primaryFields_LayerMod01_write.csv -freq 0.5 -depth 0 1024 1408 1536 -res 1e6 0.30303 1.0 1.0 1.0 -src -0.5 0.5 0 0 950 950 100
// mpiexec.exe -n 63 .\modern_WFEM_validity.exe

// 另外一个方向的源 Ey, 
// python E:\code_jintai\VFEM\src\evalWFEM_primaryField.py -locFile E:\code_jintai\VFEM\tests\outs\WFEM\primaryFields_LayerMod01_write.csv -freq 0.5 -depth 0 1024 1408 1536 -res 1e6 0.30303 1.0 1.0 1.0 -src 0 0 -0.5 0.5 950 950 100