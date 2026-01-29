// #define EIGEN_USE_MKL_ALL
// #define EIGEN_VECTORIZE_AVX2
#include <iostream>
#include <fstream>
#include <cassert>
#include <cmath>
#include "../src/Octree.cpp"
#include "../src/OctreeVFEMmpi.cpp"
#include "../src/SMWpp.h"
#include "../src/GeophysicsInversion.h"
#include "../src/PhysicsFDEM.h"
// #include <nlohmann/json.hpp>
#include <cstdlib> // 包含exit函数所需的头文件



void genReces(Eigen::MatrixXd& locs){
    // 生成接收点位置
    int nPtx = 21, nPty = 21;
    double dx = 150.0, dy=150.0;
    locs.resize(3, nPtx*(nPty+0));
    locs.setZero();
    for (int i = 0; i < nPtx; ++i) {
        for (int j = 0; j < nPty; ++j) {
            locs(0, i*nPty+j) = -1500 + i*dx;
            locs(1, i*nPty+j) = -1500 + j*dy;
            locs(2, i*nPty+j) = 0.1;
        }
    }
    // dx=100.0;
    // int nPtStart = nPtx*nPty;
    // for(int i = 0; i < nPtx; ++i) {
    //     locs(0, i+nPtStart) = -1000 + i*dx;
    //     locs(1, i+nPtStart) = 0.0;
    //     locs(2, i+nPtStart) = 0.1;
    // }

    return;
}

template <GeophysicsInversion::InversionScalar Scalar>
void set_FWD_Grid(std::shared_ptr<PhysicsFDEM<Scalar>> physics){
    int64_t maxDepth=20; int64_t minDepth=5;
    OctreeVFEMmpi& octree = physics->octreeVFEM;
    double terrin[6] = {-8000, 8000, -8000, 8000, 0.001, 8000};
    double anomaly[6] = {-512, 512, -512, 512, 512-128, 512+128};
    double anomalyB[6] = {-512, 0, -512, 512, 512-128, 512+128};

    auto funTerrin = [&terrin](double x,double y,double z) -> double {
        if (z>terrin[4] && z<terrin[5]) return -1.0;
        return 1.0;
    };
    auto funAnomaly = [&anomaly](double x,double y,double z) -> double {
        if (x>anomaly[0] && x<anomaly[1] && y>anomaly[2] && y<anomaly[3] && z>anomaly[4] && z<anomaly[5]) return -1.0;
        return 1.0;
    };
    auto funAnomalyB = [&anomalyB](double x,double y,double z) -> double {
        if (x>anomalyB[0] && x<anomalyB[1] && y>anomalyB[2] && y<anomalyB[3] && z>anomalyB[4] && z<anomalyB[5]) return -1.0;
        return 1.0;
    };

    octree.subdivideWithMetralFunc((uint64_t)7, (uint64_t)7, 0.01, terrin, 7, funTerrin);
    octree.subdivideWithMetralFunc((uint64_t)8, (uint64_t)7, 0.1, anomaly, 6, funAnomaly, 7);
    octree.subdivideWithMetralFunc((uint64_t)8, (uint64_t)7, 0.1, anomalyB, 6, funAnomalyB, 7);

    Eigen::MatrixXd locs;
    genReces(locs);
    int recePtsDepth = 11;
    octree.subdividePoints(locs.data(), locs.cols(), recePtsDepth);

    octree.subdivideByECcheck(1e-2, maxDepth, minDepth);
    octree.subdivideBalanced();
    auto layerModEC = [&terrin, &anomaly, &anomalyB](double x,double y,double z) -> double {
        if (x>anomalyB[0] && x<anomalyB[1] && y>anomalyB[2] && y<anomalyB[3] && z>anomalyB[4] && z<anomalyB[5]) return 0.005;
        if (x>anomaly[0] && x<anomaly[1] && y>anomaly[2] && y<anomaly[3] && z>anomaly[4] && z<anomaly[5]) return 0.02;
        if (z>terrin[4] && z<terrin[5]) return 0.01;
        return 1e-6;
    };
    octree.setMetrialWithFunc(layerModEC);
    octree.updateIndex();
}

template <GeophysicsInversion::InversionScalar Scalar>
void set_INV_Grid(std::shared_ptr<PhysicsFDEM<Scalar>> physics){
    int64_t maxDepth=20; int64_t minDepth=5;
    OctreeVFEMmpi& octree = physics->octreeVFEM;
    double terrin[6] = {-8000, 8000, -8000, 8000, 0.001, 8000};
    double invArea[6] = {-1000, 1000, -1000, 1000, 50, 1000};
    double anomaly[6] = {-512, 512, -512, 512, 512-128, 512+128};
    double anomalyB[6] = {-512, 0, -512, 512, 512-128, 512+128};
    double invTop[6] = {-1000, 1000, -1000, 1000, 50, 100};

    auto funTerrin = [&terrin](double x,double y,double z) -> double {
        if (z>terrin[4] && z<terrin[5]) return -1.0;
        return 1.0;
    };
    auto funAnomaly = [&anomaly](double x,double y,double z) -> double {
        if (x>anomaly[0] && x<anomaly[1] && y>anomaly[2] && y<anomaly[3] && z>anomaly[4] && z<anomaly[5]) return -1.0;
        return 1.0;
    };
    auto funAnomalyB = [&anomalyB](double x,double y,double z) -> double {
        if (x>anomalyB[0] && x<anomalyB[1] && y>anomalyB[2] && y<anomalyB[3] && z>anomalyB[4] && z<anomalyB[5]) return -1.0;
        return 1.0;
    };
    auto funInvArea = [&invArea](double x,double y,double z) -> double {
        if (x>invArea[0] && x<invArea[1] && y>invArea[2] && y<invArea[3] && z>invArea[4] && z<invArea[5]) return -1.0;
        return 1.0;
    };
    auto funInvTop = [&invTop](double x,double y,double z) -> double {
        if (x>invTop[0] && x<invTop[1] && y>invTop[2] && y<invTop[3] && z>invTop[4] && z<invTop[5]) return -1.0;
        return 1.0;
    };


    octree.subdivideWithMetralFunc((uint64_t)8, (uint64_t)8, 0.01, terrin, 6, funTerrin);
    octree.subdivideWithMetralFunc((uint64_t)7, (uint64_t)7, 0.1, invArea, 6, funInvArea, 7);
    octree.subdivideWithMetralFunc((uint64_t)8, (uint64_t)8, 0.1, invTop, 6, funInvTop, 8);

    Eigen::MatrixXd locs;
    genReces(locs);
    int recePtsDepth = 11;
    octree.subdividePoints(locs.data(), locs.cols(), recePtsDepth);

    octree.subdivideByECcheck(1e-2, maxDepth, minDepth);
    octree.subdivideBalanced();
    auto layerModEC = [&terrin, &anomaly, &anomalyB](double x,double y,double z) -> double {
        if (x>anomalyB[0] && x<anomalyB[1] && y>anomalyB[2] && y<anomalyB[3] && z>anomalyB[4] && z<anomalyB[5]) return 0.005;
        if (x>anomaly[0] && x<anomaly[1] && y>anomaly[2] && y<anomaly[3] && z>anomaly[4] && z<anomaly[5]) return 0.02;
        if (z>terrin[4] && z<terrin[5]) return 0.01;
        return 1e-6;
    };
    octree.setMetrialWithFunc(layerModEC);
    octree.updateIndex();
}

template <GeophysicsInversion::InversionScalar Scalar>
void setWFEMReceivers(std::shared_ptr<PhysicsFDEM<Scalar>> physics){
    OctreeVFEMmpi& octree = physics->octreeVFEM;
    int nFreqs = 3, nPts;/*改了频率要改这里*/
    Eigen::VectorXd freqs(nFreqs);
    freqs << 1, 10, 100;
    Eigen::MatrixXd locs;
    genReces(locs);
    nPts = locs.cols();
    Eigen::MatrixXi receFieldsInd(6, nPts);
    receFieldsInd.setZero();
    receFieldsInd(Eigen::seqN(0,1), Eigen::all).setOnes(); /*Ex,Ey, Hx, Hy*/

    octree.setReceLocsWFEM(locs, receFieldsInd);
    octree.setFreqsWFEM(freqs);
    octree.setBackgroundEC_Green(1e-6);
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
    auto file_sink = std::make_shared<spdlog::sinks::basic_file_sink_mt>("logs/mpiOctree_WFEM_GN_inversion.log", true);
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
#ifdef EIGEN_USE_BLAS
    if(rank==0) my_logger->info("启用了哪个BLAS后端?. Eigen BLAS backend : MKL");
#else
    if(rank==0) my_logger->info("启用了哪个BLAS后端? 似乎没有. Eigen BLAS backend : none");
#endif
#if true
    if(rank==0) my_logger->info("测试Eigen3 稠密矩阵求逆. 1000x1000 inverse  开始...");
    Eigen::MatrixXd A = Eigen::MatrixXd::Random(1000,1000);
    auto  t0 = std::chrono::high_resolution_clock::now();
    Eigen::MatrixXd Ainv = A.partialPivLu().inverse();
    auto  t1 = std::chrono::high_resolution_clock::now();

    my_logger->info("测试Eigen3 稠密矩阵求逆. 1000x1000 inverse  : {} s", std::chrono::duration<double>(t1-t0).count());
#endif 

    //Grid and Physics
    double halfXYZ = 3.0*std::pow(2,10);
    vec3 halfSize(halfXYZ, halfXYZ, halfXYZ);
    vec3 center(0., 0., 0.);
    int64_t maxDepth=20;//6
    int64_t minDepth=5;
    auto physicsPtr = std::make_shared<PhysicsFDEM<double>>(center, 1e-6, halfSize, maxDepth, minDepth);
    physicsPtr->set_logger(spdlog::get(GLOBAL_LOGGER_JINTAI));
    physicsPtr->octreeVFEM.logger = spdlog::get(GLOBAL_LOGGER_JINTAI);
    physicsPtr->setWorkType(1);//设置工作模式，0：AEM，1：WFEM
    //init_Grid

    double mayMods[6] = {-1000, 1000, -1000, 1000, 100, 1000};
    auto isCellModel = [&mayMods](double x, double y, double z) -> bool {
        if(x>mayMods[0] && x<mayMods[1] && y>mayMods[2] && y<mayMods[3] && z>mayMods[4] && z<mayMods[5]) return true;
        return false;
    };
    std::string outPrimaryFieldFile = "./outs/WFEM2026/inversion/primaryFields.csv";
    std::string readPrimaryFieldFile = "./outs/WFEM2026/inversion/primaryFields_read.csv";

    std::string outEp_INV_File = "./outs/WFEM2026/inversion/primaryFieldsINV.csv";
    std::string readEp_INV_File = "./outs/WFEM2026/inversion/primaryFieldsINV_read.csv";

    std::string outObsDataFile = "./outs/WFEM2026/inversion/obsData.csv";
    std::string outReConstructDataFile = "./outs/WFEM2026/inversion/reConstructData.csv";
    std::string outFWDGridFile = "./outs/WFEM2026/inversion/fwdGrid_morden.vtk";
    std::string outINVGridFile = "./outs/WFEM2026/inversion/invGrid_morden.vtk";

    std::string outINVModcsvFile = "./outs/WFEM2026/inversion/invMods.csv";

    if (runINV){
        if (rank==0) physicsPtr->log(spdlog::level::info, "set_INV_Grid...");
        set_INV_Grid(physicsPtr);

        if (rank == 0) { // output octree
            physicsPtr->octreeVFEM.toVTKFile(outINVGridFile.c_str());
            physicsPtr->log(spdlog::level::info, "outGrid is:{}", outINVGridFile);
        }//endif
    }else{      
        if (rank==0) physicsPtr->log(spdlog::level::info, "set_FWD_Grid...");
        set_FWD_Grid(physicsPtr);/*暂时改成反演网格测试一下*/

        if (rank == 0){ // output octree
            physicsPtr->octreeVFEM.toVTKFile(outFWDGridFile.c_str());
            physicsPtr->log(spdlog::level::info, "outGrid is:{}", outFWDGridFile);
        }//endif
    }
    if (rank==0) physicsPtr->octreeVFEM.logger->info("updateMaterialsMatrix");//测点信息同步到全部节点
    physicsPtr->octreeVFEM.updateMaterialsFromCells(isCellModel);//设置模型参数矢量
    if (rank==0) physicsPtr->octreeVFEM.logger->info("updateMaterialsFromCells: update model size: {}", physicsPtr->octreeVFEM.modelSize);

    if (rank == 0 && !runINV) {//生成数据
        physicsPtr->octreeVFEM.logger->info("========================================");
        physicsPtr->octreeVFEM.logger->info("==========!!!   Forward   !!!===========");
        physicsPtr->octreeVFEM.logger->info("========================================");
        physicsPtr->octreeVFEM.logger->info("setTotalSource_obj001_inversion");//手动设置信息
        setWFEMReceivers(physicsPtr);
        // physicsPtr->octreeVFEM.gatherSimulationInfo();
        physicsPtr->octreeVFEM.logger->info("gatherModelInfo");//测点信息同步到全部节点
        physicsPtr->octreeVFEM.gatherModelInfo();
        physicsPtr->octreeVFEM.logger->info("write_PrimaryField_WFEM...");
        physicsPtr->octreeVFEM.write_PrimaryField_WFEM(outPrimaryFieldFile);
        //暂停
        physicsPtr->octreeVFEM.logger->info("read_PrimaryField_WFEM...");
        bool ifsuccess = physicsPtr->octreeVFEM.read_PrimaryField_WFEM(physicsPtr->octreeVFEM.matPrimaryFieldWFEM, physicsPtr->octreeVFEM.matSecondaryFieldWFEM, readPrimaryFieldFile);
        if (!ifsuccess) {
            physicsPtr->octreeVFEM.logger->error("read_PrimaryField_WFEM failed :{}! please check the file path.", readPrimaryFieldFile);
        }else{
            std::string save_mmap_dir = "./tempData";
            std::string save_mmap_prefix = "mmap_files";
            physicsPtr->octreeVFEM.simulation_WFEM(MPI_COMM_WORLD, save_mmap_dir, save_mmap_prefix);
            // physicsPtr->octreeVFEM.simulation_WFEM(MPI_COMM_WORLD, false);
            physicsPtr->octreeVFEM.logger->info("write_yPreds_WFEM...");
            physicsPtr->octreeVFEM.write_yPreds_WFEM(outObsDataFile);
            physicsPtr->octreeVFEM.logger->info("read_yPreds_WFEM...");
            physicsPtr->octreeVFEM.read_yObs_WFEM(physicsPtr->octreeVFEM.yObs, outObsDataFile);
        }
    }else if (rank == 0 && runINV) {
        physicsPtr->octreeVFEM.logger->info("========================================");
        physicsPtr->octreeVFEM.logger->info("==========!!!  Inversion  !!!===========");
        physicsPtr->octreeVFEM.logger->info("========================================");

        //parameters
        double xyFootPrint = 300.0;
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
        // GeophysicsInversion::LBFGS<double> geo_inversion(physicsPtr, smoothRegPtr);
        // geo_inversion.memorySize = 20;
        GeophysicsInversion::GaussNewtonInverter<double> geo_inversion(physicsPtr, smoothRegPtr);
        geo_inversion.set_logger(spdlog::get(GLOBAL_LOGGER_JINTAI));
        

        //读取数据
        geo_inversion.log(spdlog::level::info, "readObsData and sourceInfo...");
        physicsPtr->octreeVFEM.read_yObs_WFEM(physicsPtr->octreeVFEM.yObs, outObsDataFile);//读取一些信息

        
        //暂停
        physicsPtr->octreeVFEM.write_PrimaryField_WFEM(outEp_INV_File);
        physicsPtr->octreeVFEM.logger->info("read_PrimaryField_WFEM...");
        bool ifsuccess = physicsPtr->octreeVFEM.read_PrimaryField_WFEM(physicsPtr->octreeVFEM.matPrimaryFieldWFEM, physicsPtr->octreeVFEM.matSecondaryFieldWFEM, readEp_INV_File);
        if (!ifsuccess) {
            physicsPtr->octreeVFEM.logger->error("read_PrimaryField_WFEM failed :{}! please check the file path and file name!", readEp_INV_File);
            int task=-1;
            MPI_Bcast(&task, 1, MPI_INT, 0, MPI_COMM_WORLD); /*通知其他进程结束*/
            MPI_Finalize();
            return 0;/*程序终止*/
        }

        my_logger->info("set output .vtk file name: {}", outINVGridFile);
        strcpy(physicsPtr->octreeVFEM.invVtkFile, outINVGridFile.c_str());

        //设置积分区间
        physicsPtr->octreeVFEM.setIntegralRangeForMultiPoint(-xyFootPrint, xyFootPrint, -xyFootPrint, xyFootPrint, 0, xyFootPrint);//设置积分区间
        physicsPtr->octreeVFEM.setBackgroundEC_Green(background_airSigma);
        //测点信息同步到全部节点
        // physicsPtr->octreeVFEM.gatherSimulationInfo();

        //设置电导率变化范围（）必须首先，初始模型和参考模型会根据这两个值改变
        physicsPtr->octreeVFEM.setECrange(ECmax, ECmin);
        //根据参数调整（模型大小现在才有）
        XRef  = 0.01*Eigen::MatrixXcd::Ones(physicsPtr->octreeVFEM.modelSize, 1); //设置参考模型,
        XInit = 0.0101*Eigen::MatrixXcd::Ones(physicsPtr->octreeVFEM.modelSize, 1); //设置初始模型
        physicsPtr->octreeVFEM.getModel(XReal);
        // XInit = XReal*1.1;
        // XInit.coeffRef(0) += 1e-5*XInit.coeff(0);
        // XInit.noalias() = 0.2*XReal+0.8*XRef;
        // XRef.noalias() = 0.8*XReal+0.1*XRef;

        modelComp.resize(physicsPtr->octreeVFEM.modelSize, 3);
        //设置参考模型@ 第一次反演不能用
        physicsPtr->octreeVFEM.setRefModel(XRef);// 应该已经用不到了
        my_logger->info("setInvInitModel...");
        physicsPtr->octreeVFEM.setInvInitModel(XInit);// 应该已经用不到了
        my_logger->info("setObsDataFilename...");
        physicsPtr->octreeVFEM.setObsDataFilename(outReConstructDataFile);
        //设置反演参数
        my_logger->info("设置反演参数...");
        logXinit = physicsPtr->octreeVFEM.EC2lnEC(XInit).real(); //这是反演中使用的模型
        logXref = physicsPtr->octreeVFEM.EC2lnEC(XRef).real(); //这是反演中使用的模型

        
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
         /*wait modified 还没有加噪声，就设置的0.01的方差*/
        configPtr->observationWeights = (100.0/configPtr->observations.array()).matrix().asDiagonal();
#if LN_OBSDATA
        configPtr->observations = configPtr->observations.array().square().log();
        Eigen::VectorXd Jlny_y_inv = 0.5*configPtr->observations.array(); /*雅可比矩阵的逆矩阵 J = (2*x)/(x**2) = 2/x, Jinv = x/2 */
        configPtr->observationWeights = 100*configPtr->observations.array().inverse().matrix().asDiagonal();
        // configPtr->observationWeights = configPtr->observationWeights*Jlny_y_inv.asDiagonal();/*Wy = Wx*Jinv*/
#endif 

        configPtr->modelRefs.push_back(logXref);
        configPtr->modelRefs.push_back(logXref);
        configPtr->modelRefs.push_back(logXref);
        configPtr->modelRefs.push_back(logXref);
        configPtr->lambdas = Eigen::Vector4d(1e1, 1e1, 1e1, 1e1);
        
        physicsPtr->octreeVFEM.genConstraintWm(configPtr->modelConstraints);
        geo_inversion.setConfigure(configPtr);
        my_logger->info("geo_inversion.iterationLoop()....反演...");
        geo_inversion.iterationLoop();//反演

        geo_inversion.log(spdlog::level::info, "outputmodel in {}...", outINVModcsvFile);
        physicsPtr->octreeVFEM.getModel(XOut);
        std::ofstream file2(outINVModcsvFile.c_str());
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
            }else if (task == 2025061601) {//正演观测数据
                physicsPtr->octreeVFEM.simulation_WFEM(MPI_COMM_WORLD, "E:\\code_jintai\\VFEM\\tests\\mumps_ooc_tmpdir", "csave_restore");
            }else if (task == 2025061602) {//伴随正演
                physicsPtr->octreeVFEM.genJacobi_WFEM(MPI_COMM_WORLD, "E:\\code_jintai\\VFEM\\tests\\mumps_ooc_tmpdir", "csave_restore");
            }else if (task == 20260119) {//伴随正演
                Eigen::VectorXcd residualErrorComplex, gradientMatrixComplex;
                physicsPtr->octreeVFEM.genGradient_WFEM(residualErrorComplex, gradientMatrixComplex, MPI_COMM_WORLD, "./tempData", "mmap_files");
            }else{
                continue;
            }//end if
            // if(rank==1) my_logger->info("rank {} task: {}, finished.", rank, task);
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

// mpiexec.exe -n 63 .\modern_WFEM_inversion01.exe && python E:\code_jintai\VFEM\src\evalWFEM_primaryField.py -locFile E:\code_jintai\VFEM\tests\outs\WFEM\inversion\primaryFields.csv -freq 1 1024 -depth 0  -res 1e6 100 -src -50 50 5000 5000 0.1 0.1 10 && mpiexec.exe -n 63 .\modern_WFEM_inversion01.exe && mpiexec.exe -n 63 .\modern_WFEM_inversion01.exe --inv
// python E:\code_jintai\VFEM\src\evalWFEM_primaryField.py -freq 1 1024 -depth 0  -res 1e6 100 -src -50 50 5000 5000 0.1 0.1 10 -locFile E:\code_jintai\VFEM\tests\outs\WFEM\inversion\primaryFieldsINV.csv && mpiexec.exe -n 63 .\modern_WFEM_inversion01.exe --inv