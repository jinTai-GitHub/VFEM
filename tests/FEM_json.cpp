#include "../src/eigenJson.h" 
#include "../src/jsonVFEM.h"  
#include "../src/genDefaultJson.h"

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

void genGrid(std::shared_ptr<Grid>& gridPtr, std::shared_ptr<Survey>& sureyPtr, std::shared_ptr<PhysicsFDEM<double>>& physicsPtr, const int& rank, const int& size, const int& root=0){
    Terrine& terrine = gridPtr->terrine_;
    terrine.setLogger(gridPtr->getLogger());
    std::shared_ptr<Source> sourcePtr = sureyPtr->sourcePtr_->clonePtr();
    SourceType sourceType = sourcePtr->getType();
    OctreeVFEMmpi& octree = physicsPtr->octreeVFEM;
    /*地形*/
    terrine.build_dem_from_matrix(terrine.terrineXYZ_);
    double targetBBox[6];
    terrine.getBoundingBox(targetBBox[0], targetBBox[1], targetBBox[2], targetBBox[3], targetBBox[4], targetBBox[5]);
    std::vector<Eigen::MatrixXd> demClouds;
    std::vector<int> depths;
    terrine.getDemClouds(demClouds, depths);
    for(int i=0; i<demClouds.size(); i++){
        if(demClouds[i].size()>0) {
            if(rank==root) gridPtr->log(spdlog::level::info, "生成地形:demClouds[{}] PtNum:{}, Depth:{}, divide...", i, demClouds[i].cols(), depths[i]);
            octree.subdividePoints(demClouds[i].data(), demClouds[i].cols(), depths[i]);
        }
    }
    // octree.subdivideWithMetralFunc(terrine.maxDepth_, terrine.minDepth_, 0.01, targetBBox, 6, terrine);/*terrine 有operator(x,y,z)*/
    /*异常体*/
    for(auto anomoly : gridPtr->anomalies_){
        if(rank==root) gridPtr->log(spdlog::level::info, "生成异常体: anomoly BBox: {:.1f}~{:.1f}, {:.1f}~{:.1f}, {:.1f}~{:.1f}, Depth:[{},{}], divide...",anomoly.range_[0], anomoly.range_[1], anomoly.range_[2], anomoly.range_[3], anomoly.range_[4], anomoly.range_[5], anomoly.minDepth_,anomoly.maxDepth_);
        octree.subdivideWithMetralFunc(anomoly.maxDepth_, anomoly.minDepth_, 0.01, 
                                    anomoly.range_.data(), anomoly.range_.size(), anomoly, anomoly.maxInnerDepth_);
    }
    /*测点*/
    if (sourceType != SourceType::AEM_LOOP && sourceType != SourceType::AEM_Dipole){
        int receDepth = gridPtr->getNearDepth(sureyPtr->receivers_.resolution_);
        if(rank==root) gridPtr->log(spdlog::level::info, "加密测点: receivers PtNum:{}, Depth:{}, resolution:{:.2f}, divide...", sureyPtr->receivers_.rec_pos_.cols(), receDepth, sureyPtr->receivers_.resolution_);
        octree.subdividePoints(sureyPtr->receivers_.rec_pos_.data(), sureyPtr->receivers_.rec_pos_.cols(), receDepth);
    }
    octree.subdivideByECcheck(1e-2, gridPtr->grid_maxDepth_, gridPtr->grid_minDepth_);
    octree.subdivideBalanced();

    if(rank==root) gridPtr->log(spdlog::level::info, "设置单元材质: set material...");
    octree.setMetrialWithFunc(
        std::function<double(double,double,double)>(
        [&gridPtr](double x,double y,double z){ 
            return gridPtr->getMaterial(x,y,z); 
        }
    ));
    octree.updateIndex();
}


void localWork(VFEMinfo& vfemInfo, std::shared_ptr<PhysicsFDEM<double>>& physicsPtr, const int rank, const int& size, const int& root, MPI_Comm& mpiComm){
    std::string mumps_saveDir = vfemInfo.mumps_saveDir;
    std::string mumps_savePrefix = vfemInfo.mumps_savePrefix;
    while (1){// 其他进程接收任务
        int task;
        MPI_Status status;
        //等待任务
        MPI_Bcast(&task, 1, MPI_INT, root, mpiComm);
        if(rank==1) vfemInfo.log(spdlog::level::info, "子节点[{}]收到任务[{}]", rank, task);
        if (task == 1 || task==2) {//run 并行任务
            bool isEvalAdjoint = (task == 2);
            physicsPtr->octreeVFEM.simulation_WFEM(mpiComm, isEvalAdjoint);
        }else if (task == -1) {//终止
            break;
        }else if (task == 3) {//同步仿真源和位置参数
            physicsPtr->octreeVFEM.gatherSimulationInfo();
        }else if (task == 4) {//同步模型参数
            physicsPtr->octreeVFEM.gatherModelInfo();
        }else if (task>= SMWpp::MPI_TASK_SHIFT && task < SMWpp::MPI_TASK_SHIFT + SMWpp::MPI_TASK_TYPE_NUM) { //反演协同// 对称矩阵，非对称矩阵
            SMWpp::dispatch_by_concept(task-static_cast<int>(SMWpp::MPI_TASK_SHIFT), mpiComm);
        }else if (task == 2025061601) {//正演观测数据
            physicsPtr->octreeVFEM.simulation_WFEM(mpiComm, mumps_saveDir, mumps_savePrefix);
        }else if (task == 2025061602) {//伴随正演
            physicsPtr->octreeVFEM.genJacobi_WFEM(mpiComm, mumps_saveDir, mumps_savePrefix);
        }else if (task == 20260119) {//伴随正演
            Eigen::VectorXcd residualErrorComplex, gradientMatrixComplex;
            physicsPtr->octreeVFEM.genGradient_WFEM(residualErrorComplex, gradientMatrixComplex, mpiComm, mumps_saveDir, mumps_savePrefix);
        }else{
            continue;
        }//end if
    }//end while (1)
};



template <GeophysicsInversion::InversionScalar Scalar>
void setWFEMReceivers(std::shared_ptr<PhysicsFDEM<Scalar>> physics, VFEMinfo& vfemInfo){
    OctreeVFEMmpi& octree = physics->octreeVFEM;
    std::shared_ptr<Grid> gridPtr = vfemInfo.grid_;
    std::shared_ptr<Survey> sureyPtr = vfemInfo.survey_;
    std::shared_ptr<Source> sourcePtr = sureyPtr->sourcePtr_->clonePtr();

    /*频率*/
    std::vector<double> freqs = sourcePtr->getFrequencies();
    int nFreqs = freqs.size();
    Eigen::VectorXd freqsVec(nFreqs);
    for (int i = 0; i < nFreqs; i++) freqsVec(i) = freqs[i];
    Eigen::Map<Eigen::VectorXd> freqsMap(freqsVec.data(), nFreqs);

    /*测点*/
    Eigen::MatrixXd locs;
    sureyPtr->receivers_.getReceiverLocs(locs);

    /*测点类型*/
    Eigen::MatrixXi receFieldsInd;
    sureyPtr->receivers_.getFieldType(receFieldsInd);
    vfemInfo.log(spdlog::level::info, "receFieldsInd[0]:[{},{},{},{},{},{}]",receFieldsInd(0),receFieldsInd(1),receFieldsInd(2),receFieldsInd(3),receFieldsInd(4),receFieldsInd(5));
    vfemInfo.log(spdlog::level::info, "receFieldsInd[1]:[{},{},{},{},{},{}]",receFieldsInd(6),receFieldsInd(7),receFieldsInd(8),receFieldsInd(9),receFieldsInd(10),receFieldsInd(11));

    /*set data*/
    octree.setReceLocsWFEM(locs, receFieldsInd);
    octree.setFreqsWFEM(freqsMap);
    /*AEM*/
    // octree.setBackgroundEC_Green(1e-6);
    // octree.setIntegralRangeForMultiPoint(-300, 300, -300, 300, 0, 500);//x_min, x_max, y_min, y_max, z_min, z_max
}


void hostSimulation(VFEMinfo& vfemInfo, std::shared_ptr<PhysicsFDEM<double>>& physicsPtr, const int rank, const int& size, const int& root, MPI_Comm& mpiComm){
    vfemInfo.log(spdlog::level::info, "========================================");
    vfemInfo.log(spdlog::level::info, "==========!!!   Forward   !!!===========");
    vfemInfo.log(spdlog::level::info, "========================================");
    std::shared_ptr<Survey> sureyPtr = vfemInfo.survey_;
    std::shared_ptr<Source> sourcePtr = sureyPtr->sourcePtr_->clonePtr();
    OctreeVFEMmpi& octree = physicsPtr->octreeVFEM;

    SourceType sourceType = sourcePtr->getType();
    std::string mumps_saveDir = vfemInfo.mumps_saveDir;
    std::string mumps_savePrefix = vfemInfo.mumps_savePrefix;
    std::string outObsDataFile = sureyPtr->obsData_Filename_;
    std::vector<double> freqs = sourcePtr->getFrequencies();
    if (sourceType == SourceType::AEM_LOOP || sourceType == SourceType::AEM_Dipole) {
        vfemInfo.log(spdlog::level::info, "设置  AEM 测点信息到物理求解器...");
    }else{
        std::shared_ptr<WFEMSource> wfemPtr = std::dynamic_pointer_cast<WFEMSource>(sourcePtr);
        std::string WFEM_Ep_OFilename_ = wfemPtr->getWFEM_Ep_OFilename();
        std::string WFEM_EP_IFilename_ = wfemPtr->getWFEM_Ep_IFilename();
        vfemInfo.log(spdlog::level::info, "设置 WFEM 测点信息到物理求解器...");
        setWFEMReceivers(physicsPtr,vfemInfo);
        vfemInfo.log(spdlog::level::info, "同步 模型信息 到全部节点...");
        physicsPtr->octreeVFEM.gatherModelInfo();
        vfemInfo.log(spdlog::level::info, "写入 棱边信息到:{}", WFEM_Ep_OFilename_);
        physicsPtr->octreeVFEM.write_PrimaryField_WFEM(WFEM_Ep_OFilename_);
        physicsPtr->octreeVFEM.logger->info("read_PrimaryField_WFEM...");
        bool ifsuccess = physicsPtr->octreeVFEM.read_PrimaryField_WFEM(physicsPtr->octreeVFEM.matPrimaryFieldWFEM, physicsPtr->octreeVFEM.matSecondaryFieldWFEM, WFEM_EP_IFilename_);
        if (!ifsuccess) {
            vfemInfo.log(spdlog::level::err, "读取WFEM棱边信息失败, 请检查文件路径:{}", WFEM_EP_IFilename_);
            vfemInfo.log(spdlog::level::err, "需要读取的棱边数量：{}, 频率:{},", octree.totalIndexEdgeNum,freqs);
        }else{
            vfemInfo.log(spdlog::level::info, "WFEM棱边信息读取成功, 开始正演(simulation_WFEM)...");
            vfemInfo.log(spdlog::level::info, "mumps缓存目录:{},前缀{}",mumps_saveDir,mumps_savePrefix);
            physicsPtr->octreeVFEM.simulation_WFEM(mpiComm, mumps_saveDir, mumps_savePrefix);
            vfemInfo.log(spdlog::level::info, "写入仿真数据到:{}...", outObsDataFile);
            physicsPtr->octreeVFEM.write_yPreds_WFEM(outObsDataFile);
            vfemInfo.log(spdlog::level::info, "(测试,无意义)读取仿真数据:{}...", outObsDataFile);
            physicsPtr->octreeVFEM.read_yObs_WFEM(physicsPtr->octreeVFEM.yObs, outObsDataFile);
            vfemInfo.log(spdlog::level::info, "(测试,无意义)仿真数据读取成功.退出...");
        }
    }
    int task=-1;
    MPI_Bcast(&task, 1, MPI_INT, root, mpiComm);
    return;
}

int main (int argc, char *argv[]) {
    // 初始化 MPI
    int rank, size;
    MPI_Comm mpiComm = MPI_COMM_WORLD;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(mpiComm, &rank);
    MPI_Comm_size(mpiComm, &size);
    int root = 0;

    /*解析输入参数是正演还是反演*/
    bool argv_runINV =false;//是否进行反演
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--inv" || std::string(argv[i]) == "--INV" 
        || std::string(argv[i]) == "-inv" || std::string(argv[i]) == "-INV") {
            argv_runINV = true;}
    }

    std::string loadJson;
    char chPtr[1024];
    if(rank==0){
        // std::filesystem::path testJsonPath = std::filesystem::path(argv[1]);
        loadJson = genDefaultVFEMinfo("./workspace/loadTest");
        strcpy(chPtr, loadJson.c_str());
        MPI_Bcast(chPtr, 1024, MPI_CHAR, 0, mpiComm);//广播路径
    }else{
        MPI_Bcast(chPtr, 1024, MPI_CHAR, 0, mpiComm);//广播路径
        loadJson = std::string(chPtr);
    }
    nlohmann::json j;
    std::ifstream i(loadJson);
    i >> j;
    i.close();
    VFEMinfo vfemInfo = j;
    vfemInfo.initLogger();
    auto logger = vfemInfo.getLogger();

    std::shared_ptr<Grid> gridPtr = vfemInfo.grid_;
    std::shared_ptr<Survey> sureyPtr = vfemInfo.survey_;
    std::shared_ptr<Source> sourcePtr = sureyPtr->sourcePtr_->clonePtr();

    SourceType sourceType = sourcePtr->getType();
    int worktype=1;// 0：AEM，1：WFEM
    if (sourceType == SourceType::AEM_LOOP || sourceType == SourceType::AEM_Dipole) worktype = 0;
    if(rank==root) logger->log(spdlog::level::info, "源工作方式：{}, 工作模式：{}", Source::getTypeName(sourceType), worktype==0?"AEM":"WFEM");

    /*grid*/
    double halfXYZ = 3.0*std::pow(2,10);
    vec3 halfSize(gridPtr->grid_halfSize_(0), gridPtr->grid_halfSize_(1), gridPtr->grid_halfSize_(2));
    vec3 center(gridPtr->grid_origin_(0), gridPtr->grid_origin_(1), gridPtr->grid_origin_(2));
    auto physicsPtr = std::make_shared<PhysicsFDEM<double>>(center, 1e-6, halfSize, gridPtr->grid_maxDepth_, gridPtr->grid_minDepth_);
    physicsPtr->set_logger(vfemInfo.getLogger());
    physicsPtr->octreeVFEM.logger = logger;
    physicsPtr->setWorkType(worktype);//设置工作模式，0：AEM，1：WFEM
    
    /*定义反演区域*/
    double mayMods[6]={sureyPtr->inv_modRegion_[0], sureyPtr->inv_modRegion_[1], 
                        sureyPtr->inv_modRegion_[2], sureyPtr->inv_modRegion_[3], 
                        sureyPtr->inv_modRegion_[4], sureyPtr->inv_modRegion_[5]};
    auto isCellModel = [&mayMods](double x, double y, double z) -> bool {
        if(x>mayMods[0] && x<mayMods[1] && y>mayMods[2] && y<mayMods[3] && z>mayMods[4] && z<mayMods[5]) return true;
        return false;
    };

    // std::string outPrimaryFieldFile = "./outs/WFEM2026/inversion/primaryFields.csv";
    // std::string readPrimaryFieldFile = "./outs/WFEM2026/inversion/primaryFields_read.csv";

    // std::string outEp_INV_File = "./outs/WFEM2026/inversion/primaryFieldsINV.csv";
    // std::string readEp_INV_File = "./outs/WFEM2026/inversion/primaryFieldsINV_read.csv";

    // std::string outObsDataFile = "./outs/WFEM2026/inversion/obsData.csv";
    // std::string outReConstructDataFile = "./outs/WFEM2026/inversion/reConstructData.csv";
    // std::string outFWDGridFile = "./outs/WFEM2026/inversion/fwdGrid_morden.vtk";
    // std::string outINVGridFile = "./outs/WFEM2026/inversion/invGrid_morden.vtk";

    // std::string outINVModcsvFile = "./outs/WFEM2026/inversion/invMods.csv";

    /*生成网格*/
    if(rank==root)logger->log(spdlog::level::info, "生成网格...");
    genGrid(gridPtr, sureyPtr, physicsPtr, rank, size, root);
    if (rank == root) { // output octree
        physicsPtr->octreeVFEM.toVTKFile(gridPtr->grid_Filename_.c_str());
        logger->log(spdlog::level::info, "outGrid is:{}", gridPtr->grid_Filename_);
    }//endif

    /*设置模型参数矢量*/
    physicsPtr->octreeVFEM.updateMaterialsFromCells(isCellModel);//设置模型参数矢量
    if (rank==root) logger->log(spdlog::level::info, "从网格中更新模型参数到矢量..., size:{}", physicsPtr->octreeVFEM.modelSize);

    /*开始工作*/
    if (rank!=root) localWork(vfemInfo, physicsPtr, rank, size, root, mpiComm);
    else if (!argv_runINV){
        hostSimulation(vfemInfo, physicsPtr, rank, size, root, mpiComm);
    }else{
        hostSimulation(vfemInfo, physicsPtr, rank, size, root, mpiComm);
        // hostInversion();
    }
    if (rank==1) vfemInfo.logInfomation();
    if (rank==1) vfemInfo.log(spdlog::level::info, "rank[{}], finished!", rank);
    MPI_Finalize();
    return 0;
}