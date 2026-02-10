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

void genGrid(std::shared_ptr<Grid>& gridPtr, std::shared_ptr<Survey>& sureyPtr, std::shared_ptr<PhysicsFDEM<double>>& physicsPtr){
    Terrine& terrine = gridPtr->terrine_;
    std::shared_ptr<Source> sourcePtr = sureyPtr->sourcePtr_->clonePtr();
    SourceType sourceType = sourcePtr->getType();
    OctreeVFEMmpi& octree = physicsPtr->octreeVFEM;
    /*地形*/
    terrine.build_dem_from_matrix(terrine.terrineXYZ_);
    double targetBBox[6];
    terrine.getBoundingBox(targetBBox[0], targetBBox[1], targetBBox[2], targetBBox[3], targetBBox[4], targetBBox[5]);
    gridPtr->log(spdlog::level::info, "terrine BBox: [{:.1f}~{:.1f}, {:.1f}~{:.1f}, {:.1f}~{:.1f}], Depth:[{},{}], divide...", 
        targetBBox[0], targetBBox[1], targetBBox[2], targetBBox[3], targetBBox[4], targetBBox[5],
        terrine.minDepth_,terrine.maxDepth_);
    
    auto setALLMaterial = [&gridPtr](double x, double y, double z)->double{
        return gridPtr->getMaterial(x,y,z); /*赋予材质参数*/
    };
    octree.subdivideWithMetralFunc(terrine.maxDepth_, terrine.minDepth_, 0.01, targetBBox, 6, terrine);/*terrine 有operator(x,y,z)*/
    /*异常体*/
    for(auto anomoly : gridPtr->anomalies_){
        gridPtr->log(spdlog::level::info, "anomoly BBox: {:.1f}~{:.1f}, {:.1f}~{:.1f}, {:.1f}~{:.1f}, Depth:[{},{}], divide...",
            anomoly.range_[0], anomoly.range_[1], anomoly.range_[2], anomoly.range_[3], anomoly.range_[4], anomoly.range_[5],
            anomoly.minDepth_,anomoly.maxDepth_);
        octree.subdivideWithMetralFunc(anomoly.maxDepth_, anomoly.minDepth_, 0.01, 
                                    anomoly.range_.data(), anomoly.range_.size(), anomoly, anomoly.maxInnerDepth_);
    }
    /*测点*/
    if (sourceType != SourceType::AEM_LOOP && sourceType != SourceType::AEM_Dipole){
        int receDepth = gridPtr->getNearDepth(sureyPtr->receivers_.resolution_);
        gridPtr->log(spdlog::level::info, "receivers PtNum:{}, Depth:{}, resolution:{:.2f}, divide...",
                sureyPtr->receivers_.rec_pos_.cols(), receDepth, sureyPtr->receivers_.resolution_);
        octree.subdividePoints(sureyPtr->receivers_.rec_pos_.data(), 
                            sureyPtr->receivers_.rec_pos_.cols(), 
                            receDepth);
    }
    /**/
    octree.subdivideByECcheck(1e-2, gridPtr->grid_maxDepth_, gridPtr->grid_minDepth_);
    octree.subdivideBalanced();

    gridPtr->log(spdlog::level::info, "set material...");
    octree.setMetrialWithFunc(setALLMaterial);
    octree.updateIndex();
}

int main (int argc, char *argv[]) {
    // 初始化 MPI
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    std::string loadJson;
    char chPtr[1024];
    if(rank==0){
        // std::filesystem::path testJsonPath = std::filesystem::path(argv[1]);
        loadJson = genDefaultVFEMinfo("./workspace/loadTest");
        strcpy(chPtr, loadJson.c_str());
        MPI_Bcast(chPtr, 1024, MPI_CHAR, 0, MPI_COMM_WORLD);//广播路径
    }else{
        MPI_Bcast(chPtr, 1024, MPI_CHAR, 0, MPI_COMM_WORLD);//广播路径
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
    logger->log(spdlog::level::info, "源工作方式：{}, 工作模式：{}", Source::getTypeName(sourceType), worktype==0?"AEM":"WFEM");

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
    genGrid(gridPtr, sureyPtr, physicsPtr);
    if (rank == 0) { // output octree
        physicsPtr->octreeVFEM.toVTKFile(gridPtr->grid_Filename_.c_str());
        logger->log(spdlog::level::info, "outGrid is:{}", gridPtr->grid_Filename_);
    }//endif

    /*生成反演区域*/
    if (rank==1) vfemInfo.logInfomation();
    if (rank==1) vfemInfo.log(spdlog::level::info, "rank[{}], finished!", rank);
    MPI_Finalize();
    return 0;
}