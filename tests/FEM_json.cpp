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
    std::unique_ptr<Source> sourcePtr = sureyPtr->source;

    SourceType sourceType = sureyPtr->source->sourceType;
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
    double mayMods[6]={inv_modRegion_[0], inv_modRegion_[1], inv_modRegion_[2], inv_modRegion_[3], inv_modRegion_[4], inv_modRegion_[5]};
    auto isCellModel = [&mayMods](double x, double y, double z) -> bool {
        if(x>mayMods[0] && x<mayMods[1] && y>mayMods[2] && y<mayMods[3] && z>mayMods[4] && z<mayMods[5]) return true;
        return false;
    };


    std::string outPrimaryFieldFile,readPrimaryFieldFile;
    if (worktype==1) {

    }

    std::string outEp_INV_File = "./outs/WFEM2026/inversion/primaryFieldsINV.csv";
    std::string readEp_INV_File = "./outs/WFEM2026/inversion/primaryFieldsINV_read.csv";

    std::string outObsDataFile = "./outs/WFEM2026/inversion/obsData.csv";
    std::string outReConstructDataFile = "./outs/WFEM2026/inversion/reConstructData.csv";
    std::string outFWDGridFile = "./outs/WFEM2026/inversion/fwdGrid_morden.vtk";
    std::string outINVGridFile = "./outs/WFEM2026/inversion/invGrid_morden.vtk";

    std::string outINVModcsvFile = "./outs/WFEM2026/inversion/invMods.csv";



    if (rank==1) vfemInfo.logInfomation();
    if (rank==1) vfemInfo.log(spdlog::level::info, "rank[{}], finished!", rank);
    MPI_Finalize();
    return 0;
}