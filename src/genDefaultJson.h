#ifndef genDefaultJson_h
#define genDefaultJson_h
#include "../src/eigenJson.h" 
#include "../src/jsonVFEM.h"  

void genPlantXYZ(Eigen::MatrixXd &xyz) {
    double xmin = -4000, dx = 100;
    double ymin = -4000, dy = 100;
    int nx = 81, ny = 81;
    xyz.resize(3,nx*ny);
    /*用sin(xy)函数生成地形数据*/
    for (int i = 0; i < nx; i++) {
        double y = ymin + i*dy;
        for (int j = 0; j < ny; j++) {
            double x = xmin + j*dx;
            double r = std::sqrt(x*x+y*y);
            xyz(0,i*ny+j) = x;
            xyz(1,i*ny+j) = y;
            xyz(2,i*ny+j) = 0.0*std::cos(r/100.0)*std::exp(-r/1000.0)+0.01;
        }
    }
}

void setDefaultGrid(VFEMinfo &vfemInfo) {
    std::shared_ptr<Grid> gridPtr = vfemInfo.getGrid();
    std::shared_ptr<Survey> surveyPtr = vfemInfo.getSurvey();

    /*设置地形信息*/
    Eigen::MatrixXd terine;
    genPlantXYZ(terine);
    gridPtr->terrine_.build_dem_from_matrix(terine);
    gridPtr->terrine_.setMaterial(0.01);/*设置地形界面以下的介质参数(电导率)*/
    gridPtr->terrine_.setDivideDepth(7, 7);

    /*设置异常体信息*/
    Anomaly anomaly1, anomaly2,invRegion;
    anomaly1.setRange(-512, 0, -512, 512, 512-128, 512+128);
    anomaly1.setMaterial(0.02);
    anomaly1.setDivideDepth(8,7,7);
    anomaly1.setAnomalyType(AnomalyType::Anomaly);

    anomaly2.setRange(0, 512, -512, 512, 512-128, 512+128);
    anomaly2.setMaterial(0.005);
    anomaly2.setDivideDepth(8,7,7);
    anomaly2.setAnomalyType(AnomalyType::Anomaly);

    invRegion.setRange(-1000, 1000, -1000, 1000, 100, 1000);
    invRegion.setMaterial(0.01);
    invRegion.setDivideDepth(7,7,7);
    invRegion.setAnomalyType(AnomalyType::InvRegion);

    gridPtr->addAnomaly(anomaly1);
    gridPtr->addAnomaly(anomaly2);
    gridPtr->addAnomaly(invRegion);

}

void setDefaultSurvey(VFEMinfo &vfemInfo) {
    std::shared_ptr<Survey> surveyPtr = vfemInfo.getSurvey();
    std::shared_ptr<Grid> gridPtr = vfemInfo.getGrid();
    /*receivers*/
    double xMin = -1500, dx = 150;
    double yMin = -1500, dy = 150;
    int nx = 21, ny = 21;
    Eigen::MatrixXd recs(3,nx*ny);
    recs.setZero();
    bool isAEM = true;

    for (int i = 0; i < nx; i++) {
        double y = yMin + i*dy;
        for (int j = 0; j < ny; j++) {
            double x = xMin + j*dx;
            recs(0,i*ny+j) = x;
            recs(1,i*ny+j) = y;
            recs(2,i*ny+j) = gridPtr->terrine_.getZ(x,y)+0.1 -50.0*isAEM; /*需要 build_dem_from_matrix*/
        }
    }

    if(isAEM){
        std::vector<double> freqs = {100, 500};
        Eigen::MatrixXd srcLocs(3,1);
        srcLocs << -10.0, 0, 0;
        auto AEMDipole_sPtr = std::make_shared<AEMDipole>("AEM_Dipole_001_test", freqs, srcLocs);
        surveyPtr->sourcePtr_ = AEMDipole_sPtr;
        surveyPtr->receivers_.setFieldType(0,0,0,0,0,1);/*是否接收 Ex,Ey,Ez, Hx,Hy,Hz*/
        surveyPtr->WyRatio = 1e-4;
    }else{
        std::vector<double> freqs = {1};
        std::filesystem::path dataPath = std::filesystem::path(surveyPtr->dataDir_);
        std::string WFEM_Ep_OFilename_ = (dataPath/"WFEM_Ep_Edges.csv").string();
        std::string WFEM_Ep_IFilename_ = (dataPath/"WFEM_Ep_Fields.csv").string();
        auto WFEM_sPtr = std::make_shared<WFEMSource>("WFEM_Source_001_test",freqs, WFEM_Ep_OFilename_, WFEM_Ep_IFilename_);
        surveyPtr->sourcePtr_ = WFEM_sPtr;
        surveyPtr->receivers_.setFieldType(1,0,0,0,0,0);/*是否接收 Ex,Ey,Ez, Hx,Hy,Hz*/
        surveyPtr->WyRatio = 1e-2;
    }

    surveyPtr->receivers_.setReceiverLocs(recs);
    surveyPtr->receivers_.setResolution(10.0);
    surveyPtr->inv_modRegion_ << -1000, 1000, -1000, 1000, 100, 1000;
}

std::string genDefaultVFEMinfo(const std::string& dirName) {
    VFEMinfo vfemInfo;
    vfemInfo.initWorkspace(dirName);
    vfemInfo.initLogger();

    auto logger = vfemInfo.getLogger();
    setDefaultGrid(vfemInfo);
    setDefaultSurvey(vfemInfo);
    std::filesystem::path testJsonPath = std::filesystem::path(vfemInfo.getWorkSpace());
    testJsonPath /= "test.json";
    nlohmann::json j = vfemInfo;
    std::ofstream o(testJsonPath.string()+".tmp");
    o << j.dump(4);
    o.close();
    std::filesystem::rename(testJsonPath.string()+".tmp", testJsonPath.string());
    std::string outString = testJsonPath.string();
    return outString;
}

#endif /* genDefaultJson_h */