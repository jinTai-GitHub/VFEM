#ifndef genDefaultJson_h
#define genDefaultJson_h
#include "../src/eigenJson.h" 
#include "../src/jsonVFEM.h"  

inline double terrain_z(double& x, double& y) {
    double pi = 3.1415926;
    double z = (400 * std::sin(pi * x / 3000) * std::cos(pi * y / 4500) +  // 主山脉，波长6000/9000m
         200 * std::sin(pi * x / 1500 + 1) * std::cos(pi * y / 2000 + 2) +  // 次级山脊
         0*80 * std::sin(2 * pi * x / 600) * std::sin(2 * pi * y / 800) +  // 丘陵
         0*25 * std::sin(2 * pi * x / 150) * std::cos(2 * pi * y / 200));  // 粗糙度
    return z;
}

void genPlantXYZ(Eigen::MatrixXd &xyz) {
    double xmin = -4000, dx = 100;
    double ymin = -4000, dy = 100;
    int nx = 81, ny = 401;
    xyz.resize(3,nx*ny);
    /*用sin(xy)函数生成地形数据*/
    for (int i = 0; i < nx; i++) {
        double x = xmin + i*dx;
        for (int j = 0; j < ny; j++) {
            double y = ymin + j*dy;
            double r = std::sqrt(x*x+y*y);
            xyz(0,i*ny+j) = x;
            xyz(1,i*ny+j) = y;
            xyz(2,i*ny+j) = 0.0*std::cos(r/100.0)*std::exp(-r/1000.0)+0.01;
            // xyz(2,i*ny+j) = terrain_z(x,y)*0.0+0.01;/*地形数据，乘以0.0是为了测试平坦地形的情况，乘以1.0则是正常地形*/
        }
    }
}

void setDefaultGrid(VFEMinfo &vfemInfo) {
    std::shared_ptr<Grid> gridPtr = vfemInfo.getGrid();

    // double gridHalfsize = 3072;
    gridPtr->grid_halfSize_ << 2048*2, 2048*5, 1600;
    gridPtr->grid_origin_   << 0, 4096*2, 400;
    /*设置地形信息*/
    Eigen::MatrixXd terine;
    genPlantXYZ(terine);
    gridPtr->terrine_.build_dem_from_matrix(terine);
    gridPtr->terrine_.setMaterial(0.01);/*设置地形界面以下的介质参数(电导率)*/
    gridPtr->terrine_.setDivideDepth(7, 7);

    /*设置异常体信息*/
    Anomaly anomaly1, anomaly2,sourceAnomaly,invRegion, AEMRefined,AEMRefined_s;
    anomaly1.setRange(-500, 0, -500, 500, 512-128-128, 512+128-128);
    anomaly1.setMaterial(0.02);
    anomaly1.setDivideDepth(9,7,7);
    anomaly1.setAnomalyType(AnomalyType::Anomaly);

    anomaly2.setRange(0, 500, -500, 500, 512-128-128, 512+128-128);
    anomaly2.setMaterial(0.005);
    anomaly2.setDivideDepth(8,7,7);
    anomaly2.setAnomalyType(AnomalyType::Anomaly);

    sourceAnomaly.setRange(-500, 500, 8000*2-500, 8000*2+500, 512-128-128, 512+128-128);
    sourceAnomaly.setMaterial(0.02);
    sourceAnomaly.setDivideDepth(8,7,7);
    sourceAnomaly.setAnomalyType(AnomalyType::Anomaly);

    invRegion.setRange(-1000, 1000, -1000, 8000*2+1000, 100, 1500);
    invRegion.setMaterial(0.01);
    invRegion.setDivideDepth(6,6,6);
    invRegion.setAnomalyType(AnomalyType::InvRegion);

    AEMRefined.setRange(-1200, 1200, -1200, 1200, 0, 100);
    AEMRefined.setMaterial(0.01);
    AEMRefined.setDivideDepth(8,8,8);
    AEMRefined.setAnomalyType(AnomalyType::Refined);

    AEMRefined_s.setRange(-200, 200, 16000-200, 16000+200, -20, 100);
    AEMRefined_s.setMaterial(0.01);
    AEMRefined_s.setDivideDepth(8,8,8);
    AEMRefined_s.setAnomalyType(AnomalyType::Refined);

    gridPtr->addAnomaly(AEMRefined);
    gridPtr->addAnomaly(AEMRefined_s);
    gridPtr->addAnomaly(anomaly1);
    gridPtr->addAnomaly(anomaly2);
    gridPtr->addAnomaly(sourceAnomaly);
    gridPtr->addAnomaly(invRegion);
}

void setAEMSurvey(VFEMinfo& vfemInfo, std::shared_ptr<Survey>& surveyPtr, std::shared_ptr<Grid>& gridPtr) {
    /*receivers*/
    double xMin = -800, dx = 80;
    double yMin = -800, dy = 80;
    int nx = 21, ny = 21;
    Eigen::MatrixXd recs(3,nx*ny);
    recs.setZero();
    for (int i = 0; i < nx; i++) {
        double y = yMin + i*dy;
        for (int j = 0; j < ny; j++) {
            double x = xMin + j*dx;
            recs(0,i*ny+j) = x;
            recs(1,i*ny+j) = y;
            recs(2,i*ny+j) = gridPtr->terrine_.getZ(x,y)-50.0; /*需要 build_dem_from_matrix*/
        }
    }
    std::vector<double> freqs = {500, 1000};
    Eigen::MatrixXd srcLocs(3,1);
    srcLocs << -10.0, 0.0, 0.0;
    auto AEMDipole_sPtr = std::make_shared<AEMDipole>("AEM_Dipole_001_", freqs, srcLocs);
    AEMDipole_sPtr->setAirEC(1e-6);/*设置计算中空气电导率(背景场介质电导率)*/
    surveyPtr->sourcePtr_ = AEMDipole_sPtr;
    surveyPtr->receivers_.setFieldType(0,0,0,0,0,1);/*是否接收 Ex, Ey, Ez, Hx, Hy, Hz*/
    surveyPtr->WyRatio = 1e-4;
    surveyPtr->receivers_.setReceiverLocs(recs);
    surveyPtr->receivers_.setResolution(10.0);
    surveyPtr->inv_modRegion_ << -1000, 1000, -1000, 1000, 100, 1000;
    surveyPtr->AEM_IEArea<<-600, 600, -600, 600, 0, 600;/*AEM积分方程的积分区域*/
    /*设置背景场参数*/
    surveyPtr->bgDepth.clear();
    surveyPtr->bgEC.clear();
    surveyPtr->bgEC.push_back(AEMDipole_sPtr->getAirEC());
}

void setWFEMSurvey(VFEMinfo& vfemInfo, std::shared_ptr<Survey>& surveyPtr, std::shared_ptr<Grid>& gridPtr) {
    /*receivers*/
    double xMin = -1500, dx = 150;
    double yMin = -1500, dy = 150;
    int nx = 21, ny = 21;
    int addTunnelPts = 0;
    Eigen::MatrixXd recs(3,nx*ny + addTunnelPts);
    recs.setZero();

    for (int i = 0; i < nx; i++) {
        double y = yMin + i*dy;
        for (int j = 0; j < ny; j++) {
            double x = xMin + j*dx;
            recs(0,i*ny+j) = x;
            recs(1,i*ny+j) = y;
            recs(2,i*ny+j) = gridPtr->terrine_.getZ(x,y)+0.1; /*需要 build_dem_from_matrix*/
        }
    }

    /*设置源信息*/
    double xMin_tunnel = -1000, dx_tunnel = 100;
    for (int i = 0; i < addTunnelPts; i++) {
        double x = xMin_tunnel + i*dx_tunnel;
        recs(0,nx*ny+i) = x;
        recs(1,nx*ny+i) = 0.0;
        recs(2,nx*ny+i) = gridPtr->terrine_.getZ(x,0.0) + 50.0; /*需要 build_dem_from_matrix*/
    }

    std::vector<double> freqs = {100, 200};
    std::filesystem::path dataPath = std::filesystem::path(surveyPtr->dataDir_);
    std::string WFEM_Ep_OFilename_ = (dataPath/"WFEM_Ep_Edges.csv").string();
    std::string WFEM_Ep_IFilename_ = (dataPath/"WFEM_Ep_Fields.csv").string();

    auto WFEM_sPtr = std::make_shared<WFEMSource>("WFEM_Source_001_", freqs, WFEM_Ep_OFilename_, WFEM_Ep_IFilename_);
    surveyPtr->sourcePtr_ = WFEM_sPtr;
    surveyPtr->receivers_.setFieldType(1,0,0,0,0,0);/*是否接收 Ex,Ey,Ez, Hx,Hy,Hz*/
    surveyPtr->WyRatio = 1e-2;

    surveyPtr->receivers_.setReceiverLocs(recs);
    surveyPtr->receivers_.setResolution(5.0);
    surveyPtr->inv_modRegion_ << -1000, 1000, -1000, 8000*2+1000, 100, 1500;

    /*设置背景场参数*/
    surveyPtr->bgDepth.clear();
    surveyPtr->bgEC.clear();
    surveyPtr->bgDepth.push_back(0.0);
    surveyPtr->bgEC.push_back(1e-6);/*设置计算中空气电导率(背景场介质电导率)*/
    surveyPtr->bgEC.push_back(1e-2);/*设置背景场第二层的depth参数, 这个层的电导率就是AEM的背景场电导率*/
}

std::string genDefaultJointInfo(const std::string& dirName) {
    VFEMinfo vfemInfo;
    vfemInfo.initWorkspace(dirName);
    vfemInfo.logInfo_->logLevel_ = spdlog::level::info;
    vfemInfo.initLogger();
    auto logger = vfemInfo.getLogger();
    setDefaultGrid(vfemInfo);
    std::shared_ptr<Survey> AEMsurvey= std::make_shared<Survey>();
    std::shared_ptr<Survey> WFEMsurvey = std::make_shared<Survey>();
    std::shared_ptr<Grid> gridPtr = vfemInfo.getGrid();
    AEMsurvey->obsData_Filename_ = "AEM001_"+AEMsurvey->obsData_Filename_;
    AEMsurvey->recData_Filename_ = "AEM001_"+AEMsurvey->recData_Filename_;
    WFEMsurvey->obsData_Filename_ = "WFEM001_"+WFEMsurvey->obsData_Filename_;
    WFEMsurvey->recData_Filename_ = "WFEM001_"+WFEMsurvey->recData_Filename_;
    AEMsurvey->initSurveyPath(vfemInfo.getSurveyPath());
    WFEMsurvey->initSurveyPath(vfemInfo.getSurveyPath());
    vfemInfo.surveys_.clear();
    // vfemInfo.surveys_.push_back(AEMsurvey);
    vfemInfo.surveys_.push_back(WFEMsurvey);
    setAEMSurvey(vfemInfo, AEMsurvey, gridPtr);
    setWFEMSurvey(vfemInfo, WFEMsurvey, gridPtr);
    std::filesystem::path testJsonPath = std::filesystem::path(vfemInfo.getWorkSpace());
    testJsonPath /= "main.json";
    nlohmann::json j = vfemInfo;
    std::ofstream o(testJsonPath.string()+".tmp");
    o << j.dump(4);
    o.close();
    std::filesystem::rename(testJsonPath.string()+".tmp", testJsonPath.string());
    std::string outString = testJsonPath.string();
    // vfemInfo.logInfomation();
    return outString;
}

#endif /* genDefaultJson_h */