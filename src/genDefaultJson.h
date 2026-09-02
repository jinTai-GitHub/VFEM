#ifndef genDefaultJson_h
#define genDefaultJson_h
#include "../src/eigenJson.h" 
#include "../src/jsonVFEM.h"  

void genPlantXYZ(Eigen::MatrixXd &xyz, bool setTerrain = true) {
    double xmin = -4000, dx = 50;
    double ymin = -4000, dy = 50;
    int nx = 161, ny = 161;
    xyz.resize(3, nx * ny);

    // 使用多层正弦/余弦叠加 + 高斯山峰来生成自然多变的地形
    auto terrain = [&](double x, double y) -> double {
        double z = 0.0;

        // 1. 大尺度缓慢起伏 (低频)
        z += 80.0 * std::sin(x / 1200.0) * std::cos(y / 900.0);
        z += 60.0 * std::sin((x + y) / 1500.0 + 1.2);

        // 2. 中尺度地形起伏
        z += 40.0 * std::sin(x / 400.0 + 0.5) * std::cos(y / 350.0 + 2.1);
        z += 30.0 * std::sin(x / 300.0 - y / 500.0 + 0.8);
        z += 25.0 * std::cos(x / 250.0) * std::sin(y / 450.0 + 1.5);

        // 3. 小尺度细节
        z += 15.0 * std::sin(x / 120.0 + 2.3) * std::cos(y / 100.0 - 0.7);
        z += 10.0 * std::sin((x - y) / 80.0 + 3.1);
        z += 8.0  * std::cos(x / 60.0 + 1.0) * std::sin(y / 70.0 + 4.2);

        // 4. 几个独立的局部山峰/山谷 (高斯型)
        auto gauss = [&](double cx, double cy, double amp, double sigma) -> double {
            double dx_ = x - cx;
            double dy_ = y - cy;
            return amp * std::exp(-(dx_ * dx_ + dy_ * dy_) / (2.0 * sigma * sigma));
        };

        z += gauss(-1500, -1200,  120.0, 600.0); // 西北大丘陵
        z += gauss( 1800,  1000,  -90.0, 700.0); // 东南盆地
        z += gauss( -500,  2000,   70.0, 400.0); // 北边小山
        z += gauss( 2000, -1800,  -60.0, 500.0); // 西南低洼
        // z += gauss(    0,     0,   50.0, 300.0); // 中心小丘
        z += gauss(-2500,  1500,   55.0, 350.0); // 西南偏西小丘
        z += gauss( 1200, -500,   -45.0, 280.0); // 东部小盆地

        // 5. 整体衰减，使边界趋于平缓（可选）
        double r = std::sqrt(x * x + y * y);
        double boundaryFade = 1.0 - std::exp(-(4500.0 - r) / 800.0);
        if (boundaryFade < 0.0) boundaryFade = 0.0;
        z *= boundaryFade;

        return z + 5.0; // 整体抬升，避免大量负值贴近0
    };

    for (int i = 0; i < nx; i++) {
        double y = ymin + i * dy;
        for (int j = 0; j < ny; j++) {
            double x = xmin + j * dx;
            xyz(0, i * ny + j) = x;
            xyz(1, i * ny + j) = y;
            xyz(2, i * ny + j) = terrain(x, y)*setTerrain;
        }
    }
}

void setDefaultGrid(VFEMinfo &vfemInfo) {
    std::shared_ptr<Grid> gridPtr = vfemInfo.getGrid();

    // double gridHalfsize = 3072;
    gridPtr->grid_halfSize_ << 2048.0,2048.0,1024.0;
    gridPtr->grid_origin_   << 0, 0, 512;
    /*设置地形信息*/
    Eigen::MatrixXd terine;
    genPlantXYZ(terine, false);
    gridPtr->terrine_.build_dem_from_matrix(terine);
    gridPtr->terrine_.setMaterial(0.01);/*设置地形界面以下的介质参数(电导率)*/
    gridPtr->terrine_.setDivideDepth(8, 8);

    /*设置异常体信息*/
    Anomaly anomaly1, anomaly2, invRegion, AEMRefined;
    anomaly1.setRange(-500, 0, -500, 500, 0,500);
    anomaly1.setMaterial(0.01);
    anomaly1.setDivideDepth(7,7,7);
    anomaly1.setAnomalyType(AnomalyType::Anomaly);
    // anomaly1.setRange(-500, 0, -500, 500, 512-128-128, 512+128-128);
    // anomaly1.setMaterial(0.02);
    // anomaly1.setDivideDepth(8,7,7);
    // anomaly1.setAnomalyType(AnomalyType::Anomaly);

    // anomaly2.setRange(0, 500, -500, 500, 512-128-128, 512+128-128);
    // anomaly2.setMaterial(0.005);
    // anomaly2.setDivideDepth(8,7,7);
    // anomaly2.setAnomalyType(AnomalyType::Anomaly);

    // invRegion.setRange(-1000, 1000, -1000, 1000, 100, 1000);
    // invRegion.setMaterial(0.01);
    // invRegion.setDivideDepth(7,7,7);
    // invRegion.setAnomalyType(AnomalyType::InvRegion);


    // AEMRefined.setRange(-500, 500, -500, 500, 0, 500);
    // AEMRefined.setMaterial(0.01);
    // AEMRefined.setDivideDepth(8,8,8);
    // AEMRefined.setAnomalyType(AnomalyType::Refined);

    // gridPtr->addAnomaly(AEMRefined);
    gridPtr->addAnomaly(anomaly1);
    // gridPtr->addAnomaly(anomaly2);
    // gridPtr->addAnomaly(invRegion);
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
    surveyPtr->AEM_IEArea<<-1000, 1000, -1000, 1000, -1000, 1000;/*AEM积分方程的积分区域*/
    /*设置背景场参数*/
    surveyPtr->bgDepth.clear();
    surveyPtr->bgEC.clear();
    surveyPtr->bgEC.push_back(AEMDipole_sPtr->getAirEC());
}

void setAEMSurveySignalPt(VFEMinfo& vfemInfo, std::shared_ptr<Survey>& surveyPtr, std::shared_ptr<Grid>& gridPtr) {
    /*receivers*/
    double xMin = 10, dx = 80;
    double yMin = -0, dy = 80;
    int nx = 1, ny = 1;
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
    std::vector<double> freqs = {100, 1000, 10000};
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
    surveyPtr->AEM_IEArea<<-1000, 1000, -1000, 1000, -1000, 1000;/*AEM积分方程的积分区域*/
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
    Eigen::MatrixXd recs(3,nx*ny + nx);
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
    for (int i = 0; i < nx; i++) {
        double x = xMin_tunnel + i*dx_tunnel;
        recs(0,nx*ny+i) = x;
        recs(1,nx*ny+i) = 0.0;
        recs(2,nx*ny+i) = gridPtr->terrine_.getZ(x,0.0) + 50.0; /*需要 build_dem_from_matrix*/
    }

    std::vector<double> freqs = {1, 10, 100, 200};
    std::filesystem::path dataPath = std::filesystem::path(surveyPtr->dataDir_);
    std::string WFEM_Ep_OFilename_ = (dataPath/"WFEM_Ep_Edges.csv").string();
    std::string WFEM_Ep_IFilename_ = (dataPath/"WFEM_Ep_Fields.csv").string();

    auto WFEM_sPtr = std::make_shared<WFEMSource>("WFEM_Source_001_", freqs, WFEM_Ep_OFilename_, WFEM_Ep_IFilename_);
    surveyPtr->sourcePtr_ = WFEM_sPtr;
    surveyPtr->receivers_.setFieldType(1,0,0,0,0,0);/*是否接收 Ex,Ey,Ez, Hx,Hy,Hz*/
    surveyPtr->WyRatio = 1e-2;

    surveyPtr->receivers_.setReceiverLocs(recs);
    surveyPtr->receivers_.setResolution(5.0);
    surveyPtr->inv_modRegion_ << -1000, 1000, -1000, 1000, 100, 1000;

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
    vfemInfo.surveys_.push_back(AEMsurvey);
    // vfemInfo.surveys_.push_back(WFEMsurvey);
    setAEMSurveySignalPt(vfemInfo, AEMsurvey, gridPtr);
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