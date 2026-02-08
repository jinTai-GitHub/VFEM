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
            xyz(2,i*ny+j) = 100.0*std::cos(r)*std::exp(-r/1000.0);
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

    /*设置异常体信息*/
    Anomaly anomaly1, anomaly2;
    anomaly1.setRange(-512, 0, -512, 512, 512-128, 512+128);
    anomaly1.setMaterial(0.02);
    anomaly1.setDivideDepth(8,7,7);
    anomaly2.setRange(0, 512, -512, 512, 512-128, 512+128);
    anomaly2.setMaterial(0.005);
    anomaly1.setDivideDepth(8,7,7);

    gridPtr->addAnomaly(anomaly1);
    gridPtr->addAnomaly(anomaly2);
}

void setDefaultSurvey(VFEMinfo &vfemInfo) {
    std::shared_ptr<Survey> surveyPtr = vfemInfo.getSurvey();
}

int main (int argc, char *argv[]) {
    using namespace nlohmann;
    VFEMinfo vfemInfo;
    vfemInfo.initWorkspace();
    vfemInfo.initLogger();
    auto logger = vfemInfo.getLogger();
    
    setDefaultGrid(vfemInfo);
    setDefaultSurvey(vfemInfo);


    std::filesystem::path testJsonPath = std::filesystem::path(vfemInfo.getWorkSpace());
    testJsonPath /= "test.json";
    json j = vfemInfo;
    std::ofstream o(testJsonPath.string());
    o << j.dump(4);
    o.close();

    std::ifstream i(testJsonPath.string());
    i >> j;
    i.close();
    VFEMinfo vfemInfo2 = j;
    vfemInfo2.setLogger(vfemInfo.getLogger());
    // vfemInfo2.initWorkspace();
    vfemInfo2.initLogger();
    // vfemInfo.logInfomation();
    vfemInfo2.logInfomation();
    std::cout << "success!"<< std::endl;
    return 0;
}