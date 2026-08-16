#ifndef jsonVFEM_H
#define jsonVFEM_H
#include "eigenJson.h"
#include "LoggerSpdlog.h"
#include <algorithm>
#include "TerrainFMM.h"
#include "Source.h"

enum class DipoleType {Electric/*电偶极子 */,Magnetic /*磁偶极子*/, Unknown=-1,};
// enum class SourceType {ElecDipoles/*电偶极子 */,MagDipoles/*磁偶极子 */, FieldFromFile/*从文件中读取一次场*/, Unknown=-1,};
enum class FieldType  {Ex,Ey,Ez,Hx,Hy,Hz, Unknown=-1};
enum class WorkType   {AEM,WFEM};
enum class AnomalyType {Anomaly, InvRegion, Refined, Unknown=-1};
// map TaskState values to JSON as strings
NLOHMANN_JSON_SERIALIZE_ENUM( DipoleType,   {{DipoleType::Electric, "Electric"},{DipoleType::Magnetic, "Magnetic"},{DipoleType::Unknown, nullptr},});
// NLOHMANN_JSON_SERIALIZE_ENUM( SourceType,   {{SourceType::ElecDipoles, "ElecDipoles"},{SourceType::MagDipoles, "MagDipoles"},{SourceType::FieldFromFile, "FieldFromFile"},{SourceType::Unknown, nullptr},});
NLOHMANN_JSON_SERIALIZE_ENUM( FieldType,    {{FieldType::Ex, "Ex"}, {FieldType::Ey, "Ey"},{FieldType::Ez, "Ez"},{FieldType::Hx, "Hx"},{FieldType::Hy, "Hy"},{FieldType::Hz, "Hz"},{FieldType::Unknown, nullptr},});
NLOHMANN_JSON_SERIALIZE_ENUM( WorkType,     {{WorkType::AEM, "AEM"}, {WorkType::WFEM, "WFEM"},});
NLOHMANN_JSON_SERIALIZE_ENUM( AnomalyType,  {{AnomalyType::Anomaly, "Anomaly"},{AnomalyType::InvRegion, "InvRegion"}, {AnomalyType::Refined, "Refined"}, {AnomalyType::Unknown, nullptr},});

class Receiver{
    public:
        std::string name_ = "receiver_0001";
        Eigen::MatrixXd rec_pos_ = Eigen::MatrixXd::Zero(3, 1);// 3xN, 接收器位置
        Eigen::MatrixXi rec_FieldType_ = Eigen::MatrixXi::Zero(6, 1);/*是否接收 Ex,Ey,Ez, Hx,Hy,Hz*/
        double resolution_ = 10.0;
        Receiver(){};
        void setReceiverLocs(const Eigen::MatrixXd& locs){rec_pos_ = locs;};
        int  getReceiverNum() const { return rec_pos_.cols();};
        void getReceiverLocs(Eigen::MatrixXd& locs) const { locs = rec_pos_;};
        void getFieldType(Eigen::MatrixXi& fieldType) const {
            Eigen::MatrixXi mat61(6,1);
            mat61<<rec_FieldType_(0), rec_FieldType_(1), rec_FieldType_(2), rec_FieldType_(3), rec_FieldType_(4), rec_FieldType_(5);
            fieldType.resize(6, rec_pos_.cols());
            fieldType = mat61.replicate(1, rec_pos_.cols());
        };
        void setResolution(const double& resolution){resolution_ = resolution;};
        void setFieldType(const int& Ex, const int& Ey, const int& Ez, const int& Hx, const int& Hy, const int& Hz){
            rec_FieldType_<< Ex, Ey, Ez, Hx, Hy, Hz;};
        std::string getFieldType() const {
            std::string fieldType="";
            std::string fieldTypeList[6] = {"Ex", "Ey", "Ez", "Hx", "Hy", "Hz"};
            for (int i = 0; i < 6; i++) {
                if (rec_FieldType_(i, 0) == 1) fieldType += fieldTypeList[i] + ", ";
            }
            if (rec_FieldType_.sum() == 0) fieldType = "None";
            return fieldType;
        };
        NLOHMANN_DEFINE_TYPE_INTRUSIVE(Receiver, rec_pos_, rec_FieldType_, resolution_);
};

class Anomaly{
    public:
        AnomalyType type_ = AnomalyType::Anomaly;
        std::vector<double> range_={-1.0, 1.0, -1.0, 1.0, -1.0, 1.0};
        double material_=-998.0;
        int maxDepth_ = 20, minDepth_=5, maxInnerDepth_=5;
        Anomaly(){};
        void setRange(const double& xmin, const double& xmax, const double& ymin, const double& ymax, const double& zmin, const double& zmax){range_ = {xmin, xmax, ymin, ymax, zmin, zmax};}
        void setAnomalyType(const AnomalyType& type){type_ = type;};
        void setDivideDepth(const int& maxDepth, const int& minDepth, const int& maxInnerDepth=-1){
            maxDepth_ = maxDepth>=minDepth?maxDepth:minDepth;
            minDepth_ = minDepth<=maxDepth?minDepth:maxDepth;
            if (maxInnerDepth == -1) {maxInnerDepth_ = maxDepth_;}
            else{maxInnerDepth_ = maxInnerDepth;}
            }
        void setMaterial(const double& material){material_ = material;};
        double getMaterial() const { return material_; };
        /*double operator(x,y,z) 返回负数表示点(x,y,z)在内部*/
        double operator()(double x, double y, double z) const {   
            if (x < range_[0] || x > range_[1] || y < range_[2] || y > range_[3] || z < range_[4] || z > range_[5])  return 1;
            return -1;};
        NLOHMANN_DEFINE_TYPE_INTRUSIVE(Anomaly, type_, range_, material_, maxDepth_, minDepth_, maxInnerDepth_);
};


class Terrine: public logsNS::Logger{
    public:
        Eigen::MatrixXd terrineXYZ_; // 3xN
        int maxDepth_ = 20, minDepth_ = 5;
        double resolutionX_= 5.0, resolutionY_ = 5.0;
        double maxDistFMM_ = 1e6;
        double material_=-999.0;
        Terrine(){};
        void setMaterial(double material){material_ = material;};
        double getMaterial(){return material_;};
        void setDivideDepth(const int& maxDepth, const int& minDepth){
            maxDepth_ = maxDepth>=minDepth?maxDepth:minDepth;
            minDepth_ = minDepth<=maxDepth?minDepth:maxDepth;};
        void build_dem_from_matrix(Eigen::MatrixXd terrineXYZ){
            terrineXYZ_ = terrineXYZ;
            xmin = terrineXYZ_.rowwise().minCoeff()[0];
            xmax = terrineXYZ_.rowwise().maxCoeff()[0];
            ymin = terrineXYZ_.rowwise().minCoeff()[1];
            ymax = terrineXYZ_.rowwise().maxCoeff()[1];
            x0_= xmin, y0_ = ymin;
            nx_ = (xmax - xmin) / resolutionX_ + 1; 
            ny_ = (ymax - ymin) / resolutionY_ + 1;
            dem_.assign(nx_ * ny_, std::numeric_limits<double>::quiet_NaN());
            /*把点云的值赋值到dem_对应位置*/
            for (int i = 0; i < terrineXYZ_.cols(); i++) {
                double z_at = terrineXYZ_(2, i);/*当前遍历的点高度*/
                int ix = (terrineXYZ_(0, i) - x0_) / resolutionX_, iy = (terrineXYZ_(1, i) - y0_) / resolutionY_;
                ix = std::clamp(ix, 0, nx_ - 1);
                iy = std::clamp(iy, 0, ny_ - 1);
                int loc = ix + iy * nx_;/*离当前点最近的dem_格点*/
                if (std::isnan(dem_[loc])) {
                    dem_[loc] = z_at;
                }else{
                    dem_[loc] = 0.5 * (dem_[loc] + z_at);
                }
            }
            /*再填充dem_中的空元素*/
            TerrainFMM fmmDEM(dem_, nx_, ny_, x0_, y0_, resolutionX_, resolutionY_);
            fmmDEM.fill(maxDistFMM_);
            dem_ = fmmDEM.getDEM();
        };
        /*若处于地形下方(z轴向下, z>surface), 返回-1*/
        double operator()(const double& x, const double& y, const double& z) {
            /*判断一个点是否在面的下方*/
            int ix = (x - x0_) / resolutionX_, iy = (y - y0_) / resolutionY_;
            ix = std::clamp(ix, 0, nx_ - 1);
            iy = std::clamp(iy, 0, ny_ - 1);
            int loc = ix + iy * nx_;
            double returnVal = (z>=dem_[loc])? -1:1;
            return returnVal;
        };
        double getZ(double x, double y) {
            int ix = (x - x0_) / resolutionX_, iy = (y - y0_) / resolutionY_;
            ix = std::clamp(ix, 0, nx_ - 1);
            iy = std::clamp(iy, 0, ny_ - 1);
            int loc = ix + iy * nx_;
            /*检测是否生成了dem*/
            if (dem_.empty()) {
                log(spdlog::level::info, "terrine.getZ({},{})=0.0 since dem_ is empty", x, y);
                return 0.0;
            }
            return dem_[loc];
        };
        void getDemClouds(std::vector<Eigen::MatrixXd>& demClouds, std::vector<int>& depths){
            /*把dem数据按照光滑程度，与Depth 对应, 最光滑点~最陡峭 => minDepth~maxDepth,
            然后把每组数据生成Eigen::MatrixXd, 最后输出到demCloud 和depths
            */
            depths.clear();
            demClouds.clear();
            int nDepth = maxDepth_ - minDepth_ + 1;
            depths.resize(nDepth);
            for (int i = 0; i < nDepth; i++) depths[i] = minDepth_ + i;
            /*若只有一个深度，不需要分组*/
            if(nDepth==1) {
                Eigen::MatrixXd demCloud_signal(3,nx_ * ny_);
                /*把每个点的数据分发到这一个demClouds*/
                for (int i = 0; i < nx_ * ny_; i++) {
                    demCloud_signal.col(i)<< x0_ + i % nx_ * resolutionX_, y0_ + i / nx_ * resolutionY_, dem_[i];
                }
                demClouds.push_back(demCloud_signal);
                return;
            }
            /*计算每个点的梯度*/
            Eigen::MatrixXd grad = Eigen::MatrixXd::Zero(2, nx_*ny_);
            Eigen::SparseMatrix<double> diffX, diffY;
            std::vector<Eigen::Triplet<double>> diffX_triplets, diffY_triplets;
            Eigen::Map<Eigen::MatrixXd> demMap(dem_.data(), nx_, ny_);
            Eigen::MatrixXd demExpanded = Eigen::MatrixXd::Zero(nx_ + 2, ny_ + 2);
            demExpanded.block(1, 1, nx_, ny_) = demMap;
            Eigen::MatrixXd kernel(3,3);// 8邻域 Laplacian（包含对角线）
            kernel <<  1,  1,  1,
                    1, -8,  1,
                    1,  1,  1;
            Eigen::MatrixXd smoothMat(nx_, ny_);
            for (int i = 0; i < nx_; i++) {
                for (int j = 0; j < ny_; j++) {
                    smoothMat(i, j) = kernel.cwiseProduct(demExpanded.block(i, j, 3, 3)).sum();
                }
            }
            demExpanded.resize(0, 0);
            kernel.resize(0, 0);
            double smoothMax = smoothMat.maxCoeff(), smoothMin = smoothMat.minCoeff();
            /*计算每个点的深度*/
            std::vector<int> depthEach(nx_*ny_);
            std::vector<int> depthCount(nDepth,0);/*每个深度的点数量*/
            demClouds.resize(nDepth);
            for (int i = 0; i < depthEach.size(); i++) {
                int addDepth = (int)((smoothMat(i) - smoothMin) / (smoothMax - smoothMin) * (nDepth - 1));
                depthEach[i] = minDepth_ + addDepth;
                depthCount[addDepth]++;
            }
            /*根据统计数据，生成每个深度的点云*/
            for (int i = 0; i < nDepth; i++) demClouds[i].resize(3, depthCount[i]);
            /*把每个点的数据分发到对应的demClouds*/
            for (int i = 0; i < depthEach.size(); i++) {
                int depth = depthEach[i];
                demClouds[depth - minDepth_].col(depthCount[depth - minDepth_]-1)<< x0_ + i % nx_ * resolutionX_, y0_ + i / nx_ * resolutionY_, dem_[i];
                depthCount[depth - minDepth_]--;
            }
        };
        void getBoundingBox(double& xmin, double& xmax, double& ymin, double& ymax, double& zmin, double& zmax) {
            xmin = terrineXYZ_.rowwise().minCoeff()[0]-resolutionX_/2.0;
            xmax = terrineXYZ_.rowwise().maxCoeff()[0]+resolutionX_/2.0;
            ymin = terrineXYZ_.rowwise().minCoeff()[1]-resolutionY_/2.0;
            ymax = terrineXYZ_.rowwise().maxCoeff()[1]+resolutionY_/2.0;
            zmin = terrineXYZ_.rowwise().minCoeff()[2];
            zmax = terrineXYZ_.rowwise().maxCoeff()[2];
            zmin -= 0.01*(zmax-zmin);
            zmax += 1e20;
        };

        NLOHMANN_DEFINE_TYPE_INTRUSIVE(Terrine, terrineXYZ_, maxDepth_, minDepth_, resolutionX_, resolutionY_, maxDistFMM_, material_);
    private:
        std::vector<double> dem_;
        double xmin = 0.0, xmax = 0.0, ymin = 0.0, ymax = 0.0;
        double x0_ = 0.0, y0_ = 0.0;
        int nx_ = 1, ny_ = 1;
        
};

class Grid: public logsNS::Logger{
    public:
        /*网格信息*/
        Eigen::Vector3d grid_origin_= Eigen::Vector3d::Zero();
        Eigen::Vector3d grid_halfSize_ = Eigen::Vector3d::Ones();
        int grid_maxDepth_=20, grid_minDepth_=5;
        std::string gridDir_ = "./workspace/grid";
        std::string grid_Filename_ = "grid_.vtk";
        double material_ = 1e-6;

        /*地形*/
        Terrine terrine_;
        /*Anomaly*/
        std::vector<Anomaly> anomalies_;

        Grid(){grid_halfSize_<< 3.0*std::pow(2,10), 3.0*std::pow(2,10), 3.0*std::pow(2,10);};
        void addAnomaly(const Anomaly& anomaly){anomalies_.push_back(anomaly);}
        void initGridPath(){
            std::filesystem::path gridPath(gridDir_);
            if (!std::filesystem::exists(gridPath)) std::filesystem::create_directories(gridPath);
            grid_Filename_ = (gridPath/grid_Filename_).string();
        };
        double getMaterial(double x, double y, double z){
            for (auto& anomaly : anomalies_) {
                /*Refined类型的anomaly不参与初始网格的划分，只参与后续的细化*/
                if (anomaly.type_ == AnomalyType::Refined) continue;
                if (anomaly(x, y, z) == -1) return anomaly.getMaterial();
            }
            
            if (terrine_(x, y, z) == -1) {
                if (false){
                    /*把地下修改出层状介质的感觉*/
                    double z_surface = terrine_.getZ(x, y);
                    double depth = z - z_surface; // 从地表向下的深度，z轴向下
                    
                    // 层状介质：组合水平层、倾斜层、起伏层
                    // 1) 整体倾斜：地层向某个方向倾斜
                    double tilt = 0.06 * x + 0.04 * y;
                    // 2) 局部起伏：地层界面的局部弯曲
                    double undulation = 25.0 * std::sin(x / 350.0 + 0.7) * std::cos(y / 450.0 + 1.2);
                    // 3) 大尺度褶皱
                    double fold = 40.0 * std::cos((x - 0.5 * y) / 900.0 + 2.0);
                    
                    double effectiveDepth = depth - tilt - undulation - fold;
                    if (effectiveDepth < 0.0) effectiveDepth = 0.0;
                    
                    // 根据地层深度赋予不同电导率 (S/m)
                    if (effectiveDepth < 100.0)  return 0.025;  // 表层覆盖层
                    if (effectiveDepth < 400.0) return 0.012;  // 上层沉积
                    if (effectiveDepth < 800.0) return 0.006;  // 中层含水层
                    if (effectiveDepth < 1500.0) return 0.002;  // 下层基岩
                }
                return terrine_.getMaterial();             // 深部高阻层
            }
            return material_;
        };
        int getNearDepth(double resolution){/*返回resolution的网格尺寸大致对应着哪个深度*/
            double baseCubeSize = grid_halfSize_.norm();
            int nearDepth = std::ceil(std::log2(baseCubeSize/resolution));/*向下取整*/
            nearDepth = std::clamp(nearDepth, grid_minDepth_, grid_maxDepth_);
            return nearDepth;
        };
        NLOHMANN_DEFINE_TYPE_INTRUSIVE(Grid, gridDir_, grid_origin_, material_, grid_halfSize_, grid_maxDepth_, grid_minDepth_, grid_Filename_, terrine_, anomalies_);
        void logInfomation(){
            log(spdlog::level::info,"------------------------------------------------------------");
            log(spdlog::level::info,"Grid: 网格文件(grid_Filename_): {}", grid_Filename_);
            log(spdlog::level::info,"Grid: 网格中心点(grid_origin_): ({},{},{})", grid_origin_[0], grid_origin_[1], grid_origin_[2]);
            log(spdlog::level::info,"Grid: 网格半边长(grid_halfSize_): ({},{},{})", grid_halfSize_[0], grid_halfSize_[1], grid_halfSize_[2]);
            log(spdlog::level::info,"Grid: 网格深度范围(grid_minDepth_~grid_maxDepth_): [{},{}]",grid_minDepth_, grid_maxDepth_);
        }
};


class Survey: public logsNS::Logger{
    public:
        /*method*/
        WorkType method_worktype_ = WorkType::WFEM;/*WFEM和AEM的工作方式目前完全不同啊*/
        bool MODEL_IS_ONLY_NOT_AIR = false;
        std::string dataDir_ = "./workspace/survey";

        /*数据, 观测数据*/
        std::string obsData_Filename_ = "obsData.csv";
        std::string recData_Filename_ = "recData.csv";
        /*反演目标区域大小*/
        Eigen::VectorXd inv_modRegion_ = Eigen::VectorXd::Zero(6);
        
        std::shared_ptr<Source> sourcePtr_;
        Receiver receivers_;

        /*Background Field*/
        Eigen::VectorXd AEM_IEArea = Eigen::VectorXd::Ones(6);
        std::vector<double> bgDepth, bgEC;/*层状介质的depth参数和电导率, 用来设置背景场 depth=[], EC=airEC 就是AEM */

        double invECmax=1.0, invECmin=1e-3, invInitEC=1e-2, WyRatio=1e-2;/*反演参数*/

        Survey(){
            inv_modRegion_<< -1000, 1000, -1000, 1000, 100, 1000;
            AEM_IEArea<< -1200, 1200, -1200, 1200, 0, 1200;
        };
        void initSurveyPath(){
            std::filesystem::path dataPath(dataDir_);
            if (!std::filesystem::exists(dataPath)) std::filesystem::create_directories(dataPath);
            obsData_Filename_ = (dataPath/obsData_Filename_).string();
            recData_Filename_ = (dataPath/recData_Filename_).string();
        };
        void initSurveyPath(std::string dataDir){dataDir_ = dataDir;initSurveyPath();};
        
        std::string getObsDataFilename(){
            return sourcePtr_->getName()+obsData_Filename_;}
        std::string getRecDataFilename(){
            return sourcePtr_->getName()+recData_Filename_;}

        NLOHMANN_DEFINE_TYPE_INTRUSIVE(Survey, method_worktype_, dataDir_, MODEL_IS_ONLY_NOT_AIR,  obsData_Filename_, recData_Filename_, inv_modRegion_, sourcePtr_, receivers_, AEM_IEArea, invECmax, invECmin, invInitEC, WyRatio, bgDepth, bgEC);
        void logInfomation(){
            nlohmann::json j = *this;
            std::string method_worktype_str = j["method_worktype_"].get<std::string>();
            log(spdlog::level::info,"------------------------------------------------------------");
            log(spdlog::level::info,"Survey: 观测数据文件(obsData_Filename_): {}", obsData_Filename_);
            log(spdlog::level::info,"Survey: 重建数据文件(recData_Filename_): {}", recData_Filename_);
            log(spdlog::level::info,"------------------------------------------------------------");
            log(spdlog::level::info,"Survey: 反演目标区域(inv_modRegion_): [{}~{},{}~{},{}~{}]", 
                inv_modRegion_[0], inv_modRegion_[1], inv_modRegion_[2], inv_modRegion_[3], inv_modRegion_[4], inv_modRegion_[5]);
            sourcePtr_->setLogger(getLogger());
            sourcePtr_->logInfomation();
        }

};

class logInfo: public logsNS::Logger{
    public:
        std::string logFilename_="VFEM_log.log";
        std::string spdlog_shared_name_ = "VFEMInfo";
        std::string logPatent_ = "[%Y-%m-%d %H:%M:%S.%e] [%4!l] [%5!t]  %v";
        spdlog::level::level_enum logLevel_ = spdlog::level::info;
        int log_flush_every_ = 1;
        logInfo(){};
        void initLogger(){
            /*检查是否已经存在spdlog_shared_name_*/
            if (spdlog::get(spdlog_shared_name_)){
                setLogger(spdlog::get(spdlog_shared_name_)); // 设置全局日志记录器
                // log(spdlog::level::info,"spdlog: NAME: {} 加入日志_, useCount:{}", spdlog_shared_name_, logger_.use_count());
                return;
            }                
            auto file_sink = std::make_shared<spdlog::sinks::basic_file_sink_mt>(logFilename_, true);
            auto console_sink = std::make_shared<spdlog::sinks::stdout_color_sink_mt>();
            logger_ = std::make_shared<spdlog::logger>(spdlog_shared_name_, spdlog::sinks_init_list{file_sink, console_sink});
            logger_->set_pattern(logPatent_); //%5!l 长度5截断
            logger_->set_level(logLevel_);
            logger_->flush_on(logLevel_); 
            spdlog::flush_every(std::chrono::seconds(log_flush_every_)); // 定期刷新日志缓冲区
            spdlog::register_logger(logger_); // 注册日志记录器
            // log(spdlog::level::info,"spdlog: NAME: {} 初始化日志, useCount:{}", spdlog_shared_name_, logger_.use_count());
        };
        NLOHMANN_DEFINE_TYPE_INTRUSIVE(logInfo, logFilename_, spdlog_shared_name_, logPatent_, logLevel_, log_flush_every_);
        void logInfomation(){
            nlohmann::json j = *this;
            std::string logLevel_str = j["logLevel_"].get<std::string>();
            log(spdlog::level::info,"------------------------------------------------------------");
            log(spdlog::level::info,"logInfo: 日志路径(logFilename_): {}", logFilename_);
            log(spdlog::level::info,"logInfo: 日志级别(logLevel_): {}", logLevel_str);
        };
};


class VFEMinfo: public logsNS::Logger{
    public:
        /*工作空间,目录,日志等信息*/
        std::string workSpace_ = "./workspace/testJson";    
        std::string logFilename_ = "VFEM_log.log";
        std::string surveyFilename = "VFEM_survey.json";
        std::string gridFilename = "VFEM_grid.json";
        std::string mumps_saveDir = "VFEM_mumps";
        std::string mumps_savePrefix = "mumps";

        std::shared_ptr<logInfo> logInfo_ = nullptr;
        std::shared_ptr<Grid> grid_ = nullptr;
        std::vector<std::shared_ptr<Survey>> surveys_;

        std::filesystem::path workSpacePath_, logFullPath_, gridFullPath_, surveyPath_, mumpsPath_;

        VFEMinfo(){};
        VFEMinfo(std::shared_ptr<logInfo> logInfo, std::shared_ptr<Grid> grid, std::vector<std::shared_ptr<Survey>> surveys):logInfo_(logInfo), grid_(grid), surveys_(surveys){};
        std::shared_ptr<Grid> getGrid(){return grid_;}
        int getSurveySize(){return surveys_.size();}
        std::shared_ptr<Survey> getSurveyAt(const int& index=0){return surveys_[index];}
        std::shared_ptr<logInfo> getLogInfo(){return logInfo_;}
        std::string getWorkSpace(){return workSpacePath_.string();}
        void initLogger(){
            logInfo_->initLogger();
            setLogger(logInfo_->getLogger()); // 设置全局日志记录器
            grid_->setLogger(logInfo_->getLogger());
            for (auto& survey: surveys_) survey->setLogger(logInfo_->getLogger());
            return;
        };
        void initWorkspace(std::string workSpace = "./workspace/testJson"){
            /*把路径全部设置在workspace里面*/
            workSpace_ = workSpace;
            workSpacePath_ = std::filesystem::path(workSpace_);
            surveyFilename = (workSpacePath_/surveyFilename).string();
            gridFilename = (workSpacePath_/gridFilename).string();
            mumpsPath_ = workSpacePath_/mumps_saveDir;
            mumps_saveDir = mumpsPath_.string();
            
            logFullPath_ = workSpacePath_/logFilename_;
            gridFullPath_ = workSpacePath_/"grid";
            surveyPath_ = workSpacePath_/"survey";
            
            if (grid_ == nullptr) grid_ = std::make_shared<Grid>();
            grid_->gridDir_ = gridFullPath_.string();

            if (logInfo_ == nullptr) logInfo_ = std::make_shared<logInfo>();
            logInfo_->logFilename_ = logFullPath_.string();

            if (surveys_.empty()) surveys_.push_back(std::make_shared<Survey>());
            for (auto& survey: surveys_) survey->dataDir_ = surveyPath_.string();
            
            /*创建文件夹*/
            if (!std::filesystem::exists(workSpacePath_)) std::filesystem::create_directories(workSpacePath_);
            if (!std::filesystem::exists(logFullPath_.parent_path())) std::filesystem::create_directories(logFullPath_.parent_path());
            if (!std::filesystem::exists(mumpsPath_)) std::filesystem::create_directories(mumpsPath_);
            grid_->initGridPath();
            logInfo_->initLogger();
            for (auto& survey: surveys_) survey->initSurveyPath();
        };
        std::string getSurveyPath(){return (std::filesystem::path(workSpace_)/"survey").string();};
        
        void logInfomation(){
            log(spdlog::level::info,"============================================================");
            log(spdlog::level::info,"====VFEMinfo_ log信息: 工作空间(workSpace_): {}", workSpace_);
            log(spdlog::level::info,"============================================================");
            logInfo_->logInfomation();
            grid_->logInfomation();
            for (auto& survey: surveys_) survey->logInfomation();
            log(spdlog::level::info,"============================================================");
        };
};


inline void to_json(nlohmann::json& j, const VFEMinfo& p){
    j = nlohmann::json{
        {"workSpace_", p.workSpace_},
        {"surveyFilename", p.surveyFilename},
        {"gridFilename", p.gridFilename},
        {"mumps_saveDir", p.mumps_saveDir},
        {"mumps_savePrefix", p.mumps_savePrefix},
        {"logInfo_", *p.logInfo_},
    };
    nlohmann::json j1 = *p.grid_;
    nlohmann::json j2;
    for (auto& survey: p.surveys_) j2.push_back(*survey);
    /*原子操作*/
    std::ofstream o(p.gridFilename + ".tmp");
    o << j1.dump(4);
    o.close();
    std::ofstream o1(p.surveyFilename+ ".tmp");
    o1 << j2.dump(4);
    o1.close();
    std::filesystem::rename(p.gridFilename + ".tmp", p.gridFilename);
    std::filesystem::rename(p.surveyFilename + ".tmp", p.surveyFilename);
};
inline void from_json(const nlohmann::json& j, VFEMinfo& p){
    j.at("workSpace_").get_to(p.workSpace_);
    j.at("surveyFilename").get_to(p.surveyFilename);
    j.at("gridFilename").get_to(p.gridFilename);
    j.at("mumps_saveDir").get_to(p.mumps_saveDir);
    j.at("mumps_savePrefix").get_to(p.mumps_savePrefix);
    if (p.logInfo_ == nullptr) p.logInfo_ = std::make_shared<logInfo>();
    j.at("logInfo_").get_to(*p.logInfo_);
    nlohmann::json j1,j2;
    std::ifstream i(p.gridFilename);
    i >> j1;
    i.close();
    std::ifstream i1(p.surveyFilename);
    i1 >> j2;
    i1.close();
    if (p.grid_ == nullptr) p.grid_ = std::make_shared<Grid>();
    j1.get_to(*p.grid_);

    p.surveys_.clear();
    for(int i = 0; i < j2.size(); i++){
        p.surveys_.push_back(std::make_shared<Survey>());
        j2[i].get_to(*p.surveys_[i]);
    }
};

#endif