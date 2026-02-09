#ifndef jsonVFEM_H
#define jsonVFEM_H
#include "eigenJson.h"
#include "LoggerSpdlog.h"
#include <algorithm>
#include "TerrainFMM.h"

enum class DipoleType {Electric/*电偶极子 */,Magnetic /*磁偶极子*/, Unknown=-1,};
enum class SourceType {ElecDipoles/*电偶极子 */,MagDipoles/*磁偶极子 */, FieldFromFile/*从文件中读取一次场*/, Unknown=-1,};
enum class FieldType  {Ex,Ey,Ez,Hx,Hy,Hz, Unknown=-1};
enum class WorkType   {AEM,WFEM};
// map TaskState values to JSON as strings
NLOHMANN_JSON_SERIALIZE_ENUM( DipoleType,   {{DipoleType::Electric, "Electric"},{DipoleType::Magnetic, "Magnetic"},{DipoleType::Unknown, nullptr},});
NLOHMANN_JSON_SERIALIZE_ENUM( SourceType,   {{SourceType::ElecDipoles, "ElecDipoles"},{SourceType::MagDipoles, "MagDipoles"},{SourceType::FieldFromFile, "FieldFromFile"},{SourceType::Unknown, nullptr},});
NLOHMANN_JSON_SERIALIZE_ENUM( FieldType,    {{FieldType::Ex, "Ex"}, {FieldType::Ey, "Ey"},{FieldType::Ez, "Ez"},{FieldType::Hx, "Hx"},{FieldType::Hy, "Hy"},{FieldType::Hz, "Hz"},{FieldType::Unknown, nullptr},});
NLOHMANN_JSON_SERIALIZE_ENUM( WorkType,     {{WorkType::AEM, "AEM"}, {WorkType::WFEM, "WFEM"},});


// 类型分离计数器（支持多类型独立计数）
template<typename T>
class Counter {
public:
    static int next() { return counter_.fetch_add(1); }
    static int current() { return counter_.load(); }
private:
    inline static std::atomic<int> counter_{0};
};

// class Dipole:private Counter<Dipole> {
//     public:
//         const int id_ = 0;
//         std::string name_ = "dipole_0001";
//         DipoleType type_ = DipoleType::Electric;
//         Eigen::Vector3d position_ = Eigen::Vector3d::Zero();
//         Eigen::Vector3d length_ = Eigen::Vector3d::UnitX(); // 长度也算在里面,
//         std::vector<double> frequencies_ = {0.0}; // 频率 (Hz)
//         std::vector<double> strengths_ = {1.0}; // 强度, Electric: 电流 (A), Magnetic: 电流密度 (A/m^2)
//         Dipole(): id_(next()){name_ = "dipole_" + std::format("{:04d}", id_);};
//         NLOHMANN_DEFINE_TYPE_INTRUSIVE(Dipole, type_, position_, length_, frequencies_, strengths_, name_);
// };

// class fieldFromFile:private Counter<fieldFromFile> {
//     public:
//     const int id_ = 0;
//     std::string name_ = "fieldFromFile_0001";
//     std::string filename_ = "fieldFromFile001.csv";
//     std::vector<double> frequencies_ = {1.0}; // 频率 (Hz)
//     fieldFromFile():id_(next()){name_ = "fieldFromFile_" + std::format("{:04d}", id_);};
//     NLOHMANN_DEFINE_TYPE_INTRUSIVE(fieldFromFile, name_, filename_, frequencies_, name_);
// };

// class Source:private Counter<Source> {
//     public:
//     const int id_ = 0;
//     std::string name_ = "source_0001";
//     std::vector<Dipole> dipoles_;
//     std::vector<fieldFromFile> fields_;
//     Source(): id_(next()){ name_ = "source_"+std::format("{:04d}", id_);};
//     NLOHMANN_DEFINE_TYPE_INTRUSIVE(Source, name_, dipoles_, fields_, name_);
// };
// class Receiver:private Counter<Receiver> {
//     public:
//     const int id_ = 0;
//     std::string name_ = "receiver_0001";
//     std::vector<double> source_;
//     Eigen::Vector3d position_ = Eigen::Vector3d::Zero();
//     std::vector<double> frequencies_ = {1.0}; // 频率 (Hz)
//     Receiver(): id_(next()){name_ = "receiver_" + std::format("{:04d}", id_);};
//     NLOHMANN_DEFINE_TYPE_INTRUSIVE(Receiver, name_, position_, frequencies_, name_);
// };

class Source{
    public:
        std::string name_ = "source_0001";
        Eigen::MatrixXd sourceLocs_= Eigen::MatrixXd::Zero(3, 2); // 3xN, 偶极子端点位置
        std::vector<double> frequencies_ = {1.0}; // 频率 (Hz)
        SourceType type_ = SourceType::MagDipoles; /*磁偶极子*/
        Source(){};
        void setSourceLocs(const Eigen::MatrixXd& locs){sourceLocs_ = locs;};
        void setFrequencies(const std::vector<double>& freqs){frequencies_ = freqs;};
        void setType(const SourceType& type){type_ = type;};
        int getDipolesNum() const { return sourceLocs_.cols()-1;};
        int getFreqsNum() const { return frequencies_.size();};
        NLOHMANN_DEFINE_TYPE_INTRUSIVE(Source, sourceLocs_, frequencies_, type_);
};

class Receiver{
    public:
        std::string name_ = "receiver_0001";
        Eigen::MatrixXd rec_pos_ = Eigen::MatrixXd::Zero(3, 1);// 3xN, 接收器位置
        Eigen::MatrixXi rec_FieldType_ = Eigen::MatrixXi::Zero(6, 1);/*是否接收 Ex,Ey,Ez, Hx,Hy,Hz*/
        Receiver(){};
        void setReceiverLocs(const Eigen::MatrixXd& locs){rec_pos_ = locs;};
        int getReceiverNum() const { return rec_pos_.cols();};
        std::string getFieldType() const {
            std::string fieldType="";
            std::string fieldTypeList[6] = {"Ex", "Ey", "Ez", "Hx", "Hy", "Hz"};
            for (int i = 0; i < 6; i++) {
                if (rec_FieldType_(i, 0) == 1) fieldType += fieldTypeList[i] + ", ";
            }
            if (rec_FieldType_.sum() == 0) fieldType = "None";
            return fieldType;
        };
        NLOHMANN_DEFINE_TYPE_INTRUSIVE(Receiver, rec_pos_, rec_FieldType_);
};



class Anomaly{
    public:
        std::vector<double> range_={-1.0, 1.0, -1.0, 1.0, -1.0, 1.0};
        double material_=-998.0;
        int maxDepth_ = 20, minDepth_=5, maxInnerDepth_=5;
        Anomaly(){};
        void setRange(const double& xmin, const double& xmax, const double& ymin, const double& ymax, const double& zmin, const double& zmax){range_ = {xmin, xmax, ymin, ymax, zmin, zmax};}
        void setDivideDepth(const int& maxDepth, const int& minDepth, const int& maxInnerDepth=-1){
            maxDepth_ = maxDepth; 
            minDepth_ = minDepth;
            if (maxInnerDepth == -1) {maxInnerDepth_ = maxDepth_;}
            else{maxInnerDepth_ = maxInnerDepth;}
            }
        void setMaterial(const double& material){material_ = material;};
        double getMaterial() const { return material_; };
        /*double operator(x,y,z) 返回负数表示点(x,y,z)在内部*/
        double operator()(double x, double y, double z) const {   
            if (x < range_[0] || x > range_[1] || y < range_[2] || y > range_[3] || z < range_[4] || z > range_[5])  return 1;
            return -1;};
        NLOHMANN_DEFINE_TYPE_INTRUSIVE(Anomaly, range_, material_, maxDepth_, minDepth_, maxInnerDepth_);
};

class Terrine{
    public:
        Eigen::MatrixXd terrineXYZ_; // 3xN
        int maxDepth_ = 20, minDepth_ = 5;
        double resolutionX_= 10.0, resolutionY_ = 10.0;
        double maxDistFMM_ = 100.0;
        double material_=-999.0;
        Terrine(){};
        void setMaterial(double material){material_ = material;};
        double getMaterial(){return material_;}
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
        double operator()(double x, double y, double z) const {
            /*判断一个点是否在面的下方*/
            int ix = (x - x0_) / resolutionX_, iy = (y - y0_) / resolutionY_;
            ix = std::clamp(ix, 0, nx_ - 1);
            iy = std::clamp(iy, 0, ny_ - 1);
            int loc = ix + iy * nx_;
            if (dem_[loc] <= z) return -1;
            return 1;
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
        int grdi_maxDepth_=20, grdi_minDepth_=5;
        std::string gridDir_ = "./workspace/grid";
        std::string grid_Filename_ = "grid_.vtk";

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
        NLOHMANN_DEFINE_TYPE_INTRUSIVE(Grid, gridDir_, grid_origin_, grid_halfSize_, grdi_maxDepth_, grdi_minDepth_, grid_Filename_, terrine_, anomalies_);
        void logInfomation(){
            log(spdlog::level::info,"------------------------------------------------------------");
            log(spdlog::level::info,"Grid: 网格文件(grid_Filename_): {}", grid_Filename_);
            log(spdlog::level::info,"Grid: 网格中心点(grid_origin_): ({},{},{})", grid_origin_[0], grid_origin_[1], grid_origin_[2]);
            log(spdlog::level::info,"Grid: 网格半边长(grid_halfSize_): ({},{},{})", grid_halfSize_[0], grid_halfSize_[1], grid_halfSize_[2]);
            log(spdlog::level::info,"Grid: 网格深度范围(grdi_minDepth_~grdi_maxDepth_): [{},{}]",grdi_minDepth_, grdi_maxDepth_);
        }
};


class Survey: public logsNS::Logger{
    public:
        /*method*/
        WorkType method_worktype = WorkType::WFEM;/*WFEM和AEM的工作方式目前完全不同啊*/
        int MANUAL_GAUSS_INTEGRAL_PTNUM = 0;
        bool MODEL_IS_ONLY_NOT_AIR = false;
        std::string dataDir_ = "./workspace/survey";

        /*WFEM数据, primaryField*/
        std::string WFEM_Ep_OFilename_ = "WFEM_Ep_Edges.csv";
        std::string WFEM_Ep_IFilename_ = "WFEM_Ep_Fields.csv";

        /*数据, 观测数据*/
        std::string obsData_Filename_ = "obsData.csv";
        std::string recData_Filename_ = "recData.csv";
        /*反演目标区域大小*/
        Eigen::VectorXd inv_modRegion_ = Eigen::VectorXd::Zero(6);
        
        Source source_;
        Receiver receivers_;

        /*Background Field*/
        double AEM_airEC = 1e-6;
        Eigen::VectorXd AEM_IEArea = Eigen::VectorXd::Ones(1);

        Survey(){inv_modRegion_<< -1000, 1000, -1000, 1000, 0, 1000;};
        void initSurveyPath(){
            std::filesystem::path dataPath(dataDir_);
            if (!std::filesystem::exists(dataPath)) std::filesystem::create_directories(dataPath);
            WFEM_Ep_OFilename_ = (dataPath/WFEM_Ep_OFilename_).string();
            WFEM_Ep_IFilename_ = (dataPath/WFEM_Ep_IFilename_).string();
            obsData_Filename_ = (dataPath/obsData_Filename_).string();
            recData_Filename_ = (dataPath/recData_Filename_).string();
        };
        NLOHMANN_DEFINE_TYPE_INTRUSIVE(Survey, method_worktype, dataDir_, MANUAL_GAUSS_INTEGRAL_PTNUM, MODEL_IS_ONLY_NOT_AIR, WFEM_Ep_OFilename_, WFEM_Ep_IFilename_, obsData_Filename_, recData_Filename_, inv_modRegion_, source_, receivers_, AEM_airEC, AEM_IEArea);
        void logInfomation(){
            nlohmann::json j = *this;
            std::string method_worktype_str = j["method_worktype"].get<std::string>();
            log(spdlog::level::info,"------------------------------------------------------------");
            log(spdlog::level::info,"Survey: 工作方式(method_worktype): {}", method_worktype_str);
            if (method_worktype == WorkType::AEM){
                log(spdlog::level::info,"Survey: AEM手动高斯积分点数(MANUAL_GAUSS_INTEGRAL_PTNUM): {}", MANUAL_GAUSS_INTEGRAL_PTNUM);}
            log(spdlog::level::info,"Survey: 模型是否只有空气(MODEL_IS_ONLY_NOT_AIR): {}", MODEL_IS_ONLY_NOT_AIR);
            
            log(spdlog::level::info,"------------------------------------------------------------");
            if(method_worktype == WorkType::WFEM){
                log(spdlog::level::info,"Survey: WFEM背景场(输出Edges)数据文件(WFEM_Ep_OFilename_): {}", WFEM_Ep_OFilename_);
                log(spdlog::level::info,"Survey: WFEM背景场(读取Field)数据文件(WFEM_Ep_IFilename_): {}", WFEM_Ep_IFilename_);}
            log(spdlog::level::info,"Survey: 观测数据文件(obsData_Filename_): {}", obsData_Filename_);
            log(spdlog::level::info,"Survey: 重建数据文件(recData_Filename_): {}", recData_Filename_);
            
            log(spdlog::level::info,"------------------------------------------------------------");
            log(spdlog::level::info,"Survey: 反演目标区域(inv_modRegion_): [{}~{},{}~{},{}~{}]", 
                inv_modRegion_[0], inv_modRegion_[1], inv_modRegion_[2], inv_modRegion_[3], inv_modRegion_[4], inv_modRegion_[5]);
            log(spdlog::level::info,"------------------------------------------------------------");
            log(spdlog::level::info,"Survey: 测点数量(receivers_.getReceiverNum()): {}", receivers_.getReceiverNum());
            log(spdlog::level::info,"Survey: 观测场: {}", receivers_.getFieldType());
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
            setLogger(logger_); // 设置全局日志记录器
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
    private:
        std::shared_ptr<spdlog::logger> logger_=nullptr; // 日志器
        
    public:
        /*工作空间,目录,日志等信息*/
        std::string workSpace_ = "./workspace/testJson";    
        std::string logFilename_ = "VFEM_log.log";
        std::string surveyFilename = "VFEM_survey.json";
        std::string gridFilename = "VFEM_grid.json";

        std::shared_ptr<logInfo> logInfo_ = nullptr;
        std::shared_ptr<Grid> grid_ = nullptr;
        std::shared_ptr<Survey> survey_ = nullptr;

        std::filesystem::path workSpacePath_, logFullPath_, gridFullPath_,surveyPath_;

        VFEMinfo(){};
        VFEMinfo(std::shared_ptr<logInfo> logInfo, std::shared_ptr<Grid> grid, std::shared_ptr<Survey> survey):logInfo_(logInfo), grid_(grid), survey_(survey){};
        std::shared_ptr<Grid> getGrid(){return grid_;}
        std::shared_ptr<Survey> getSurvey(){return survey_;}
        std::shared_ptr<logInfo> getLogInfo(){return logInfo_;}
        std::string getWorkSpace(){return workSpacePath_.string();}
        void initLogger(){
            logInfo_->initLogger();
            setLogger(logInfo_->getLogger()); // 设置全局日志记录器
            grid_->setLogger(logInfo_->getLogger());
            survey_->setLogger(logInfo_->getLogger());
        };
        void initWorkspace(std::string workSpace = "./workspace/testJson"){
            /*把路径全部设置在workspace里面*/
            workSpace_ = workSpace;
            workSpacePath_ = std::filesystem::path(workSpace_);
            surveyFilename = (workSpacePath_/surveyFilename).string();
            gridFilename = (workSpacePath_/gridFilename).string();
            logFullPath_ = workSpacePath_/logFilename_;
            gridFullPath_ = workSpacePath_/"grid";
            surveyPath_ = workSpacePath_/"survey";
            if (grid_ == nullptr) grid_ = std::make_shared<Grid>();
            if (survey_ == nullptr) survey_ = std::make_shared<Survey>();
            if (logInfo_ == nullptr) logInfo_ = std::make_shared<logInfo>();
            grid_->gridDir_ = gridFullPath_.string();
            survey_->dataDir_ = surveyPath_.string();
            logInfo_->logFilename_ = logFullPath_.string();
            /*创建文件夹*/
            if (!std::filesystem::exists(workSpacePath_)) std::filesystem::create_directories(workSpacePath_);
            if (!std::filesystem::exists(logFullPath_.parent_path())) std::filesystem::create_directories(logFullPath_.parent_path());
            grid_->initGridPath();
            survey_->initSurveyPath();
            logInfo_->initLogger();
        };
        void logInfomation(){
            log(spdlog::level::info,"============================================================");
            log(spdlog::level::info,"VFEMinfo: 工作空间(workSpace_): {}", workSpace_);
            logInfo_->logInfomation();
            grid_->logInfomation();
            survey_->logInfomation();
            log(spdlog::level::info,"============================================================");
        };


};


inline void to_json(nlohmann::json& j, const VFEMinfo& p){
    j = nlohmann::json{
        {"workSpace_", p.workSpace_},
        {"surveyFilename", p.surveyFilename},
        {"gridFilename", p.gridFilename},
        {"logInfo_", *p.logInfo_},
    };
    nlohmann::json j1 = *p.grid_;
    nlohmann::json j2 = *p.survey_;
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
    if (p.survey_ == nullptr) p.survey_ = std::make_shared<Survey>();
    j1.get_to(*p.grid_);
    j2.get_to(*p.survey_);
};

#endif