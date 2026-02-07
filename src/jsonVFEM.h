#ifndef jsonVFEM_H
#define jsonVFEM_H
#include "eigenJson.h"
#include "LoggerSpdlog.h"

enum class DipoleType {Electric/*电偶极子 */,Magnetic /*磁偶极子*/, Unknown=-1,};
enum class SourceType {Dipoles/*偶极子的场*/,FieldFromFile/*从文件中读取一次场*/, Unknown=-1,};
enum class FieldType  {Ex,Ey,Ez,Hx,Hy,Hz, Unknown=-1};
enum class WorkType   {AEM,WFEM};
// map TaskState values to JSON as strings
NLOHMANN_JSON_SERIALIZE_ENUM( DipoleType,   {{DipoleType::Electric, "Electric"},{DipoleType::Magnetic, "Magnetic"},{DipoleType::Unknown, nullptr},});
NLOHMANN_JSON_SERIALIZE_ENUM( SourceType,   {{SourceType::Dipoles, "Dipoles"},{SourceType::FieldFromFile, "FieldFromFile"},{SourceType::Unknown, nullptr},});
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

class Dipole:private Counter<Dipole> {
    public:
        const int id_ = 0;
        std::string name_ = "dipole_0001";
        DipoleType type_ = DipoleType::Electric;
        Eigen::Vector3d position_ = Eigen::Vector3d::Zero();
        Eigen::Vector3d length_ = Eigen::Vector3d::UnitX(); // 长度也算在里面,
        std::vector<double> frequencies_ = {0.0}; // 频率 (Hz)
        std::vector<double> strengths_ = {1.0}; // 强度, Electric: 电流 (A), Magnetic: 电流密度 (A/m^2)
        Dipole(): id_(next()){name_ = "dipole_" + std::format("{:04d}", id_);};
        NLOHMANN_DEFINE_TYPE_INTRUSIVE(Dipole, type_, position_, length_, frequencies_, strengths_, name_);
};

class fieldFromFile:private Counter<fieldFromFile> {
    public:
    const int id_ = 0;
    std::string name_ = "fieldFromFile_0001";
    std::string filename_ = "fieldFromFile001.csv";
    std::vector<double> frequencies_ = {1.0}; // 频率 (Hz)
    fieldFromFile():id_(next()){name_ = "fieldFromFile_" + std::format("{:04d}", id_);};
    NLOHMANN_DEFINE_TYPE_INTRUSIVE(fieldFromFile, name_, filename_, frequencies_, name_);
};

class Source:private Counter<Source> {
    public:
    const int id_ = 0;
    std::string name_ = "source_0001";
    std::vector<Dipole> dipoles_;
    std::vector<fieldFromFile> fields_;
    Source(): id_(next()){ name_ = "source_"+std::format("{:04d}", id_);};
    NLOHMANN_DEFINE_TYPE_INTRUSIVE(Source, name_, dipoles_, fields_, name_);
};

class Receiver:private Counter<Receiver> {
    public:
    const int id_ = 0;
    std::string name_ = "receiver_0001";
    std::vector<double> source_;
    Eigen::Vector3d position_ = Eigen::Vector3d::Zero();
    std::vector<double> frequencies_ = {1.0}; // 频率 (Hz)
    Receiver(): id_(next()){name_ = "receiver_" + std::format("{:04d}", id_);};
    NLOHMANN_DEFINE_TYPE_INTRUSIVE(Receiver, name_, position_, frequencies_, name_);
};


class GridInfo{
    public:
        Eigen::Vector3d origin_ = Eigen::Vector3d::Zero();
        Eigen::Vector3d halfSize = Eigen::Vector3d::Ones();
};


class VFEMinfo: public logsNS::Logger{
    private:
        std::shared_ptr<spdlog::logger> logger_=nullptr; // 日志器
        
    public:
        /*工作空间,目录,日志等信息*/
        std::string workSpace_ = "./workspace/testJson";    
        std::string logFilename = "VFEM_log.log", spdlog_shared_name_ = "VFEMInfo";
        std::string logPatent_ = "[%Y-%m-%d %H:%M:%S.%e] [%5!l] [%5!t]  %v";
        spdlog::level::level_enum logLevel_ = spdlog::level::info;
        int log_flush_every_ = 1;
        
        /*网格信息*/
        Eigen::Vector3d grid_origin_= Eigen::Vector3d::Zero();
        Eigen::Vector3d grid_halfSize_ = Eigen::Vector3d::Ones();
        int grdi_maxDepth_=20, grdi_minDepth_=5;
        std::string grid_Filename_ = "data/grid_.vtk";

        /*method*/
        WorkType method_worktype = WorkType::WFEM;/*WFEM和AEM的工作方式目前完全不同啊*/
        int MANUAL_GAUSS_INTEGRAL_PTNUM = 0;
        bool MODEL_IS_ONLY_NOT_AIR = false;

        /*WFEM数据, primaryField*/
        std::string WFEM_Ep_OFilename_ = "data/WFEM_Ep_Edges.csv";
        std::string WFEM_Ep_IFilename_ = "data/WFEM_Ep_Fields.csv";

        /*数据, 观测数据*/
        std::string obsData_Filename_ = "data/obsData.csv";
        std::string recData_Filename_ = "data/recData.csv";
        /*反演目标区域大小*/
        Eigen::VectorXd inv_modRegion_ = Eigen::VectorXd::Zero(6);
        
        /*receivers*/
        Eigen::MatrixXd rec_pos_ = Eigen::MatrixXd::Zero(3, 1);
        Eigen::VectorXd rec_freq_ = Eigen::VectorXd::Ones(1);
        Eigen::MatrixXi rec_FieldType_ = Eigen::MatrixXi::Zero(6, 1);

        /*Background Field*/
        double AEM_airEC = 1e-6;
        Eigen::VectorXd AEM_IEArea = Eigen::VectorXd::Ones(1);

        std::filesystem::path workSpacePath_, logPathPath_, gridPathPath_, WFEM_Ep_OPathPath_, WFEM_Ep_IPathPath_, obsDataPathPath_, recDataPathPath_;

        VFEMinfo(){
            grid_halfSize_<< 3.0*std::pow(2,10), 3.0*std::pow(2,10), 3.0*std::pow(2,10);
            inv_modRegion_<< -1000, 1000, -1000, 1000, -1000, 1000;
        };
        void initWorkspace(){
            /*把路径全部设置在workspace里面*/
            workSpacePath_ = std::filesystem::path(workSpace_);
            logPathPath_ = workSpacePath_/logFilename;
            gridPathPath_ = workSpacePath_/grid_Filename_;
            WFEM_Ep_OPathPath_ = workSpacePath_/WFEM_Ep_OFilename_;
            WFEM_Ep_IPathPath_ = workSpacePath_/WFEM_Ep_IFilename_;
            obsDataPathPath_ = workSpacePath_/obsData_Filename_;
            recDataPathPath_ = workSpacePath_/recData_Filename_;
            if (!std::filesystem::exists(workSpacePath_)) std::filesystem::create_directories(workSpacePath_);
            /*创建log的文件夹*/
            if (!std::filesystem::exists(logPathPath_.parent_path())) std::filesystem::create_directories(logPathPath_.parent_path());
        }

        void initLog(){
            initWorkspace();
            auto file_sink = std::make_shared<spdlog::sinks::basic_file_sink_mt>(logPathPath_.string(), true);
            auto console_sink = std::make_shared<spdlog::sinks::stdout_color_sink_mt>();
            logger_ = std::make_shared<spdlog::logger>(spdlog_shared_name_, spdlog::sinks_init_list{file_sink, console_sink});
            logger_->set_pattern(logPatent_); //%5!l 长度5截断
            logger_->set_level(logLevel_);
            logger_->flush_on(logLevel_); 
            spdlog::flush_every(std::chrono::seconds(log_flush_every_)); // 定期刷新日志缓冲区
            spdlog::register_logger(logger_); // 注册日志记录器
            setLogger(logger_); // 设置全局日志记录器
        }

        NLOHMANN_DEFINE_TYPE_INTRUSIVE(VFEMinfo, workSpace_, 
            logFilename, logPatent_,logLevel_,log_flush_every_,
            grid_origin_, grid_halfSize_, grdi_maxDepth_, grdi_minDepth_, grid_Filename_,
            WFEM_Ep_OFilename_, WFEM_Ep_IFilename_,
            obsData_Filename_, recData_Filename_, inv_modRegion_,
            method_worktype, MANUAL_GAUSS_INTEGRAL_PTNUM, MODEL_IS_ONLY_NOT_AIR,
            rec_pos_, rec_freq_, rec_FieldType_, AEM_airEC, AEM_IEArea
        );
        void logInfo(){
            nlohmann::json j = *this;
            std::string logLevel_str = j["logLevel_"].get<std::string>();
            std::string method_worktype_str = j["method_worktype"].get<std::string>();
            log(spdlog::level::info,"============================================================");
            log(spdlog::level::info,"VFEMinfo: 工作空间(workSpace_): {}", workSpace_);
            
            log(spdlog::level::info,"------------------------------------------------------------");
            log(spdlog::level::info,"VFEMinfo: 日志路径(logFilename): {}", logFilename);
            log(spdlog::level::info,"VFEMinfo: 日志级别(logLevel_): {}", logLevel_str);
            
            log(spdlog::level::info,"------------------------------------------------------------");
            log(spdlog::level::info,"VFEMinfo: 网格文件(grid_Filename_): {}", grid_Filename_);
            log(spdlog::level::info,"VFEMinfo: 网格中心点(grid_origin_): ({},{},{})", grid_origin_[0], grid_origin_[1], grid_origin_[2]);
            log(spdlog::level::info,"VFEMinfo: 网格半边长(grid_halfSize_): ({},{},{})", grid_halfSize_[0], grid_halfSize_[1], grid_halfSize_[2]);
            log(spdlog::level::info,"VFEMinfo: 网格深度范围(grdi_minDepth_~grdi_maxDepth_): [{},{}]",grdi_minDepth_, grdi_maxDepth_);
            
            log(spdlog::level::info,"------------------------------------------------------------");
            log(spdlog::level::info,"VFEMinfo: 工作方式(method_worktype): {}", method_worktype_str);
            if (method_worktype == WorkType::AEM){
                log(spdlog::level::info,"VFEMinfo: AEM手动高斯积分点数(MANUAL_GAUSS_INTEGRAL_PTNUM): {}", MANUAL_GAUSS_INTEGRAL_PTNUM);}
            log(spdlog::level::info,"VFEMinfo: 模型是否只有空气(MODEL_IS_ONLY_NOT_AIR): {}", MODEL_IS_ONLY_NOT_AIR);
            
            log(spdlog::level::info,"------------------------------------------------------------");
            if(method_worktype == WorkType::WFEM){
                log(spdlog::level::info,"VFEMinfo: WFEM背景场(输出Edges)数据文件(WFEM_Ep_OFilename_): {}", WFEM_Ep_OFilename_);
                log(spdlog::level::info,"VFEMinfo: WFEM背景场(读取Field)数据文件(WFEM_Ep_IFilename_): {}", WFEM_Ep_IFilename_);}
            log(spdlog::level::info,"VFEMinfo: 观测数据文件(obsData_Filename_): {}", obsData_Filename_);
            log(spdlog::level::info,"VFEMinfo: 重建数据文件(recData_Filename_): {}", recData_Filename_);
            
            log(spdlog::level::info,"------------------------------------------------------------");
            log(spdlog::level::info,"VFEMinfo: 反演目标区域(inv_modRegion_): [{}~{},{}~{},{}~{}]", 
                inv_modRegion_[0], inv_modRegion_[1], inv_modRegion_[2], inv_modRegion_[3], inv_modRegion_[4], inv_modRegion_[5]);
            
                log(spdlog::level::info,"------------------------------------------------------------");
            log(spdlog::level::info,"VFEMinfo: 测点数量(rec_pos_.cols()): {}", rec_pos_.cols());
            log(spdlog::level::info,"VFEMinfo: 频率数量(rec_freq_.size()): {}", rec_freq_.size());
            log(spdlog::level::info,"============================================================");
        };
};



#endif