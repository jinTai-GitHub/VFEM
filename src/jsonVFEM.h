#ifndef jsonVFEM_H
#define jsonVFEM_H
#include "eigenJson.h"

enum DipoleType {Unknown,Electric/*电偶极子 */,Magnetic /*磁偶极子*/,
};
// map TaskState values to JSON as strings
NLOHMANN_JSON_SERIALIZE_ENUM( DipoleType, {{Unknown, nullptr},{Electric, "Electric"},{Magnetic, "Magnetic"},});

enmu SourceType {Unknown,Dipoles/*偶极子的场*/,FieldFromFile/*从文件中读取一次场*/,};
NLOHMANN_JSON_SERIALIZE_ENUM( SourceType, {{Unknown, nullptr},{Dipoles, "Dipoles"},{FieldFromFile, "FieldFromFile"},});

enmu FieldType {Unknown,Ex,Ey,Ez,Hx,Hy,Hz,};
NLOHMANN_JSON_SERIALIZE_ENUM( FieldType, {{Unknown, nullptr},{Ex, "Ex"},{Ey, "Ey"},{Ez, "Ez"},{Hx, "Hx"},{Hy, "Hy"},{Hz, "Hz"},});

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
        Dipole(): id_(next_id()), name_("dipole_" + std::format("{:04d}", id_)){};
        NLOHMANN_DEFINE_TYPE_INTRUSIVE(Dipole, type_, position_, length_, frequencies_, strengths_, name_);
};

class fieldFromFile:private Counter<fieldFromFile> {
    public:
    const int id_ = 0;
    std::string name_ = "fieldFromFile_0001";
    std::string filename_ = "fieldFromFile001.csv";
    std::vector<double> frequencies_ = {1.0}; // 频率 (Hz)
    fieldFromFile():id_(next_id()),name_("fieldFromFile_" + std::format("{:04d}", fieldFromFileID)){};
    NLOHMANN_DEFINE_TYPE_INTRUSIVE(fieldFromFile, name_, filename_, frequencies_, name_);
};

class Source:private Counter<Source> {
    public:
    const int id_ = 0;
    std::string name_ = "source_0001";
    std::vector<Dipole> dipoles_;
    std::vector<fieldFromFile> fields_;
    Source(): id_(next_id()), name_("source_" + std::format("{:04d}", id_)){};
    NLOHMANN_DEFINE_TYPE_INTRUSIVE(Source, name_, dipoles_, fields_, name_);
};

class Receiver:private Counter<Receiver> {
    public:
    const int id_ = 0;
    std::string name_ = "receiver_0001";
    std::vector<double> source_;
    Eigen::Vector3d position_ = Eigen::Vector3d::Zero();
    std::vector<double> frequencies_ = {1.0}; // 频率 (Hz)
    receiver(): id_(next_id()), name_("receiver_" + std::format("{:04d}", id_)){};
    NLOHMANN_DEFINE_TYPE_INTRUSIVE(Receiver, name_, position_, frequencies_, name_);
};


class GridInfo{
    public:
        Eigen::Vector3d origin_ = Eigen::Vector3d::Zero();
        Eigen::Vector3d halfSize = Eigen::Vector3d::Ones();
        int 
};


NLOHMANN_JSON_SERIALIZE_ENUM( FieldType, {{Unknown, nullptr},{Ex, "Ex"},{Ey, "Ey"},{Ez, "Ez"},{Hx, "Hx"},{Hy, "Hy"},{Hz, "Hz"},});


class VFEMinfo{
    public:
        /*工作空间,目录,日志等信息*/
        std::string workSpace_ = "./VFEM_workspace";
        std::string logPath_ = "VFEM_log.log", spdlog_shared_name_ = "VFEM";
        std::string logPatent_ = "[%Y-%m-%d %H:%M:%S.%e] [%5!l] [%5!t]  %v";
        std::string logLevel_ = "info";

        /*网格信息*/
        Eigen::Vector3d grid_origin_ = Eigen::Vector3d::Zero();
        Eigen::Vector3d grid_halfSize = Eigen::Vector3d::Ones();

}



#endif