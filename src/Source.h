#ifndef Source_H
#define Source_H
#include "eigenJson.h"
#include "LoggerSpdlog.h"
#include <algorithm>
#include <string>
#include <vector>

enum class SourceType {
    AEM_LOOP,        // 航空电磁, 回线(多电偶极子)
    AEM_Dipole,     // 航空电磁, (磁)偶极子
    WFEM,       // 频率域电磁 (固定接地)
    MT,         // 大地电磁 (天然场)
    TEM,         // 瞬变电磁 (未来扩展)
    Unknown=-1,
};
NLOHMANN_JSON_SERIALIZE_ENUM(SourceType, {
    {SourceType::Unknown, "Unknown"},
    {SourceType::AEM_LOOP, "AEM_LOOP"},
    {SourceType::AEM_Dipole, "AEM_Dipole"},
    {SourceType::WFEM, "WFEM"},
    {SourceType::MT, "MT"},
    {SourceType::TEM, "TEM"}
})

// ============================================
// 2. 抽象基类：定义通用接口
// ============================================

class Source: public logsNS::Logger  {
public:
    static std::string getTypeName(SourceType t) {
        switch(t) {
            case SourceType::AEM_Dipole: return "AEMDipole";
            case SourceType::AEM_LOOP: return "AEMLoop";
            case SourceType::WFEM: return "WFEMSource";
            default: return "Unknown";
        }
    };
    virtual ~Source() = default;
    // 核心接口
    virtual SourceType getType() const = 0;
    virtual std::string getName() const = 0;
    virtual int getDipoleCount() const = 0;
    virtual int getFreqCount() const = 0;
    virtual std::vector<double> getFrequencies() const = 0;
    virtual std::shared_ptr<Source> clonePtr() = 0;/*纯虚克隆*/
    /*解方程需要*/
    // virtual void getEpAt(const Eigen::MatrixXd& locs, const Eigen::MatrixXi& Dirs, Eigen::MatrixXcd& outEp) const = 0;
    // virtual void getEp(Eigen::MatrixXcd& outEp) const = 0;/*若求解后已经保存，就不需要再计算了*/
    
    // 关键：派生类实现具体的 JSON 转换
    // 关键：虚序列化接口
    virtual void toJsonImpl(nlohmann::json& j) const = 0;
    virtual void fromJsonImpl(const nlohmann::json& j) = 0;
    // 统一入口：添加类型标记
    nlohmann::json toJson() const {
        nlohmann::json j;
        j["__type"] = getTypeName(getType());  // 需要辅助函数
        toJsonImpl(j);
        return j;
    };
    // 工厂方法
    static std::unique_ptr<Source> fromJson(const nlohmann::json& j);  // 关键：虚反序列化接口
    
    // 日志信息
    virtual void logInfomation() = 0;
};

class AEMDipole: public Source {
public:
    std::string name="AEM_Dipole_Source_001";
    SourceType type=SourceType::AEM_Dipole;
    std::vector<double> freqs={0.0};
    double AEM_airEC = 1e-6;
    int MANUAL_GAUSS_INTEGRAL_PTNUM = 0;
    Eigen::MatrixXd relativeLoc=Eigen::MatrixXd::Zero(3,1); /* (3,1) */

    ~AEMDipole() = default;
    AEMDipole(){};
    AEMDipole(const std::string& name, const std::vector<double>& freqs, const Eigen::MatrixXd& relativeLoc): name(name),freqs(freqs){
        if (relativeLoc.cols()!=1 || relativeLoc.rows()!=3) {
            log(spdlog::level::err, "AEM_Dipole relativeLoc must be (3,1)");
        }else{
            this->relativeLoc=relativeLoc;
        }
    };
    SourceType getType() const override { return SourceType::AEM_Dipole; };
    std::string getName() const override { return name; };
    int getDipoleCount() const override { return 1;};
    int getFreqCount() const override { return freqs.size(); };
    double getAirEC() const { return AEM_airEC; };
    double setAirEC(const double& airEC) { AEM_airEC = airEC; };
    std::vector<double> getFrequencies() const override { return freqs; };
    std::shared_ptr<Source> clonePtr() override { return std::make_shared<AEMDipole>(*this); };
    void toJsonImpl(nlohmann::json& j) const override {
        j["name"] = name;
        j["type"] = type;
        j["freqs"] = freqs;
        j["relativeLoc"] = relativeLoc;
        j["AEM_airEC"] = AEM_airEC;
        j["MANUAL_GAUSS_INTEGRAL_PTNUM"] = MANUAL_GAUSS_INTEGRAL_PTNUM;
    };
    void fromJsonImpl(const nlohmann::json& j) override {
        name = j.at("name").get<std::string>();
        type = j.at("type").get<SourceType>();
        freqs = j.at("freqs").get<std::vector<double>>();
        AEM_airEC = j.at("AEM_airEC").get<double>();
        MANUAL_GAUSS_INTEGRAL_PTNUM = j.at("MANUAL_GAUSS_INTEGRAL_PTNUM").get<int>();
        relativeLoc = j.at("relativeLoc").get<Eigen::MatrixXd>();
        if (relativeLoc.cols()!=1 || relativeLoc.rows()!=3) 
        log(spdlog::level::err, "fromJsonImpl: AEM_Dipole relativeLoc must be (3,1)");
    };
    void logInfomation() override {
        log(spdlog::level::info,"------------------------------------------------------------");
        log(spdlog::level::info, "AEM_Dipole Source: {}", name);
        log(spdlog::level::info, "relativeLoc: ({},{},{})", relativeLoc(0,0),relativeLoc(1,0),relativeLoc(2,0));
        log(spdlog::level::info, "freqs: {}", freqs);
        log(spdlog::level::info, "AEM_airEC: {}", AEM_airEC);
        log(spdlog::level::info, "MANUAL_GAUSS_INTEGRAL_PTNUM: {}", MANUAL_GAUSS_INTEGRAL_PTNUM);
    }
};

class AEMLoop: public Source {
public:
    std::string name="AEM_Loop_Source_001";
    SourceType type=SourceType::AEM_LOOP;
    std::vector<double> freqs={0.0};
    double AEM_airEC = 1e-6;
    int MANUAL_GAUSS_INTEGRAL_PTNUM = 0;
    Eigen::MatrixXd relativeLocs=Eigen::MatrixXd::Zero(3,2); /* (3,N) */
    Eigen::Vector3d centerLoc;
    
    ~AEMLoop() = default;
    AEMLoop(){};
    AEMLoop(const std::string& name, const std::vector<double>& freqs, const Eigen::MatrixXd& relativeLocs): name(name),freqs(freqs){
        if (relativeLocs.rows()!=3) {
            log(spdlog::level::err, "AEMLoop relativeLocs must be (3,n)");
        }else{this->relativeLocs=relativeLocs;
            centerLoc=relativeLocs.colwise().mean();
        }
    };
    SourceType getType() const override { return SourceType::AEM_LOOP; };
    std::string getName() const override { return name; };
    int getDipoleCount() const override { return relativeLocs.cols()-1;};
    int getFreqCount() const override { return freqs.size(); };
    double getAirEC() const { return AEM_airEC; };
    double setAirEC(const double& airEC) { AEM_airEC = airEC; };
    std::vector<double> getFrequencies() const override { return freqs; };
    std::shared_ptr<Source> clonePtr() override { return std::make_shared<AEMLoop>(*this); };
    void toJsonImpl(nlohmann::json& j) const override {
        j["name"] = name;
        j["type"] = type;
        j["freqs"] = freqs;
        j["AEM_airEC"] = AEM_airEC;
        j["MANUAL_GAUSS_INTEGRAL_PTNUM"] = MANUAL_GAUSS_INTEGRAL_PTNUM;
        j["relativeLocs"] = relativeLocs;
    };
    void fromJsonImpl(const nlohmann::json& j) override {
        name = j.at("name").get<std::string>();
        type = j.at("type").get<SourceType>();
        freqs = j.at("freqs").get<std::vector<double>>();
        AEM_airEC = j.at("AEM_airEC").get<double>();
        relativeLocs = j.at("relativeLocs").get<Eigen::MatrixXd>();
        if (relativeLocs.rows()!=3)
            log(spdlog::level::err, "fromJsonImpl: AEMLoop relativeLocs must be (3,n)");
        centerLoc=relativeLocs.colwise().mean();
    };
    void logInfomation() override {
        log(spdlog::level::info,"------------------------------------------------------------");
        log(spdlog::level::info, "AEMLoop Source: {}", name);
        log(spdlog::level::info, "dipoles Count: {}", getDipoleCount());
        log(spdlog::level::info, "freqs: {}", freqs);
        log(spdlog::level::info, "AEM_airEC: {}", AEM_airEC);
        log(spdlog::level::info, "MANUAL_GAUSS_INTEGRAL_PTNUM: {}", MANUAL_GAUSS_INTEGRAL_PTNUM);
    }
};

class WFEMSource: public Source {
protected:
    std::string name="WFEM_Source_001";
    SourceType type=SourceType::WFEM;
    std::vector<double> freqs={0.0};
    std::string WFEM_Ep_OFilename_ = "WFEM_Ep_Edges.csv";
    std::string WFEM_Ep_IFilename_ = "WFEM_Ep_Fields.csv";
public:
    ~WFEMSource() = default;
    WFEMSource(){};
    WFEMSource(const std::string& name, const std::vector<double>& freqs, const std::string& WFEM_Ep_OFilename, const std::string& WFEM_Ep_IFilename){
        this->name=name;
        this->freqs=freqs;
        this->WFEM_Ep_OFilename_=WFEM_Ep_OFilename;
        this->WFEM_Ep_IFilename_=WFEM_Ep_IFilename;}
    SourceType getType() const override { return SourceType::WFEM; };
    std::string getName() const override { return name; };
    int getDipoleCount() const override { return 1;};
    int getFreqCount() const override { return freqs.size(); };
    std::string getWFEM_Ep_OFilename() const { return WFEM_Ep_OFilename_; };
    std::string getWFEM_Ep_IFilename() const { return WFEM_Ep_IFilename_; };
    std::vector<double> getFrequencies() const override { return freqs; };
    std::shared_ptr<Source> clonePtr() override { return std::make_shared<WFEMSource>(*this); };
    void toJsonImpl(nlohmann::json& j) const override {
        j["name"] = name;
        j["type"] = type;
        j["freqs"] = freqs;
        j["WFEM_Ep_OFilename"] = WFEM_Ep_OFilename_;
        j["WFEM_Ep_IFilename"] = WFEM_Ep_IFilename_;
    };
    void fromJsonImpl(const nlohmann::json& j) override {
        name = j.at("name").get<std::string>();
        type = j.at("type").get<SourceType>();
        freqs = j.at("freqs").get<std::vector<double>>();
        WFEM_Ep_OFilename_ = j.at("WFEM_Ep_OFilename").get<std::string>();
        WFEM_Ep_IFilename_ = j.at("WFEM_Ep_IFilename").get<std::string>();
    };
    void logInfomation() override{
        log(spdlog::level::info,"------------------------------------------------------------");
        log(spdlog::level::info, "WFEMSource Source: {}", name);
        log(spdlog::level::info, "dipoles Count: {}", getDipoleCount());
        log(spdlog::level::info, "freqs: {}", freqs);
        log(spdlog::level::info, "WFEM_Ep_OFilename: {}", WFEM_Ep_OFilename_);
        log(spdlog::level::info, "WFEM_Ep_IFilename: {}", WFEM_Ep_IFilename_);
    }
};


// ============================================
// 工厂方法实现（必须在类定义之后）
// ============================================
inline std::unique_ptr<Source> Source::fromJson(const nlohmann::json& j) {
    std::string typeStr = j.value("__type", "Unknown");
    std::unique_ptr<Source> ptr;
    if (typeStr == "AEMDipole") {
        ptr = std::make_unique<AEMDipole>();
    } else if (typeStr == "AEMLoop") {
        ptr = std::make_unique<AEMLoop>();
    } else if (typeStr == "WFEMSource") {
        ptr = std::make_unique<WFEMSource>();
    } else {
        spdlog::error("fromJson: Unknown source type: {}", typeStr);
        return nullptr;
    }
    ptr->fromJsonImpl(j);
    return ptr;
};

// ============================================
// 智能指针的序列化（用于 Survey）
// ============================================
inline void to_json(nlohmann::json& j, const std::unique_ptr<Source>& ptr) {j = ptr ? ptr->toJson() : nullptr;};
inline void from_json(const nlohmann::json& j, std::unique_ptr<Source>& ptr) { ptr = j.is_null() ? nullptr : Source::fromJson(j);};
// shared_ptr 序列化（和 unique_ptr 类似）
inline void to_json(nlohmann::json& j, const std::shared_ptr<Source>& ptr) {j = ptr ? ptr->toJson() : nullptr;}
inline void from_json(const nlohmann::json& j, std::shared_ptr<Source>& ptr) {ptr = j.is_null() ? nullptr : Source::fromJson(j);}
#endif