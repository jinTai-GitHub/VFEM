#ifndef GeophysicsInversion_h
#define GeophysicsInversion_h
#include <cstddef>
#include <concepts>
#include <memory>
#include <vector>
#include <functional>
#include <numbers> //c++20 pi
#include <algorithm> //std::max
#include "include/nlohmann/json.hpp" /* single include file*/
#include <Eigen/Core>
#include <Eigen/Sparse>
#include "unsupported/Eigen/MatrixFunctions"
#include "Eigen/Sparse"
#include <format>
#include "./diffField.h" /*这个分支测试场差分的效果*/

#pragma optimize("", off) //关闭优化选项
#include "LoggerSpdlog.h"
#include "LinearSearch.hpp"
#include "MUMPSpp.h"
#include "SMWpp.h"
namespace GeophysicsInversion {
// 核心概念约束
//约束为浮点数或者复数
template <typename T>
concept InversionScalar = std::floating_point<T> || requires(T a) { 
        requires std::is_same_v<T, std::complex<typename T::value_type>>;
        { a.real() } -> std::floating_point;
        { a.imag() } -> std::floating_point;
};
//约束矩阵行列数可以转为int
template <typename M>
concept InversionMatrix = requires(M m) {
    requires InversionScalar<typename M::Scalar>;
    { m.rows() } -> std::convertible_to<int>;
    { m.cols() } -> std::convertible_to<int>;
};

// 定义类型别名
template <InversionScalar Scalar> 
using EigenDenseMatrix = typename Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
template <InversionScalar Scalar> 
using EigenDenseVector = typename Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;
template <InversionScalar Scalar> 
using EigenSparseMatrix = typename Eigen::SparseMatrix<Scalar>;
template <InversionScalar Scalar> 
using EigenSparseVector = typename Eigen::SparseVector<Scalar>;


// 核心物理策略接口,用户定义物理场计算函数(虚拟函数,需要根据问题具体实现)
template <InversionScalar Scalar>
class PhysicsStrategy: public logsNS::Logger  {
public:
    PhysicsStrategy() = default;
    ~PhysicsStrategy() = default;
    /*计算yPred,并返回目标函数值*/
    virtual void operator()(const EigenDenseVector<Scalar>& xIn, EigenDenseVector<Scalar>& yPredOut) = 0;
    /*根据上次的模型，计算雅可比矩阵*/
    virtual void computeJacobian(EigenDenseMatrix<Scalar>& jacobianOut) = 0;
    virtual void computeGradient(const EigenDenseVector<Scalar>& residual, EigenDenseVector<Scalar>& gradientOut) = 0;
    virtual void saveModels(const std::vector<EigenDenseVector<Scalar>>& model_History) = 0;
    virtual void saveModels(const std::vector<EigenDenseVector<Scalar>>& model_History, const std::vector<EigenDenseVector<Scalar>>& grad_History) =0; 
};


// 正则化策略(虚拟函数,需要根据问题具体实现)
template <InversionScalar Scalar>
class InversionConfig;//前置声明模板类 Forward Declaration

template <InversionScalar Scalar>
class IRegularizationStrategy: public logsNS::Logger {
public:
    virtual void initialize(std::shared_ptr<InversionConfig<Scalar>>& config, const EigenDenseMatrix<Scalar>& jacobian) = 0; //需要前置声明
    virtual void initialize(std::shared_ptr<InversionConfig<Scalar>>& config, const EigenDenseVector<Scalar>& gradientData, const EigenDenseVector<Scalar>& xCurrent) =0;
    virtual void updateParameters(std::shared_ptr<InversionConfig<Scalar>>& config, const EigenDenseVector<Scalar>& gradient, Scalar stepSize) = 0;
    virtual Scalar computeObjective(const std::shared_ptr<InversionConfig<Scalar>>& config, const EigenDenseVector<Scalar>& xCurrent) = 0;
    virtual EigenDenseVector<Scalar> computeGradient(const std::shared_ptr<InversionConfig<Scalar>>& config, const EigenDenseVector<Scalar>& xCurrent) = 0;
};

// 核心配置结构体
template <InversionScalar Scalar>
struct InversionConfig {
    /*Eigen数据保存路径, config 的文件基本上不会更改*/
    bool isConfigDataAdjusted = true;/*标记配置数据是否被调整过*/
    std::string observationsFilePath;
    std::string initialModelFilePath;
    std::string observationWeightsFilePath;
    std::vector<std::string> modelConstraintsFilePath;
    std::vector<std::string> modelRefsFilePath;

    // 观测数据
    EigenDenseVector<Scalar> observations;
    // 模型初始值
    EigenDenseVector<Scalar> initialModel;

    // 权重矩阵
    EigenSparseMatrix<Scalar> observationWeights;
    std::vector<EigenSparseMatrix<Scalar>> modelConstraints;

    // 模型参考值
    std::vector<EigenDenseVector<Scalar>> modelRefs;
    
    // 正则化参数
    EigenDenseVector<Scalar> lambdas;
    // std::shared_ptr<IRegularizationStrategy<Scalar>> regularizationStrategy;
    
    // 反演控制参数
    /*反应是否被外部调整过参数*/
    bool parameters_adjusted = false;

    /*SMW 增加的单位阵权重*/
    Scalar SMW_weight = 1e-10;
    Scalar SMW_tolerance = 1e-6;

    /*迭代控制*/
    bool saveIterationSteps = true;
    int maxIterations = 100, currentIteration = 0;
    Scalar convergenceTolerance = 1e-6, RMS_threshold = 1e-6;
    /*正则化控制*/
    bool lambda_adjust_enabled = true;
    Scalar lambda_adjustFactor_success = 0.7,/*成功后,缩小正则化项权重*/
        lambda_adjustFactor_fail = 10.0 /* 失败后增大正则化项权重*/;

    /*线搜索控制*/
    int linearSearch_maxIter = 20;
    Scalar linearSearchStepInit=1.0, /*线搜索初始步长*/
        linearSearchStepMax = 1e20, /*线搜索最大步长*/
        linearSearchStepMin = 1e-20, /*线搜索最小步长*/
        linearSearchStepExpand = 2.0;/*线搜索步长扩张因子,步长往外试探时乘它*/
    Scalar linearSearch_amijo_fTol = 1e-6; /* amijo 条件容忍度,fx必须至少下降多少*/
    Scalar linearSearch_wolfe_tol = 0.9; /*Wolfe条件容忍度, 梯度需要大于这个*/

};

// 反演结果结构体
template <InversionScalar Scalar>
struct InversionResult {
    bool converged= false;
    bool linearSearchSuccess = false;
    int iter_indice = 0; // 哪一次的迭代结果
    Scalar currentRMS, current_phi_d, current_phi_m, 
        currentObjective, gradient_dot_step;/*gradient_dot_step: grad.dot(Dx)<0*/

    /*本次迭代的当前状态, 本次迭代最重要的矢量，
    只要记住这个，和正则化参数与模型约束等信息就可以重启反演。
    保存数据到二进制，保存路径到json
    包括：当前模型, */
    EigenDenseVector<Scalar> currentModel;
    std::string currentModelPath;

    /*反演中的重要参数，重启计算不用，但是从外部观测结果，可能会用到，属于是 只写不读的类型？
    预测值，和梯度可以用来观测反演过程的变化趋势
    */
    EigenDenseVector<Scalar> currentPreds,  currentGradient;
    std::string currentPredsPath, currentGradientPath;

    /* 反演控制参数, 也需要记住, 这样的话新的反演才能记住来时路
    这些参数比较简单，直接压入json存储和恢复即可,*/
    std::vector<Scalar> objective_History, phi_d_History, phi_m_History;
    std::vector<Scalar> RMS_History;

    /*本次迭代的当前状态, 其他的一些不需要太多计算量就可以获得的矢量
    包括：当前 残差，当前梯度, 负梯度, 当前更新方向,不存储了*/
    EigenDenseVector<Scalar> currentDx, currentResidual, currentNegaGradient;
    
    /*线搜索中产生的，为了减少计算用到的，不存储了*/
    EigenDenseVector<Scalar> tempPreds_forLinearSearch, tempResidual_forLinearSearch,tempGradient_forLinearSearch,linSearch_try_model,nextModel;

    /*雅可比矩阵, 如果是高斯牛顿法，这个矩阵会存在，否则不存在的，不要存储读取*/
    EigenDenseMatrix<Scalar> jacobian, tempJacobian_forLinearSearch; //雅可比矩阵, 太大了只保存2个, 一个是雅可比, 另外一个是线搜索时候的雅可比

    /*反演历史记录, 这些也需要保存,保存数据到二进制，保存路径到json*/
    std::vector<EigenDenseVector<Scalar>> model_History; //记录每次迭代的模型
    std::vector<EigenDenseVector<Scalar>> preds_History; //记录每次迭代的预测值
    std::vector<EigenDenseVector<Scalar>> gradient_History; //记录每次迭代的梯度
    std::vector<std::string> model_HistoryPaths; //记录每次迭代保存的模型文件路径
    std::vector<std::string> preds_HistoryPaths; //记录每次迭代的预测值文件路径
    std::vector<std::string> gradient_HistoryPaths; //记录每次迭代的梯度文件路径
};

template <InversionScalar Scalar>
class InversionStateManager: public logsNS::Logger {
public:
    using json = nlohmann::json; // 使用nlohmann::json命名空间
    InversionStateManager(std::string workspacePath){
        workSpacePath_ = std::filesystem::path(workspacePath);
        stateFileDir_ = workSpacePath_ / "InvState";
        dataFileDir_ = workSpacePath_ / "InvData";
        runtimeConfigFilePath_ = workSpacePath_ / "inversionRuntime_config.json";
        if(!std::filesystem::exists(workSpacePath_)) std::filesystem::create_directories(workSpacePath_);
        if(!std::filesystem::exists(stateFileDir_)) std::filesystem::create_directories(stateFileDir_);
        if(!std::filesystem::exists(dataFileDir_)) std::filesystem::create_directories(dataFileDir_);
    };
    ~InversionStateManager() = default;

    void checkConfigPath(std::shared_ptr<InversionConfig<Scalar>>& config){
        /*
        初始化路径,检测config中是否设置了路径,
        如果没有，需要初始化后再使用,
        总共有5类：
        1. 初始模型 initialModelFilePath ==> initialModel, 是稠密矢量
        2. 观测数据 observationsFilePath ==> observations, 是稠密矢量
        3. 观测数据权重矩阵 weightsFilePath ==> observationWeights, 是稀疏矩阵
        4. 模型约束项权重矩阵 modelConstraintsFilePath ==> modelConstraints, 是稀疏矩阵
        5. 模型约束项参考模型 modelRefsFilePath ==> modelRefs, 是稠密矢量

        执行功能: 
        0. 数据不存在, 报错
        1. 路径不存在(未初始化，为空), 数据存在, 则使用默认路径, 并将数据写入文件
        3. 路径存在, 则直接读取数据
        */
        /*初始模型*/
        /*TO DO 针对数据不存在，报错的代码*/

        /*数据应该存在，负责按照路径写入数据*/
        if(config->observationsFilePath.empty()) config->observationsFilePath = (dataFileDir_ / "observations.mtx").string();
        if(config->initialModelFilePath.empty()) config->initialModelFilePath = (dataFileDir_ / "initialModel.mtx").string();
        if(config->observationWeightsFilePath.empty()) config->observationWeightsFilePath = (dataFileDir_ / "weightsWy.spmtx").string();

        /*模型约束项参考模型*/
        if(config->modelRefsFilePath.size()!= config->modelRefs.size()) {
            log(spdlog::level::info, "模型参考项路径数量 {} 不等于 参考项数量 {},重新设置", config->modelRefsFilePath.size(), config->modelRefs.size());
            config->modelRefsFilePath.clear();
            for(int idx=0; idx<config->modelRefs.size(); ++idx){
                std::string idx_2d = std::format("{:0>2}", idx);
                std::filesystem::path tempPath = dataFileDir_ / ("modelRefs_" + idx_2d + ".mtx");
                config->modelRefsFilePath.push_back(tempPath.string());
                log(spdlog::level::info, "模型参考项路径:{}", tempPath.string());
            }
        }
        /*模型约束项权重矩阵*/
        if(config->modelConstraintsFilePath.size() != config->modelConstraints.size()) {
            log(spdlog::level::info, "模型约束项路径数量 {} 不等于 约束项数量 {},重新设置", config->modelConstraintsFilePath.size(), config->modelConstraints.size());
            config->modelConstraintsFilePath.clear();
            for(int idx=0; idx<config->modelConstraints.size(); ++idx){
                std::string idx_2d = std::format("{:0>2}", idx);
                std::filesystem::path tempPath = dataFileDir_ / ("constraints_" + idx_2d + ".spmtx");
                config->modelConstraintsFilePath.push_back(tempPath.string());
                log(spdlog::level::info, "模型约束权重路径:{}", tempPath.string());
            }
        }
    }//endFunc

    void writeConfigToJson(std::shared_ptr<InversionConfig<Scalar>>& config, json& configJson, const std::string& timeStamp, const std::string& iterStr){
        configJson["parameters_adjusted"] = config->parameters_adjusted;
        /*SMW求解器权重*/
        configJson["SMW_weight"] = config->SMW_weight;
        configJson["SMW_tolerance"] = config->SMW_tolerance;

        /*反演参数*/
        configJson["iteration"] = config->currentIteration;
        configJson["convergenceTolerance"] = config->convergenceTolerance;
        configJson["RMS_threshold"] = config->RMS_threshold;
        configJson["maxIterations"] = config->maxIterations;
        configJson["saveIterationSteps"] = config->saveIterationSteps;
        /*正则化参数*/
        for(size_t i=0; i<config->lambdas.size(); ++i){
            configJson["lambdas"].push_back(config->lambdas[i]);
        }
        configJson["lambda_adjust_enabled"] = config->lambda_adjust_enabled;
        configJson["lambda_adjustFactor_success"] = config->lambda_adjustFactor_success;
        configJson["lambda_adjustFactor_fail"] = config->lambda_adjustFactor_fail;
        /*线搜索参数*/
        configJson["ls_stepInit"] = config->linearSearchStepInit;
        configJson["ls_stepExpand"] = config->linearSearchStepExpand;
        configJson["ls_maxIterations"] = config->linearSearch_maxIter;
        configJson["ls_amijo_fTol"] = config->linearSearch_amijo_fTol;
        configJson["ls_wolfe_tol"] = config->linearSearch_wolfe_tol;
        configJson["ls_stepMax"] = config->linearSearchStepMax;
        configJson["ls_stepMin"] = config->linearSearchStepMin;

        /*数据(矩阵，向量，保存路径即可, 不需要保存数据本身,)*/
        configJson["isConfigDataAdjusted"] = config->isConfigDataAdjusted;
        configJson["path_obsData"] = config->observationsFilePath;
        configJson["path_initialModel"] = config->initialModelFilePath;
        configJson["path_observationWeights"] = config->observationWeightsFilePath;
        for(const auto& path : config->modelConstraintsFilePath){
            configJson["path_modelConstraints"].push_back(path);
        }
        for(const auto& path : config->modelRefsFilePath){
            configJson["path_modelRefs"].push_back(path);
        }


        /*保存数据, 会覆盖掉旧的*/
        log(spdlog::level::info, "保存观测数据到路径(writeConfigToJson):{} ,...", config->observationsFilePath);
        writeMatrix(config->observationsFilePath+".tmp", config->observations.data(), config->observations.size(), 1);
        std::filesystem::rename(config->observationsFilePath+".tmp", config->observationsFilePath);
        
        log(spdlog::level::info, "保存初始模型路径(writeConfigToJson):{} ,...", config->initialModelFilePath);
        writeMatrix(config->initialModelFilePath+".tmp", config->initialModel.data(), config->initialModel.size(), 1);
        std::filesystem::rename(config->initialModelFilePath+".tmp", config->initialModelFilePath);
        

        for (int idx=0; idx<config->modelRefs.size(); ++idx){
            log(spdlog::level::info, "保存模型参考项 {} 路径(writeConfigToJson):{} ,...", idx, config->modelRefsFilePath[idx]);
            writeMatrix(config->modelRefsFilePath[idx]+".tmp",config->modelRefs[idx].data(), config->modelRefs[idx].size(), 1);
            std::filesystem::rename(config->modelRefsFilePath[idx]+".tmp", config->modelRefsFilePath[idx]);
            
        }
        
        
        simpleWriteSparseMatrix(config->observationWeightsFilePath,config->observationWeights);
        log(spdlog::level::info, "保存观测数据权重矩阵路径(writeConfigToJson):{}", config->observationWeightsFilePath);

        for (int idx=0; idx<config->modelConstraints.size(); ++idx){
            
            simpleWriteSparseMatrix(config->modelConstraintsFilePath[idx],config->modelConstraints[idx]);
            log(spdlog::level::info, "保存模型约束项权重矩阵 {} 路径(writeConfigToJson):{}", idx, config->modelConstraintsFilePath[idx]);
        }
    };
    

    void writeResultToJson(InversionResult<Scalar>& result, json& resultJson, const std::string& timeStamp, const std::string& iterStr){
        /*迭代结果, 状态，bool*/
        resultJson["converged"] = result.converged;
        resultJson["linearSearchSuccess"] = result.linearSearchSuccess;
        /*迭代结果, 数值*/
        resultJson["iter_indice"] = result.iter_indice;
        resultJson["currentObjective"] = result.currentObjective;
        resultJson["currentRMS"] = result.currentRMS;
        resultJson["current_phi_d"] = result.current_phi_d;
        resultJson["current_phi_m"] = result.current_phi_m;
        resultJson["gradient_dot_step"] = result.gradient_dot_step;

        /*迭代结果, 迭代历史状态*/
        for(int iter=0; iter<result.RMS_History.size(); ++iter){
            resultJson["RMSHistory"].push_back(result.RMS_History[iter]);
            resultJson["phiD_History"].push_back(result.phi_d_History[iter]);
            resultJson["phiM_History"].push_back(result.phi_m_History[iter]);
            resultJson["phi_History"].push_back(result.objective_History[iter]);
        }
        
        /*迭代结果, 当前状态数组,因为这个是本次迭代新生成的，所以需要生成，然后赋值给results*/
        result.currentModelPath = (dataFileDir_ / ("Iter_" + iterStr  +"_Model.mtx")).string();
        result.currentPredsPath = (dataFileDir_ / ("Iter_" + iterStr  +"_Preds.mtx")).string();
        result.currentGradientPath = (dataFileDir_ / ("Iter_" + iterStr  +"_Gradient.mtx")).string();
        result.model_HistoryPaths.push_back(result.currentModelPath);
        result.preds_HistoryPaths.push_back(result.currentPredsPath);
        result.gradient_HistoryPaths.push_back(result.currentGradientPath);

        /*现在应该全部的数据都具有了记录到json并保存*/
        resultJson["path_currentModel"]= result.currentModelPath;
        resultJson["path_currentPreds"] = result.currentPredsPath;
        resultJson["path_currentGradient"] = result.currentGradientPath;

        /*历史记录中的哪些模型、预测值*/
        for(const auto& path: result.model_HistoryPaths){
            resultJson["path_modelHistory"].push_back(path);
        }
        for(const auto& path: result.preds_HistoryPaths){
            resultJson["path_predsHistory"].push_back(path);
        }
        for(const auto& path: result.gradient_HistoryPaths){
            resultJson["path_gradientHistory"].push_back(path);
        }

        /*保存数据, 会覆盖掉旧的*/
        log(spdlog::level::info, "保存Results数据(writeResultToJson): Model....");
        writeMatrix(result.currentModelPath+".tmp", result.currentModel.data(), result.currentModel.size(), 1);
        std::filesystem::rename(result.currentModelPath+".tmp", result.currentModelPath);

        log(spdlog::level::info, "保存Results数据(writeResultToJson): Preds....");
        writeMatrix(result.currentPredsPath+".tmp", result.currentPreds.data(), result.currentPreds.size(), 1);
        std::filesystem::rename(result.currentPredsPath+".tmp", result.currentPredsPath);

        log(spdlog::level::info, "保存Results数据(writeResultToJson): Gradient....");
        writeMatrix(result.currentGradientPath+".tmp", result.currentGradient.data(), result.currentGradient.size(), 1);
        std::filesystem::rename(result.currentGradientPath+".tmp", result.currentGradientPath);
    }

    template <typename dtype>
    bool updatePosibleConfig(dtype& config_data, json& configJson, const std::string &key, bool isForceUpdate = false){
        /*从Json 中读取可能的参数，读取到了，则更新，并返回true，
        否则返回false,
        若isForceUpdate为true，则若未找到，就log Error并返回false,
        若isForceUpdate为false，则若未找到，就不反应,
        */
        if (configJson.contains(key)){
            log(spdlog::level::info, "从Json读取数据(updatePosibleConfig): {} updated: {} => {}", key, config_data, configJson[key].get<dtype>());
            config_data = configJson[key].get<dtype>();
            return true;
        }else{
            if(isForceUpdate) log(spdlog::level::err, "从Json读取数据(updatePosibleConfig): {} 未找到, not Found", key);
            return false;
        }
    }

    void updateConfigFromJson(std::shared_ptr<InversionConfig<Scalar>>& config, json& configJson, bool isForceUpdate = false){
        /*读取config,判断是否有这个参数，有则更新到config里面并log*/
        updatePosibleConfig(config->isConfigDataAdjusted,  configJson, "isConfigDataAdjusted", isForceUpdate);
        /*SMW 对角阵权重*/
        updatePosibleConfig(config->SMW_weight,  configJson, "SMW_weight", isForceUpdate);
        updatePosibleConfig(config->SMW_tolerance,  configJson, "SMW_tolerance", isForceUpdate);
        /*反演参数*/
        updatePosibleConfig(config->currentIteration, configJson, "iteration",isForceUpdate);
        updatePosibleConfig(config->convergenceTolerance, configJson, "convergenceTolerance",isForceUpdate);
        updatePosibleConfig(config->RMS_threshold, configJson, "RMS_threshold",isForceUpdate);
        updatePosibleConfig(config->maxIterations, configJson, "maxIterations",isForceUpdate);
        updatePosibleConfig(config->saveIterationSteps, configJson, "saveIterationSteps",isForceUpdate);
        
        /*线搜索参数*/
        updatePosibleConfig(config->linearSearchStepInit, configJson, "ls_stepInit",isForceUpdate);
        updatePosibleConfig(config->linearSearchStepExpand, configJson, "ls_stepExpand",isForceUpdate);
        updatePosibleConfig(config->linearSearch_maxIter, configJson, "ls_maxIterations",isForceUpdate);
        updatePosibleConfig(config->linearSearch_amijo_fTol,  configJson,"ls_amijo_fTol" ,isForceUpdate);
        updatePosibleConfig(config->linearSearch_wolfe_tol,  configJson, "ls_wolfe_tol" ,isForceUpdate);
        updatePosibleConfig(config->linearSearchStepMax,  configJson, "ls_stepMax" ,isForceUpdate);
        updatePosibleConfig(config->linearSearchStepMin,  configJson, "ls_stepMin" ,isForceUpdate);

        /*正则化参数*/
        updatePosibleConfig(config->lambda_adjust_enabled,  configJson, "lambda_adjust_enabled" ,isForceUpdate);
        updatePosibleConfig(config->lambda_adjustFactor_success,  configJson, "lambda_adjustFactor_success" ,isForceUpdate);
        updatePosibleConfig(config->lambda_adjustFactor_fail,  configJson, "lambda_adjustFactor_fail" ,isForceUpdate);

        std::vector<Scalar> temVec;
        temVec.clear();
        if (updatePosibleConfig(temVec,  configJson, "lambdas" ,isForceUpdate)){
            config->lambdas.resize( configJson["lambdas"].size() );
            for(int i=0; i<temVec.size(); ++i) config->lambdas[i] = temVec[i];
        }

        /*数据(矩阵，向量，保存路径即可, 不需要保存数据本身,)*/
        std::string temStr;
        config->observationsFilePath.clear();
        config->modelConstraintsFilePath.clear();
        config->modelRefsFilePath.clear();
        updatePosibleConfig(config->isConfigDataAdjusted,  configJson, "isConfigDataAdjusted" ,isForceUpdate);
        updatePosibleConfig(config->observationsFilePath,  configJson, "path_obsData" ,isForceUpdate);
        updatePosibleConfig(config->initialModelFilePath,  configJson, "path_initialModel" ,isForceUpdate);
        updatePosibleConfig(config->observationWeightsFilePath,  configJson, "path_observationWeights" ,isForceUpdate);
        updatePosibleConfig(config->modelConstraintsFilePath,  configJson, "path_modelConstraints" ,isForceUpdate);
        updatePosibleConfig(config->modelRefsFilePath,  configJson, "path_modelRefs" ,isForceUpdate);
        
        
    }//endFunc

    void loadConfigFromJson(json &configJson, std::shared_ptr<InversionConfig<Scalar>>& config){
    /*从config 中读取数据，有一些是数据有一些是数据的路径，
    和update不同的是，这里需要全部的数据都存在，也就是说，config文件需要是完整的*/   
        bool isForceUpdate = true;
        updateConfigFromJson(config, configJson, isForceUpdate);
        /*读取数据
        1. observationsFilePath=> observations
        2. initialModelFilePath=> initialModel
        3. observationWeightsFilePath=> observationWeights
        4. modelConstraintsFilePath=> modelConstraints
        5. modelRefsFilePath => modelRefs
        */
        log(spdlog::level::info, "读取观测数据文件: {}", config->observationsFilePath);
        readMatrix(config->observationsFilePath, config->observations);
        log(spdlog::level::info, "读取初始模型文件: {}", config->initialModelFilePath);
        readMatrix(config->initialModelFilePath, config->initialModel);
        log(spdlog::level::info, "读取观测权重文件: {}", config->observationWeightsFilePath);
        simpleReadSparseMatrix(config->observationWeightsFilePath, config->observationWeights);
        
        
        config->modelRefs.clear();
        for (int i = 0; i < config->modelRefsFilePath.size(); i++){
            EigenDenseVector<Scalar> tempVec;
            log(spdlog::level::info, "读取模型参考文件 [{}]: {}", i, config->modelRefsFilePath[i]);
            readMatrix(config->modelRefsFilePath[i], tempVec);
            config->modelRefs.push_back(tempVec);
        }
        config->modelConstraints.clear();
        for (int i = 0; i < config->modelConstraintsFilePath.size(); i++){
            EigenSparseMatrix<Scalar> tempSPMat;
            log(spdlog::level::info, "读取模型权重矩阵文件 [{}]: {}", i, config->modelConstraintsFilePath[i]);
            simpleReadSparseMatrix(config->modelConstraintsFilePath[i], tempSPMat);
            config->modelConstraints.push_back(tempSPMat);
        }

    };


    void loadResultFromJson(json& resultJson, InversionResult<Scalar>& result){
        bool isForceUpdate = true;
        /*迭代结果, 状态，bool*/
        updatePosibleConfig(result.converged, resultJson, "converged",isForceUpdate);
        updatePosibleConfig(result.linearSearchSuccess, resultJson, "linearSearchSuccess" ,isForceUpdate);
        /*迭代结果, 数值*/
        updatePosibleConfig(result.iter_indice, resultJson, "iter_indice" ,isForceUpdate);
        updatePosibleConfig(result.currentObjective, resultJson, "currentObjective" ,isForceUpdate);
        updatePosibleConfig(result.currentRMS, resultJson, "currentRMS" ,isForceUpdate);
        updatePosibleConfig(result.current_phi_d, resultJson, "current_phi_d" ,isForceUpdate);
        updatePosibleConfig(result.current_phi_m, resultJson, "current_phi_m" ,isForceUpdate);
        updatePosibleConfig(result.gradient_dot_step, resultJson, "gradient_dot_step" ,isForceUpdate);
        /*迭代结果, 迭代历史状态*/
        result.RMS_History.clear();
        result.phi_d_History.clear();
        result.phi_m_History.clear();
        result.objective_History.clear();
        updatePosibleConfig(result.RMS_History, resultJson, "RMSHistory" ,isForceUpdate);
        updatePosibleConfig(result.phi_d_History, resultJson, "phiD_History" ,isForceUpdate);
        updatePosibleConfig(result.phi_m_History, resultJson, "phiM_History" ,isForceUpdate);
        updatePosibleConfig(result.objective_History, resultJson, "phi_History" ,isForceUpdate);

        /*迭代结果, 当前状态数组,因为这个是本次迭代新生成的，所以需要生成，然后赋值给results*/
        updatePosibleConfig(result.currentModelPath, resultJson, "path_currentModel" ,isForceUpdate);
        updatePosibleConfig(result.currentPredsPath, resultJson, "path_currentPreds" ,isForceUpdate);
        updatePosibleConfig(result.currentGradientPath, resultJson, "path_currentGradient" ,isForceUpdate);
        /*历史记录中的哪些模型、预测值*/
        result.model_HistoryPaths.clear();
        result.preds_HistoryPaths.clear();
        result.gradient_HistoryPaths.clear();
        updatePosibleConfig(result.model_HistoryPaths, resultJson, "path_modelHistory" ,isForceUpdate);
        updatePosibleConfig(result.preds_HistoryPaths, resultJson, "path_predsHistory" ,isForceUpdate);
        updatePosibleConfig(result.gradient_HistoryPaths, resultJson, "path_gradientHistory" ,isForceUpdate);

        /*把数据读出来*/
        readMatrix(result.currentModelPath, result.currentModel);
        readMatrix(result.currentPredsPath, result.currentPreds);
        readMatrix(result.currentGradientPath, result.currentGradient);

        /*把历史数据读出来*/
        result.model_History.clear();
        for(int idx=0; idx<result.model_HistoryPaths.size(); ++idx){
            EigenDenseVector<Scalar> tempVec;
            log(spdlog::level::info, "loadResultFromJson_: 加载 迭代 {} 的模型", idx);
            readMatrix(result.model_HistoryPaths[idx], tempVec);
            result.model_History.push_back(tempVec);
        }
        result.preds_History.clear();
        for(int idx=0; idx<result.preds_HistoryPaths.size(); ++idx){
            EigenDenseVector<Scalar> tempVec;
            log(spdlog::level::info, "loadResultFromJson_: 加载 迭代 {} 的预测值", idx);
            readMatrix(result.preds_HistoryPaths[idx], tempVec);
            result.preds_History.push_back(tempVec);
        }

        result.gradient_History.clear();
        for(int idx=0; idx<result.gradient_HistoryPaths.size(); ++idx){
            EigenDenseVector<Scalar> tempVec;
            log(spdlog::level::info, "loadResultFromJson_: 加载 迭代 {} 的梯度", idx);
            readMatrix(result.gradient_HistoryPaths[idx], tempVec);
            result.gradient_History.push_back(tempVec);
        }

        log(spdlog::level::info, "完成 迭代 {} 的加载 (loadResultFromJson_). ", result.iter_indice);
    }

    void removeLastHistory(std::shared_ptr<InversionConfig<Scalar>>& config, InversionResult<Scalar>& result){
        /*删除历史记录中的最后一个记录,
        当我们从state 中恢复结果时，需要删除最后一个记录，
        因为从恢复的记录重新跑结果时，会重新生成最后一次模型的记录，
        所以，需要删除最后一个记录后形成的迭代历史就是正确的
        */
       result.objective_History.pop_back();
       result.RMS_History.pop_back();
       result.phi_d_History.pop_back();
       result.phi_m_History.pop_back();
       result.model_History.pop_back();
       result.preds_History.pop_back();
       result.gradient_History.pop_back();
       result.model_HistoryPaths.pop_back();
       result.preds_HistoryPaths.pop_back();
       result.gradient_HistoryPaths.pop_back();
       stateHsitoryFiles_.pop_back();
    }

    void loadStateFromFile(const std::string &filePath, std::shared_ptr<InversionConfig<Scalar>>& config, InversionResult<Scalar>& result, bool removeLastHistory_enabled=false){
        /*从state 中还原某一次迭代的结果,
        1. 从state 中读取 configJson, resultsJson,
        2. 然后, 从configJson 中还原 config,从resultsJson 中还原 result两个结构体
        */
        json stateJson, configJson, resultsJson;
        std::ifstream file(filePath);
        file >> stateJson;
        file.close();
        configJson = stateJson["config"];/*保存在config*/
        resultsJson = stateJson["result"];//保存在results
        /*stateJson*/
        taskName = stateJson["taskName"];//任务名称
        workSpacePath_ = std::filesystem::path(stateJson["workSpacePath"]);
        stateFileDir_ = std::filesystem::path(stateJson["stateFileDir"]);
        dataFileDir_ = std::filesystem::path(stateJson["dataFileDir"]);
        runtimeConfigFilePath_ = std::filesystem::path(stateJson["runtimeConfigFilePath"]);
        stateHsitoryFiles_ = stateJson["path_stateHistory"];//stateManager 中的历史文件

        if(!std::filesystem::exists(workSpacePath_)) std::filesystem::create_directories(workSpacePath_);
        if(!std::filesystem::exists(stateFileDir_)) std::filesystem::create_directories(stateFileDir_);
        if(!std::filesystem::exists(dataFileDir_)) std::filesystem::create_directories(dataFileDir_);


        /*另外两个*/
        loadConfigFromJson(configJson, config);
        loadResultFromJson(resultsJson, result);
        log(spdlog::level::info, "从文件 {} 中读取迭代结果, 迭代次数: {}", filePath, result.iter_indice);
        /*若removeLastHistory_enabled 为 true ,删掉最后一个以形成连续记录*/
        if(removeLastHistory_enabled){
            log(spdlog::level::info, "删除历史记录中的最后一个记录,以形成连续迭代记录...");
            removeLastHistory(config, result);
        }
    };


    void saveState(std::shared_ptr<InversionConfig<Scalar>>& config, InversionResult<Scalar>& result){
    /*保存config 和 results 中的数据到文件
        1. 保存 config 到 configFilePath_ / config_iteration_{iter}.json
        2. 保存 result 到 resultFilePath_ / result_iteration_{iter}.json
    */
        json stateJson, configJson, resultJson;
        /*用一个时间戳来标识这次迭代的结果吧*/
        std::string timeStamp = std::to_string(std::time(nullptr));
        /*转成固定长度的字符串 4d*/
        std::string iterStr = std::format("{:0>4}", result.iter_indice)+"_";
        std::filesystem::path stateFilePath = stateFileDir_ / ("state_iteration_" + iterStr + taskName + ".json");
        stateHsitoryFiles_.push_back(stateFilePath.string());

        stateJson["taskName"] = taskName;
        stateJson["workSpacePath"] = workSpacePath_.string();
        stateJson["runtimeConfigFilePath"] = runtimeConfigFilePath_.string();
        stateJson["stateFileDir"]  =  stateFileDir_.string();
        stateJson["dataFileDir"] = dataFileDir_.string();
        stateJson["path_stateHistory"] = stateHsitoryFiles_;/*把全部的历史文件路径存进去*/
        /*观测数据，初始模型, 观测数据权重很重要,
        检测这三个路径是否存在，如果不存在，则使用默认路径并写入 config 结构体*/
        checkConfigPath(config);

        /*把数据写入json,把路径对应的矩阵，写入.mtx, 和.spmtx 文件*/
        writeConfigToJson( config, configJson, timeStamp, iterStr);
        writeResultToJson( result, resultJson, timeStamp, iterStr);

        /*整合起来*/
        stateJson["config"] = configJson;
        stateJson["result"] = resultJson;
        /*原子替换保存*/
        log(spdlog::level::info, "开始 迭代 {} 的state.json保存, 时间戳：{}", iterStr, timeStamp);
        std::ofstream tempStateFile(stateFilePath.string() + ".tmp");
        tempStateFile << stateJson.dump(4);
        tempStateFile.close();
        std::filesystem::rename(stateFilePath.string() + ".tmp", stateFilePath.string());
        log(spdlog::level::info, "保存状态文件(saveState)到:{}. ", stateFilePath.string());
    };
    
    void initRunTimeConfig(std::shared_ptr<InversionConfig<Scalar>>& config, InversionResult<Scalar>& result){
        /*runtimeConfig 在初次运行的时候可能不存在或者不知道有哪些参数，用来初始化*/
        json modifiedJson, initDefaultJson, outJson;
        std::string timeStamp = std::to_string(std::time(nullptr)); // 获取当前时间戳
        taskName = "timeStamp_"+timeStamp;
        int iterIndice = result.iter_indice;
        std::string iterStr = std::format("{:0>4}", iterIndice);
        
        /*检测文件是否存在，
        若存在，看是否设置为需要从某些参数开始，是则读取，
        若不存在，则创建一个新的文件，写入默认参数
        */
        if (!std::filesystem::exists(runtimeConfigFilePath_.string())){
            log(spdlog::level::info, "未找到运行参数调整文件(initRunTimeConfig): 初始化一个到{}, .", runtimeConfigFilePath_.string());
            outJson["use_default_as_init"] = true;
            outJson["load_from_stateFile_enabled"] = false;
            outJson["load_from_stateFile_path"] = "";
            outJson["runTime_restart_from_iteration_enabled"] = false;
            outJson["restart_iteration_index"] = 0;
            outJson["modified_parameters"] = modifiedJson;
            outJson["taskName"] = taskName;
            outJson["timeStamp"] = timeStamp;
            outJson["modified_enabled"] = false;
            /*写入默认参数*/
            outJson["load_from_stateFile_description"] = "如果需要从某个状态文件中加载参数, 请把 load_from_stateFile_enabled 设为 true, 并指定 load_from_stateFile_path 为对应的文件路径";
            outJson["restart_description"] = "如果需要从某次迭代重启, 请把 runTime_restart_from_iteration_enabled 设为 true, 并指定 restart_iteration_index 为对应的迭代索引";
            modifiedJson["description"] = "把需要修改的参数仿照default_parameters的格式写在这里, 然后修改 modified_enabled 为 true 即可在迭代中读取修改的参数";
            
            checkConfigPath(config);
            log(spdlog::level::info, "写入默认参数到运行参数调整文件, initRunTimeConfig: 完成, 任务名字：{},时间戳：{}", taskName, timeStamp);
            writeConfigToJson(config, initDefaultJson, timeStamp, iterStr);
            
            /*整合到一起*/
            outJson["modified_parameters"] = modifiedJson;
            outJson["default_parameters"] = initDefaultJson;

            /*保存结果, 原子*/
            std::ofstream tempRuntimeConfigFile(runtimeConfigFilePath_.string() + ".tmp");
            tempRuntimeConfigFile << outJson.dump(4);
            tempRuntimeConfigFile.close();
            std::filesystem::rename(runtimeConfigFilePath_.string() + ".tmp", runtimeConfigFilePath_.string());
            log(spdlog::level::info, "初始化运行参数调整文件, initRunTimeConfig: 完成, 任务名字：{},时间戳：{}", taskName, timeStamp);
            return;
        }
        /*文件存在，则读取文件，看是否需要从默认参数开始，或者从某个文件开始*/
        log(spdlog::level::info, "找到了运行参数调整文件:{}, initRunTimeConfig...", runtimeConfigFilePath_.string());
        json inJson;
        std::ifstream file(runtimeConfigFilePath_.string());
        file >> inJson;
        file.close();
        if (inJson["load_from_stateFile_enabled"]){
            std::string stateFilePath = inJson["load_from_stateFile_path"];
            log(spdlog::level::info, "从运行参数调整文件加载状态文件, load_from_stateFile_enabled=true, 读取文件中的状态文件:{}", stateFilePath);
            loadStateFromFile(stateFilePath, config, result, true);
        }else if (inJson["use_default_as_init"]){
            modifiedJson = inJson["default_parameters"];
            log(spdlog::level::info, "从运行参数调整文件加载默认参数, use_default_as_init=true, 读取文件中的默认参数");
            updateConfigFromJson(config, modifiedJson);
        }

        if(inJson["modified_enabled"]){
            modifiedJson = inJson["modified_parameters"];
            log(spdlog::level::info, "从运行参数调整文件加载修改参数, modified_enabled=true, 读取修改的参数:");
            updateConfigFromJson(config, modifiedJson);
        }  
        return;
    };


private:
    std::filesystem::path workSpacePath_, stateFileDir_, dataFileDir_;/*存数据的文件夹*/
    std::filesystem::path runtimeConfigFilePath_;/*运行时 实时调整的*/
    json state_;
    std::string taskName;
    std::vector<std::string> stateHsitoryFiles_;
};

//回调接口
template <InversionScalar Scalar>
class InversionCallback {
public:
    virtual ~InversionCallback() = default;
    // 迭代开始前触发
    virtual void preIteration(int /*iter*/, std::shared_ptr<InversionConfig<Scalar>>&, const InversionResult<Scalar>& /*state*/) {return;}
    // 迭代结束后触发
    virtual void postIteration(int /*iter*/, std::shared_ptr<InversionConfig<Scalar>>&, const InversionResult<Scalar>& /*state*/) {return;}
    // 收敛检查前触发
    virtual bool preConvergenceCheck(int /*iter*/, std::shared_ptr<InversionConfig<Scalar>>&, const InversionResult<Scalar>& /*state*/) { 
        return true; /*返回false可跳过本次收敛检查*/}
    // 反演异常时触发
    // virtual void onError(const std::exception& /*e*/, const InversionResult<Scalar>& /*state*/) {}
};

// 核心反演器类
template <InversionScalar Scalar = double>
class GaussNewtonInverter: public logsNS::Logger {
public:
    explicit GaussNewtonInverter(
        std::shared_ptr<PhysicsStrategy<Scalar>> forwardModel,
        std::shared_ptr<IRegularizationStrategy<Scalar>> regStrategy = nullptr
    );
    // void setConfigure(const InversionConfig<Scalar>& config);
    void setConfigure(std::shared_ptr<InversionConfig<Scalar>> config);
    void iterationLoop(const std::string& workspaceDir = "./workspace");
    void addCallback(std::shared_ptr<InversionCallback<Scalar>> callback);
    void clearCallbacks();
    /*计算目标函数值*/
    Scalar operator()(const EigenDenseVector<Scalar>& evalModel);
    /*根据operator() 计算时使用的模型，计算目标函数对他的梯度*/
    void computeGradient(EigenDenseVector<Scalar>& gradient);

    // 并行计算支持
    // void setParallelExecutor(std::function<void(std::function<void()>)> executor);
    // 日志记录接口
// private:
    std::shared_ptr<InversionConfig<Scalar>> config_;
    InversionResult<Scalar> result_;
    std::shared_ptr<PhysicsStrategy<Scalar>> forwardModel_;//物理场计算策略
    std::shared_ptr<IRegularizationStrategy<Scalar>> reguStrategy_;//正则化策略
    std::vector<std::shared_ptr<InversionCallback<Scalar>>> callbacks_;//回调函数，在反演中触发，包括输出，检查，异常处理，参数调整等
    // std::function<void(std::function<void()>)> parallelExecutor_;
};


template <InversionScalar Scalar = double>
class LBFGS: public logsNS::Logger {
public:
    explicit LBFGS(
        std::shared_ptr<PhysicsStrategy<Scalar>> forwardModel,
        std::shared_ptr<IRegularizationStrategy<Scalar>> regStrategy = nullptr
    ): forwardModel_(forwardModel), reguStrategy_(regStrategy) {};
    // void setConfigure(const InversionConfig<Scalar>& config);
    void setConfigure(std::shared_ptr<InversionConfig<Scalar>> config){config_ = config;};
    void addCallback(std::shared_ptr<InversionCallback<Scalar>> callback){callbacks_.push_back(callback);};
    void clearCallbacks(){callbacks_.clear();};
    void update_memory(const EigenDenseVector<Scalar>& s, const EigenDenseVector<Scalar>& y);
    void LBFGS_dx(std::vector<EigenDenseVector<Scalar>>& s_list, std::vector<EigenDenseVector<Scalar>>& y_list, EigenDenseVector<Scalar>& q, EigenDenseVector<Scalar>& dx);
    void iterationLoop(const std::string& workspaceDir= "./workspace");
    /*计算目标函数值*/
    Scalar operator()(const EigenDenseVector<Scalar>& evalModel);
    /*根据operator() 计算时使用的模型，计算目标函数对他的梯度*/
    void computeGradient(EigenDenseVector<Scalar>& gradient);
    Scalar fLBFGS(EigenDenseVector<Scalar>& evalModel, EigenDenseVector<Scalar>& gradient);

// private:
    std::shared_ptr<InversionConfig<Scalar>> config_;
    InversionResult<Scalar> result_;
    std::shared_ptr<PhysicsStrategy<Scalar>> forwardModel_;//物理场计算策略
    std::shared_ptr<IRegularizationStrategy<Scalar>> reguStrategy_;//正则化策略
    //回调函数，在反演中触发，包括输出，检查，异常处理，参数调整等
    std::vector<std::shared_ptr<InversionCallback<Scalar>>> callbacks_;
    int memorySize = 6; // L-BFGS 记忆长度
    std::vector<EigenDenseVector<Scalar>> _sList;
    std::vector<EigenDenseVector<Scalar>> _yList;
    // std::function<void(std::function<void()>)> parallelExecutor_;
};


namespace Utils {
    template <InversionScalar Scalar>
    bool isDescentDirection(
        const EigenDenseVector<Scalar>& updateDirection,
        const EigenDenseVector<Scalar>& gradient);

    template <InversionScalar Scalar>
    bool isOrthogonal(
        const EigenDenseVector<Scalar>& updateDirection,
        const EigenDenseVector<Scalar>& gradient,
        Scalar maxAngleDeviation = 0.5*3.141592653589793 - 1e-3);

    template <InversionScalar Scalar>
    auto calculateAngleCos(const EigenDenseVector<Scalar>& a, const EigenDenseVector<Scalar>& b);

    template <InversionScalar Scalar>
    bool checkDirectionAndLog(const InversionResult<Scalar>& result_, const std::shared_ptr<spdlog::logger> logger){
        /*检查更新方向是否是下降方向*/
        if (!Utils::isDescentDirection(result_.currentGradient, result_.currentDx)) {
            logger->log(spdlog::level::err, "下降方向检查: 不是下降方向, (grad@dx>0)!!!!!!");
            return false;
        }else{
            auto angle = 180.0/std::numbers::pi*Utils::calculateAngleCos(result_.currentGradient, result_.currentDx);
            auto grad_dx = result_.currentGradient.dot(result_.currentDx);
            logger->log(spdlog::level::info, "下降方向检查: 是下降方向, grad@dx: {:.5e}, 夹角(0~90,越小越好):{:.2f}, DxNorm:{:.5e}, gradNorm:{:.5e}", grad_dx, angle, result_.currentDx.norm(), result_.currentGradient.norm());
            return true;
        }
    };


    template <InversionScalar Scalar>
    Scalar adaptive_initial_step(
        std::vector<Scalar> &candidateSteps,
        const EigenDenseVector<Scalar> &currentX, 
        const EigenDenseVector<Scalar> &Dx, 
        const EigenDenseVector<Scalar> &gradient,
        const std::vector<EigenDenseVector<Scalar>> &s_list, 
        const std::vector<EigenDenseVector<Scalar>> &y_list, 
        const Scalar previousStepSize=1.0);
} // namespace Utils

// 实现细节...
//--------------------------
// Utils namespace
// --------------------------
template <InversionScalar Scalar>
inline bool Utils::isDescentDirection(const EigenDenseVector<Scalar>& updateDirection, const EigenDenseVector<Scalar>& gradient){
    if (gradient.dot(updateDirection) < 0) return true;// dx 和 g Hermitian 内积的实部小于0，则认为是下降方向
    return false;
}

template <InversionScalar Scalar>
inline bool Utils::isOrthogonal(const EigenDenseVector<Scalar>& updateDirection, const EigenDenseVector<Scalar>& gradient, Scalar maxAngleDeviation)
{
    const auto angleCos = calculateAngleCos(updateDirection, gradient);
    if (angleCos < maxAngleDeviation) return true; // 夹角小于 maxAngleDeviation，则认为是正交
    return false;
}

template <InversionScalar Scalar>
inline auto Utils::calculateAngleCos(const EigenDenseVector<Scalar>& a, const EigenDenseVector<Scalar>& b){
    // 计算 Hermitian 内积（自动处理复数共轭）
    // auto logger = spdlog::get(GLOBAL_LOGGER_JINTAI);
    const auto inner_product = a.dot(b);
    const auto norm_a = a.norm();
    const auto norm_b = b.norm();
    if (std::isinf(norm_a) || std::isinf(norm_b)) {
        // logger->error("向量a或向量b的模长为无穷大, 无法计算夹角");
        throw std::invalid_argument("向量a或向量b的模长为无穷大, 无法计算夹角");
    }
    if (std::isnan(norm_a) || std::isnan(norm_b)) {
        // logger->error("向量a或向量b的模长为NaN, 无法计算夹角");
        throw std::invalid_argument("向量a或向量b的模长为NaN, 无法计算夹角");
    }
    if (std::abs(norm_a) < std::numeric_limits<Scalar>::epsilon()
        ||std::abs(norm_b) < std::numeric_limits<Scalar>::epsilon()) {
            // logger->error("向量a或向量b的模长接近于零, 无法计算夹角");
            throw std::invalid_argument("向量a或向量b的模长接近于零, 无法计算夹角");
            return 0.0; // 零向量与任何向量的夹角都是 0
        }
    return std::abs(inner_product) / (norm_a * norm_b); // 计算夹角的余弦值（取绝对值）
}

template <InversionScalar Scalar>
Scalar Utils::adaptive_initial_step(std::vector<Scalar> &candidateSteps,const EigenDenseVector<Scalar> &currentX, const EigenDenseVector<Scalar> &Dx, const EigenDenseVector<Scalar> &gradient,const std::vector<EigenDenseVector<Scalar>> &s_list, const std::vector<EigenDenseVector<Scalar>> &y_list, const Scalar previousStepSize)
{
    /*自适应初始步长选择策略
    参数：
    currentX: 当前模型
    Dx: 模型更新方向
    gradient: 目标函数梯度
    s: 上一次的模型变化量 x_{k} - x_{k-1}
    y: 上一次的梯度变化量 g_{k} - g_{k-1}
    previousStepSize: 上一次的步长

    返回值：
    新的初始化步长
    */
    candidateSteps.clear();
    /* 0. 基于上一次的步长（连续性假设）,稍微放大 */
    if (previousStepSize > std::numeric_limits<Scalar>::epsilon()){
        candidateSteps.push_back(previousStepSize*1.1);
    }

    /* 1. 基于梯度下降的最优理论步长（用于最速下降法）
    最速下降法，步长 = (g^T g) / (g^T H g)
    这里近似用 ||g||^2 / ||Dx||^2 作为步长估计
    */
    Scalar dxnorm = Dx.norm(), gnorm = gradient.norm();
    if (dxnorm > std::numeric_limits<Scalar>::epsilon()) {
        Scalar step_sd = (gnorm * gnorm) / (dxnorm * dxnorm);
        candidateSteps.push_back(step_sd);
    }

    /* 2 BB 步长 Barzilai-Borwein*/
    if (s_list.size() > 0 && y_list.size() > 0) {
        const EigenDenseVector<Scalar>& s = s_list.back();
        const EigenDenseVector<Scalar>& y = y_list.back();
        Scalar sy = s.dot(y);
        Scalar yy = y.dot(y);
        Scalar ss = s.dot(s);
        /* 2. 两种BB步长 */
        if (sy > std::numeric_limits<Scalar>::epsilon()) {
            Scalar step_BB1 = ss / sy;
            candidateSteps.push_back(step_BB1);
        }
        if (yy > std::numeric_limits<Scalar>::epsilon()) {
            Scalar step_BB2 = sy / yy;
            candidateSteps.push_back(step_BB2);
        }
    }

    /* 3. 基于信赖域的启发式步长, 假设参数变化不超过某个阈值*/
    Scalar trustRegionRadius = 0.1; // 可以根据需要调整
    if (Dx.norm() > std::numeric_limits<Scalar>::epsilon()) {
        Scalar step_trust = trustRegionRadius / Dx.norm();
        candidateSteps.push_back(step_trust);
    }

    /* 4. 基于函数值变化的启发式步长 
    二次模型估计，f(x+a*dx) = f(x)+ a*g^T*dx + 0.5*a^2*dx^T*H*dx
    取导数并令其为0，得到 a = - (g^T*dx) / (dx^T*H*dx)
    这里近似用 - (g^T*dx) / ||dx||^2 作为步长估计
    */
    if (gradient.dot(Dx) < -std::numeric_limits<Scalar>::epsilon()) {
        Scalar step_fval = - (gradient.dot(Dx)) / (dxnorm * dxnorm);
        candidateSteps.push_back(step_fval);
    }
    
    /*
    选择所有候选步长中的中位数作为最终的初始步长，避免极端值影响
    */
    if (!candidateSteps.empty()) {
        /*取正数值*/
        std::vector<Scalar> positiveSteps;
        for (const auto& step : candidateSteps) {
            if (step > std::numeric_limits<Scalar>::epsilon()) {
                positiveSteps.push_back(step);
            }
        }
        /*若所有候选步长都为非正数，则返回1.0*/
        if (positiveSteps.empty()) {
            return Scalar(1.0);
        }
        /*若所有候选步长都为正数，则取中位数*/
        std::sort(positiveSteps.begin(), positiveSteps.end());
        size_t midIndex = positiveSteps.size() / 2;
        if (positiveSteps.size() % 2 == 0) {
            return  std::exp((std::log(positiveSteps[midIndex - 1]) + std::log(positiveSteps[midIndex])) / 2.0);
        } else {
            return positiveSteps[midIndex];
        }
        /* 限制其范围 */
        Scalar minStep = 1e-6;
        Scalar maxStep = 1e6;
        return (std::max)(minStep, (std::min)(maxStep, positiveSteps[midIndex]));
    }
    return Scalar(1.0);
}

//--------------------------
// GaussNewtonInverter class
// --------------------------
template <InversionScalar Scalar>
inline GaussNewtonInverter<Scalar>::GaussNewtonInverter(std::shared_ptr<PhysicsStrategy<Scalar>> forwardModel, std::shared_ptr<IRegularizationStrategy<Scalar>> regStrategy){
    forwardModel_ = forwardModel;
    reguStrategy_ = regStrategy;
    return;
}

template <InversionScalar Scalar>
inline void GaussNewtonInverter<Scalar>::setConfigure(std::shared_ptr<InversionConfig<Scalar>> config){
    config_ = config;
    return;
}

template <InversionScalar Scalar>
inline void GaussNewtonInverter<Scalar>::iterationLoop(const std::string& workspaceDir){

    if (!forwardModel_) {
        this->log(spdlog::level::err, "Forward method is not set");
        return ;
    }
    if (!reguStrategy_) {
        this->log(spdlog::level::err, "Regularization strategy is not set");
        return ;
    }

    // 初始化参数...
    result_.currentModel = config_->initialModel; //装填初始模型
    int modelSize = result_.currentModel.size();
    int dataSize = config_->observations.size();
    int semiDataSize = dataSize / 2;

    EigenDenseVector<Scalar> real_imag_transform(dataSize);/*把这个乘在残差和雅可比矩阵上*/
    real_imag_transform.head(semiDataSize).setOnes();
    // real_imag_transform.tail(semiDataSize).setConstant(-1.0);
    real_imag_transform.tail(semiDataSize).setOnes();

    EigenSparseMatrix<Scalar> simpleA(modelSize, modelSize),simpleA_upper(modelSize, dataSize);
    int matA_SYM = 2, MUMPS_PAR = 1, rank_, size_; // 对称矩阵, host 参与计算
    MPI_Comm comm = MPI_COMM_WORLD;
    MPI_Comm_rank(comm, &rank_);
    MPI_Comm_size(comm, &size_);
    
    EigenDenseVector<Scalar> prev_model, prev_gradient; // 保存上一次的模型和梯度
    InversionStateManager<Scalar> stateManager_(workspaceDir);
    stateManager_.set_logger(this->getLogger());
    stateManager_.initRunTimeConfig(config_, result_);

    std::filesystem::path workspaceDirPath(workspaceDir);
    std::string smwDir = "smwRank"+std::to_string(size_);
    std::filesystem::path smwPath(workspaceDirPath / smwDir);
    if (!std::filesystem::exists(smwPath)) std::filesystem::create_directories(smwPath);
    
    GSpp::lsParam<double> linearSearchParam = GSpp::lsParam();// 默认 LINESEARCH_BACKTRACKING_STRONG_WOLFE
    linearSearchParam.max_linesearch = config_->linearSearch_maxIter;
    linearSearchParam.ftol = config_->linearSearch_amijo_fTol;
    linearSearchParam.wolfe = config_->linearSearch_wolfe_tol;

    // 反演过程...
    int start_indice = result_.iter_indice;
    bool init_lambda = result_.iter_indice ==0; /*若iter大于0, 则不是完全初始状态开始的，应该已经设置过lambda了*/
    for(int iter = start_indice; iter < config_->maxIterations; ++iter){
        result_.iter_indice= iter;
        config_->currentIteration = iter;
        log(spdlog::level::info, "Iteration: {}", iter+1);
        //反演计算前回调 preIterationCallback
        for (const auto& callback : callbacks_) {
            callback->preIteration(iter, config_, result_);
        }

        //获取雅可比矩阵和预测值
        log(spdlog::level::info, "获取雅可比矩阵和预测值");
        if(iter == start_indice){
            //调用forwardModel_指向对象的operator()函数
            (*forwardModel_)(result_.currentModel, result_.currentPreds);/*计算预测值*/
            (*forwardModel_).computeJacobian(result_.jacobian);/*计算雅可比矩阵*/
            if (init_lambda) {reguStrategy_->initialize(config_, result_.jacobian);};//初始化正则化因子
            result_.currentResidual = result_.currentPreds - config_->observations; //计算初始残差
        }else if (result_.linearSearchSuccess){
            result_.jacobian = result_.tempJacobian_forLinearSearch;
            result_.currentPreds = result_.tempPreds_forLinearSearch;
            result_.currentResidual = result_.tempResidual_forLinearSearch;
        }else{
            // 若线搜索失败，则使用上一次的雅可比矩阵和预测值
            log(spdlog::level::info, "iter={}, 线搜索失败,雅可比矩阵和预测值不变", iter+1);
        }

        //计算反演参数
        log(spdlog::level::info, "计算新的反演参数");/*lambda更新了，所以要更新目标函数和梯度*/
        result_.current_phi_d = 0.5*(config_->observationWeights*result_.currentResidual).squaredNorm();
        result_.current_phi_m = reguStrategy_->computeObjective(config_, result_.currentModel);
        result_.currentObjective = result_.current_phi_d + result_.current_phi_m; //计算目标函数值。 残差二范数 + 正则化项

        result_.currentGradient = result_.jacobian.adjoint()*config_->observationWeights.adjoint()*config_->observationWeights*real_imag_transform.asDiagonal()*result_.currentResidual;
        result_.currentGradient += reguStrategy_->computeGradient(config_, result_.currentModel);//计算目标函数对模型的梯度
        result_.currentRMS = std::sqrt((config_->observationWeights*result_.currentResidual).squaredNorm() / config_->observations.size());

        log(spdlog::level::info, "记录反演参数,保存模型...");
        result_.model_History.push_back(result_.currentModel);
        result_.preds_History.push_back(result_.currentPreds);
        result_.gradient_History.push_back(result_.currentGradient);
        result_.phi_d_History.push_back(result_.current_phi_d);// 数据拟合项 目标函数值
        result_.phi_m_History.push_back(result_.current_phi_m);// 模型拟合项 目标函数值
        result_.objective_History.push_back(result_.currentObjective);//计算目标函数值。 残差二范数 + 正则化项
        result_.RMS_History.push_back(result_.currentRMS);
        
#if true
        log(spdlog::level::info, "仅在这个分支，测试差分场的计算方案，能不能改进梯度。开始,每个频率数据量强行设置为441....");
        Eigen::SparseMatrix<double> matDiffL;
        genDiffFieldMatrix(matDiffL, result_.currentResidual.size(), 4);
        Eigen::MatrixXd denseDiffL = matDiffL.toDense();
        log(spdlog::level::info,"printMatrix:{}", denseDiffL);
        log(spdlog::level::info, "仅在这个分支，测试差分场的计算方案，生成差分矩阵完成, iter:{:4d}...", iter);
        result_.gradient_History.pop_back();/*把保存的梯度删掉*/
        log(spdlog::level::info, "仅在这个分支，测试差分场的计算方案，删除旧梯度完成, iter:{:4d}...", iter);
        auto tempResidual = matDiffL.transpose()*matDiffL*config_->observationWeights*result_.currentResidual;
        log(spdlog::level::info, "仅在这个分支，测试差分场的计算方案，计算差分残差完成, iter:{:4d}...", iter);
        auto modifiedGrid = result_.jacobian.adjoint()*config_->observationWeights.adjoint()*tempResidual;
        log(spdlog::level::info, "仅在这个分支，测试差分场的计算方案，计算差分梯度完成, iter:{:4d}...", iter);
        result_.gradient_History.push_back(modifiedGrid);/*把计算出来的梯度保存起来*/
        log(spdlog::level::info, "仅在这个分支，测试差分场的计算方案，修正g = J.T @Wy.T @ Wy @L.T @L @ Res");
        log(spdlog::level::info, "仅在这个分支，测试差分场的计算方案，能不能改进梯度。保存到.vtk....");
        log(spdlog::level::info, "仅在这个分支，测试差分场的计算方案，能不能改进梯度。结束....");
#endif
forwardModel_->saveModels(result_.model_History, result_.gradient_History);//可以保存模型
        /* TO DO 是不是应该在这里保存结果，或者重启结果？  */
        log(spdlog::level::info, "记录参数,保存到工作空间 state to config and data, iter:{:4d}...", iter);
        stateManager_.saveState(config_, result_);
        //收敛检查前回调 preConvergenceCheckCallback
        for (const auto& callback : callbacks_) {
            callback->preConvergenceCheck(iter, config_, result_);
        }
        //收敛输出检查 callBack_logs
        for(int idIter = 0; idIter < result_.RMS_History.size(); idIter++){
            log(spdlog::level::info, "iter:{:2d}, Fx:{:4e}, phiD:{:.4e}, phiM:{:.4e}, RMS: {:.4e}",
                idIter,
                result_.objective_History[idIter],
                result_.phi_d_History[idIter],
                result_.phi_m_History[idIter],
                result_.RMS_History[idIter]);
        }
        //收敛测试
        if (std::abs(result_.currentRMS ) < 1.0+config_->RMS_threshold ) {
            log(spdlog::level::info, "Convergence reached at iteration {}, RMS={:.6e}, RMS_threshold={:.3e}", iter, result_.currentRMS, 1.0+config_->RMS_threshold);
            break; /*收敛测试通过，跳出循环*/
        }else{
            log(spdlog::level::info, "Convergence not reached at iteration {}, RMS={:.6e}, RMS_threshold={:.3e}", iter, result_.currentRMS, 1.0+config_->RMS_threshold );
        }//end if 收敛测试

        //计算更新方向 调用SMW solver 求解线性方程组 
        log(spdlog::level::info, "计算更新方向 init smwSolver Host ...");//可能需要改进，加入求解器模块，集成
        simpleA.setZero();
        for (int i = 0; i < config_->modelConstraints.size(); ++i){
            simpleA += config_->lambdas[i]*config_->modelConstraints[i].adjoint()*config_->modelConstraints[i];
        }
        
        simpleA_upper = simpleA.template triangularView<Eigen::Upper>();
        simpleA_upper += config_->SMW_weight*simpleA.template triangularView<Eigen::Upper>().template triangularView<Eigen::Lower>();
        result_.currentNegaGradient = -result_.currentGradient;
        auto smwSolverPtr = std::make_shared<SMWpp::ShermanMorrisonWoodburySolver<Scalar>>(comm);
        smwSolverPtr->set_logger(this->get_logger());
        smwSolverPtr->setTolerance(config_->SMW_tolerance);
        smwSolverPtr->setMatA(simpleA_upper, matA_SYM);
        smwSolverPtr->setMUMPS_DIR(smwDir);
        // smwSolverPtr->setMatU(result_.jacobian.adjoint()*config_->observationWeights.adjoint());
        // smwSolverPtr->setMatVt(real_imag_transform.asDiagonal()*config_->observationWeights*result_.jacobian);/*U*RI*Vt是海瑟矩阵*/
        // smwSolverPtr->setRhs(result_.currentNegaGradient); // 设置方程组的右侧向量
        Eigen::MatrixXd smwOutDx;
        Eigen::MatrixXd Umatrix= result_.jacobian.adjoint()*config_->observationWeights.adjoint();
        Eigen::MatrixXd RHS = result_.currentNegaGradient;
        smwSolverPtr->solveHostBlocked(Umatrix, Umatrix, RHS, smwOutDx, size_*7);
        result_.currentDx = smwOutDx;

        log(spdlog::level::info, "计算更新方向 smwSolver 结束,计算残差...");
        /*更新方向误差*/
        Eigen::VectorXd resAx= simpleA*result_.currentDx + result_.jacobian.adjoint()*config_->observationWeights.adjoint()* (config_->observationWeights*result_.jacobian*result_.currentDx);
        log(spdlog::level::info,"计算更新方向 残差 residual : Adx.norm = {:.6e}, b.norm = {:.6e}, Dx.norm = {:.6e}, (Ax-b).norm/b.norm = {:.6e}", resAx.norm(), result_.currentNegaGradient.norm(), result_.currentDx.norm(), (resAx - result_.currentNegaGradient).norm()/result_.currentNegaGradient.norm());

        //下降方向检查，isDescentDirection chechk if the update direction is a descent direction
        result_.gradient_dot_step = result_.currentGradient.dot(result_.currentDx);
        Utils::checkDirectionAndLog(result_, this->getLogger());
        
        
        //计算更新步长
        log(spdlog::level::info, "计算更新步长 by GSpp::LineSearchNocedalWright<Scalar>::GSppLineSearch...");
        double step=config_->linearSearchStepInit;
        result_.linearSearchSuccess = GSpp::LineSearchNocedalWright<Scalar>::GSppLineSearch(*this, linearSearchParam, result_.currentModel, result_.currentDx, config_->linearSearchStepMax, step, config_->linearSearchStepExpand, result_.currentObjective, result_.currentGradient, result_.gradient_dot_step, result_.nextModel, this->get_logger());
        log(spdlog::level::info, "计算更新步长 by GSpp::LineSearchNocedalWright<Scalar>::GSppLineSearch finished...");
        //反演计算后回调 postIterationCallback
        for (const auto& callback : callbacks_) {
            callback->postIteration(iter, config_, result_);
        }

        log(spdlog::level::info, "move to new point ...");
        if (result_.linearSearchSuccess){
            prev_model = result_.currentModel;/*用于BB初始步长*/
            prev_gradient = result_.currentGradient;/*用于BB初始步长*/
            result_.currentModel = result_.nextModel;
        }else{
            log(spdlog::level::warn, "Line search failed in iteration {}", iter+1);
            result_.currentModel = result_.model_History.back();
        }

        //adjust lambdas
        log(spdlog::level::info, "调整正则化参数");
        //可以修正为回调函数  callBack_不进行收敛测试，直接进入下一次迭代
        if(result_.linearSearchSuccess){//default 
            for (int i=0; i<config_->lambdas.size(); i++){
                log(spdlog::level::info, "未达到收敛标准 lambda 减小: lambda_{:2d}: {:.2e} * {:.2f}==>{:.2e}", 
                    i, config_->lambdas[i], config_->lambda_adjustFactor_success, config_->lambdas[i]*config_->lambda_adjustFactor_success);
                config_->lambdas[i] *= config_->lambda_adjustFactor_success;
            }// end for lambda
        }else{
            for(int i=0; i<config_->lambdas.size(); i++){
                log(spdlog::level::info, "线搜索失败 lambda 增大: lambda_{:2d}: {:.2e} * {:.2f}==>{:.2e}", 
                i, config_->lambdas[i], config_->lambda_adjustFactor_fail, config_->lambdas[i]*config_->lambda_adjustFactor_fail);
                config_->lambdas[i] *= config_->lambda_adjustFactor_fail;
            }
        }//endif
    }//invLoop
    return ;

}

template <InversionScalar Scalar>
inline void GaussNewtonInverter<Scalar>::addCallback(std::shared_ptr<InversionCallback<Scalar>> callback){
    callbacks_.push_back(callback);
    return;
}

template <InversionScalar Scalar>
inline void GaussNewtonInverter<Scalar>::clearCallbacks(){
    callbacks_.clear();
    return;
}

template <InversionScalar Scalar>
inline Scalar GaussNewtonInverter<Scalar>::operator()(const EigenDenseVector<Scalar>& evalModel){
    log(spdlog::level::info, "计算目标函数对模型的预测值...");
    result_.linSearch_try_model = evalModel;/*给computeGradient()函数用*/
    (*forwardModel_)(evalModel, result_.tempPreds_forLinearSearch);//计算初始预测值
    log(spdlog::level::info, "计算残差yPred-yObs...");
    result_.tempResidual_forLinearSearch = result_.tempPreds_forLinearSearch - config_->observations;
    log(spdlog::level::info, "返回目标函数值-outPut...");
    return Scalar(
        0.5*(config_->observationWeights*result_.tempResidual_forLinearSearch).squaredNorm() 
        + reguStrategy_->computeObjective(config_, evalModel)
    );/*||Wy*残差||二范数 + 正则化项*/

}

template <InversionScalar Scalar>
inline void GaussNewtonInverter<Scalar>::computeGradient(EigenDenseVector<Scalar> &gradient)
{
    //计算上次operator()计算模型，的雅可比矩阵，伴随正演
    (*forwardModel_).computeJacobian(result_.tempJacobian_forLinearSearch);
    //计算目标函数对模型的梯度 J^T*W^T*W*R + 正则化项的梯度
    log(spdlog::level::info, "计算目标函数对模型的梯度_outPut...");
    gradient = result_.tempJacobian_forLinearSearch.adjoint()*config_->observationWeights.adjoint()*config_->observationWeights*result_.tempResidual_forLinearSearch + reguStrategy_->computeGradient(config_, result_.linSearch_try_model);
    return;
}



template <InversionScalar Scalar>
inline Scalar LBFGS<Scalar>::operator()(const EigenDenseVector<Scalar> &evalModel)
{
    log(spdlog::level::info, "计算目标函数对模型的预测值...");
    /*( 同时记录下临时的模型、预测值)*/
    result_.linSearch_try_model = evalModel;/*给computeGradient()函数用*/
    (*forwardModel_)(evalModel, result_.tempPreds_forLinearSearch);//计算初始预测值
    result_.tempResidual_forLinearSearch = result_.tempPreds_forLinearSearch - config_->observations;
    return Scalar(
        0.5*(config_->observationWeights*result_.tempResidual_forLinearSearch).squaredNorm() 
        + reguStrategy_->computeObjective(config_, evalModel)
    );/*||Wy*残差||二范数 + 正则化项*/
}

template <InversionScalar Scalar>
inline void LBFGS<Scalar>::computeGradient(EigenDenseVector<Scalar> &gradient)
{
    //计算上次operator()计算模型，的雅可比矩阵，伴随正演
    /*不需要计算雅可比矩阵, 同时记录下临时的梯度(只包含数据拟合项,因为模型拟合项梯度会随着正则化参数变)，
    用在下次迭代起始,减少一次计算*/
    log(spdlog::level::info, "计算目标函数对模型的梯度_outPut...");
    (*forwardModel_).computeGradient(config_->observationWeights.adjoint()*config_->observationWeights*result_.tempResidual_forLinearSearch, result_.tempGradient_forLinearSearch);
    //计算目标函数对模型的梯度 J^T*W^T*W*R + 正则化项的梯度
    gradient = result_.tempGradient_forLinearSearch + reguStrategy_->computeGradient(config_, result_.linSearch_try_model);/*给LBFGS_dx()函数用*/
    return;
}

template <InversionScalar Scalar>
inline Scalar LBFGS<Scalar>::fLBFGS(EigenDenseVector<Scalar> &evalModel, EigenDenseVector<Scalar> &gradient)
{
    Scalar Fx = this->operator()(evalModel);
    computeGradient(gradient);
    return Fx;
}
template <InversionScalar Scalar>
inline void LBFGS<Scalar>::LBFGS_dx(std::vector<EigenDenseVector<Scalar>> &s_list, std::vector<EigenDenseVector<Scalar>> &y_list, EigenDenseVector<Scalar> &q, EigenDenseVector<Scalar> &dx)
{
/*
L-BFGS递归计算 - 双循环递归算法
    
    这个函数实现了L-BFGS算法的双循环递归，用于计算搜索方向：
    d_k = -H_k * g_k  (近似海森矩阵逆乘以负梯度)
    
    参数说明：
    ----------
    S : list of numpy arrays
        存储最近的m个"s向量"的列表，s_i = x_{i+1} - x_i
        (每次迭代中的参数变化量)
    
    Y : list of numpy arrays  
        存储最近的m个"y向量"的列表，y_i = g_{i+1} - g_i
        (每次迭代中的梯度变化量，g是梯度)
    
    q : numpy array
        当前迭代的梯度向量 g_k (或负梯度，取决于调用方式)
        在本算法中，通常传入的是负梯度: q = -g_k
    
    返回值：
    -------
    dx : numpy array
        计算出的搜索方向: dx ≈ H_k^{-1} * q
*/

    int N = s_list.size(); // 获取存储的对数 (memory size)

    // # 初始化alpha数组，用于存储内积系数
    // # alpha_i = ρ_i * s_i^T * q_{i+1}
    EigenDenseVector<Scalar> alpha(N);
    // # --- 第一步：反向循环 (从最新到最旧) ---
    // # 这个循环计算中间变量并更新q
    for (int i = N - 1; i >= 0; i--){
        // # ρ_i = 1 / (y_i^T * s_i) 
        // # 这是曲率条件的分母，确保正定性
        Scalar rho = 1.0 / (y_list[i].adjoint()*s_list[i]).value();
        // # α_i = ρ_i * s_i^T * q
        // # 存储当前内积系数
        alpha(i) = rho * (s_list[i].adjoint()*q).value();
        // # 更新q: q = q - α_i * y_i
        // # 这是递归更新，为下一步做准备
        q -= alpha(i)*y_list[i];
    }
    // # --- 第二步：应用初始海森矩阵近似 ---
    // # 计算缩放因子γ_k (初始海森矩阵的近似)
    // # γ_k = (s_{k-1}^T * y_{k-1}) / (y_{k-1}^T * y_{k-1})
    // # 这个缩放因子帮助数值稳定性
    Scalar gamma = 1.0;
    if (N > 0){
        gamma = (s_list[N - 1].adjoint()*y_list[N - 1]).value() / (y_list[N - 1].adjoint()*y_list[N - 1]).value();
    }
    // # 应用初始海森近似：z = γ_k * q
    // # 注意：此时的q已经经过反向循环更新
    dx = gamma * q;

    // # --- 第三步：正向循环 (从最旧到最新) ---
    // # 这个循环使用反向循环中计算的α来恢复搜索方向
    for (int i = 0; i < N; i++){
        // # 重新计算ρ_i (与反向循环中相同)
        Scalar rho = 1.0 / (y_list[i].adjoint()*s_list[i]).value();
        // # β_i = ρ_i * y_i^T * z
        // # 计算当前内积系数
        Scalar beta = rho * (y_list[i].adjoint()*dx).value();
        // # 更新z: z = z + s_i * (α_i - β_i)
        // # 这是递归更新，恢复最终的搜索方向
        dx += (alpha(i) - beta)*s_list[i];
    }
    return;
}

template <InversionScalar Scalar>
inline void LBFGS<Scalar>::update_memory(const EigenDenseVector<Scalar> &s, const EigenDenseVector<Scalar> &y)
{
    // # 更新存储的s和y
    //# s = x_new - x_old, 是模型参数的变化
    //# y = g_new - g_old, 是梯度的变化
    this->_sList.push_back(s);
    this->_yList.push_back(y);
    // # 如果存储满了，删除最旧的一对
    if (this->_sList.size() > this->memorySize){
        this->_sList.erase(this->_sList.begin());
        this->_yList.erase(this->_yList.begin());
    }
}

template <InversionScalar Scalar>
inline void LBFGS<Scalar>::iterationLoop(const std::string& workspaceDir)
{
    result_.currentModel = config_->initialModel; //装填初始模型
    /*用于计算s=x_{i+1}-x_i, y=g_{i+1}-g_i*/
    EigenDenseVector<Scalar> prev_Dx= EigenDenseVector<Scalar>::Zero(config_->initialModel.size());
    EigenDenseVector<Scalar> prev_gradient= EigenDenseVector<Scalar>::Zero(config_->initialModel.size());
    int modelSize = result_.currentModel.size();
    int dataSize = config_->observations.size();
    int semiDataSize = dataSize / 2;
    this->_sList.clear();
    this->_yList.clear();

    EigenDenseVector<Scalar> real_imag_transform(dataSize);/*把这个乘在残差和雅可比矩阵上*/
    real_imag_transform.head(semiDataSize).setOnes();
    // real_imag_transform.tail(semiDataSize).setConstant(-1.0);
    real_imag_transform.tail(semiDataSize).setOnes();

    /*线性搜索参数设置*/
    GSpp::lsParam<double> linearSearchParam = GSpp::lsParam();// 默认 LINESEARCH_BACKTRACKING_STRONG_WOLFE
    linearSearchParam.max_linesearch = 5;
    linearSearchParam.ftol = 1e-6;
    linearSearchParam.wolfe = 0.90;
    double stepInit=1.0; //一般来说。初始步长为1总是好的.

    /*调整正则因子，暂时没有，从外面手动设置*/
    for(int iter = 0; iter < config_->maxIterations; ++iter){
        log(spdlog::level::info, "Iteration: {}", iter+1);

        //adjust lambdas
        if (iter > 0) {
            log(spdlog::level::info, "调整正则化参数");
            //可以修正为回调函数  callBack_不进行收敛测试，直接进入下一次迭代
            if(result_.linearSearchSuccess){//default 
                for (int i=0; i<config_->lambdas.size(); i++){
                    log(spdlog::level::info, "未达到收敛标准 lambda 减小: lambda_{:2d}: {:.6e}==>{:.6e}", i, config_->lambdas[i], config_->lambdas[i]*config_->lambda_adjustFactor_success);
                    config_->lambdas[i] *= config_->lambda_adjustFactor_success;
                }// end for lambda
            }else{
                for(int i=0; i<config_->lambdas.size(); i++){
                    log(spdlog::level::info, "线搜索失败 lambda 增大: lambda_{:2d}: {:.6e}==>{:.6e}", i, config_->lambdas[i], config_->lambdas[i]*config_->lambda_adjustFactor_fail);
                    config_->lambdas[i] *= config_->lambda_adjustFactor_fail;
                }
            }//endif
        }

        /*计算预测值,计算总梯度*/
        log(spdlog::level::info, "计算预测值,计算总梯度");
        if (iter == 0 || !result_.linearSearchSuccess){
            /*初始迭代，计算预测值和梯度*/
            this->operator()(result_.currentModel);
            result_.currentPreds = result_.tempPreds_forLinearSearch;
            this->computeGradient(result_.currentGradient);
            reguStrategy_->initialize(config_, result_.currentGradient, result_.currentModel);
        }else{
            /*非初始迭代，应该已经计算过了, 获取目标函数值和预测值, 
            这里tempGradient_forLinearSearch 只保存了数据拟合项的梯度，
            模型拟合项的梯度会随着正则化参数变化而变化，
            需要补全*/
            result_.currentPreds    = result_.tempPreds_forLinearSearch;
            result_.currentGradient = result_.tempGradient_forLinearSearch;
            auto reguGrad = reguStrategy_->computeGradient(config_, result_.currentModel);
            result_.currentGradient += reguGrad;
        }

        log(spdlog::level::info, "计算残差");
        /*计算残差*/
        result_.currentResidual = result_.currentPreds - config_->observations; 
        /*计算目标函数值各个拟合项*/
        result_.current_phi_d = 0.5*(config_->observationWeights*result_.currentResidual).squaredNorm();
        result_.current_phi_m = reguStrategy_->computeObjective(config_, result_.currentModel);
        /*综合目标函数值*/
        result_.currentObjective = result_.current_phi_d + result_.current_phi_m; 
        /*计算RMS*/
        result_.currentRMS = std::sqrt((config_->observationWeights*result_.currentResidual).squaredNorm() / config_->observations.size());
        
        /*更新历史记录*/
        log(spdlog::level::info, "记录反演参数,保存模型...");
        result_.model_History.push_back(result_.currentModel);
        result_.preds_History.push_back(result_.currentPreds);
        result_.phi_d_History.push_back(result_.current_phi_d);
        result_.phi_m_History.push_back(result_.current_phi_m);
        result_.objective_History.push_back(result_.currentObjective);
        result_.RMS_History.push_back(result_.currentRMS);
        forwardModel_->saveModels(result_.model_History);//可以保存模型


        //收敛输出检查 callBack_logs
        for(int idIter = 0; idIter < result_.RMS_History.size(); idIter++){
            log(spdlog::level::info, "iter:{:2d}, Fx:{:4e}, phiD:{:.4e}, phiM:{:.4e}, RMS: {:.4e}",
                idIter,
                result_.objective_History[idIter],
                result_.phi_d_History[idIter],
                result_.phi_m_History[idIter],
                result_.RMS_History[idIter]);
        }

        /*判断当前新的点是否已经收敛了*/
        if (std::abs(result_.currentRMS ) < 1.0+config_->RMS_threshold ) {
            log(spdlog::level::info, "Convergence reached at iteration {}, RMS={:.6e}, RMS_threshold={:.3e}", iter, result_.currentRMS, 1.0+config_->RMS_threshold);
            break; /*收敛测试通过，跳出循环*/
        }else{
            log(spdlog::level::info, "Convergence not reached at iteration {}, RMS={:.6e}, RMS_threshold={:.3e}", iter, result_.currentRMS, 1.0+config_->RMS_threshold );
        }//end if 收敛测试

#if false
/* 用差分法检查一下计算的梯度是否有问题*/
        log(spdlog::level::info, "用差分法检查一下计算的梯度是否有问题, 正式运行要删掉........");
        Eigen::Vector3d grad_diff, gradAdjoint, Fx;
        int modelID = 0;
        Scalar delta_x = result_.currentModel[modelID] * 1e-6;
        
        gradAdjoint[1] = result_.currentGradient[modelID];
        Fx[1] = result_.currentObjective;
        
        result_.currentModel[modelID] += delta_x;
        Fx[2] = this->operator()(result_.currentModel);
        result_.currentPreds = result_.tempPreds_forLinearSearch;
        this->computeGradient(result_.currentGradient);
        gradAdjoint[2] = result_.currentGradient[modelID];

        result_.currentModel[modelID] -= 2*delta_x;
        Fx[0] = this->operator()(result_.currentModel);
        result_.currentPreds = result_.tempPreds_forLinearSearch;
        this->computeGradient(result_.currentGradient);
        gradAdjoint[0] = result_.currentGradient[modelID];

        grad_diff[0] = (Fx[2] - Fx[0]) / (2*delta_x);
        grad_diff[1] = (Fx[1] - Fx[0]) / (delta_x);
        grad_diff[2] = (Fx[2] - Fx[1]) / (delta_x);
        log(spdlog::level::info, "grad_diff  : {:.6e}, {:.6e}, {:.6e}", grad_diff[0], grad_diff[1], grad_diff[2]);
        log(spdlog::level::info, "gradAdjoint: {:.6e}, {:.6e}, {:.6e}", gradAdjoint[0], gradAdjoint[1], gradAdjoint[2]);
        log(spdlog::level::info, "用差分法检查一下计算的梯度是否有问题,结束, 正式运行要删掉");
#endif

        /*获取更新方向*/
        log(spdlog::level::info, "计算更新方向 LBFGS_dx  : -grad.size:{},norm:{:.4e}", result_.currentGradient.size(), result_.currentGradient.norm());
        EigenDenseVector<Scalar> negaGradient = -result_.currentGradient;
        LBFGS_dx(this->_sList, this->_yList, negaGradient, result_.currentDx);

        /*检查更新方向是否为下降方向 gradient_dot_step 小于0 则是下降方向*/
        result_.gradient_dot_step = result_.currentGradient.dot(result_.currentDx);
        Utils::checkDirectionAndLog(result_, this->getLogger());
         
        /*确定初始步长*/
        log(spdlog::level::info, "计算初始步长 adaptive_initial_step...");
        std::vector<Scalar> candidateSteps;
        Utils::adaptive_initial_step(candidateSteps, result_.currentModel, result_.currentDx, result_.currentGradient,
                    this->_sList, this->_yList, stepInit);
        for (const auto& s : candidateSteps) log(spdlog::level::info, "候选初始步长: {:.6e}", s);
        if(iter == 0) {
            stepInit = 1e-2*result_.currentModel.norm()/result_.currentDx.norm(); //初始迭代，步长设置小一点
        }
        log(spdlog::level::info, "选择初始步长: {:.6e}...", stepInit);     
        
        /*确定初始步长*/
        log(spdlog::level::info, "调用线搜索..., a*dx.norm():{:.6e}, X.norm():{:.6e}", stepInit*result_.currentDx.norm(), result_.currentModel.norm());
        result_.linearSearchSuccess = GSpp::LineSearchNocedalWright<Scalar>::GSppLineSearch(*this, linearSearchParam, result_.currentModel, result_.currentDx, config_->linearSearchStepMax, stepInit, config_->linearSearchStepExpand, result_.currentObjective, result_.currentGradient, result_.gradient_dot_step, result_.nextModel, this->get_logger());

        /*移动到新点*/
        log(spdlog::level::info, "move to new point ...");
        if (result_.linearSearchSuccess){
            result_.currentModel = result_.nextModel;
        }else{
            log(spdlog::level::warn, "Line search failed in iteration {}", iter+1);
            result_.currentModel = result_.model_History.back();
        }

        /*更新记忆*/
        EigenDenseVector<Scalar> s = result_.currentDx - prev_Dx;
        EigenDenseVector<Scalar> y = result_.currentGradient - prev_gradient;
        update_memory(result_.currentDx-prev_Dx, result_.currentGradient-prev_gradient);
        prev_Dx = result_.currentDx;
        prev_gradient = result_.currentGradient;
    }

    return ;
}

} // namespace GeophysicsInversion
#pragma optimize("", on) //恢复优化选项
#endif