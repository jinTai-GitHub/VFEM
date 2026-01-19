#ifndef GeophysicsInversion_h
#define GeophysicsInversion_h
#pragma optimize("", off) //关闭优化选项
#include <cstddef>
#include <concepts>
#include <memory>
#include <vector>
#include <functional>
#include <numbers> //c++20 pi

#include "LoggerSpdlog.h"

#include <Eigen/Core>
#include <Eigen/Sparse>
#include "unsupported/Eigen/MatrixFunctions"
#include "Eigen/Sparse"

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
    virtual void saveModels(const std::vector<EigenDenseVector<Scalar>>& model_History) = 0;
};


// 正则化策略(虚拟函数,需要根据问题具体实现)
template <InversionScalar Scalar>
class InversionConfig;//前置声明模板类 Forward Declaration

template <InversionScalar Scalar>
class IRegularizationStrategy: public logsNS::Logger {
public:
    virtual void initialize(std::shared_ptr<InversionConfig<Scalar>>& config, const EigenDenseMatrix<Scalar>& jacobian) = 0; //需要前置声明
    virtual void updateParameters(std::shared_ptr<InversionConfig<Scalar>>& config, const EigenDenseVector<Scalar>& gradient, Scalar stepSize) = 0;
    virtual Scalar computeObjective(const std::shared_ptr<InversionConfig<Scalar>>& config, const EigenDenseVector<Scalar>& xCurrent) = 0;
    virtual EigenDenseVector<Scalar> computeGradient(const std::shared_ptr<InversionConfig<Scalar>>& config, const EigenDenseVector<Scalar>& xCurrent) = 0;
};


// 核心配置结构体
template <InversionScalar Scalar>
struct InversionConfig {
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
    Scalar convergenceTolerance = 1e-6, RMS_threshold = 1e-6;
    int maxIterations = 100;
    bool saveIterationSteps = true;
    Scalar linearSearchStepMax = 1e20, linearSearchStepExpand = 2.0;
};

// 反演结果结构体
template <InversionScalar Scalar>
struct InversionResult {
    EigenDenseVector<Scalar> currentPreds, currentResidual, tempPreds_forLinearSearch, tempResidual_forLinearSearch;
    EigenDenseVector<Scalar> currentModel, currentGradient, currentDx, nextModel, currentNegaGradient, tempGradient_forLinearSearch, linSearch_try_model;


    Scalar currentObjective, finalObjectiveValue, gradient_step, currentRMS;//gradient_step: grad.dot(Dx)<0
    Scalar current_phi_d, current_phi_m;

    EigenDenseMatrix<Scalar> jacobian, tempJacobian_forLinearSearch; //雅可比矩阵, 太大了只保存2个, 一个是雅可比, 另外一个是线搜索时候的雅可比
    std::vector<EigenDenseVector<Scalar>> model_History; //记录每次迭代的模型
    std::vector<EigenDenseVector<Scalar>> preds_History; //记录每次迭代的预测值
    std::vector<Scalar> objective_History, phi_d_History, phi_m_History;
    std::vector<Scalar> RMS_History;
    Scalar RMS_threshold=1e-3;
    int iterationsPerformed;
    bool converged= false;
    bool linearSearchSuccess = false;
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
    void iterationLoop();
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
    auto calculateAngleCos(const EigenDenseVector<Scalar>& a, const EigenDenseVector<Scalar>& b
    );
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
inline void GaussNewtonInverter<Scalar>::iterationLoop(){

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
    GSpp::lsParam<double> linearSearchParam = GSpp::lsParam();// 默认 LINESEARCH_BACKTRACKING_STRONG_WOLFE
    linearSearchParam.max_linesearch = 10;
    linearSearchParam.ftol = 1e-6;
    linearSearchParam.wolfe = 0.90;
    double step=1.0; //一般来说。初始步长为1总是好的。
    EigenDenseVector<Scalar> prev_model, prev_gradient; // 保存上一次的模型和梯度
    // 反演过程...
    for(int iter = 0; iter < config_->maxIterations; ++iter){
        log(spdlog::level::info, "Iteration: {}", iter+1);
        //反演计算前回调 preIterationCallback
        for (const auto& callback : callbacks_) {
            callback->preIteration(iter, config_, result_);
        }

        //adjust lambdas
        if (iter > 0) {
            log(spdlog::level::info, "调整正则化参数");
            //可以修正为回调函数  callBack_不进行收敛测试，直接进入下一次迭代
            if(result_.linearSearchSuccess){//default 
                for (int i=0; i<config_->lambdas.size(); i++){
                    log(spdlog::level::info, "未达到收敛标准 lambda 减小: lambda_{:2d}: {:.6e}==>{:.6e}", i, config_->lambdas[i], config_->lambdas[i]*0.2);
                    config_->lambdas[i] *= 0.2;
                }// end for lambda
            }else{
                for(int i=0; i<config_->lambdas.size(); i++){
                    log(spdlog::level::info, "线搜索失败 lambda 增大: lambda_{:2d}: {:.6e}==>{:.6e}", i, config_->lambdas[i], config_->lambdas[i]*10.0);
                    config_->lambdas[i] *= 10.0;
                }
            }//endif
        }

        //获取雅可比矩阵和预测值
        log(spdlog::level::info, "获取雅可比矩阵和预测值");
        if(iter == 0){
            //调用forwardModel_指向对象的operator()函数
            (*forwardModel_)(result_.currentModel, result_.currentPreds);/*计算预测值*/
            (*forwardModel_).computeJacobian(result_.jacobian);/*计算雅可比矩阵*/
            reguStrategy_->initialize(config_, result_.jacobian);//初始化正则化因子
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

#if false
        log(spdlog::level::info, "这个block 开始, 准备采用差分法检验一下当前的雅可比矩阵的计算是否有问题...,若处于正式的反演过程中,请注释掉这个block!!!");
        int tID = 0;
        log(spdlog::level::info, "model(tID)={:.4e},grad(tID):{:.4e}, phiD={:.4e}, phiM={:.4e}, Fx={:.8e}, ", result_.currentModel(tID), result_.currentGradient(tID), result_.current_phi_d, result_.current_phi_m, result_.currentObjective);
        double Fx1 = result_.currentObjective;
        double grad1 = (result_.jacobian.adjoint()*config_->observationWeights.adjoint()*config_->observationWeights*real_imag_transform.asDiagonal()*result_.currentResidual)(tID);
        Scalar dx0 = 1e-5*result_.currentModel(tID);
        std::vector<Scalar> logger_group_5;
        logger_group_5.push_back(result_.currentModel(tID));
        logger_group_5.push_back(result_.currentGradient(tID));
        logger_group_5.push_back(result_.current_phi_d);
        logger_group_5.push_back(result_.current_phi_m);
        logger_group_5.push_back(result_.currentObjective);

        result_.currentModel(tID) += dx0;
        (*forwardModel_)(result_.currentModel, result_.currentPreds);/*计算预测值*/
        (*forwardModel_).computeJacobian(result_.jacobian);/*计算雅可比矩阵*/
        result_.currentResidual = result_.currentPreds - config_->observations; //计算初始残差
        result_.current_phi_d = 0.5*(config_->observationWeights*result_.currentResidual).squaredNorm();
        result_.current_phi_m = reguStrategy_->computeObjective(config_, result_.currentModel);
        result_.currentObjective = result_.current_phi_d + result_.current_phi_m; //计算目标函数值。 残差二范数 + 正则化项
        result_.currentGradient = result_.jacobian.adjoint()*config_->observationWeights.adjoint()*config_->observationWeights*real_imag_transform.asDiagonal()*result_.currentResidual;
        result_.currentGradient += reguStrategy_->computeGradient(config_, result_.currentModel);//计算目标函数对模型的梯度
        result_.currentRMS = std::sqrt((config_->observationWeights*result_.currentResidual).squaredNorm() / config_->observations.size());

        log(spdlog::level::info, "model(tID)={:.4e},grad(tID):{:.4e}, phiD={:.4e}, phiM={:.4e}, Fx={:.8e}, ", result_.currentModel(tID), result_.currentGradient(tID), result_.current_phi_d, result_.current_phi_m, result_.currentObjective);
        logger_group_5.push_back(result_.currentModel(tID));
        logger_group_5.push_back(result_.currentGradient(tID));
        logger_group_5.push_back(result_.current_phi_d);
        logger_group_5.push_back(result_.current_phi_m);
        logger_group_5.push_back(result_.currentObjective);
        /*差分法计算梯度*/
        double Fx2 = result_.currentObjective;
        double grad2 = (result_.jacobian.adjoint()*config_->observationWeights.adjoint()*config_->observationWeights*real_imag_transform.asDiagonal()*result_.currentResidual)(tID);
        double grad_diff1 = (Fx2-Fx1)/(dx0);
        log(spdlog::level::info, "grad_diff:{:.4e}", grad_diff1);

        result_.currentModel(tID) -= 2*dx0;
        (*forwardModel_)(result_.currentModel, result_.currentPreds);/*计算预测值*/
        (*forwardModel_).computeJacobian(result_.jacobian);/*计算雅可比矩阵*/
        result_.currentResidual = result_.currentPreds - config_->observations; //计算初始残差
        result_.current_phi_d = 0.5*(config_->observationWeights*result_.currentResidual).squaredNorm();
        result_.current_phi_m = reguStrategy_->computeObjective(config_, result_.currentModel);
        result_.currentObjective = result_.current_phi_d + result_.current_phi_m; //计算目标函数值。 残差二范数 + 正则化项
        result_.currentGradient = result_.jacobian.adjoint()*config_->observationWeights.adjoint()*config_->observationWeights*real_imag_transform.asDiagonal()*result_.currentResidual;
        result_.currentGradient += reguStrategy_->computeGradient(config_, result_.currentModel);//计算目标函数对模型的梯度
        result_.currentRMS = std::sqrt((config_->observationWeights*result_.currentResidual).squaredNorm() / config_->observations.size());
        log(spdlog::level::info, "model(tID)={:.4e},grad(tID):{:.4e}, phiD={:.4e}, phiM={:.4e}, Fx={:.8e}, ", result_.currentModel(tID), result_.currentGradient(tID), result_.current_phi_d, result_.current_phi_m, result_.currentObjective);
        logger_group_5.push_back(result_.currentModel(tID));
        logger_group_5.push_back(result_.currentGradient(tID));
        logger_group_5.push_back(result_.current_phi_d);
        logger_group_5.push_back(result_.current_phi_m);
        logger_group_5.push_back(result_.currentObjective);


        double Fx0 = result_.currentObjective;
        double grad0 = (result_.jacobian.adjoint()*config_->observationWeights.adjoint()*config_->observationWeights*real_imag_transform.asDiagonal()*result_.currentResidual)(tID);
        // 计算差分法计算出的梯度：
        log(spdlog::level::info, "差分法(数据拟合项)梯度 V.S. 雅可比矩阵计算的(数据拟合项)梯度; 下面的输出应该与后续grad(tID)一致");
        log(spdlog::level::info, "dx:{:.4e}, 目标函数值FX(-dx):{:.8e}, FX(0)={:.8e}, FX(dx)={:.8e}", dx0, Fx0, Fx1, Fx2);
        log(spdlog::level::info, "差分法梯度: Pt1-Pt0: grad_diff:{:.4e}", (Fx1-Fx0)/(dx0));
        log(spdlog::level::info, "差分法梯度: Pt2-Pt1: grad_diff:{:.4e}", (Fx2-Fx1)/(dx0));
        log(spdlog::level::info, "差分法梯度: Pt2-Pt0: grad_diff:{:.4e}", (Fx2-Fx0)/(2*dx0));
        log(spdlog::level::info, "数据项雅可比梯度: grad0:{:.4e}, grad1:{:.4e}, grad2:{:.4e}", grad0, grad1, grad2);
        log(spdlog::level::info, "梯度检查: model(tID), grad(tID), phiD, phiM, Fx");
        log(spdlog::level::info, "下面是目标函数的梯度(数据拟合项+模型约束项目)");
        for(int idIter = 0; idIter < 3; idIter++){
            log(spdlog::level::info, "{:.4e}, {:.4e},{:.8e},{:.4e},{:.8e}",
                logger_group_5[idIter*5], logger_group_5[idIter*5+1],
                logger_group_5[idIter*5+2], logger_group_5[idIter*5+3],logger_group_5[idIter*5+4]);
        }

// [2025-08-30 16:52:44.899] [ info] [ 18528]  grad_0:-0.0000e+00, grad_1:-0.0000e+00, grad_2:-0.0000e+00
// [2025-08-30 16:52:44.899] [ info] [ 18528]  数值梯度检查: model(100), grad(100), phiD, phiM, Fx
// [2025-08-30 16:52:44.899] [ info] [ 18528]  -3.9431e+00, -1.5804e+01,1.0276e+05,0.0000e+00,1.0276e+05
// [2025-08-30 16:52:44.899] [ info] [ 18528]  -3.9435e+00, -1.5800e+01,1.0276e+05,0.0000e+00,1.0276e+05
// [2025-08-30 16:52:44.899] [ info] [ 18528]  -3.9427e+00, -1.5809e+01,1.0276e+05,0.0000e+00,1.0276e+05
        log(spdlog::level::info, "这个block 结束. 准备采用差分法检验一下当前的雅可比矩阵的计算是否有问题...,若处于正式的反演过程中,请注释掉这个block!!!");
#endif 


        log(spdlog::level::info, "记录反演参数,保存模型...");
        result_.model_History.push_back(result_.currentModel);
        result_.preds_History.push_back(result_.currentPreds);
        result_.phi_d_History.push_back(result_.current_phi_d);// 数据拟合项 目标函数值
        result_.phi_m_History.push_back(result_.current_phi_m);// 模型拟合项 目标函数值
        result_.objective_History.push_back(result_.currentObjective);//计算目标函数值。 残差二范数 + 正则化项
        result_.RMS_History.push_back(result_.currentRMS);
        forwardModel_->saveModels(result_.model_History);//可以保存模型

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
        simpleA_upper += 1e-3*simpleA.template triangularView<Eigen::Upper>().template triangularView<Eigen::Lower>();
        result_.currentNegaGradient = -result_.currentGradient;
        auto smwSolverPtr = std::make_shared<SMWpp::ShermanMorrisonWoodburySolver<Scalar>>(comm);
        smwSolverPtr->set_logger(this->get_logger());
        smwSolverPtr->setMatA(simpleA_upper, matA_SYM);
        smwSolverPtr->setMatU(result_.jacobian.adjoint()*config_->observationWeights.adjoint());
        smwSolverPtr->setMatVt(real_imag_transform.asDiagonal()*config_->observationWeights*result_.jacobian);/*U*RI*Vt是海瑟矩阵*/
        smwSolverPtr->setRhs(result_.currentNegaGradient); // 设置方程组的右侧向量
        smwSolverPtr->solveHost(); // 求解方程组
        smwSolverPtr->getSolution(result_.currentDx); // 获取解
        log(spdlog::level::info, "计算更新方向 smwSolver 结束,计算残差...");
        /*更新方向误差*/
        Eigen::VectorXd resAx= simpleA*result_.currentDx + result_.jacobian.adjoint()*config_->observationWeights.adjoint()* (config_->observationWeights*result_.jacobian*result_.currentDx);
        log(spdlog::level::info,"计算更新方向 残差 residual : Adx.norm = {:.6e}, b.norm = {:.6e}, Dx.norm = {:.6e}, Ax-b.norm = {:.6e}", resAx.norm(), result_.currentNegaGradient.norm(), result_.currentDx.norm(), (resAx - result_.currentNegaGradient).norm());

        //下降方向检查， chechk if the update direction is a descent direction
        log(spdlog::level::info, "下降方向检查， chechk if the update direction is a descent direction");
        if (!Utils::isDescentDirection(result_.currentGradient, result_.currentDx)) {
            log(spdlog::level::err, "The update direction is not a descent direction");
        }else{
            auto angle = 180.0/std::numbers::pi*Utils::calculateAngleCos(result_.currentGradient, result_.currentDx);
            result_.gradient_step = result_.currentGradient.dot(result_.currentDx);//应该小于0
            log(spdlog::level::info, "gradient_step : {:.5e}, ang:{:.3e}, DxNorm:{:.5e}, gradNorm:{:.5e}, ", result_.gradient_step, angle, result_.currentDx.norm(), result_.currentGradient.norm());
        }

        //计算更新步长
        log(spdlog::level::info, "计算更新步长 by GSpp::LineSearchNocedalWright<Scalar>::GSppLineSearch...");
        /*确定初始步长,采用曲率感知步长*/
        // if (result_.linearSearchSuccess){
        //     EigenDenseVector<Scalar> s = result_.currentModel - prev_model;
        //     EigenDenseVector<Scalar> y = result_.currentGradient - prev_gradient ;
        //     Scalar BB1 = s.dot(s) / (s.dot(y) + 1e-15); // BB1变体
        //     Scalar BB2 = s.dot(y) / (y.dot(y) + 1e-15); // BB2变体
        //     Scalar step_curvature = std::min(BB1, BB2);
        //     step = std::min(step_curvature, config_->linearSearchStepMax); // 保守取小值
        //     log(spdlog::level::info, "BB步长 step = {:.6e} choose: {:.6e}...", step_curvature, step);
        // }else{
        //     step = 1.0;
        //     log(spdlog::level::info, "上次失败/初次迭代 step = {:.6e}...", step);
        // }
        step=1.0; //初始步长为1.0
        result_.linearSearchSuccess = GSpp::LineSearchNocedalWright<Scalar>::GSppLineSearch(*this, linearSearchParam, result_.currentModel, result_.currentDx, config_->linearSearchStepMax, step, config_->linearSearchStepExpand, result_.currentObjective, result_.currentGradient, result_.gradient_step, result_.nextModel, this->get_logger());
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


} // namespace GeophysicsInversion
#pragma optimize("", on) //恢复优化选项
#endif