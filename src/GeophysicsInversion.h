#ifndef GeophysicsInversion_h
#define GeophysicsInversion_h
#include <concepts>
#include <memory>
#include <vector>
#include <functional>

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

// 核心物理策略接口,用户定义物理场计算函数(虚拟函数,需要根据问题具体实现)
template <InversionScalar Scalar>
class PhysicsStrategy {
public:
    virtual ~PhysicsStrategy() = default;
    virtual Scalar operator()(const Eigen::Matrix<Scalar, Eigen::Dynamic, 1>& x,
                            Eigen::Matrix<Scalar, Eigen::Dynamic, 1>& yPred,
                            Eigen::Matrix<Scalar, Eigen::Dynamic, 1>& residual,
                            Eigen::SparseMatrix<Scalar>& jacobian,
                            Eigen::Matrix<Scalar, Eigen::Dynamic, 1>& gradient) = 0;
};

// 正则化策略(虚拟函数,需要根据问题具体实现)
template <InversionScalar Scalar>
class IRegularizationStrategy {
public:
    virtual void initialize(Eigen::SparseMatrix<Scalar>& jacobian,
                        const Eigen::Matrix<Scalar, Eigen::Dynamic, 1>& x,
                        const Eigen::Matrix<Scalar, Eigen::Dynamic, 1>& residual) = 0;
    virtual void updateParameters(std::vector<Scalar>& lambdas,
                                const Eigen::Matrix<Scalar, Eigen::Dynamic, 1>& grad,
                                Scalar stepSize) = 0;
};

// 核心配置结构体
template <InversionScalar Scalar>
struct InversionConfig {
    using EigenDenceVector = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;
    using EigenSparseMatrix = Eigen::SparseMatrix<Scalar>;
    
    // 观测数据
    EigenDenceVector observations;
    
    // 权重矩阵
    EigenSparseMatrix observationWeights;
    std::vector<EigenSparseMatrix> modelWeights;
    
    // 正则化参数
    std::vector<Scalar> regularizationParams;
    std::shared_ptr<IRegularizationStrategy<Scalar>> regularizationStrategy;
    
    // 反演控制参数
    Scalar convergenceTolerance = 1e-6;
    int maxIterations = 100;
    bool saveIterationSteps = true;
};

// 反演结果结构体
template <InversionScalar Scalar>
struct InversionResult {
    using VectorType = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;
    
    VectorType optimalModel;
    Scalar finalObjectiveValue;
    std::vector<VectorType> iterationHistory;
    std::vector<Scalar> objectiveHistory;
    int iterationsPerformed;
    bool converged;
};

// 核心反演器类
template <InversionScalar Scalar = double>
class GaussNewtonInverter: public LoggerSpdlog::Logger {
public:
    explicit GaussNewtonInverter(
        std::shared_ptr<PhysicsStrategy<Scalar>> forwardModel,
        std::shared_ptr<IRegularizationStrategy<Scalar>> regStrategy = nullptr
    );
    void configure(const InversionConfig<Scalar>& config);
    InversionResult<Scalar> invert(const Eigen::Matrix<Scalar, Eigen::Dynamic, 1>& initialModel);
    // 并行计算支持
    // void setParallelExecutor(std::function<void(std::function<void()>)> executor);
    // 日志记录接口
private:
    InversionConfig<Scalar> config_;
    std::shared_ptr<PhysicsStrategy<Scalar>> forwardModel_;
    std::shared_ptr<IRegularizationStrategy<Scalar>> regularizationStrategy_;
    // std::function<void(std::function<void()>)> parallelExecutor_;
    
};

namespace Utils {
    template <InversionScalar Scalar>
    bool isDescentDirection(
        const Eigen::Matrix<Scalar, Eigen::Dynamic, 1>& updateDirection,
        const Eigen::Matrix<Scalar, Eigen::Dynamic, 1>& gradient);

    template <InversionScalar Scalar>
    bool isOrthogonal(
        const Eigen::Matrix<Scalar, Eigen::Dynamic, 1>& updateDirection,
        const Eigen::Matrix<Scalar, Eigen::Dynamic, 1>& gradient,
        Scalar maxAngleDeviation = 0.5*3.141592653589793 - 1e-3);

    template <InversionScalar Scalar>
    auto calculateAngleCos(const Eigen::Matrix<Scalar, Eigen::Dynamic, 1>& a,
                        const Eigen::Matrix<Scalar, Eigen::Dynamic, 1>& b
    ) -> typename Scalar::value_type;
} // namespace Utils



// 实现细节...
//--------------------------
// Utils namespace
// --------------------------
template <InversionScalar Scalar>
inline bool Utils::isDescentDirection(const Eigen::Matrix<Scalar, Eigen::Dynamic, 1> &updateDirection, const Eigen::Matrix<Scalar, Eigen::Dynamic, 1> &gradient){
    if (updateDirection.dot(gradient) < 0) return true;// dx 和 g Hermitian 内积的实部小于0，则认为是下降方向
    return false;
}

template <InversionScalar Scalar>
inline bool Utils::isOrthogonal(const Eigen::Matrix<Scalar, Eigen::Dynamic, 1> &updateDirection, const Eigen::Matrix<Scalar, Eigen::Dynamic, 1> &gradient, Scalar maxAngleDeviation)
{
    const auto angleCos = calculateAngleCos(updateDirection, gradient);
    if (angleCos < maxAngleDeviation) return true; // 夹角小于 maxAngleDeviation，则认为是正交
    return false;
}

template <InversionScalar Scalar>
inline auto Utils::calculateAngleCos(const Eigen::Matrix<Scalar, Eigen::Dynamic, 1> &a, const Eigen::Matrix<Scalar, Eigen::Dynamic, 1> &b) -> typename Scalar::value_type{
    // 计算 Hermitian 内积（自动处理复数共轭）
    const auto inner_product = a.dot(b);
    const auto norm_a = a.norm();
    const auto norm_b = b.norm();
    if (norm_a == 0 || norm_b == 0) return 0.0; // 零向量与任何向量的夹角都是 0
    return std::abs(inner_product) / (a_norm * b_norm); // 计算夹角的余弦值（取绝对值）
}

//--------------------------
// GaussNewtonInverter class
// --------------------------


} // namespace GeophysicsInversion
#endif