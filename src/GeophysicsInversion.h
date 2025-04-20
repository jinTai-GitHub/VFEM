#ifndef GeophysicsInversion_h
#define GeophysicsInversion_h
#include <concepts>
#include <memory>
#include <vector>
#include <functional>

#include "spdlog/spdlog.h"//日志库
#include "spdlog/sinks/basic_file_sink.h"//文件日志
#include "spdlog/sinks/stdout_color_sinks.h"//color need 应该是指多进程多线程之类的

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
    using VectorType = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;
    using SparseMatrixType = Eigen::SparseMatrix<Scalar>;
    
    // 观测数据
    VectorType observations;
    
    // 权重矩阵
    SparseMatrixType observationWeights;
    std::vector<SparseMatrixType> modelWeights;
    
    // 正则化参数
    std::vector<Scalar> regularizationParams;
    std::shared_ptr<IRegularizationStrategy<Scalar>> regularizationStrategy;
    
    // 反演控制参数
    Scalar convergenceTolerance = 1e-6;
    int maxIterations = 100;
    bool saveIterationSteps = false;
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
class GaussNewtonInverter {
public:
    explicit GaussNewtonInverter(
        std::shared_ptr<PhysicsStrategy<Scalar>> forwardModel,
        std::shared_ptr<IRegularizationStrategy<Scalar>> regStrategy = nullptr
    );
    void configure(const InversionConfig<Scalar>& config);
    InversionResult<Scalar> invert(const Eigen::Matrix<Scalar, Eigen::Dynamic, 1>& initialModel);
    // 并行计算支持
    void setParallelExecutor(std::function<void(std::function<void()>)> executor);
    // 日志记录接口
    void setLogger(std::shared_ptr<spdlog::logger> logger);
private:
    // 内部实现细节...
};

namespace Utils {
    template <InversionScalar Scalar>
    bool validateUpdateDirection(
        const Eigen::Matrix<Scalar, Eigen::Dynamic, 1>& updateDirection,
        const Eigen::Matrix<Scalar, Eigen::Dynamic, 1>& gradient,
        Scalar maxAngleDeviation = 0.5*3.141592653589793 - 1e-3
    );
    
    template <InversionScalar Scalar>
    Scalar calculateAngleCos(
        const Eigen::Matrix<Scalar, Eigen::Dynamic, 1>& a,
        const Eigen::Matrix<Scalar, Eigen::Dynamic, 1>& b
    );
} // namespace Utils


} // namespace GeophysicsInversion
#endif