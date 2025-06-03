#ifndef PhysicsFDEM_H
#define PhysicsFDEM_H

#include "GeophysicsInversion.h"
#include "OctreeVFEMmpi.h"

template <GeophysicsInversion::InversionScalar Scalar>
class PhysicsFDEM : public GeophysicsInversion::PhysicsStrategy<Scalar>{
public:
    using EigenDenseVector = typename GeophysicsInversion::EigenDenseVector<Scalar>;
    using EigenDenseMatrix = typename GeophysicsInversion::EigenDenseMatrix<Scalar>;
    OctreeVFEMmpi octreeVFEM;
    PhysicsFDEM(vec3 center, COMPLEX128_t EC, vec3 halfSize, uint64_t maxDepth, uint64_t minDepth);
    void saveModels (const std::vector<EigenDenseVector>& model_History) override; // save inversion models
    Scalar operator() (const EigenDenseVector& xIn, EigenDenseVector& yPredOut, EigenDenseMatrix& jacobianOut) override; //计算雅可比
};

template <GeophysicsInversion::InversionScalar Scalar>
class RegularizationFDEM : public GeophysicsInversion::IRegularizationStrategy<Scalar>{
public:
    using EigenDenseVector = typename GeophysicsInversion::EigenDenseVector<Scalar>;
    using EigenDenseMatrix = typename GeophysicsInversion::EigenDenseMatrix<Scalar>;
    using EigenSparseMatrix = typename GeophysicsInversion::EigenSparseMatrix<Scalar>;
    using EigenSparseVector = typename GeophysicsInversion::EigenSparseVector<Scalar>;
    RegularizationFDEM(){};
    /*初始化正则化因子*/
    void initialize(std::shared_ptr<GeophysicsInversion::InversionConfig<Scalar>>& config, const EigenDenseMatrix& jacobian) override;

    /*更新正则化参数*/
    void updateParameters(std::shared_ptr<GeophysicsInversion::InversionConfig<Scalar>>& config, const EigenDenseVector& gradient, Scalar stepSize) override;

    /*计算正则化项*/
    Scalar computeObjective(const std::shared_ptr<GeophysicsInversion::InversionConfig<Scalar>>& config, const EigenDenseVector& xCurrent) override;

    /*计算正则化项的梯度*/
    EigenDenseVector computeGradient(const std::shared_ptr<GeophysicsInversion::InversionConfig<Scalar>>& config, const EigenDenseVector& xCurrent) override;
};

//实现

template <GeophysicsInversion::InversionScalar Scalar>
inline PhysicsFDEM<Scalar>::PhysicsFDEM(vec3 center, COMPLEX128_t EC, vec3 halfSize, uint64_t maxDepth, uint64_t minDepth): octreeVFEM(center, EC, halfSize, maxDepth, minDepth){}

template <GeophysicsInversion::InversionScalar Scalar>
inline void PhysicsFDEM<Scalar>::saveModels(const std::vector<PhysicsFDEM<Scalar>::EigenDenseVector> &model_History){
    std::vector<Eigen::VectorXcd> model_History_complex;
    int invStep = model_History.size();
    for (auto& model : model_History){
        model_History_complex.push_back(model.cast<COMPLEX128_t>());
    }
    octreeVFEM.saveSteps(model_History_complex, invStep-1);
    return;
}

template <GeophysicsInversion::InversionScalar Scalar>
inline Scalar PhysicsFDEM<Scalar>::operator() (const PhysicsFDEM<Scalar>::EigenDenseVector& xIn, PhysicsFDEM<Scalar>::EigenDenseVector& yPredOut, PhysicsFDEM<Scalar>::EigenDenseMatrix& jacobianOut){
    //计算场值
    
    int modelSize = xIn.size(), yObsSize;
    Eigen::VectorXcd xIn_Complex = xIn.cast<COMPLEX128_t>();
    Eigen::VectorXcd vecEC = octreeVFEM.lnEC2EC(xIn_Complex), yPredsComplex;
    for(int i=0;i< octreeVFEM.modelSize;i++){
        if (vecEC(i).real()<octreeVFEM.minSigma) log(spdlog::level::warn, "vecEC({}) is less than minSigma({})", i, octreeVFEM.minSigma);
        if(vecEC(i).real()>octreeVFEM.maxSigma) log(spdlog::level::warn, "vecEC({}) is greater than maxSigma({})",  i, octreeVFEM.maxSigma);
        assert(!vecEC(i).real()<octreeVFEM.minSigma && "vecEC is less than minSigma");
        assert(!vecEC(i).real()>octreeVFEM.maxSigma && "vecEC is greater than maxSigma");
    }
    Eigen::VectorXcd vec_EC_partial_lnEC = octreeVFEM.EC_partial_lnEC(xIn_Complex);
    octreeVFEM.updateSimulationModel(vecEC);//更新到materials
    log(spdlog::level::info, "gatherModelInfo...");
    octreeVFEM.gatherModelInfo();//更新模型参数到全部节点
    log(spdlog::level::info, "gatherModelInfo finished...");
    log(spdlog::level::info, "runPredictionParallel...");

#define RUN_AEM_FORWARD false
#if RUN_AEM_FORWARD
    octreeVFEM.runPredictionParallel(true, true);//并行正演
    log(spdlog::level::info, "runPredictionParallel finished...");
    yPredsComplex = octreeVFEM.yPred;
    yObsSize = yPredsComplex.size();
    Eigen::MatrixXcd matJacobiComplex(yObsSize, modelSize);
    matJacobiComplex = (octreeVFEM.matJacobi_E + octreeVFEM.matJacobi_L)*vec_EC_partial_lnEC.asDiagonal();
#else
    octreeVFEM.simulation_WFEM(MPI_COMM_WORLD, true);
    octreeVFEM.getYpredWFEM(yPredsComplex);
    yObsSize = yPredsComplex.size();
    Eigen::MatrixXcd matJacobiComplex(yObsSize, modelSize);
    octreeVFEM.getJacobiWFEM(matJacobiComplex);
#endif
    // log(spdlog::level::info, "yObsSize = {}", octreeVFEM.yObs.size());
    yPredOut.resize(yObsSize*2);
    yPredOut.segment(       0, yObsSize) = yPredsComplex.real();//场值
    yPredOut.segment(yObsSize, yObsSize) = yPredsComplex.imag();//场值

    ///Jacobi Matrix
    jacobianOut.resize(yObsSize*2, modelSize);
    // log(spdlog::level::info, "jacobianOut.rows() = {}, jacobianOut.cols() = {}", jacobianOut.rows(), jacobianOut.cols());
    jacobianOut.block(0, 0, yObsSize, modelSize) = matJacobiComplex.real();
    jacobianOut.block(yObsSize, 0, yObsSize, modelSize) = matJacobiComplex.imag();
    return Scalar(0);
}


template <GeophysicsInversion::InversionScalar Scalar>
inline void RegularizationFDEM<Scalar>::initialize(std::shared_ptr<GeophysicsInversion::InversionConfig<Scalar>>& config, const RegularizationFDEM<Scalar>::EigenDenseMatrix &jacobian)
{
    /*计算雅可比矩阵的F范数*/
    Scalar Fnorm_jacobi = (config->observationWeights* jacobian).norm();

    // Eigen::MatrixXcd jacobian_complex(jacobian.rows()/2, jacobian.cols());
    // jacobian_complex.real() = jacobian.block(0, 0, jacobian.rows()/2, jacobian.cols());
    // jacobian_complex.imag() = jacobian.block(jacobian.rows()/2, 0, jacobian.rows()/2, jacobian.cols());
    // Eigen::SparseMatrix<double> Wy(jacobian_complex.rows(), jacobian_complex.rows());
    // for (int i=0;i<jacobian_complex.rows();i++){
    //     Wy.insert(i,i) = 1.0/std::sqrt(
    //         std::pow((1.0/config->observationWeights.coeff(i,i)),2) 
    //         + std::pow((1.0/config->observationWeights.coeff(i+jacobian_complex.rows(),i+jacobian_complex.rows())),2)
    //         );
    // }
    // Scalar Fnorm_jacobi = (Wy* jacobian_complex).norm();
    int idx = 0;
    /*计算正则化参数 与config中每个模型约束矩阵F范数 的比值*/
    for (auto &modelConstraint : config->modelConstraints){  
        config->lambdas[idx++] = (Fnorm_jacobi/modelConstraint.norm());
        log(spdlog::level::info, "lambda_{} = {:.6e}, Fnorm_jacobi = {:.6e}, F_Wm={:.6e}", idx, config->lambdas[idx-1], Fnorm_jacobi, modelConstraint.norm()); 
    }
    return;
}

template <GeophysicsInversion::InversionScalar Scalar>
inline void RegularizationFDEM<Scalar>::updateParameters(std::shared_ptr<GeophysicsInversion::InversionConfig<Scalar>>& config, const RegularizationFDEM<Scalar>::EigenDenseVector &gradient, Scalar stepSize){
    /*更新正则化参数*/
    log(spdlog::level::warn, "not implemented RegularizationFDEM<Scalar>::updateParameters()"); 
    return;
}

template <GeophysicsInversion::InversionScalar Scalar>
inline Scalar RegularizationFDEM<Scalar>::computeObjective(const std::shared_ptr<GeophysicsInversion::InversionConfig<Scalar>>& config, const RegularizationFDEM<Scalar>::EigenDenseVector &xCurrent){
    /*计算正则化项*/
    Scalar objective = Scalar(0);
    int idx = 0;
    for (auto &modelConstraint : config->modelConstraints){
        objective += config->lambdas[idx]*0.5*(modelConstraint*(xCurrent-config->modelRefs[idx])).squaredNorm(); // 0.5*|Wm*(x-xref)|^2
        idx++;
    }
    return Scalar(objective);
}

template <GeophysicsInversion::InversionScalar Scalar>
inline RegularizationFDEM<Scalar>::EigenDenseVector RegularizationFDEM<Scalar>::computeGradient(const std::shared_ptr<GeophysicsInversion::InversionConfig<Scalar>>& config, const RegularizationFDEM<Scalar>::EigenDenseVector &xCurrent){
    RegularizationFDEM<Scalar>::EigenDenseVector gradient(xCurrent.size());
    gradient.setZero();
    int idx = 0;
    for (auto &modelConstraint : config->modelConstraints){
        gradient += config->lambdas[idx]*(modelConstraint.adjoint()*modelConstraint*(xCurrent-config->modelRefs[idx]));
        idx++;
    }
    return gradient;
}

//实现
#endif