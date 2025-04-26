#ifndef PhysicsFDEM_H
#define PhysicsFDEM_H

#include "GeophysicsInversion.h"
#include "OctreeVFEMmpi.h"

template <GeophysicsInversion::InversionScalar Scalar>
class PhysicsFDEM : public GeophysicsInversion::PhysicsStrategy<Scalar>, public OctreeVFEMmpi{
public:
    using EigenDenseVector = typename GeophysicsInversion::EigenDenseVector<Scalar>;
    using EigenDenseMatrix = typename GeophysicsInversion::EigenDenseMatrix<Scalar>;
    PhysicsFDEM(vec3 center, COMPLEX128_t EC, vec3 halfSize, uint64_t maxDepth, uint64_t minDepth);
    void saveInvModels  (const std::vector<EigenDenseVector>& model_History) override; // save inversion models
    Scalar operator() (const EigenDenseVector& xIn, EigenDenseVector& yPredOut, EigenDenseMatrix& jacobianOut) override; //计算雅可比
};

template <GeophysicsInversion::InversionScalar Scalar>
class RegularizationFDEM : public GeophysicsInversion::RegularizationStrategy<Scalar>{
public:
    using EigenDenseVector = typename GeophysicsInversion::EigenDenseVector<Scalar>;
    using EigenDenseMatrix = typename GeophysicsInversion::EigenDenseMatrix<Scalar>;
    using EigenSparseMatrix = typename GeophysicsInversion::EigenSparseMatrix<Scalar>;
    using EigenSparseVector = typename GeophysicsInversion::EigenSparseVector<Scalar>;
    RegularizationFDEM(){};
    /*初始化正则化因子*/
    void initialize(InversionConfig<Scalar>& config, const EigenDenseMatrix& jacobian) override;

    /*更新正则化参数*/
    void updateParameters(InversionConfig<Scalar>& config, const EigenDenseVector& gradient, Scalar stepSize) override;

    /*计算正则化项*/
    Scalar computeObjective(const InversionConfig<Scalar>& config, const EigenDenseVector& xCurrent) override;

    /*计算正则化项的梯度*/
    EigenDenseVector gradient computeGradient(const InversionConfig<Scalar>& config, const EigenDenseVector& xCurrent) override;
}

//实现

template <GeophysicsInversion::InversionScalar Scalar>
inline PhysicsFDEM<Scalar>::PhysicsFDEM(vec3 center, COMPLEX128_t EC, vec3 halfSize, uint64_t maxDepth, uint64_t minDepth): OctreeVFEMmpi(center, EC, halfSize, maxDepth, minDepth){}

template <GeophysicsInversion::InversionScalar Scalar>
inline void PhysicsFDEM<Scalar>::saveInvModels(const std::vector<EigenDenseVector> &model_History){
    std::vector<Eigen::VectorXcd> model_History_complex;
    int invStep = model_History.size();
    for (auto& model : model_History){
        model_History_complex.pushback(model.cast<COMPLEX128_t>());
    }
    OctreeVFEMmpi::saveSteps(model_History_complex, invStep);
}

template <GeophysicsInversion::InversionScalar Scalar>
inline Scalar PhysicsFDEM::operator() (const EigenDenseVector& xIn, EigenDenseVector& yPredOut, EigenDenseMatrix& jacobianOut){
    //计算场值
    int modelSize = xIn.size(), yObsSize;
    Eigen::VectorXcd xIn_Complex = xIn.cast<COMPLEX128_t>();
    Eigen::VectorXcd vecEC = this->lnEC2EC(xIn_Complex);
    for(int i=0;i<this->modelSize;i++){
        if (vecEC(i).real()<this->minSigma) log(spdlog::level::warn, "vecEC({}) is less than minSigma({})", i, this->minSigma);
        if(vecEC(i).real()>this->maxSigma) log(spdlog::level::warn, "vecEC({}) is greater than maxSigma({})",  i, this->maxSigma);
        assert(!vecEC(i).real()<this->minSigma || "vecEC is less than minSigma");
        assert(!vecEC(i).real()>this->maxSigma || "vecEC is greater than maxSigma");
    }
    Eigen::VectorXcd vec_EC_partial_lnEC = this->EC_partial_lnEC(xIn_Complex);
    this->updateSimulationModel(vecEC);//更新到materials
    this->gatherModelInfo();//更新模型参数到全部节点
    this->runPredictionParallel(true, true);//并行正演

    yObsSize = this->yObs.size();
    yPredOut.resize(yObsSize*2);
    yPredOut.segment(       0, yObsSize) = this->yPred.real();//场值
    yPredOut.segment(yObsSize, yObsSize) = this->yPred.imag();//场值

    ///Jacobi Matrix
    Eigen::MatrixXcd matJacobiComplex(yObsSize, modelSize);
    // matJacobi = ((this->matJacobi_E + this->matJacobi_L)*vec_EC_partial_lnEC.asDiagonal()).sparseView();// 对数化的模型需要作用到雅可比矩阵中
    matJacobiComplex = ((this->matJacobi_E + this->matJacobi_L)*vec_EC_partial_lnEC.asDiagonal()).sparseView();
    // matJacobi = (this->matJacobi_L*vec_EC_partial_lnEC.asDiagonal()).sparseView();
    matJacobiComplex.makeCompressed();
    jacobianOut.block(0, 0, yObsSize, modelSize) = matJacobiComplex.real();
    jacobianOut.block(yObsSize, 0, yObsSize, modelSize) = matJacobiComplex.imag();
    return Scalar(0);
}


template <GeophysicsInversion::InversionScalar Scalar>
inline void RegularizationFDEM<Scalar>::initialize(InversionConfig<Scalar> &config, const EigenDenseMatrix &jacobian)
{
    /*计算雅可比矩阵的F范数*/
    Scalar Fnorm_jacobi = jacobian.norm();
    int idx = 0;
    /*计算正则化参数 与config中每个模型约束矩阵F范数 的比值*/
    for (auto &modelConstraint : config.modelConstraints){   
        config.lamdas[idx++] *= (Fnorm_jacobi/modelConstraint.norm()); 
    }
}

template <GeophysicsInversion::InversionScalar Scalar>
inline void RegularizationFDEM<Scalar>::updateParameters(InversionConfig<Scalar> &config, const EigenDenseVector &gradient, Scalar stepSize){
    /*更新正则化参数*/
    log(spdlog::level::warn, "not implemented RegularizationFDEM<Scalar>::updateParameters()"); 
}

template <GeophysicsInversion::InversionScalar Scalar>
inline Scalar RegularizationFDEM<Scalar>::computeObjective(const InversionConfig<Scalar> &config, const EigenDenseVector &xCurrent){
    /*计算正则化项*/
    Scalar objective = Scalar(0);
    int idx = 0;
    for (auto &modelConstraint : config.modelConstraints){
        objective += config.lambdas[idx]*(modelConstraint*(xCurrent-config.modelRefs[idx])).squaredNorm();
        idx++;
    }
    return objective;
}

template <GeophysicsInversion::InversionScalar Scalar>
inline EigenDenseVector gradient RegularizationFDEM<Scalar>::computeGradient(const InversionConfig<Scalar> &config, const EigenDenseVector &xCurrent){
    EigenDenseVector gradient(xCurrent.size());
    gradient.setZero();
    int idx = 0;
    for (auto &modelConstraint : config.modelConstraints){
        gradient += config.lambdas[idx]*(modelConstraint.adjoint()*modelConstraint*(xCurrent-config.modelRefs[idx]));
        idx++;
    }
    return gradient;
}

//实现
#endif


