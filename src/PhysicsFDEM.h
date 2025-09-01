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
    // save inversion models
    void saveModels (const std::vector<EigenDenseVector>& model_History) override; 

    /*计算yPred,并返回目标函数值*/
    void operator()(const EigenDenseVector& xIn, EigenDenseVector& yPredOut) override; 
    /*根据上次的模型，计算雅可比矩阵*/
    void computeJacobian(EigenDenseMatrix& jacobianOut) override;
    void setWorkType(int workType) {this->workType = workType;}
private:
    EigenDenseVector xInModel;
    int workType=-1;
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
inline void PhysicsFDEM<Scalar>::operator() (const PhysicsFDEM<Scalar>::EigenDenseVector& xIn, PhysicsFDEM<Scalar>::EigenDenseVector& yPredOut){
    /*记录下xInModel = xIn，以供后续的计算，jacobian*/
    xInModel = xIn;
    //计算场值
    int modelSize = xIn.size(), yObsSize;
    Eigen::VectorXcd xIn_Complex = xIn.cast<COMPLEX128_t>();
    Eigen::VectorXcd vecEC = octreeVFEM.lnEC2EC(xIn_Complex), yPredsComplex;
    log(spdlog::level::info, "operator simulation... xIn.norm:{:.6e}, vecEC.norm:{:.6e}", xInModel.norm(), vecEC.norm());
    log(spdlog::level::info, "check inputModel...");
    
    if(xIn.array().isNaN().any() || xIn.array().isInf().any() ) {
        log(spdlog::level::err, "Error: input model xIn contains NaN or Inf values");
        throw std::invalid_argument("input model xIn contains NaN or Inf values");
    }
    if(xIn_Complex.array().isNaN().any() || xIn_Complex.array().isInf().any() ) {
        log(spdlog::level::err, "Error: input model xIn_Complex contains NaN or Inf values");
        throw std::invalid_argument("input model xIn_Complex contains NaN or Inf values");
    }

    if(vecEC.array().isNaN().any() || vecEC.array().isInf().any() ) {
        log(spdlog::level::err, "Error: input model vecEC contains NaN or Inf values");
        throw std::invalid_argument("input model vecEC contains NaN or Inf values");
    }

    if((vecEC.array().real()<octreeVFEM.minSigma).any() || (vecEC.array().real()>octreeVFEM.maxSigma).any()){
        log(spdlog::level::err, "Error: input model vecEC contains values outside the allowed range");
        throw std::invalid_argument("input model vecEC contains values outside the allowed range");
    }

    for(int i=0;i< octreeVFEM.modelSize;i++){
        if (vecEC(i).real()<octreeVFEM.minSigma) 
            log(spdlog::level::warn, "vecEC({}) is less than minSigma({})", i, octreeVFEM.minSigma);
        if(vecEC(i).real()>octreeVFEM.maxSigma) 
            log(spdlog::level::warn, "vecEC({}) is greater than maxSigma({})",  i, octreeVFEM.maxSigma);
    }
    
    log(spdlog::level::info, "updateSimulationModel...");
    octreeVFEM.updateSimulationModel(vecEC);//更新到materials
    log(spdlog::level::info, "gatherModelInfo...");
    octreeVFEM.gatherModelInfo();//更新模型参数到全部节点
    log(spdlog::level::info, "simulation for yPred...");


    std::string save_mmap_dir = "./tempData";
    std::string save_mmap_prefix = "mmap_files";
    switch (workType){
        case 0:
            octreeVFEM.simulation_AEM(MPI_COMM_WORLD, save_mmap_dir, save_mmap_prefix);
            octreeVFEM.getYpred_AEM(yPredsComplex);
            break;
        case 1:
            octreeVFEM.simulation_WFEM(MPI_COMM_WORLD, save_mmap_dir, save_mmap_prefix);
            octreeVFEM.getYpredWFEM(yPredsComplex);
            break;
        default:
            log(spdlog::level::err, "workType is not defined!");
            break;
    }
    yObsSize = yPredsComplex.size();
    yPredOut.resize(yObsSize*2);
    yPredOut.segment(       0, yObsSize) = yPredsComplex.real();//场值
    yPredOut.segment(yObsSize, yObsSize) = yPredsComplex.imag();//场值


    return;
}

template <GeophysicsInversion::InversionScalar Scalar>
inline void PhysicsFDEM<Scalar>::computeJacobian(PhysicsFDEM<Scalar>::EigenDenseMatrix &jacobianOut){
    Eigen::VectorXcd yPredsComplex, vec_EC_partial_lnEC;
    std::string save_mmap_dir = "./tempData";
    std::string save_mmap_prefix = "mmap_files";\
    int yObsSize,modelSize;
    Eigen::MatrixXcd matJacobiComplex;/*计算场值*/
    Eigen::MatrixXcd matJacobi_FEM, matJacobi_IE;
    switch (workType){
        case 0:/*AEM*/
            octreeVFEM.genJacobi_AEM(MPI_COMM_WORLD, save_mmap_dir, save_mmap_prefix);
            octreeVFEM.getYpred_AEM(yPredsComplex);
            yObsSize = yPredsComplex.size();
            modelSize = octreeVFEM.modelSize;
            octreeVFEM.getJacobiE_AEM(matJacobi_FEM);
            octreeVFEM.getJacobiL_AEM(matJacobi_IE);
            matJacobiComplex = matJacobi_FEM + matJacobi_IE;
            // matJacobiComplex = matJacobi_FEM;
            log(spdlog::level::info, "check jacobi_FEM.norm:{}...", matJacobi_FEM.norm());
            log(spdlog::level::info, "check jacobi_IE.norm:{}...", matJacobi_IE.norm());
            log(spdlog::level::info, "check jacobi.norm:{}...", matJacobiComplex.norm());
            vec_EC_partial_lnEC = octreeVFEM.EC_partial_lnEC(xInModel.cast<COMPLEX128_t>());
            /*计算雅可比矩阵对数电导率的偏导数*/
            matJacobiComplex.noalias() = matJacobiComplex*vec_EC_partial_lnEC.asDiagonal();
            break;
        case 1:/*WFEM*/
            octreeVFEM.genJacobi_WFEM(MPI_COMM_WORLD, save_mmap_dir, save_mmap_prefix);
            octreeVFEM.getYpredWFEM(yPredsComplex);
            yObsSize = yPredsComplex.size();
            modelSize = octreeVFEM.modelSize;
            matJacobiComplex.resize(yObsSize, modelSize);
            octreeVFEM.getJacobiWFEM(matJacobiComplex);
            vec_EC_partial_lnEC = octreeVFEM.EC_partial_lnEC(xInModel.cast<COMPLEX128_t>());
            /*计算雅可比矩阵对数电导率的偏导数*/
            matJacobiComplex.noalias() = matJacobiComplex*vec_EC_partial_lnEC.asDiagonal();
            break;
        default:
            log(spdlog::level::err, "workType is not defined!");
            break;
    }
    ///Jacobi Matrix
    jacobianOut.resize(yObsSize*2, modelSize);
    jacobianOut.setZero();
    jacobianOut.block(0, 0, yObsSize, modelSize) = matJacobiComplex.real();
    jacobianOut.block(yObsSize, 0, yObsSize, modelSize) = matJacobiComplex.imag();
    log(spdlog::level::info, "check jacobianOut.norm:{}...", jacobianOut.norm());
    return;
}

template <GeophysicsInversion::InversionScalar Scalar>
inline void RegularizationFDEM<Scalar>::initialize(std::shared_ptr<GeophysicsInversion::InversionConfig<Scalar>>& config, const RegularizationFDEM<Scalar>::EigenDenseMatrix &jacobian)
{
    /*计算雅可比矩阵的F范数*/
    Scalar Fnorm_jacobi = (config->observationWeights* jacobian).norm();
    int idx = 0;
    /*计算正则化参数 与config中每个模型约束矩阵F范数 的比值*/
    for (auto &modelConstraint : config->modelConstraints){  
        /*好像WFEM的初始设置为0.01 倍效果还行， AEM不知道*/
        config->lambdas[idx] = 0.01*config->lambdas[idx]*(Fnorm_jacobi/modelConstraint.norm());
        log(spdlog::level::info, "初始化正则因子: lambda_{} = {:.6e}, Fnorm_jacobi = {:.6e}, F_Wm={:.6e}", idx, config->lambdas[idx], Fnorm_jacobi, modelConstraint.norm());
        idx++;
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