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
    void saveModels (const std::vector<EigenDenseVector>& model_History, const std::vector<EigenDenseVector>& grad_History) override; 

    /*计算yPred,并返回目标函数值*/
    void operator()(const EigenDenseVector& xIn, EigenDenseVector& yPredOut) override; 
    /*根据上次的模型，计算雅可比矩阵*/
    void computeJacobian(EigenDenseMatrix& jacobianOut) override;
    void computeGradient(const EigenDenseVector& residual, EigenDenseVector& gradientOut) override;
    void setWorkType(int workType) {this->workType = workType;}
    void setMUMPSPath(const std::string& mumps_dir, const std::string& mumps_prefix) {this->mumps_dir_ = mumps_dir;this->mumps_prefix_ = mumps_prefix;}
    void setMPIComm(MPI_Comm comm) {this->comm_ = comm;}
    void setBgEC_AEM(const Eigen::VectorXcd& bgEC_AEM) {this->bgEC_AEM = bgEC_AEM;}
    void setBgEC_WFEM(const Eigen::VectorXcd& bgEC_WFEM) {this->bgEC_WFEM = bgEC_WFEM;}
private:
    std::string mumps_dir_="./mumps_physics/", mumps_prefix_="mumps_physics";
    MPI_Comm comm_=MPI_COMM_WORLD;
    EigenDenseVector xInModel;
    Eigen::VectorXcd bgEC_AEM, bgEC_WFEM;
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
    void initialize(std::shared_ptr<GeophysicsInversion::InversionConfig<Scalar>>& config, const EigenDenseVector& gradientData, const EigenDenseVector& xCurrent) override;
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
    octreeVFEM.saveSteps(model_History_complex, invStep-1, this->workType);
    return;
}

template <GeophysicsInversion::InversionScalar Scalar>
inline void PhysicsFDEM<Scalar>::saveModels(const std::vector<EigenDenseVector> &model_History, const std::vector<EigenDenseVector> &grad_History)
{
    std::vector<Eigen::VectorXcd> xHisZ, gradHisZ, dxHisZ;
    int invStep = model_History.size();
    for (auto& model : model_History){
        xHisZ.push_back(model.cast<COMPLEX128_t>());
    }
    for (auto& grad : grad_History){
        gradHisZ.push_back(grad.cast<COMPLEX128_t>());
    }
    dxHisZ.push_back(xHisZ[0].array().log10());
    for (int i=1; i<xHisZ.size(); i++){
        dxHisZ.push_back(xHisZ[i].array().log10()-xHisZ[i-1].array().log10());
    }
    octreeVFEM.saveSteps(xHisZ, gradHisZ, dxHisZ, invStep-1, this->workType);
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
    if( xIn.array().isNaN().any() ) log(spdlog::level::err, "Error: input model xIn contains NaN values");
    if( xIn.array().isInf().any() ) log(spdlog::level::err, "Error: input model xIn contains Inf values");
    if ( (vecEC.array().real()<octreeVFEM.minSigma).any() ) 
        log(spdlog::level::err, "Error: vecEC contains values less than minSigma");
    if ( (vecEC.array().real()>octreeVFEM.maxSigma).any() )
        log(spdlog::level::err, "Error: vecEC contains values greater than maxSigma");
    
    log(spdlog::level::info, "updateSimulationModel...");
    octreeVFEM.updateSimulationModel(vecEC);//更新到materials
    // log(spdlog::level::info, "gatherModelInfo...");
    // octreeVFEM.gatherModelInfo();//更新模型参数到全部节点
    log(spdlog::level::info, "simulation for yPred...");
    Eigen::VectorXcd yPredsComplex_AEM, yPredsComplex_WFEM;
    switch (workType){
        case 0:
            octreeVFEM.setBackgroundEC(bgEC_AEM);
            octreeVFEM.gatherModelInfo();//更新模型参数到全部节点
            octreeVFEM.simulation_AEM(comm_, mumps_dir_, mumps_prefix_);
            octreeVFEM.getYpred_AEM(yPredsComplex);
            break;
        case 1:
            octreeVFEM.setBackgroundEC(bgEC_WFEM);
            octreeVFEM.gatherModelInfo();//更新模型参数到全部节点
            octreeVFEM.simulation_WFEM(comm_, mumps_dir_, mumps_prefix_);
            octreeVFEM.getYpredWFEM(yPredsComplex);
            break;
        case 20260213:/*一个AEM, 一个WFEM*/
            octreeVFEM.setBackgroundEC(bgEC_AEM);
            octreeVFEM.gatherModelInfo();//更新模型参数到全部节点
            octreeVFEM.simulation_AEM(comm_,  mumps_dir_+"AEM", mumps_prefix_);
            octreeVFEM.getYpred_AEM(yPredsComplex_AEM);
            octreeVFEM.setBackgroundEC(bgEC_WFEM);
            octreeVFEM.gatherModelInfo();//更新模型参数到全部节点
            octreeVFEM.simulation_WFEM(comm_, mumps_dir_+"WFEM", mumps_prefix_);
            octreeVFEM.getYpredWFEM(yPredsComplex_WFEM);
            yPredsComplex.resize(yPredsComplex_AEM.size()+yPredsComplex_WFEM.size());
            yPredsComplex.segment(0, yPredsComplex_AEM.size()) = yPredsComplex_AEM;
            yPredsComplex.segment(yPredsComplex_AEM.size(), yPredsComplex_WFEM.size()) = yPredsComplex_WFEM;
            break;
        default:
            log(spdlog::level::err, "workType is not defined! is {}, did you call PhysicsFDEM.setWorkType() before call a simulation?", workType);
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
    PhysicsFDEM<Scalar>::EigenDenseVector yPred;
    int yObsSize,modelSize;
    Eigen::MatrixXcd matJacobiComplex;/*计算场值*/
    Eigen::MatrixXcd matJacobi_FEM, matJacobi_IE;
    Eigen::MatrixXcd jAEM,jWFEM;
    switch (workType){
        case 0:/*AEM*/
            octreeVFEM.setBackgroundEC(bgEC_AEM);/*不确定是否需要，好像不需要啊*/
            octreeVFEM.gatherModelInfo();
            octreeVFEM.genJacobi_AEM(comm_, mumps_dir_, mumps_prefix_);
            octreeVFEM.getYpred_AEM(yPredsComplex);
            yObsSize = yPredsComplex.size();
            modelSize = octreeVFEM.modelSize;
            octreeVFEM.getJacobiE_AEM(matJacobi_FEM);
            octreeVFEM.getJacobiL_AEM(matJacobi_IE);
            matJacobiComplex = matJacobi_FEM + matJacobi_IE;
            // matJacobiComplex = matJacobi_FEM;
            vec_EC_partial_lnEC = octreeVFEM.EC_partial_lnEC(xInModel.cast<COMPLEX128_t>());
            /*计算雅可比矩阵对数电导率的偏导数*/
            matJacobiComplex.noalias() = matJacobiComplex*vec_EC_partial_lnEC.asDiagonal();
            break;
        case 1:/*WFEM*/
            octreeVFEM.setBackgroundEC(bgEC_WFEM);/*不确定是否需要，好像不需要啊*/
            octreeVFEM.gatherModelInfo();
            octreeVFEM.genJacobi_WFEM(comm_, mumps_dir_, mumps_prefix_);
            octreeVFEM.getYpredWFEM(yPredsComplex);
            yObsSize = yPredsComplex.size();
            modelSize = octreeVFEM.modelSize;
            matJacobiComplex.resize(yObsSize, modelSize);
            octreeVFEM.getJacobiWFEM(matJacobiComplex);
            vec_EC_partial_lnEC = octreeVFEM.EC_partial_lnEC(xInModel.cast<COMPLEX128_t>());
            /*计算雅可比矩阵对数电导率的偏导数*/
            matJacobiComplex.noalias() = matJacobiComplex*vec_EC_partial_lnEC.asDiagonal();
            break;
        case 20260213:/*一个AEM, 一个WFEM*/
            octreeVFEM.setBackgroundEC(bgEC_AEM);/*不确定是否需要，好像不需要啊*/
            octreeVFEM.gatherModelInfo();
            octreeVFEM.genJacobi_AEM(comm_, mumps_dir_+"AEM", mumps_prefix_);
            octreeVFEM.getJacobiE_AEM(matJacobi_FEM);
            octreeVFEM.getJacobiL_AEM(matJacobi_IE);
            jAEM = matJacobi_FEM + matJacobi_IE;
            vec_EC_partial_lnEC = octreeVFEM.EC_partial_lnEC(xInModel.cast<COMPLEX128_t>());
            jAEM.noalias() = jAEM*vec_EC_partial_lnEC.asDiagonal();
            /*WFEM*/
            octreeVFEM.setBackgroundEC(bgEC_WFEM);/*不确定是否需要，好像不需要啊*/
            octreeVFEM.gatherModelInfo();
            octreeVFEM.genJacobi_WFEM(comm_, mumps_dir_+"WFEM", mumps_prefix_);
            octreeVFEM.getJacobiWFEM(jWFEM);
            jWFEM.noalias() = jWFEM*vec_EC_partial_lnEC.asDiagonal();
            /*合并*/
            matJacobiComplex.resize(jAEM.rows()+jWFEM.rows(), jAEM.cols());
            matJacobiComplex.setZero();
            matJacobiComplex.block(0, 0, jAEM.rows(), jAEM.cols()) = jAEM;
            matJacobiComplex.block(jAEM.rows(), 0, jWFEM.rows(), jAEM.cols()) = jWFEM;
            yObsSize = matJacobiComplex.rows();
            modelSize = matJacobiComplex.cols();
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
    log(spdlog::level::info, "jAEM.norm={:.2e}, jWFEM.norm={:.2e}, jZ.norm={:.2e}, j.norm={:.2e}", jAEM.norm(), jWFEM.norm(), matJacobiComplex.norm(),jacobianOut.norm());
    return;
}

template <GeophysicsInversion::InversionScalar Scalar>
inline void PhysicsFDEM<Scalar>::computeGradient(const EigenDenseVector &residual, EigenDenseVector &gradientOut)
{
    Eigen::VectorXcd yPredsComplex, vec_EC_partial_lnEC;
    int yObsSize,modelSize;
    Eigen::MatrixXcd matJacobiComplex;/*计算场值*/
    Eigen::MatrixXcd matJacobi_FEM, matJacobi_IE;
    switch (workType){
        case 0:/*AEM*/{
            /*航空电磁法要求解的右端项太多了,和计算雅可比矩阵差不了多少*/
            PhysicsFDEM<Scalar>::EigenDenseMatrix jacobiAEM;
            octreeVFEM.setBackgroundEC(bgEC_AEM);
            octreeVFEM.gatherModelInfo();
            computeJacobian(jacobiAEM);
            /*计算梯度*/
            gradientOut = jacobiAEM.adjoint() * residual;/*adjoint()为转置共轭*/
            break;
        }case 1:{/*WFEM*/
            /*如果是广域电磁法，通常只有一两个源，那么求解雅可比矩阵就很划不来了,直接把残差带进去算梯度更好*/
            octreeVFEM.setBackgroundEC(bgEC_WFEM);
            octreeVFEM.gatherModelInfo();
            Eigen::VectorXcd residualErrorComplex(residual.size()/2);
            residualErrorComplex.real() = residual.segment(0, residual.size()/2);
            residualErrorComplex.imag() = residual.segment(residual.size()/2, residual.size()/2);
            Eigen::VectorXcd gradientMatrixComplex;
            /*这里计算的是正演函数对电导率的雅可比矩阵和残差的乘积 J1.H @ R*/
            octreeVFEM.genGradient_WFEM(residualErrorComplex, gradientMatrixComplex, comm_, mumps_dir_, mumps_prefix_);
            /*需要修正为f(x)对lnEC的偏导数, J2.H @ J1.H @R */
            vec_EC_partial_lnEC = octreeVFEM.EC_partial_lnEC(xInModel.cast<COMPLEX128_t>());
            /*计算雅可比矩阵对数电导率的偏导数,Eigen3 对角视图没有adjoint,所以先取.H转置*/
            matJacobiComplex.noalias() = vec_EC_partial_lnEC.adjoint().asDiagonal() * gradientMatrixComplex;
            /* JComplex.H @ Residual 只含实部，不含虚部*/
            gradientOut = matJacobiComplex.real();
            break;
        }default:
            {log(spdlog::level::err, "workType is not defined!");
            break;}
    }
    log(spdlog::level::info, "gradient.norm={:.2e}", gradientOut.norm());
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
inline void RegularizationFDEM<Scalar>::initialize(std::shared_ptr<GeophysicsInversion::InversionConfig<Scalar>> &config, const EigenDenseVector &gradientData, const RegularizationFDEM<Scalar>::EigenDenseVector &xCurrent)
{
    /*初始化正则化参数, 根据输入的数据拟合项梯度，和模型约束项的梯度*/
    Scalar d_norm = gradientData.norm();
    int idx=0;
    /*计算正则化参数 与config中每个模型梯度范数 的比值*/
    for (auto &modelConstraint : config->modelConstraints){  
        Scalar m_norm = this->computeGradient( config, xCurrent ).norm();
        config->lambdas[idx] = config->lambdas[idx]*(d_norm/m_norm);
        log(spdlog::level::info, "初始化正则因子: lambda_{} = {:.6e}, data_norm = {:.6e}, model_norm={:.6e}", idx, config->lambdas[idx], d_norm, m_norm);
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