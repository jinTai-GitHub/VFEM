#include "../src/GeophysicsInversion.h"
#include <iostream>

template <GeophysicsInversion::InversionScalar Scalar>
class physicsExample: public GeophysicsInversion::PhysicsStrategy<Scalar>{
public:
    using EigenDenseVector = typename GeophysicsInversion::EigenDenseVector<Scalar>;
    using EigenDenseMatrix = typename GeophysicsInversion::EigenDenseMatrix<Scalar>;
    physicsExample(){};
    ~physicsExample(){};
    // save inversion models
    void saveModels (const std::vector<EigenDenseVector>& model_History)override {}; 
    /*计算yPred,并返回目标函数值*/
    void operator() (const EigenDenseVector& xIn, EigenDenseVector& yPredOut)override{
        xInModel = xIn;
        yPredOut = xIn.array().pow(2.0); /* y  = x**2*/
    } ; 
    /*根据上次的模型，计算雅可比矩阵*/
    void computeJacobian (EigenDenseMatrix& jacobianOut) override{
        jacobianOut = 2.0 * xInModel.asDiagonal();
    };
private:
    EigenDenseVector xInModel;
};

template <GeophysicsInversion::InversionScalar Scalar>
class RegularizationExample: public GeophysicsInversion::IRegularizationStrategy<Scalar>{
public:
    using EigenDenseVector = typename GeophysicsInversion::EigenDenseVector<Scalar>;
    using EigenDenseMatrix = typename GeophysicsInversion::EigenDenseMatrix<Scalar>;
    using EigenSparseMatrix = typename GeophysicsInversion::EigenSparseMatrix<Scalar>;
    using EigenSparseVector = typename GeophysicsInversion::EigenSparseVector<Scalar>;
    RegularizationExample(){};
    /*初始化正则化因子*/
    void initialize(std::shared_ptr<GeophysicsInversion::InversionConfig<Scalar>>& config, const EigenDenseMatrix& jacobian) override{
        /*计算雅可比矩阵的F范数*/
        Scalar Fnorm_jacobi = (config->observationWeights* jacobian).norm();
        int idx = 0;
        /*计算正则化参数 与config中每个模型约束矩阵F范数 的比值*/
        for (auto &modelConstraint : config->modelConstraints){  
            config->lambdas[idx++] = (Fnorm_jacobi/modelConstraint.norm());
            log(spdlog::level::info, "lambda_{} = {:.6e}, Fnorm_jacobi = {:.6e}, F_Wm={:.6e}", idx, config->lambdas[idx-1], Fnorm_jacobi, modelConstraint.norm()); 
        }
        return;
    };

    /*更新正则化参数*/
    void updateParameters(std::shared_ptr<GeophysicsInversion::InversionConfig<Scalar>>& config, const EigenDenseVector& gradient, Scalar stepSize) override{
        return;
    };

    /*计算正则化项*/
    Scalar computeObjective(const std::shared_ptr<GeophysicsInversion::InversionConfig<Scalar>>& config, const EigenDenseVector& xCurrent)override{
        /*计算正则化项*/
        Scalar objective = Scalar(0);
        int idx = 0;
        for (auto &modelConstraint : config->modelConstraints){
            objective += config->lambdas[idx]*0.5*(modelConstraint*(xCurrent-config->modelRefs[idx])).squaredNorm(); // 0.5*|Wm*(x-xref)|^2
            idx++;
        }
        return Scalar(objective);
    };

    /*计算正则化项的梯度*/
    EigenDenseVector computeGradient(const std::shared_ptr<GeophysicsInversion::InversionConfig<Scalar>>& config, const EigenDenseVector& xCurrent)override {
        EigenDenseVector gradient(xCurrent.size());
        gradient.setZero();
        int idx = 0;
        for (auto &modelConstraint : config->modelConstraints){
            gradient += config->lambdas[idx]*(modelConstraint.adjoint()*modelConstraint*(xCurrent-config->modelRefs[idx]));
            idx++;
        }
        return gradient;
    };
};

int main(int argc, char *argv[]){
    // 初始化 MPI
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    // 设置 MPI 错误处理程序为抛出异常
    MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI::ERRORS_THROW_EXCEPTIONS);

    auto console_sink = std::make_shared<spdlog::sinks::stdout_color_sink_mt>();
    // 创建一个日志记录器，将文件输出目标和控制台输出目标都传递给它
    auto my_logger = std::make_shared<spdlog::logger>("my_logger", spdlog::sinks_init_list{console_sink});
    my_logger->set_pattern("[%Y-%m-%d %H:%M:%S.%e] [%5!l] [%5!t]  %v"); //%5!l 长度5截断
    my_logger->set_level(spdlog::level::trace);
    spdlog::flush_every(std::chrono::seconds(1)); // 定期刷新日志缓冲区
    my_logger->flush_on(spdlog::level::trace); 
    spdlog::register_logger(my_logger); // 注册日志记录器

if (rank == 0){
    auto physicsPtr = std::make_shared<physicsExample<double>>();
    auto regularizationPtr = std::make_shared<RegularizationExample<double>>();
    GeophysicsInversion::GaussNewtonInverter<double> GNinvter(physicsPtr, regularizationPtr);

    physicsPtr->set_logger(my_logger);
    regularizationPtr->set_logger(my_logger);
    GNinvter.set_logger(my_logger);

    int modelSize = 10;
    Eigen::VectorXd XRef, XInit,XOut, XReal(modelSize); //设置真实模型
    for (int i = 0; i < modelSize; i++) XReal[i] = i+1;
    XRef = Eigen::VectorXd::Zero(modelSize);
    XInit = Eigen::VectorXd::Constant(modelSize, 1.0);
    std::cout << "XReal: " << XReal.transpose() << std::endl;
    std::cout << "XRef: " << XRef.transpose() << std::endl;
    std::cout << "XInit: " << XInit.transpose() << std::endl;
    
    Eigen::VectorXd yObs;
    auto configPtr = std::make_shared<GeophysicsInversion::InversionConfig<double>>();
    (*physicsPtr)(XReal, configPtr->observations);
    configPtr->observationWeights = (100.0/configPtr->observations.array().abs()).matrix().asDiagonal();
    std::cout << "yObs: " << configPtr->observations.transpose() << std::endl;
    
    configPtr->modelRefs.push_back(XRef);
    configPtr->modelRefs.push_back(XRef);
    configPtr->lambdas = Eigen::VectorXd::Constant(2, 1.0);
    Eigen::MatrixXd modConstrain= Eigen::MatrixXd::Identity(modelSize-1, modelSize), jacobi;
    for( int i = 0; i < modelSize-1; i++){
        modConstrain(i,i) = -1.0;
        modConstrain(i,i+1) = 1.0;
    }
    (*physicsPtr).computeJacobian(jacobi);
    std::cout<<"jacobi:\n "<<jacobi<<std::endl;
    std::cout<<"jacobi.Form:\n "<<jacobi.norm()<<std::endl;
    std::cout<<"modConstrain:\n "<<modConstrain<<std::endl;
    configPtr->modelConstraints.push_back(Eigen::MatrixXd::Identity(modelSize, modelSize).sparseView());
    configPtr->modelConstraints.push_back(modConstrain.sparseView());
    configPtr->initialModel = XInit;
    GNinvter.setConfigure(configPtr);
    my_logger->info("GNinvter.iterationLoop()....反演...");
    GNinvter.iterationLoop();//反演
    my_logger->info("GNinvter.iterationLoop()....反演完成!");
    XOut = GNinvter.result_.currentModel;
    std::cout << "XOut: " << XOut.transpose() << std::endl;
}else{
    while (1){// 其他进程接收任务
        int task;
        MPI_Status status;
        int root = 0;
        int tagIcan = 0;
        //等待任务
        MPI_Bcast(&task, 1, MPI_INT, root, MPI_COMM_WORLD);
        if (task == -1) {//终止
            break;
        }else if (task>= SMWpp::MPI_TASK_SHIFT && task < SMWpp::MPI_TASK_SHIFT + SMWpp::MPI_TASK_TYPE_NUM) { //反演协同// 对称矩阵，非对称矩阵
            SMWpp::dispatch_by_concept(task-static_cast<int>(SMWpp::MPI_TASK_SHIFT), MPI_COMM_WORLD);
        }else{
            continue;
        }//end if
    }//end while (1)
}//endif 
if (rank == 0) {//终止其他节点的循环
    int tagForThem =0;
    int task = -1;
    MPI_Bcast(&task, 1, MPI_INT, 0, MPI_COMM_WORLD);
}
    return 0;
}