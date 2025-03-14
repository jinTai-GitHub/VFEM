#ifndef OctreeVFEMmpi_h
#define OctreeVFEMmpi_h
#include "Octree.h"
#include "AEMInfo.h"
#include <windows.h>
#include "include/eigen3/unsupported/Eigen/MatrixFunctions"
class OctreeVFEMmpi: public Octree{
    public:
    Eigen::Vector3d sourceDipoleLoc, sourceDipoleDir, receiverLoc, receiverDir;
    bool isMagDipole; //是否是磁偶极子,磁性源
    double magMoment;
    bool isEvalAdjoint=false; //是否计算伴随场(用于反演的灵敏度信息)
    std::vector<OcTreeCell*> modCellsPtr, nonModCellsPtr;//模型单元与非模型单元的指针
    std::vector<int64_t> edgeIndexUnZip, edgeIndexZip; //降维压缩前后对应关系
    std::vector<double> sourceFreqs;
    COMPLEX128_t backgroundEC = 0.0; //设置一个明显错误的值，用于检查是否赋值
    COMPLEX128_t *ElecFieldPrimary=nullptr, *ElecFieldSecondary=nullptr; //主电场
    uint64_t zipSize, unZipSize; //压缩后未知数大小，压缩前未知数大小
    Eigen::SparseMatrix<double> constrainMatrix; //约束矩阵unZipSize*zipSize，压缩未知数
    COMPLEX128_t *rhs=nullptr, *rhsAdjoint=nullptr, *rhsBd_partical_x=nullptr; //右端项
    Eigen::SparseMatrix<COMPLEX128_t> *matSystem=nullptr,  matSystemUpperView;//系统矩阵
    Eigen::SparseMatrix<COMPLEX128_t> matSystem_K, matSystem_M_Model, matSystem_M_Model_RHS, matSystem_M_NotModel, matSystem_M_NotModel_RHS;
    Eigen::SparseMatrix<COMPLEX128_t> *matAd_partical_x=nullptr, *matRhsBd_partical_x=nullptr, matSystemAdjointUpperView;//系统矩阵A对x偏导数
    Eigen::MatrixXcd jacobi_E_vecT, jacobi_L_vecT;//shape: (1, this->modelSize) , 行向量，本观测数据对模型的偏导数
    //积分方程矩阵; 
    // Hs = matIntgralEquationOfEs*(ElecFieldSecondary+ElecFieldPrimary)
    //矩阵大小 3*unZipSize
    Eigen::SparseMatrix<COMPLEX128_t> matIntgralEquationOfEs;
    // Hs = (matIE_partical_x*(ElecFieldSecondary+ElecFieldPrimary)).reshaped(3, modelSize).transpose()*delta_x
    Eigen::SparseMatrix<COMPLEX128_t> matIE_partical_x; //对x偏导数 3*modelSize x unZipSize
    Eigen::MatrixXd evalLocOfIEmat;//矩阵大小 3*1; 存储积分方程矩阵积分点坐标

    int64_t modelSize; //介质参数个数
    //totalLeafCellPtrs.size()个介质参数, 可能有别的参数，用vector存储. 
    //materials[0]存储全部介质参数1, materials[1]存储模型介质参数2, materials[2]存储模型介质更新参数2,...
    uint64_t TOTAL=0; //介质参数1
    uint64_t MODEL=1; //介质参数2
    uint64_t UPDATE=2; //介质参数更新2
    std::vector<COMPLEX128_t*> materials; 
    std::vector<COMPLEX128_t*> materials_modelx;
    Eigen::SparseMatrix<double> updateModelMatrix; //materials = updateModelMatrix*materials_modelx
    std::vector<int64_t> index_cellToMod, index_modToCell; //cellToMod: cellIndex->modIndex,modToCell: modIndex->cellIndex

    OctreeVFEMmpi(vec3 center, COMPLEX128_t EC, vec3 halfSize, uint64_t maxDepth, uint64_t minDepth);
    ~OctreeVFEMmpi();
    //计算得到全部叶子棱边上的一次场
    void setSource(const Eigen::Vector3d &sourceDipoleLoc,const Eigen::Vector3d &sourceDipoleDir,const double &magMoment,const bool &isMagDipole, const std::vector<double> &sourceFreqs);
    void setFrequencys(const std::vector<double> &sourceFreqs);
    void setReceiver(Eigen::Vector3d receiverLoc, Eigen::Vector3d receiverDir);
    void setBackgroundEC(COMPLEX128_t backgroundEC);
    //应用边界条件,进一步缩减待求解边数量
    void applyBoundaryCondition();
    void assembleSystemMatrx(bool IsSymmetric);
    void solveWithMUMPS(bool IsSymmetric, bool showInfo = false, bool isEvalAdjoint=false);
    void solveWithMUMPS(MUMPSEigenSolver &solver, bool isEvalAdjoint=false);
    void eval_EsCell(double *inLocPtr, uint64_t locLen, COMPLEX128_t *outField, uint64_t outPtrLen, OcTreeCell* &cellPtr); //计算单个单元的电场
    void eval_Es(double *inLocPtr, uint64_t locLen, COMPLEX128_t *outField, uint64_t outPtrLen);
    void eval_Ep(double *inLocPtr, uint64_t locLen, COMPLEX128_t *outField, uint64_t outPtrLen);
    void eval_Hs(double *inLocPtr, uint64_t locLen, COMPLEX128_t *outField, uint64_t outPtrLen);
    void eval_Hp(double *inLocPtr, uint64_t locLen, COMPLEX128_t *outField, uint64_t outPtrLen);
    void eval_Hs_integral(double *inTargetLoc, size_t locLen,
                    COMPLEX128_t *outField, size_t outPtrLen,
                    double xIntRange_min, double xIntRange_max,
                    double yIntRange_min, double yIntRange_max,
                    double zIntRange_min, double zIntRange_max);
    void eval_PPM(double *inTargetLoc, size_t locLen,
                    COMPLEX128_t *outPPM, size_t outPtrLen,
                    double xIntRange_min, double xIntRange_max,
                    double yIntRange_min, double yIntRange_max,
                    double zIntRange_min, double zIntRange_max);
    //new solusion
    void updateIndex();
    void assembleSystemMatrx_new(bool IsSymmetric=true, bool isEvalAdjoint=false);
    void assembleSystemMatrix_Amat();//组装正演系统矩阵
    void assembleSystemMatrix_Brhs();//组装正演右端项
    /// @brief 按照非模型单元和模型单元生成系统矩阵，非模型单元在不同频率下的矩阵是相同的，模型单元在不同频率下矩阵不同，因此多频计算时候只需要计算一次非模型单元矩阵
    /// @param IsSymmetric 是否生成对称矩阵。是的话，矩阵的右上角和左下角是对称的，不会填充另一半
    /// @param isEvalTwoComponents 如果为true，则计算两个矩阵，否则只计算模型单元矩阵
    void assembleSystemMatrx_twoPart(bool IsSymmetric=true, bool isEvalTwoComponents=true);
    void pushBackTriplet(OcTreeCell *cellPtr, std::vector<Eigen::Triplet<COMPLEX128_t>> &triplet_matK, std::vector<Eigen::Triplet<COMPLEX128_t>> &triplet_matM,std::vector<Eigen::Triplet<COMPLEX128_t>> &triplet_matM_RHS, bool isEvalTwoComponents);
    void assembleSystemMatrx_twoPart_Amat(double &Frequency);
    void assembleSystemMatrx_twoPart_Brhs(double &Frequency);
    void evalAdjoint_Row(Eigen::Map<Eigen::MatrixXcd> jacobi_E_vecT, Eigen::Map<Eigen::MatrixXcd> solvedEsd, Eigen::Map<Eigen::MatrixXcd> solvedvT, double &Frequency);
    void eval_Es_new(double *inLocPtr, uint64_t locLen, COMPLEX128_t *outField, uint64_t outPtrLen);
    void eval_EsCell_new(double *inLocPtr, uint64_t locLen, COMPLEX128_t *outField, uint64_t outPtrLen, OcTreeCell* &cellPtr); //计算单个单元的电场
    void eval_EsCell_IntegralEquationMatrix(Eigen::Map<Eigen::SparseMatrix<double>> IEmat, double *inLocPtr, uint64_t locLen, OcTreeCell* &cellPtr);
    void eval_Hs_integral_new(double *inTargetLoc, size_t locLen,
                    COMPLEX128_t *outField, size_t outPtrLen,
                    double xIntRange_min, double xIntRange_max,
                    double yIntRange_min, double yIntRange_max,
                    double zIntRange_min, double zIntRange_max);
    //matrix_L
    void collectCells(std::vector<OcTreeCell*>& cellsVec, std::vector<int64_t> &cellModIndex, double xIntRange_min, double xIntRange_max,double yIntRange_min, double yIntRange_max, double zIntRange_min, double zIntRange_max);
    void eval_IntegralEquationMatrix(double *inTargetLoc, size_t locLen, double xIntRange_min, double xIntRange_max,double yIntRange_min, double yIntRange_max,double zIntRange_min, double zIntRange_max);
    //这里其实是算的不准的，因为这里把一次场也用用矩阵积分插值了，其实一次场是可以直接计算的
    void eval_Hs_withIEmat(COMPLEX128_t *outField, size_t outPtrLen);//利用IE_EsMatGlobal计算Hs
    void eval_PPM_withIEmat(COMPLEX128_t *outPPM, COMPLEX128_t *outHs, COMPLEX128_t *outHp, size_t outPtrLen);//利用IE_EsMatGlobal计算PPM
    void eval_PPM_new(double *inTargetLoc, size_t locLen,
                    COMPLEX128_t *outPPM, size_t outPtrLen,
                    double xIntRange_min, double xIntRange_max,
                    double yIntRange_min, double yIntRange_max,
                    double zIntRange_min, double zIntRange_max);
    void checkConstrain(); //检查边界和悬挂棱边
    void checkHangEdges(int *edgeTypeArr, uint64_t arrLen); //检查悬挂棱边
    //多测点计算
    Eigen::MatrixXd multiSource_Loc, multiSource_Dir, multiTarget_Loc, multiTarget_Dir;
    Eigen::MatrixXi multiSource_IsMagDipole;
    Eigen::MatrixXd multi_freqsForEachSource, multi_momentForEachSource;
    uint64_t multiSourceNum, multiFreqNum;
    Eigen::MatrixXd integralRangeForMultiPoint;
    Eigen::MatrixXcd simulationPPM, simulationHs, simulationHp;
    //全部观测数据对模型的雅可比矩阵 shape(ptNum*freqNum, modelNum)
    //matJacobi_E:有限元雅可比矩阵；matJacobi_L:积分方程雅可比矩阵
    Eigen::MatrixXcd matJacobi_E, matJacobi_L; 
    /// @brief 设置多源信息
    /// @params multiSource_Loc，multiSource_Dir，multiTarget_Loc，multiTarget_Dir: 每个源的空间信息，
    /// shape(3, ptNum),列优先存储
    /// @params multiSource_IsMagDipole: 每个源是否为磁偶极子，shape(ptNum)
    /// @params multi_freqsForEachSource，multi_momentForEachSource: 每个源的频率和每个频率的强度 shape(freqNum)
    void setMultiPointInfo(Eigen::Map<Eigen::MatrixXd> multiSource_Loc,
                        Eigen::Map<Eigen::MatrixXd> multiSource_Dir,
                        Eigen::Map<Eigen::MatrixXd> multiTarget_Loc,
                        Eigen::Map<Eigen::MatrixXd> multiTarget_Dir,
                        Eigen::Map<Eigen::MatrixXi> multiSource_IsMagDipole);
    void setInfoForEachSource(Eigen::Map<Eigen::MatrixXd> multi_momentForEachSource,
                            Eigen::Map<Eigen::MatrixXd> multi_freqsForEachSource);
    void setIntegralRangeForMultiPoint(double xIntRange_min, double xIntRange_max,
                    double yIntRange_min, double yIntRange_max,
                    double zIntRange_min, double zIntRange_max);
    void runMultiPointSimulation(bool IsSymmetric=true, bool isEvalAdjoint=false);
    void runPrediction(bool IsSymmetric=true, bool isEvalAdjoint=false);
    void getSimulationRes(Eigen::Map<Eigen::MatrixXcd> simulationPPM, bool isDirectional = false);
    void getSimulationHs(Eigen::Map<Eigen::MatrixXcd> simulationHs, bool isDirectional = false);
    void saveSimulationRes(const std::string& filename);

    //inversion
    Eigen::VectorXcd yObs, yPred, yRes;//runMultiPointSimulation会计算yPred;
    Eigen::VectorXcd xRef_ln, xInv_ln, f_grad_x;

    /// @brief 将 x 中的数据更新到 matMaterials[TOTAL],matMaterials[MODEL]中，并将原来的这两个矩阵放在matMaterials[pushback]中
    void updateSimulationModel(const Eigen::VectorXcd &x); //更新模型
    void saveObsData(const std::string& filename);
    void readObsData(const std::string& filename);
    void setObsData(const Eigen::VectorXcd& yObs);
    void setRefModel(const Eigen::VectorXcd& xRef);
    void setInvInitModel(const Eigen::VectorXcd& xInv);
    void getModel(Eigen::VectorXcd& model);
    Eigen::SparseMatrix<double> matWmTWm_diff1_x, matWmTWm_diff1_y, matWmTWm_diff1_z, matWyTWy, matWmTWm;
    double lambda_m=1.0, lambda_diff1_x=1.0, lambda_diff1_y=1.0, lambda_diff1_z=1.0;
    /// @brief 生成模型一阶差分约束算子
    void genConstraintWm();
    void genDataConstraintWy();
    void setlambda(double lambda_m, double lambda_diff1_x, double lambda_diff1_y, double lambda_diff1_z);
    /// @brief 高斯牛顿反演 f(x) = gaussNewtonObjFunc(x, yPred, yRes, matJacobi, grad_x)
    /// @param x in 模型参数，size(modelNum); out 反演结果模型
    /// @param yPred out 模型x预测数据 shape(ptNum*freqNum)
    /// @param yRes out 残差 yRes= yPred-yObs(函数内部给出), shape(ptNum*freqNum)
    /// @param matJacobi out 雅可比矩阵，shape(ptNum*freqNum, modelNum)
    /// @param grad_x out 目标函数在x处的梯度，shape(modelNum)
    /// @return 目标函数在x处的值
    double operator()(const Eigen::VectorXcd& x, const std::vector<Eigen::VectorXcd> &xRefVec, const std::vector<double> &lambdas, Eigen::VectorXcd& yPred, Eigen::VectorXcd& yRes,  Eigen::SparseMatrix<COMPLEX128_t> &matJacobi, Eigen::VectorXcd &grad_x, std::vector<double> &phiOfEachObjFunc, std::vector<Eigen::VectorXcd> &grad_xOfEachObjFunc);

    // double operator()(const Eigen::VectorXcd& x, Eigen::VectorXcd& yPred, Eigen::VectorXcd& yRes,  Eigen::SparseMatrix<COMPLEX128_t> &matJacobi, Eigen::VectorXcd &grad_x);

    void evalSystemPrimaryField_MagSource(bool evalMagneticField);
    int mpiInit_state = false;
    int mpiRank, ierr, mpiSize;
    int argc= NULL;
    char **argv= NULL;
    std::vector<MPI_Comm> mpiComms;
    void runMultiPointParallel(bool IsSymmetric=true, bool isEvalAdjoint=false);
    void evalSystemPrimaryField_MagSource(AEMSourceInfo &sourceInfo, bool evalMagneticField);
    void assembleSystemMatrx_twoPart_Brhs(AEMSourceInfo &sourceInfo);
    void eval_IntegralEquationMatrix(AEMSourceInfo &sourceInfo);
    void solveWithMUMPS(AEMSourceInfo &sourceInfo, MUMPSEigenSolver &solver, bool isEvalAdjoint);
    void eval_Hp(AEMSourceInfo &sourceInfo);
    void eval_Hs_withIEmat(AEMSourceInfo &sourceInfo, bool &isEvalAdjoint);
    void eval_PPM_withIEmat(AEMSourceInfo &sourceInfo, bool &isEvalAdjoint);
    void assembleSystemMatrx_twoPart_Amat(MUMPSEigenSolver &solver, double Frequency);
    void createSharedMemory();
    void computeSingleSource(AEMSourceInfo &sourceInfo, bool isEvalAdjoint);
    void solveWithMUMPS(AEMSourceInfo &sourceInfo, MUMPSEigenSolver &solver);
    void evalAdjoint_Row(AEMSourceInfo &sourceInfo, Eigen::Map<Eigen::MatrixXcd> solvedvT);
    void solveWithMUMPSAdjoint(AEMSourceInfo &sourceInfo, MUMPSEigenSolver &solver);
    void runPredictionParallel(bool IsSymmetric=true, bool isEvalAdjoint=false);
    void gatherSimulationInfo();
    void gatherModelInfo();
    void getyPred(Eigen::Map<Eigen::MatrixXcd> yPred);
    char invVtkFile[200]; //保存反演结果，到vtk(可视化)
    int gaussNewtonInversion(bool &saveInvStep, const char *vtkFile);

    void saveSteps(const std::vector<Eigen::VectorXcd> &xInvLogs, const int &invStps);//保存反演结果，到vtk(可视化)
    void saveInvModels(const std::vector<Eigen::VectorXcd> &xInvLogs, const int &invStps);//保存反演结果，到vtk(可视化)
    void updateMaterialsMatrix();
    bool isModCell(OcTreeCell *cellptr, double &maxDistance2);
    std::shared_ptr<spdlog::logger> logger=nullptr;
    AEMSourceInfo *sourceInfoPtr = nullptr; //源信息
    void saveField(const char *filename);

    double maxSigma = 10.0;
    double minSigma = 1e-4;
    void setECrange(double maxSigma, double minSigma);
    Eigen::VectorXcd lnEC2EC(const Eigen::VectorXcd &xIn);
    Eigen::VectorXcd EC2lnEC(const Eigen::VectorXcd &xIn);
    Eigen::VectorXcd EC_partial_lnEC(const Eigen::VectorXcd &xIn);
};
#endif