#ifndef OctreeVFEMmpi_h
#define OctreeVFEMmpi_h
#include "Octree.h"
#include "AEMInfo.h"
#include <windows.h>
#include <span>
#include "include/eigen3/unsupported/Eigen/MatrixFunctions"
#include "MUMPSpp.h"
#include "matrix_io.hpp"
#include <filesystem>
typedef std::complex<double> COMPLEX128_t;
typedef std::complex<float> COMPLEX64_t;

class OctreeVFEMmpi: public Octree{
    public:
    std::string analyzePrefix="analyze_defaultprefix"; //分析文件前缀
    Eigen::Vector3d sourceDipoleLoc, sourceDipoleDir, receiverLoc, receiverDir;
    bool isMagDipole; //是否是磁偶极子,磁性源
    double magMoment;
    bool isEvalAdjoint=false; //是否计算伴随场(用于反演的灵敏度信息)
    std::vector<OcTreeCell*> modCellsPtr, nonModCellsPtr;//模型单元与非模型单元的指针
    std::vector<int64_t> edgeIndexUnZip, edgeIndexZip; //降维压缩前后对应关系
    std::vector<double> sourceFreqs;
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
    COMPLEX128_t backgroundEC_Green = 0.0; //设置一个明显错误的值，用于检查是否赋值
    std::vector<COMPLEX128_t*> materials; 
    std::vector<COMPLEX128_t*> materials_modelx;
    Eigen::SparseMatrix<double> updateModelMatrix; //materials = updateModelMatrix*materials_modelx
    std::vector<int64_t> index_cellToMod, index_modToCell; //cellToMod: cellIndex->modIndex,modToCell: modIndex->cellIndex

    OctreeVFEMmpi(vec3 center, COMPLEX128_t EC, vec3 halfSize, uint64_t maxDepth, uint64_t minDepth);
    ~OctreeVFEMmpi();
    
    int mpiRank, ierr, mpiSize,mpiInit_state = false;
    int argc= NULL;
    char **argv= NULL;
    std::vector<MPI_Comm> mpiComms;
    char invVtkFile[200]; //保存反演结果，到vtk(可视化)
    std::shared_ptr<spdlog::logger> logger=nullptr;
    AEMSourceInfo *sourceInfoPtr = nullptr; //源信息
    //多测点计算
    Eigen::MatrixXd multiSource_Loc, multiSource_Dir, multiTarget_Loc, multiTarget_Dir;
    Eigen::MatrixXi multiSource_IsMagDipole;
    Eigen::MatrixXd multi_freqsForEachSource, multi_momentForEachSource;
    uint64_t multiSourceNum, multiFreqNum;
    Eigen::MatrixXd integralRangeForMultiPoint;
    Eigen::MatrixXcd simulationPPM, simulationHs, simulationHp;
    //全部观测数据对模型的雅可比矩阵 shape(ptNum*freqNum, modelNum)
    Eigen::MatrixXcd matJacobi_E, matJacobi_L; //matJacobi_E:有限元雅可比矩阵；matJacobi_L:积分方程雅可比矩阵
    /* inversion*/
    Eigen::VectorXcd yObs, yPred, yRes;//runMultiPointSimulation会计算yPred; yObs是观测值的平均值 yMu，
    Eigen::VectorXd  yObsSigma; //yObs_stdDev (标准差) ySigma
    Eigen::VectorXcd xRef_ln, xInv_ln, f_grad_x;
    std::string saveObsDataFilename;
    Eigen::SparseMatrix<double> matWmTWm_diff1_x, matWmTWm_diff1_y, matWmTWm_diff1_z, matWy, matWmTWm;
    Eigen::SparseMatrix<double> matWm_diff1_x, matWm_diff1_y, matWm_diff1_z, matWm;
    double lambda_m=1.0, lambda_diff1_x=1.0, lambda_diff1_y=1.0, lambda_diff1_z=1.0;
// 重新调整
    double maxSigma = 10.0;
    double minSigma = 1e-3;

    auto getEp_AEM_RW(const MPI_Comm& comm, AEMSourceInfo& sourceInfo,const std::string &save_prefix = "AEM_Ep_MTX", const std::string &save_dir = "./getEp_AEM_RW");
    auto getIE_AEM_RW(const MPI_Comm& comm, AEMSourceInfo& sourceInfo,const std::string &save_prefix = "AEM_IE_SPMTX", const std::string &save_dir = "./getIE_AEM_RW");

    // resorted funcs used;
    void updateIndex();
    void gatherSimulationInfo();
    void gatherModelInfo(); //广播materials[MODEL], materials[TOTAL]
    /*设置分层背景场参数，生成backgroundEC_vec*/
    void setLayered_bgEC(const std::vector<double> &bgDepth, const std::vector<double> &bgEC);
    void evalLayered_bgEC(const std::vector<double> &bgDepth, const std::vector<double> &bgEC, Eigen::VectorXcd &bgECvec_out);
    void getBackgroundEC(Eigen::VectorXcd &ECvec_out);
    void setBackgroundEC(const Eigen::VectorXcd &ECvec_out);

    /// @brief 设置多源信息
    /// @params multiSource_Loc，multiSource_Dir，multiTarget_Loc，multiTarget_Dir: 每个源的空间信息，
    /// shape(3, ptNum),列优先存储
    /// @params multiSource_IsMagDipole: 每个源是否为磁偶极子，shape(ptNum)
    /// @params multi_freqsForEachSource，multi_momentForEachSource: 每个源的频率和每个频率的强度 shape(freqNum)
    void setMultiPointInfo(Eigen::Map<Eigen::MatrixXd> multiSource_Loc, Eigen::Map<Eigen::MatrixXd> multiSource_Dir, Eigen::Map<Eigen::MatrixXd> multiTarget_Loc, Eigen::Map<Eigen::MatrixXd> multiTarget_Dir, Eigen::Map<Eigen::MatrixXi> multiSource_IsMagDipole);
    void setInfoForEachSource(Eigen::Map<Eigen::MatrixXd> multi_momentForEachSource, Eigen::Map<Eigen::MatrixXd> multi_freqsForEachSource);
    void setIntegralRangeForMultiPoint(double xIntRange_min, double xIntRange_max, double yIntRange_min, double yIntRange_max, double zIntRange_min, double zIntRange_max);
    void setBackgroundEC_Green(COMPLEX128_t backgroundEC_Green); //设置背景场参数
    void saveObsData(const std::string& filename);
    void readObsData(const std::string& filename);

    void checkConstrain(); //检查边界和悬挂棱边
    void checkHangEdges(int *edgeTypeArr, uint64_t arrLen); //检查悬挂棱边


    void simulation_AEM(const MPI_Comm& comm, const std::string &save_dir = "", const std::string &save_prefix = ""); //正演
    void genJacobi_AEM(const MPI_Comm& comm, const std::string &save_dir = "", const std::string &save_prefix = ""); //伴随正演，生成雅可比矩阵
    inline void getYpred_AEM(Eigen::VectorXcd &yPreds);
    inline void getJacobiE_AEM(Eigen::MatrixXcd &matJacobi_E);
    inline void getJacobiL_AEM(Eigen::MatrixXcd &matJacobi_L);

    void setECrange(double maxSigma, double minSigma);
    Eigen::VectorXcd lnEC2EC(const Eigen::VectorXcd &xIn);
    Eigen::VectorXcd EC2lnEC(const Eigen::VectorXcd &xIn);
    Eigen::VectorXcd EC_partial_lnEC(const Eigen::VectorXcd &xIn);

    void setObsData(const Eigen::VectorXcd& yObs);
    void setRefModel(const Eigen::VectorXcd& xRef);
    void setInvInitModel(const Eigen::VectorXcd& xInv);
    void getModel(Eigen::VectorXcd& model);

    void setObsDataFilename(const std::string& filename);
 
    void genConstraintWm();
    void genDataConstraintWy();
    

    /// @brief 按照非模型单元和模型单元生成系统矩阵，非模型单元在不同频率下的矩阵是相同的，模型单元在不同频率下矩阵不同，因此多频计算时候只需要计算一次非模型单元矩阵
    /// @param IsSymmetric 是否生成对称矩阵。是的话，矩阵的右上角和左下角是对称的，不会填充另一半
    /// @param isEvalTwoComponents 如果为true，则计算两个矩阵，否则只计算模型单元矩阵
    void assembleSystemMatrx_twoPart(bool IsSymmetric=true, bool isEvalTwoComponents=true);
    void pushBackTriplet(OcTreeCell *cellPtr, std::vector<Eigen::Triplet<COMPLEX128_t>> &triplet_matK, std::vector<Eigen::Triplet<COMPLEX128_t>> &triplet_matM,std::vector<Eigen::Triplet<COMPLEX128_t>> &triplet_matM_RHS, bool isEvalTwoComponents);

    void computeSingleSource(AEMSourceInfo &sourceInfo, bool isEvalAdjoint);

    void evalSystemPrimaryField_MagSource(AEMSourceInfo &sourceInfo, bool evalMagneticField); //计算单源场
    void assembleSystemMatrx_twoPart_Brhs(AEMSourceInfo &sourceInfo);
    void assembleSystemMatrx_twoPart_Amat(MUMPSEigenSolver &solver, double Frequency);
    
    void collectCells(std::vector<OcTreeCell*>& cellsVec, std::vector<int64_t> &cellModIndex, double xIntRange_min, double xIntRange_max,double yIntRange_min, double yIntRange_max, double zIntRange_min, double zIntRange_max);
    void eval_IntegralEquationMatrix(AEMSourceInfo &sourceInfo);
    

    void eval_Hp(AEMSourceInfo &sourceInfo);
    void eval_Hs_withIEmat(AEMSourceInfo &sourceInfo, bool &isEvalAdjoint);
    
    /// @brief 计算当前网格下由二次场vecEs, 其中vecEs为未压缩的场向量, 计算点inLoc处二次磁场的算子
    /// @param outVecL_geom 计算点inLoc处二次磁场的算子中的几何部分 Hs = coeff_freq* outVecL.adjoint() * vecEs
    /// @param inLoc 目标点位置 vec3d
    /// @param inDir 目标点方向 vec3d
    /// @param isEvalMagneticField 是否计算磁场, 默认为true, false计算电场
    void eval_Hs_FEM(Eigen::VectorXd& outVecL_geom, const Eigen::VectorXd& inLoc, const Eigen::VectorXd& inDir, const bool& isEvalMagneticField=true);
    void eval_PPM_withIEmat(AEMSourceInfo &sourceInfo, bool &isEvalAdjoint);

    /// @brief 将 x 中的数据更新到 matMaterials[TOTAL], matMaterials[MODEL]中，并将原来的这两个矩阵放在matMaterials[pushback]中
    void updateSimulationModel(const Eigen::VectorXcd &x); //更新模型到 materials[MODEL], materials[TOTAL]
    
    void eval_Es_new(double *inLocPtr, uint64_t locLen, COMPLEX128_t *outField, uint64_t outPtrLen);
    void eval_EsCell_new(double *inLocPtr, uint64_t locLen, COMPLEX128_t *outField, uint64_t outPtrLen, OcTreeCell* &cellPtr); //计算单个单元的电场
    //保存反演结果，到vtk(可视化), methodType=0: AEM，methodType=1: WFEM
    void saveSteps(const std::vector<Eigen::VectorXcd> &xInvLogs, const int &invStps, const int &methodType=0);
    void saveSteps(const std::vector<Eigen::VectorXcd> &xHistory, 
                    const std::vector<Eigen::VectorXcd> &gradHistory,
                    const std::vector<Eigen::VectorXcd> &dxHistory, const int &invStps, const int &methodType=0);

    void saveInvModels(const std::vector<Eigen::VectorXcd> &xInvLogs, const int &invStps);//保存反演结果，到vtk(可视化)

    //将单元的材料参数更新从网格中更新到materials[MODEL]，materials[TOTAL]中
    void updateMaterialsFromCells(std::function<bool(double, double, double)> isModelCell_in);
    
    void setBackgroundEC_Geometry(std::function<COMPLEX128_t(double, double, double)> EC_geometry);
    void setBackgroundECvec(const Eigen::VectorXcd &ECvec);/*设置 backgroundEC_vec*/

    /*WFEM modules*/
    Eigen::VectorXcd backgroundEC_vec/*一次场的（背景）电导率, nCells*/;//可能别的地方也要用
    Eigen::MatrixXd receLocsWFEM/*接受点位置(3, nLocs)*/;
    Eigen::MatrixXi receFieldsWFEM/*每个接收点是否接收场(6, nLocs)(Esx,Esy,Esz,Hsx,Hsy,Hsz)*/;
    Eigen::VectorXd freqsWFEM/*频率向量,nFreqs*/;
    Eigen::VectorXcd yPredWFEM_vecFormat/*观测值(nLocs*nField, nFreqs)*/;
    Eigen::MatrixXcd yPredWFEM_matFormat/*观测值每列就是一个频率，列内顺序别管，有插值矩阵控制着(nLocs*nField, nFreqs)*/,
     jacobiWFEM, matRhsWFEM, matPrimaryFieldWFEM, matSecondaryFieldWFEM, matLfreqWFEM;
    Eigen::SparseMatrix<double> matLLocWFEM;
    //存储每个单元的质量矩阵*mu，理论上来说这里每个矩阵的非零元素应该是12*12,
    //jacobian矩阵的计算，计算时候需要乘以频率相关的参数 j*omega*mats_CMCt*(Ep+Es) 
    std::vector<Eigen::SparseMatrix<double>> mats_CMCt;
    Eigen::MatrixXi indices_C_in_Edges_12;/*本节点，每个单元质量矩阵12x12 对应的12条压缩棱边 indices*/
    Eigen::VectorXd mag_C_in_myCells;/*本节点，每个单元质量矩阵对应的磁化率参数*/
    Eigen::VectorXi depth_in_myCells;/*本节点，每个单元的深度*/
    Eigen::MatrixXi recvcounts_displs/*用于存储每个节点上单元数量和偏移量*/;

    void setFreqsWFEM(const Eigen::VectorXd &freqs);
    void setReceLocsWFEM(const Eigen::MatrixXd &receLocs, const Eigen::MatrixXi &receFields);
    void getYpredWFEM(Eigen::VectorXcd &yPreds);
    void getJacobiWFEM(Eigen::MatrixXcd &jacobi);
    void write_PrimaryField_WFEM(const std::string &filename);
    void write_yPreds_WFEM(const std::string &filename);
    bool read_PrimaryField_WFEM(Eigen::MatrixXcd& FieldPri, Eigen::MatrixXcd& FieldSec, const std::string &filename);
    void read_yObs_WFEM(Eigen::VectorXcd& yObs, const std::string &filename);
    void eval_Rhs_WFEM(Eigen::MatrixXcd &matRhsWFEM, const Eigen::MatrixXcd &matPrimaryFieldWFEM, Eigen::VectorXd freqsWFEM);
    void eval_sysMat_WFEM(Eigen::SparseMatrix<COMPLEX128_t> &matSysWFEM_Upper, const double& freqsWFEM);
    void evalMatrixL_Loc_WFEM(const Eigen::MatrixXd &receLocs, const Eigen::MatrixXi& receFieldsWFEM, Eigen::SparseMatrix<double> &matLLocWFEM, const auto logFlag);
    void evalMatrixL_Freq_WFEM(const Eigen::MatrixXd &receLocs, const Eigen::MatrixXi& receFieldsWFEM, const Eigen::VectorXd &freqsWFEM, Eigen::MatrixXcd &matLfreqWFEM);
    void evalMatrixL_WFEM(Eigen::SparseMatrix<COMPLEX128_t> &matLWFEM, const Eigen::SparseMatrix<double> &matLLocWFEM, const Eigen::VectorXcd &matLfreqWFEM_col);
    /*只正演，并且保存数据到指定路径*/
    void simulation_WFEM(const MPI_Comm& comm, const std::string &save_dir = "", const std::string &save_prefix = ""); 
    /*从指定路径获取mumps状态，进行伴随正演获取jacobi矩阵*/
    void genJacobi_WFEM(const MPI_Comm& comm, const std::string &save_dir = "", const std::string &save_prefix = "");
    void genGradient_WFEM(Eigen::VectorXcd &residualError, Eigen::VectorXcd &outGradient, const MPI_Comm &comm, const std::string &save_dir, const std::string &save_prefix);
    /*将模型单元分组，在各个节点上生成mats_CMCt*/
    void genDistributedMats_CMCt(const MPI_Comm& comm);
    void evalDistributedJacobian(Eigen::MatrixXcd& jacobian_Hostout, const Eigen::MatrixXcd& matVt_cols, const MPI_Comm& comm, const double& frequency, const Eigen::MatrixXcd &Ep_plus_Es, const int& workType=0);/*workType=0,AEM, EpEs.cols=Vt.cols; workType=1, EpEs.cols=1, WFEM*/
    
    /// @brief 生成模型约束矩阵 Wmx,Wmy,Wmz,Wm
    /// @param modelConstraints 
    void genConstraintWm(std::vector<Eigen::SparseMatrix<double>> &modelConstraints);
    /*让某一个通信子的成员来计算，每个测点的观测数据需要的积分方程单元*/
    Eigen::VectorXi recored_ECellsTotalIndex;
    int IECells_index_version =20250807, recoded_IECells_index_version=-20250806;
    void genIECellsInfo(const MPI_Comm& comm, Eigen::VectorXi& outPut_IECellsTotalIndex, Eigen::MatrixXd& obsPoints_3rows, Eigen::VectorXd& IE_Range6d);



#if DropFunction
/*把那些不用的函数放在这里准备删掉*/
    void runPredictionParallel(bool IsSymmetric=true, bool isEvalAdjoint=false);
    void simulation_WFEM(const MPI_Comm& comm, const bool& isEvalAdjoint);

    void solveWithMUMPS(AEMSourceInfo &sourceInfo, MUMPSEigenSolver &solver);
    void solveWithMUMPSAdjoint(AEMSourceInfo &sourceInfo, MUMPSEigenSolver &solver);
    void evalAdjoint_Row(AEMSourceInfo &sourceInfo, Eigen::Map<Eigen::MatrixXcd> solvedvT);
    void setlambda(double lambda_m, double lambda_diff1_x, double lambda_diff1_y, double lambda_diff1_z);
    bool isModCell(OcTreeCell *cellptr, double &maxDistance2);
    void updateMaterialsMatrix();//这个函数兼容性有问题，只支持AEM的数据。需要调整
#endif
};
#endif