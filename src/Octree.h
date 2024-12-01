#ifndef Octree_h
#define Octree_h
#include "OctreeSupport.h"
#include "inversion.hpp" //反演模块
#include <iostream>
#include <string>
#include <fstream>//文件流

struct vec3{
    double x, y, z;
    int64_t index,indexVersion;
    vec3(double x = 0, double y = 0, double z = 0, uint64_t index=-1, uint64_t indexVersion=-1) : x(x), y(y), z(z), index(index), indexVersion(indexVersion) {};
};
class Point;
class BinEdge;
class OcTreeCell; // 前向声明
class OcTree; // 前向声明
double distance(vec3* a, vec3* b);
int isHexahedral(const std::array<BinEdge*, 12> &outerEdgePtr);

static const uint64_t EDGEINDEX_COMPLEX = 0;//以更复杂的形象编码棱边。棱边总数约为单元总数的5倍
static const uint64_t EDGEINDEX_SIMPLE = 1;//以更简单的形式编码棱边。棱边总数约为单元总数的3倍


class Point{
    public:
    double x, y, z;
    COMPLEX128_t metrial;
    OcTreeCell* nodePtr;//找到本点所属的节点
    Point(double x=0., double y=0., double z=0., COMPLEX128_t metrial=1e-9, OcTreeCell* nodePtr=nullptr);
};

class BinEdge{
    public:
    vec3* startPtr;
    vec3* endPtr;
    uint64_t depth;
    vec3* centerPtr;
    BinEdge** childernPtr; //指向子节点
    uint64_t index; //编号
    uint64_t indexVersion; //编号版本
    BinEdge(); //指向父节点
    BinEdge(vec3* startPtr, vec3* endPtr, uint64_t depth);
    BinEdge(vec3* startPtr, vec3* endPtr, vec3* centerPtr, uint64_t depth);
    ~BinEdge();
    bool isLeaf();
    void divide();
    void print();
    bool setVersion(const uint64_t &version);
    bool setLeafIndex(const uint64_t &Index, std::list<BinEdge*> &edgePtrList, const uint64_t &indexVersion); //设置编号，版本不同则设置返回true, 否则就返回false
    bool setLeafIndex_new(const uint64_t &Index, std::list<BinEdge*> &edgePtrList, const uint64_t &indexVersion, bool shouldPushBack); //设置编号，版本不同则设置返回true, 否则就返回false
    void getFieldCoeff(std::vector<double> &coeffs, std::vector<BinEdge*> &edgePtrs, double scale);//获得本棱边场的系数*叶子棱边形式
    uint64_t getLeafNum();
    void getLeafIndex(std::vector<uint64_t> &leafIndexList); //获得本棱边所有叶子节点的编号
    int64_t getDirection(); //获得本棱边方向
    double getLength(); //获得本棱边长度
};
class OcTreeCell{
    public:
    vec3 center;
    COMPLEX128_t metrial; //能量场
    vec3 halfSize;
    size_t depth; 
    uint64_t mortonCode; //morton编码，用于快速查找节点
    std::list<Point*> containPointsPtr; //节点包含的点
    OcTreeCell** childrenPtr; //不一定会有,用动态数组,8个子节点的指针，每个都是动态变量
    OcTreeCell* parent; //end public
    int64_t modIndex,totalIndex; //记录本单元在模型单元/全部单元中的编号。modeIndex==-1,表示本单元不是模型单元

    std::array<vec3*, 8> vertexPtr; //节点包含的8个顶点
    std::array<BinEdge*, 12> outerEdgePtr; //节点包含的12条边
    BinEdge** innerEdgePtr; //指向本节点内部的3个edge
    vec3** faceCenterPtr; //指向本节点的6个面的中心点
    BinEdge** faceEdgePtr; //指向本节点的6个面的12条edge(面上的存在共用，用指针)
    
    static Eigen::Matrix4d matA;//静态 static ; Eigen::MatrixXd K1(4,4)
    static Eigen::Matrix4d matB;//K1.dot(K2) 点乘； K1*K2 矩阵乘法
    static Eigen::Matrix4d matC;//K1.transpose()转置
    static Eigen::Matrix<double,12,12> matMbase;//eigen 默认都是列优先
    static const int xi[12];
    static const int eta[12];
    static const int zeta[12];
    OcTreeCell(vec3 center, COMPLEX128_t metrial, vec3 halfSize, size_t depth, uint64_t mortonCode,  OcTreeCell* parent);
    OcTreeCell(const std::array<vec3 *, 8> vertexPtr, const std::array<BinEdge*, 12> outerEdgePtr, COMPLEX128_t metrial, vec3 halfSize, size_t depth, uint64_t mortonCode, OcTreeCell *parent);
    OcTreeCell(const std::array<BinEdge*, 12> outerEdgePtr, COMPLEX128_t metrial, vec3 halfSize, size_t depth, uint64_t mortonCode, OcTreeCell *parent);
    ~OcTreeCell();
    bool isLeaf();
    bool contains(const Point* ptr);
    bool contains(double *inLocPtr, uint64_t locLen);
    int inWhichChild(const Point* ptr);
    int inWhichChild(double *inLocPtr, uint64_t locLen);
    bool addPoint(Point* ptr);
    void subdivide(const uint64_t maxDepth, const uint64_t minDepth);
    void divideByECCheck(const double ECtolerance, const uint64_t maxDepth, const uint64_t minDepth);
    void getLeafNodes(std::vector<uint64_t> &MortonCodeSet, std::vector<OcTreeCell*> &leafNodes);
    /// @brief 返回本节点的6个邻居withorder(LEFT=0, RIGHT, FRONT, BACK, BOTTOM, TOP)
    /// @param neighborNode out 节点列表
    /// @param Length 6
    void getNeighborCell(OcTreeCell** neighborNode, size_t Length);
    void setMetrialWithFunc(std::function<COMPLEX128_t(double, double, double)> metrialFunc);
    void divideWithMetralFunc(uint64_t &MaxDepth, uint64_t &innerDepth, uint64_t &minDepth, COMPLEX128_t metrial, double *inRangePtr, uint64_t rangeLen, std::function<double(double, double, double)> lenToOuterFace);
    void subdivideWithDepthConstraint(uint64_t &maxDepth, uint64_t &minDepth, std::function<double(double, double, double)> depthOfLoc);
    void getTransFromMat(Eigen::SparseMatrix<double>& modifiedMat, std::vector<BinEdge*> &totalEdgesPtr);
    void getTransFromMat_new(Eigen::SparseMatrix<double>& modifiedMat, std::vector<BinEdge*> &totalEdgesPtr);
    //定位点所在的单元, 修改指针值!,用* &传入指针并修改
    void locateCell(double *inLocPtr, uint64_t locLen, OcTreeCell* &outCellPtr); 
    void getNaturalCoord(double *inLocPtr, double *outLocNaturalPtr); //自然坐标
    void baseFunc(double *inLocPtr, double *outVecFunsPtr);
    void baseFunc_curl(double *inLocPtr, double *outVecFunsPtr);
    };

class Octree{
    public:
    OcTreeCell* root;
    vec3 center;
    vec3 halfSize; //全区域的一半边长
    std::array<vec3*,8> verticesPtr; //整个计算区域的八个顶点
    std::array<BinEdge*,12> outerEdgesPtr; //整个计算区域的12条边
    uint64_t edgeConstrainType; //棱边约束类型
    //全部叶子单元的指针
    std::vector<OcTreeCell*> totalLeafCellPtr;
    std::vector<uint64_t> totalLeafCellMortonCode;//全部叶子单元的莫顿码
    //全部叶子棱边
    BinEdge** totalEdgesPtr;//全部叶子棱边的指针,动态-指针数组
    uint64_t totalIndexEdgeNum;//全部叶子棱边总量，编号的
    uint64_t edgeIndexVersion;//当前棱边编号版本
    //全部顶点
    uint64_t totalVertexNum;//全部顶点数量
    vec3** totalVertexPtr;//全部顶点棱边的指针,动态-指针数组

    uint64_t maxDepth; // 最大深度
    uint64_t minDepth; // 最小深度
    //K和M只和深度和最大有关，因此可以全部单元共用，节省内存
    std::vector<Eigen::Matrix<double,12,12>> matK_depth;
    std::vector<Eigen::Matrix<double,12,12>> matM_depth;
    std::list<Point> addedPointVec;//EC3d的list表示
    Octree(vec3 center,COMPLEX128_t EC, vec3 halfSize, uint64_t maxDepth, uint64_t minDepth);
    ~Octree();
    void setMetrialWithFunc(std::function<COMPLEX128_t(double, double, double)> metrialFunc);
    uint64_t containPointsPtrSize();
    void addExtraPoint(Point p);
    void subdivide(uint64_t maxDepth, uint64_t minDepth);
    OcTreeCell* getNodeFromMortonCode(uint64_t MortonCode, const uint64_t &depth);
    void getNeighborNodes(OcTreeCell* &node, const uint64_t & depth, std::vector<OcTreeCell*>& neighborNodes);
    void subdivideByECcheck(const double ECtolerance, const uint64_t maxDepth, const uint64_t minDepth);
    void subdivideBalanced();
    void subdivideWithMetralFunc(uint64_t MaxDepth, uint64_t innerDepth, COMPLEX128_t metrial, double *inRangePtr, uint64_t rangeLen, std::function<double(double, double, double)> lenToOuterFace);
    void subdivideWithDepthConstraint(std::function<double(double, double, double)> depthOfLoc);
    void saveToFile_csv(std::string filename);

    void locateCell(double *inLocPtr, uint64_t locLen,OcTreeCell *outCellPtr);
    void collectCells(std::vector<OcTreeCell*>& cellsVec, double xIntRange_min, double xIntRange_max,double yIntRange_min, double yIntRange_max, double zIntRange_min, double zIntRange_max);
    void toVTKFile(const char *filename);

    //遍历全部叶子单元棱边并编号，只包含叶子单元的叶子棱边
    void updateTotalLeafEdgeIndex();
    void setEdgeConstrainType(uint64_t edgeConstrainType);
};

class OctreeVFEM: public Octree{
    public:
    Eigen::Vector3d sourceDipoleLoc, sourceDipoleDir, receiverLoc, receiverDir;
    bool isMagDipole; //是否是磁偶极子,磁性源
    double magMoment;
    bool isEvalAdjoint=false; //是否计算伴随场(用于反演的灵敏度信息)

    std::vector<OcTreeCell*> modCellsPtr, nonModCellsPtr;//模型单元与非模型单元的指针
    std::vector<int64_t> edgeIndexUnZip, edgeIndexZip; //降维压缩前后对应关系
    std::vector<double> sourceFreqs;
    COMPLEX128_t backgroundEC;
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

    OctreeVFEM(vec3 center, COMPLEX128_t EC, vec3 halfSize, uint64_t maxDepth, uint64_t minDepth);
    ~OctreeVFEM();
    //计算得到全部叶子棱边上的一次场
    void setSource(const Eigen::Vector3d &sourceDipoleLoc,const Eigen::Vector3d &sourceDipoleDir,const double &magMoment,const bool &isMagDipole, const std::vector<double> &sourceFreqs);
    void setFrequencys(const std::vector<double> &sourceFreqs);
    void setReceiver(Eigen::Vector3d receiverLoc, Eigen::Vector3d receiverDir);
    void setBackgroundEC(COMPLEX128_t backgroundEC);
    //应用边界条件,进一步缩减待求解边数量
    void applyBoundaryCondition();
    void evalSystemPrimaryField_MagSource(bool evalMagneticField);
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
    void assembleSystemMatrx_twoPart_Amat(double &Frequency);
    void assembleSystemMatrx_twoPart_Brhs(double &Frequency);
    void evalAdjoint_Row(Eigen::Map<Eigen::MatrixXcd> jacobi_E_vecT, Eigen::Map<Eigen::MatrixXcd> solvedEsd, Eigen::Map<Eigen::MatrixXcd> solvedvT);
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
    void updateMaterialsMatrix();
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
    Eigen::VectorXcd xRef, xInv, f_grad_x;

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
    double operator()(const Eigen::VectorXcd& x, Eigen::VectorXcd& yPred, Eigen::VectorXcd& yRes,  Eigen::SparseMatrix<COMPLEX128_t> &matJacobi, Eigen::VectorXcd &grad_x);
    int gaussNewtonInversion();
};
#endif