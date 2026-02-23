#ifndef Octree_h
#define Octree_h
#include "OctreeSupport.h"
#include <iostream>
#include <string>
#include <fstream>//文件流
#include <filesystem>//文件系统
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
    vec3* centerPtr;//只有非叶子节点（剖分了的边）才有中心点
    BinEdge** childernPtr; //指向子节点
    uint64_t index=0xFFFFFFFFFFFFFFFF; //编号
    uint64_t indexVersion=0xFFFFFFFFFFFFFFFF; //编号版本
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
    int64_t modIndex=-20250308; //modeIndex==-1,表示本单元不是模型单元。初始一个值免得出问题
    int64_t totalIndex; //记录本单元在模型单元/全部单元中的编号。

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

    static Eigen::Matrix4d matMbase_4x4() {
        return (Eigen::Matrix4d() << 
            4, 2, 2, 1,
            2, 4, 1, 2,
            2, 1, 4, 2,
            1, 2, 2, 4
        ).finished();};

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
    void setMetrialWithFunc(const std::function<COMPLEX128_t(double, double, double)>& metrialFunc);
    void divideWithMetralFunc(uint64_t &MaxDepth, uint64_t &innerDepth, uint64_t &minDepth, COMPLEX128_t metrial, double *inRangePtr, uint64_t rangeLen, const std::function<double(double, double, double)>& lenToOuterFace, const int& insideMinDepth=-1);
    void subdivideWithDepthConstraint(uint64_t &maxDepth, uint64_t &minDepth, const std::function<double(double, double, double)>& depthOfLoc);
    void getTransFromMat(Eigen::SparseMatrix<double>& modifiedMat, std::vector<BinEdge*> &totalEdgesPtr);
    void getTransFromMat_new(Eigen::SparseMatrix<double>& modifiedMat, std::vector<BinEdge*> &totalEdgesPtr);
    //定位点所在的单元, 修改指针值!,用* &传入指针并修改
    void locateCell(double *inLocPtr, uint64_t locLen, OcTreeCell* &outCellPtr); 
    void getNaturalCoord(double *inLocPtr, double *outLocNaturalPtr); //自然坐标
    static void baseFunc(double *inLocPtr, double *outVecFunsPtr);
    static std::vector<Eigen::MatrixXd> evalBaseFuncAt_gaussPts(const std::vector<int> &wanted_ranks); 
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
    std::vector<Eigen::Matrix4d> matMBlock_4x4_depth; //每个单元深度的的质量矩阵的对角块
    std::list<Point> addedPointVec;//EC3d的list表示
    Octree(vec3 center,COMPLEX128_t EC, vec3 halfSize, uint64_t maxDepth, uint64_t minDepth);
    ~Octree();
    void setMetrialWithFunc(const std::function<COMPLEX128_t(double, double, double)>& metrialFunc);
    uint64_t containPointsPtrSize();
    void addExtraPoint(Point p);
    void subdivide(uint64_t maxDepth, uint64_t minDepth);
    OcTreeCell* getNodeFromMortonCode(uint64_t MortonCode, const uint64_t &depth);
    void getNeighborNodes(OcTreeCell* &node, const uint64_t & depth, std::vector<OcTreeCell*>& neighborNodes);
    void subdivideByECcheck(const double ECtolerance, const uint64_t maxDepth, const uint64_t minDepth);
    void subdivideBalanced();
    void subdivideWithMetralFunc(uint64_t MaxDepth, uint64_t innerDepth, COMPLEX128_t metrial, double *inRangePtr, uint64_t rangeLen, const std::function<double(double, double, double)>& lenToOuterFace, const int& insideMinDepth=-1);
    void subdivideWithDepthConstraint(const std::function<double(double, double, double)>& depthOfLoc);
    
    void saveToFile_csv(std::string filename);

    void locateCell(double *inLocPtr, uint64_t locLen, OcTreeCell*& outCellPtr);
    void collectCells(std::vector<OcTreeCell*>& cellsVec, double xIntRange_min, double xIntRange_max,double yIntRange_min, double yIntRange_max, double zIntRange_min, double zIntRange_max);
    void toVTKFile(const char *filename);

    //遍历全部叶子单元棱边并编号，只包含叶子单元的叶子棱边
    void updateTotalLeafEdgeIndex();
    void setEdgeConstrainType(uint64_t edgeConstrainType);
    void writeEdgeLoc(const std::string& filename);
    void subdividePoints(double* locPts, const uint64_t ptNum, const uint64_t ptDepth);
};
#endif