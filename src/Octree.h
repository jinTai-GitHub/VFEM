#ifndef Octree_h
#define Octree_h
#include "OctreeSupport.h"
#include <list>
#include <array>
struct vec3{
    double x, y, z;
    vec3(double x = 0, double y = 0, double z = 0) : x(x), y(y), z(z){};
};
class Point;
class BinEdge;
class OcTreeCell; // 前向声明
class OcTree; // 前向声明
double distance(vec3* a, vec3* b);
int isHexahedral(const std::array<BinEdge*, 12> &outerEdgePtr);

class Point{
    public:
    double x, y, z;
    COMPLEX128_t EC;
    OcTreeCell* nodePtr;//找到本点所属的节点
    Point(double x, double y, double z, COMPLEX128_t EC, OcTreeCell* nodePtr);
};

class BinEdge{
    public:
    vec3* startPtr;
    vec3* endPtr;
    uint64_t depth;
    vec3* centerPtr;
    BinEdge** childernPtr; //指向子节点
    BinEdge(); //指向父节点
    BinEdge(vec3* startPtr, vec3* endPtr, uint64_t depth);
    BinEdge(vec3* startPtr, vec3* endPtr, vec3* centerPtr, uint64_t depth);
    ~BinEdge();
    bool isLeaf();
    void divide();
    void print();
};
class OcTreeCell{
    public:
    vec3 center;
    COMPLEX128_t EC;
    double halfSize;
    size_t depth; 
    uint64_t mortonCode; //morton编码，用于快速查找节点
    std::list<Point*> containPointsPtr; //节点包含的点
    OcTreeCell** childrenPtr; //不一定会有,用动态数组,8个子节点的指针，每个都是动态变量
    OcTreeCell* parent; //end public

    std::array<vec3*, 8> vertexPtr; //节点包含的8个顶点
    std::array<BinEdge*, 12> outerEdgePtr; //节点包含的12条边
    BinEdge** innerEdgePtr; //指向本节点内部的3个edge
    vec3** faceCenterPtr; //指向本节点的6个面的中心点
    BinEdge** faceEdgePtr; //指向本节点的6个面的12条edge(面上的存在共用，用指针)
    
    static Eigen::Matrix4d matA;//静态 static ; Eigen::MatrixXd K1(4,4)
    static Eigen::Matrix4d matB;//K1.dot(K2) 点乘； K1*K2 矩阵乘法
    static Eigen::Matrix4d matC;//K1.transpose()转置
    static Eigen::Matrix<double,12,12> matMbase;//eigen 默认都是列优先

    OcTreeCell(vec3 center, COMPLEX128_t EC, double halfSize, size_t depth, uint64_t mortonCode,  OcTreeCell* parent);
    OcTreeCell(const std::array<vec3 *, 8> vertexPtr, const std::array<BinEdge*, 12> outerEdgePtr, COMPLEX128_t EC, double halfSize, size_t depth, uint64_t mortonCode, OcTreeCell *parent);
    OcTreeCell(const std::array<BinEdge*, 12> outerEdgePtr, COMPLEX128_t EC, double halfSize, size_t depth, uint64_t mortonCode, OcTreeCell *parent);
    ~OcTreeCell();
    bool isLeaf();
    bool contains(const Point* ptr);
    int inWhichChild(const Point* ptr);
    bool addPoint(Point* ptr);
    void subdivide(const uint64_t maxDepth, const uint64_t minDepth);
    void divideByECCheck(const double ECtolerance, const uint64_t maxDepth, const uint64_t minDepth);
    void getLeafNodes(std::vector<uint64_t> &MortonCodeSet, std::vector<OcTreeCell*> &leafNodes);
    void getNeighborCell(OcTreeCell** neighborNode, size_t Length);
    void getKmat(Eigen::Map<Eigen::MatrixXcd> outMat);
    void getMmat(Eigen::Map<Eigen::MatrixXcd> outMat);
    };

class Octree{
    public:
    OcTreeCell* root;
    vec3 center;
    // vec3 outerNode[8]; //整个计算区域的八个顶点
    std::array<vec3*,8> verticesPtr; //整个计算区域的八个顶点
    std::array<BinEdge*,12> outerEdgesPtr; //整个计算区域的12条边
    uint64_t maxDepth; // 最大深度
    uint64_t minDepth; // 最小深度
    double minElemSize;
    double maxElemSize;
    
    Point* EC3d;//EC3d的阵列表示
    uint64_t lenEC1d;//EC3d的长度
    std::list<Point> ECPointVec;//EC3d的list表示
    Octree(vec3 center,COMPLEX128_t EC, double halfSize, uint64_t maxDepth, uint64_t minDepth);
    ~Octree();
    void setEC3d(COMPLEX128_t* EC3dInArray, uint64_t lenEC3dIn);
    void addEC3dToTree();
    uint64_t containPointsPtrSize();
    void addExtraPoint(Point p);
    void subdivide(uint64_t maxDepth, uint64_t minDepth);
    OcTreeCell* getNodeFromMortonCode(uint64_t MortonCode, const uint64_t &depth);
    void getNeighborNodes(OcTreeCell* &node, const uint64_t & depth, std::vector<OcTreeCell*>& neighborNodes);
    void subdivideByECcheck(const double ECtolerance, const uint64_t maxDepth, const uint64_t minDepth);
    void subdivideBalanced();
    void saveToFile_csv(std::string filename);
};
#endif