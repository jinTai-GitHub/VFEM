#ifndef Octree_h
#define Octree_h
#include "OctreeSupport.h"
#include <list>

struct vec3{
    double x, y, z;
    vec3(double x = 0, double y = 0, double z = 0) : x(x), y(y), z(z){};
};

class Point;
class Edge;
class OcTreeCell; // 前向声明
class OcTree; // 前向声明

class Point{
    public:
    double x, y, z;
    COMPLEX128_t EC;
    OcTreeCell* nodePtr;//找到本点所属的节点
    Point(double x, double y, double z, COMPLEX128_t EC, OcTreeCell* nodePtr);
};

class BinEdge{
    public:
    Point* p1;
    Point* p2;
    BinEdge(Point* p1, Point* p2);
};

class OcTreeCell{
    public:
    vec3 center;
    COMPLEX128_t EC;
    double halfSize;
    size_t depth; 
    uint64_t mortonCode; //morton编码，用于快速查找节点
    std::list<Point*> containPointsPtr; //节点包含的点
    OcTreeCell* children[8];
    OcTreeCell* parent;//end public
    // Point* pointPtr[8];//指向本单元的8个顶点
    // OctreeEdge edgeInnerPtr[3]; //指向本节点内部的3个edge(完全属于本单元,用实体)
    // OctreeEdge* edgeOuterPtr[12];//指向本节点的12条边(棱边存在共用，用指针)
    // OctreeEdge* edgeFacePtr[12]; //指向本节点的6个面的12条edge(面上的存在共用，用指针)
    OcTreeCell(vec3 center, COMPLEX128_t EC, double halfSize, size_t depth, uint64_t mortonCode,  OcTreeCell* parent);
    ~OcTreeCell();
    bool isLeaf();
    bool contains(const Point* ptr);
    int inWhichChild(const Point* ptr);
    bool addPoint(Point* ptr);
    void subdivide(const uint64_t maxDepth, const uint64_t minDepth);
    void divideByECCheck(const double ECtolerance, const uint64_t maxDepth, const uint64_t minDepth);
    void getLeafNodes(std::vector<uint64_t> &MortonCodeSet, std::vector<OcTreeCell*> &leafNodes);
    };

class Octree{
    public:
    OcTreeCell* root;
    vec3 center;
    vec3 outerPt[8];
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