#ifndef OctreeCell_h
#define OctreeCell_h
#include "OctreeSupport.h"
#include <list>
class OcTreeCell; // 前向声明
class OcTree; // 前向声明
class Point{
    public:
    double x, y, z;
    COMPLEX128_t EC;
    OcTreeCell* nodePtr;//找到本点所属的节点
    Point(double x = 0, double y = 0, double z = 0, COMPLEX128_t EC = 1e-9, OcTreeCell* nodePtr = NULL) : x(x), y(y), z(z), EC(EC), nodePtr(nodePtr){};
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
    void initInnerEdge(){
        //初始化本节点的内部边
    }
    OcTreeCell(vec3 center, COMPLEX128_t EC, double halfSize, size_t depth, uint64_t mortonCode,  OcTreeCell* parent): center(center), EC(EC), halfSize(halfSize), depth(depth), mortonCode(mortonCode), parent(parent){
        //mortonCode 最好是知道本节点是父节点是第几个子节点,所以最好是生成时由父节点赋值给自己
        for (int i = 0; i < 8; i++) {
            this->children[i] = NULL;
        }//endfor

    };//endFunc

    ~OcTreeCell(){
        for (int i = 0; i < 8; i++) {
            if (this->children[i] != NULL) {
                delete this->children[i];//释放子节点
            }
        }
    };
    bool isLeaf() {
        return this->children[0] == NULL;
    };
    bool contains(const Point* ptr) {
        // 判断点是否在节点内
        return std::abs(ptr->x - this->center.x) <= this->halfSize && std::abs(ptr->y - this->center.y) <= this->halfSize && std::abs(ptr->z - this->center.z) <= this->halfSize;
    };
    int inWhichChild(const Point* ptr) {
        // 查找点属于哪个子节点
        int boolx = (ptr->x >= this->center.x) ? 1 : 0;
        int booly = (ptr->y >= this->center.y) ? 1 : 0;
        int boolz = (ptr->z >= this->center.z) ? 1 : 0;
        return (boolz<<2) | (booly<<1) | boolx;
    }
    bool addPoint(Point* ptr) {// 添加点到节点
        if (this->contains(ptr)){//在本节点内
            if (this->children[0] != NULL){//有子节点，加入子节点
                return this->children[this->inWhichChild(ptr)]->addPoint(ptr);
            }else{//没有子节点尝试加入本节点
                ptr->nodePtr = this;//使该数据指向本节点
                this->containPointsPtr.push_back(ptr);
                return true;
            }//endif
        }else{
            printf("    addPoint error: point(%.3f,%.3f,%.3f) not in node(%.2f,%.2f,%.2f)\n", ptr->x, ptr->y, ptr->z, this->center.x, this->center.y, this->center.z);
            return false;//不在本节点内
        }//endif
    };
    // 分割节点 同时满足深度要求
    void subdivide(const uint64_t maxDepth, const uint64_t minDepth) {
        if (this->depth >= maxDepth) {return;}//已经达到最小单元
        if (this->children[0] != NULL) {//本节点已经分割,尝试分割子节点
            //如果子节点深度仍然小于最小深度，子节点继续分割
            if ((this->depth +1 )< minDepth) {
                for (auto& child : this->children) {
                    child->subdivide(maxDepth, minDepth); //递归分割全部子节点
                }//endfor
            }//endif
            return;
        }else{//没有子节点，分割自己
            double newHalfSize = this->halfSize / 2.0;
            for (int i = 0; i < 8; ++i) {
                double xOffset = (i & 1) ? newHalfSize : -newHalfSize;//zorder(z,y,x)
                double yOffset = (i & 2) ? newHalfSize : -newHalfSize;//zorder(z,y,x)
                double zOffset = (i & 4) ? newHalfSize : -newHalfSize;//zorder(z,y,x)
                vec3 newCenter(this->center.x + xOffset, this->center.y + yOffset, this->center.z + zOffset);//复制自己的EC给子节点
                this->children[i] = new OcTreeCell(newCenter, this->EC, newHalfSize, this->depth + 1,(uint64_t)((this->mortonCode<<3)|i), this);
            }//endfor 生成子节点
            //遍历list，将数据EC分配到子节点中
            if (this->containPointsPtr.size() > 0) {
                for (auto& ptr : this->containPointsPtr) {//输出这个点含有的全部点信息
                    this->children[this->inWhichChild(ptr)]->addPoint(ptr); //将数据EC分配到子节点中
                }//endfor
            }//if
            this->containPointsPtr.clear(); // 清空当前节点的点列表
            if ((this->depth +1 )< minDepth) {
                for (auto& child : this->children) {
                    child->subdivide(maxDepth, minDepth); //递归分割子节点
                }//endfor
            }//endif
        }//endif
    };//endFunc

    void divideByECCheck(const double ECtolerance, const uint64_t maxDepth, const uint64_t minDepth) {
        //检查本节点是否只含有相同的EC,若有不同EC则分割
        //本节点所有点都相同(各个子节点内部相同)，不需要分割
        if (this->children[0] != NULL) {//有子节点，检查子节点是否全部相同
            for (auto& child : this->children) {
                child->divideByECCheck(ECtolerance, maxDepth, minDepth);
            }//endfor
        }else{//本节点没有子节点，检查本节点是否只含有相同的EC
            if (this->containPointsPtr.size() <= 1) {return;}
            COMPLEX128_t EC = this->containPointsPtr.front()->EC;
            for (auto& ptr : this->containPointsPtr) {
                if (std::abs(EC - ptr->EC) > ECtolerance) {
                    this->subdivide(maxDepth, minDepth);
                    if(this->children[0]!= NULL){//达到最大深度的话不一定有子节点
                        for (auto& child : this->children) {
                            child->divideByECCheck(ECtolerance, maxDepth, minDepth); //递归分割全部子节点
                        }//endfor
                    }//endif
                    return;
                }//endif
            }//endfor
        }//endif
    }//endFunc
    void getLeafNodes(std::vector<uint64_t> &MortonCodeSet, std::vector<OcTreeCell*> &leafNodes){
        //获得本节点下所有叶子节点的MortonCode添加到MortonCodeSet尾部
        if (this->children[0] != NULL) {//有子节点，递归获得子节点下所有叶子节点的MortonCode
            for (auto& child : this->children) {
                child->getLeafNodes(MortonCodeSet, leafNodes); //递归分割全部子节点
            }//endfor   
        }else{
            //本节点没有子节点，本节点就是叶子节点
            MortonCodeSet.push_back(this->mortonCode);
            leafNodes.push_back(this);
        }
    }//endFunc
};//end class OcTreeCell
#endif