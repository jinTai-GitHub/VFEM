#ifndef Octree_h
#define Octree_h
#include "OctreeCell.h"
#include <list>
class Octree{
    public:
    OcTreeCell* root;
    vec3 center;
    uint64_t maxDepth; // 最大深度
    uint64_t minDepth; // 最小深度
    double minElemSize;
    double maxElemSize;
    
    Point* EC3d;//EC3d的阵列表示
    uint64_t lenEC1d;//EC3d的长度
    
    std::list<Point> ECPointVec;//EC3d的list表示
    Octree(vec3 center,COMPLEX128_t EC, double halfSize, uint64_t maxDepth, uint64_t minDepth): root(new OcTreeCell(center, EC, halfSize, 0, (uint64_t) 0, NULL)), maxDepth(maxDepth), minDepth(minDepth) {
        //halfSize定义了全区域上是正方形，组装有限元矩阵时候需要拉伸成其他6面体
        //最大深度不要大于2的21次方，因为如果大于21次方，zorder用uint64会溢出
        if (maxDepth > 21) {maxDepth = 21;}
        this->minElemSize = 2*halfSize / std::pow(2, maxDepth);
        this->maxElemSize = 2*halfSize / std::pow(2, minDepth);
        this->root->subdivide(this->maxDepth, this->minDepth);
        this->lenEC1d = 1<<maxDepth;
        this->EC3d = new Point[lenEC1d*lenEC1d*lenEC1d]();
        this->center = center;
        Point baseLoc = Point(this->center.x-halfSize, this->center.y-halfSize, this->center.z-halfSize, 1e-9,NULL);
        for (int idz = 0; idz < lenEC1d; ++idz) {
            for (int idy = 0; idy < lenEC1d; ++idy) {
                for (int idx = 0; idx < lenEC1d; ++idx) {
                    this->EC3d[idz*lenEC1d*lenEC1d + idy*lenEC1d + idx] = Point(
                    idx*this->minElemSize + baseLoc.x + 0.5*this->minElemSize,
                    idy*this->minElemSize  + baseLoc.y + 0.5*this->minElemSize,
                    idz*this->minElemSize  + baseLoc.z + 0.5*this->minElemSize, 1e-9, NULL);//zorder(z,y,x)
                }//endfor 1
            }//endfor 2
        }//endfor 3rd
    }
    ~Octree() {delete this->root; delete[] this->EC3d;}
    void setEC3d(COMPLEX128_t* EC3dInArray, uint64_t lenEC3dIn) {
        if (lenEC3dIn == this->lenEC1d*this->lenEC1d*this->lenEC1d) {
            for (uint64_t idz = 0; idz < this->lenEC1d; ++idz) {
                for (uint64_t idy = 0; idy < this->lenEC1d; ++idy) {
                    for (uint64_t idx = 0; idx < this->lenEC1d; ++idx) {
                        this->EC3d[idz*this->lenEC1d*this->lenEC1d + idy*this->lenEC1d + idx].EC = EC3dInArray[idz*this->lenEC1d*this->lenEC1d + idy*this->lenEC1d + idx];//zorder(z,y,x)   
                    }//endfor 1
                }//endfor 2
            }//endfor 3rd
        }//endif
    }//endFunc
    void addEC3dToTree(){//把阵列数据加入八叉树
        uint64_t len = lenEC1d*lenEC1d*lenEC1d;
        for (uint64_t idx = 0; idx < len; ++idx) {
            this->root->addPoint(&this->EC3d[idx]);
        }//endfor
    }//endFunc
    uint64_t containPointsPtrSize(){
        std::vector<uint64_t> leafMortonCode;
        std::vector<OcTreeCell*> leafVec;
        uint64_t ptNum=0;
        this->root->getLeafNodes(leafMortonCode, leafVec);//装填vector
        for (uint64_t i = 0; i < leafMortonCode.size(); ++i) {
            ptNum+=leafVec[i]->containPointsPtr.size();
        }
        return ptNum;
    }
    void addExtraPoint(Point p) {//额外的数据加入八叉树
        if(this->root->contains(&p)){
            this->ECPointVec.push_back(p);
            this->root->addPoint(&this->ECPointVec.back());
        }else{
            printf("Failed addExtraPoint: %lf, %lf, %lf; NOT contained in the octree\n", p.x, p.y, p.z);
        }//endif
    }//endFunc
    void subdivide(uint64_t maxDepth, uint64_t minDepth) {
        uint64_t usedMaxDepth = maxDepth <= this->maxDepth ? maxDepth:this->maxDepth;
        uint64_t usedMinDepth = minDepth >= this->minDepth ? minDepth:this->minDepth;
        this->root->subdivide(usedMaxDepth, usedMinDepth);
        }
    OcTreeCell* getNodeFromMortonCode(uint64_t MortonCode, const uint64_t &depth){
        //根据MortonCode获得对应的节点
        //解码序号列表
        uint64_t childID;
        OcTreeCell* node = this->root;//root的深度是0
        for(uint64_t i = 1; i <= depth; ++i){//一直找到目标节点的深度
            if (node->children[0]!= NULL){
                //右移3*(depth-i)位，取后三位
                childID = (MortonCode >> (3*(depth-i))) & 0b111;//当前depth的编号 
                node = node->children[childID];//node指向深度i的节点
            }else{
                //不存在这个深度的子节点，返回这个父节点
                //其实应该也可以直接从这里细分到目标节点？
                return node;
            }//endIF
        }//endFor
        return node;//返回本节点
    }//endFunc
    void getNeighborNodes(OcTreeCell* &node, const uint64_t & depth, std::vector<OcTreeCell*>& neighborNodes) {
        //计算出同级邻居节点的莫顿码并赋值给neighborNodes
        //x 方向(每个方向只需要找一个，因为八叉树分解出来的一定有3个方向是同胞单元)
        if (depth<1){//为什么会小于1,装填6个本体
            for(int i = 0; i < 6; ++i){neighborNodes.push_back(node);}
            return;
        }
        uint64_t neighborArr[6];
        assignNeighborMortonCode(node->mortonCode, depth, neighborArr);
        for (int i = 0; i < 3; ++i) {neighborNodes.push_back(getNodeFromMortonCode(neighborArr[i], depth));}
        for (int i = 3; i < 6; ++i) {
            if (neighborArr[i]!=node->mortonCode){
                neighborNodes.push_back(getNodeFromMortonCode(neighborArr[i], depth));
            }//endif
        }//endFor
    }//endFunc
    
    //检查每个单元是否有多个电导率，有则细分
    void subdivideByECcheck(const double ECtolerance, const uint64_t maxDepth, const uint64_t minDepth){
        uint64_t usedMaxDepth = maxDepth <= this->maxDepth ? maxDepth:this->maxDepth;
        uint64_t usedMinDepth = minDepth >= this->minDepth ? minDepth:this->minDepth;
        this->root->divideByECCheck(ECtolerance, usedMaxDepth, usedMinDepth);
        }//endFunc

    void subdivideBalanced(){
        //获取所有已经存在的叶子节点指针和mortonCode
        //仅检查是否存在比自己大的单元，避免重复计算
        std::vector<uint64_t> leafMortonCode;
        std::vector<OcTreeCell*> leafVec;
        //遍历全部的叶子节点并计算其相邻节点
        uint64_t currentDepth = 0;
        std::vector<OcTreeCell*> neighborNodes;
        bool totalDoneFlag = false;
        while (!totalDoneFlag){
            totalDoneFlag =true;//尝试不进去下次循环
            leafMortonCode.clear();//清空vector
            leafVec.clear();//清空vector
            this->root->getLeafNodes(leafMortonCode, leafVec);//装填vector
            // printf("leafNum: %lld\n", leafMortonCode.size());
            for (uint64_t i = 0; i < leafMortonCode.size(); ++i) {//遍历全部叶子节点
                currentDepth = leafVec[i]->depth;
                neighborNodes.clear(); //清空vector
                this->getNeighborNodes(leafVec[i], currentDepth, neighborNodes);//neighborNodes装填
                for (uint64_t idx = 3; idx < neighborNodes.size(); ++idx){//遍历neighborNodes非同胞节点
                    if (neighborNodes[idx]->depth+1 < currentDepth){
                        //存在比自己大两级的单元，进行分割//不保证一次分割就达成目标，需要多次分割
                        neighborNodes[idx]->subdivide(this->maxDepth, this->minDepth);
                        totalDoneFlag = false;//可能还没完全是实现balance，需要继续分割
                    }//endif 
                }//endfor 检查三个不同级别节点并分割一次
            }//endfor 遍历全部叶子节点
        }//endWhile
    }//endFunc

    void saveToFile_csv(std::string filename){
        //把网格的信息输出到csv文件里
        std::vector<uint64_t> leafMortonCode;
        std::vector<OcTreeCell*> leafVec;
        this->root->getLeafNodes(leafMortonCode, leafVec);//装填vector
        //把全部的叶子节点信息输出到csv文件里
        std::ofstream file(filename);
        if (file.is_open()){
            file << "x,y,z,depth,pointsLen,EC\n";
            for (uint64_t i = 0; i < leafMortonCode.size(); ++i) {//遍历全部叶子节点
                file << leafVec[i]->center.x << ", " << leafVec[i]->center.y << ", " << leafVec[i]->center.z << ", " << leafVec[i]->depth <<", "<<leafVec[i]->containPointsPtr.size() <<", " << leafVec[i]->EC.real()<< "\n";
            }//endFor
            file.close();
        }
    }//endFunc
};//end class Octree
#endif