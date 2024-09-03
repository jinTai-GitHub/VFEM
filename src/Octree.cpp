#include "Octree.h"

Point::Point(double x = 0, double y = 0, double z = 0, COMPLEX128_t EC = 1e-9, OcTreeCell* nodePtr = NULL) : x(x), y(y), z(z), EC(EC), nodePtr(nodePtr){};

BinEdge::BinEdge() : startPtr(NULL), endPtr(NULL), depth(0), center(NULL), childern(NULL) {};
BinEdge::BinEdge(vec3* startPtr, vec3* endPtr, uint64_t depth) : startPtr(startPtr), endPtr(endPtr), depth(depth) {};
BinEdge::~BinEdge(){};
void BinEdge::divide(){
    this->center = new vec3((this->startPtr->x + this->endPtr->x) / 2, (this->startPtr->y + this->endPtr->y) / 2, (this->startPtr->z + this->endPtr->z) / 2);
    this->childern = new BinEdge[2]();
    this->childern[0] = BinEdge(this->startPtr, this->center, this->depth + 1);
    this->childern[1] = BinEdge(this->center, this->endPtr, this->depth + 1);
}



OcTreeCell::OcTreeCell(vec3 center, COMPLEX128_t EC, double halfSize, size_t depth, uint64_t mortonCode,  OcTreeCell* parent): center(center), EC(EC), halfSize(halfSize), depth(depth), mortonCode(mortonCode), parent(parent){
    //mortonCode 最好是知道本节点是父节点是第几个子节点,所以最好是生成时由父节点赋值给自己
    this->childrenPtr = NULL;
}
OcTreeCell::OcTreeCell(vec3 center, COMPLEX128_t EC, double halfSize, size_t depth, uint64_t mortonCode, OcTreeCell *parent, std::array<vec3 *, 8> vertexPtr):center(center), EC(EC), halfSize(halfSize), depth(depth), mortonCode(mortonCode), parent(parent),vertexPtr(vertexPtr) {
    this->childrenPtr = NULL;
}; // endFunc

OcTreeCell::~OcTreeCell(){
    if (!this->isLeaf()) {
        delete[] this->childrenPtr;
    }//如果有，释放动态数组
};//endFunc
bool OcTreeCell::isLeaf() {
    return this->childrenPtr == NULL;
};
bool OcTreeCell::contains(const Point* ptr) {
    // 判断点是否在节点内
    return std::abs(ptr->x - this->center.x) <= this->halfSize && std::abs(ptr->y - this->center.y) <= this->halfSize && std::abs(ptr->z - this->center.z) <= this->halfSize;
};
int OcTreeCell::inWhichChild(const Point* ptr) {
    // 查找点属于哪个子节点
    int boolx = (ptr->x >= this->center.x) ? 1 : 0;
    int booly = (ptr->y >= this->center.y) ? 1 : 0;
    int boolz = (ptr->z >= this->center.z) ? 1 : 0;
    return (boolz<<2) | (booly<<1) | boolx;
}
bool OcTreeCell::addPoint(Point* ptr) {// 添加点到节点
    if (this->contains(ptr)){//在本节点内
        if (!this->isLeaf()){//有子节点，加入子节点
            return this->childrenPtr[this->inWhichChild(ptr)]->addPoint(ptr);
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
void OcTreeCell::subdivide(const uint64_t maxDepth, const uint64_t minDepth) {
    if (this->depth >= maxDepth) {return;}//已经达到最小单元
    if (!this->isLeaf()) {//本节点已经分割,尝试分割子节点
        //如果子节点深度仍然小于最小深度，子节点继续分割
        if ((this->depth +1 )< minDepth) {
            for (int i = 0; i < 8; ++i) {
                this->childrenPtr[i]->subdivide(maxDepth, minDepth); //递归分割子节点
            }
        }//endif
        return;
    }else{//没有子节点，分割自己
        double newHalfSize = this->halfSize / 2.0;
        this->childrenPtr = new OcTreeCell*[8]();//new创建子节点
        for (int i = 0; i < 8; ++i) {
            double xOffset = (i & 1) ? newHalfSize : -newHalfSize;//zorder(z,y,x)
            double yOffset = (i & 2) ? newHalfSize : -newHalfSize;//zorder(z,y,x)
            double zOffset = (i & 4) ? newHalfSize : -newHalfSize;//zorder(z,y,x)
            vec3 newCenter(this->center.x + xOffset, this->center.y + yOffset, this->center.z + zOffset);//复制自己的EC给子节点
            this->childrenPtr[i] = new OcTreeCell(newCenter, this->EC, newHalfSize, this->depth + 1,(uint64_t)((this->mortonCode<<3)|i), this);
        }//endfor 生成子节点
        //遍历list，将数据EC分配到子节点中
        if (this->containPointsPtr.size() > 0) {
            for (auto& ptr : this->containPointsPtr) {//输出这个点含有的全部点信息
                this->childrenPtr[this->inWhichChild(ptr)]->addPoint(ptr); //将数据EC分配到子节点中
            }//endfor
        }//if
        this->containPointsPtr.clear(); // 清空当前节点的点列表
        if ((this->depth +1 )< minDepth) {
            for (int i = 0; i < 8; ++i) {
                this->childrenPtr[i]->subdivide(maxDepth, minDepth); //递归分割子节点
            }//endfor
        }//endif
    }//endif
};//endFunc

void OcTreeCell::divideByECCheck(const double ECtolerance, const uint64_t maxDepth, const uint64_t minDepth) {
    //检查本节点是否只含有相同的EC,若有不同EC则分割
    //本节点所有点都相同(各个子节点内部相同)，不需要分割
    if (!this->isLeaf()) {//有子节点，检查子节点是否全部相同
        for (int i = 0; i < 8; ++i) {
            this->childrenPtr[i]->divideByECCheck(ECtolerance, maxDepth, minDepth);
        }//endfor
    }else{//本节点没有子节点，检查本节点是否只含有相同的EC
        if (this->containPointsPtr.size() <= 1) {return;}
        COMPLEX128_t EC = this->containPointsPtr.front()->EC;
        for (auto& ptr : this->containPointsPtr) {
            if (std::abs(EC - ptr->EC) > ECtolerance) {
                this->subdivide(maxDepth, minDepth);
                if(!this->isLeaf()){//达到最大深度的话不一定有子节点
                    for (int i = 0; i < 8; ++i) {
                        this->childrenPtr[i]->divideByECCheck(ECtolerance, maxDepth, minDepth); //递归分割全部子节点
                    }//endfor
                }//endif
                return;
            }//endif
        }//endfor
    }//endif
}//endFunc
void OcTreeCell::getLeafNodes(std::vector<uint64_t> &MortonCodeSet, std::vector<OcTreeCell*> &leafNodes){
    //获得本节点下所有叶子节点的MortonCode添加到MortonCodeSet尾部
    if (!this->isLeaf()) {//有子节点，递归获得子节点下所有叶子节点的MortonCode
        for (int i = 0; i < 8; ++i) {
            this->childrenPtr[i]->getLeafNodes(MortonCodeSet, leafNodes); 
        }//endfor   
    }else{
        //本节点没有子节点，本节点就是叶子节点
        MortonCodeSet.push_back(this->mortonCode);
        leafNodes.push_back(this);
    }
}//endFunc


Octree::Octree(vec3 center,COMPLEX128_t EC, double halfSize, uint64_t maxDepth, uint64_t minDepth): root(new OcTreeCell(center, EC, halfSize, 0, (uint64_t) 0, NULL)), maxDepth(maxDepth), minDepth(minDepth) {
    //halfSize定义了全区域上是正方形，组装有限元矩阵时候需要拉伸成其他6面体
    //最大深度不要大于2的21次方，因为如果大于21次方，zorder用uint64会溢出
    if (maxDepth > 21) {maxDepth = 21;}
    this->minElemSize = 2*halfSize / std::pow(2, maxDepth);
    this->maxElemSize = 2*halfSize / std::pow(2, minDepth);
    this->root->subdivide(this->maxDepth, this->minDepth);
    this->lenEC1d = 1<<maxDepth;
    this->EC3d = new Point[lenEC1d*lenEC1d*lenEC1d]();
    this->center = center;
    //初始化八个顶点
    for (int idx = 0; idx < 8; ++idx) {
        this->outerNode[idx].x = center.x + halfSize * ((idx & 1) ? 1 : -1);
        this->outerNode[idx].y = center.y + halfSize * ((idx & 2) ? 1 : -1);
        this->outerNode[idx].z = center.z + halfSize * ((idx & 4) ? 1 : -1);
    }
    for (int idz = 0; idz < lenEC1d; ++idz) {
        for (int idy = 0; idy < lenEC1d; ++idy) {
            for (int idx = 0; idx < lenEC1d; ++idx) {
                this->EC3d[idz*lenEC1d*lenEC1d + idy*lenEC1d + idx] = Point(
                idx*this->minElemSize + this->outerNode[0].x + 0.5*this->minElemSize,
                idy*this->minElemSize  + this->outerNode[0].y + 0.5*this->minElemSize,
                idz*this->minElemSize  + this->outerNode[0].z + 0.5*this->minElemSize, 1e-9, NULL);//zorder(z,y,x)
            }//endfor 1
        }//endfor 2
    }//endfor 3rd
}

Octree::~Octree() {
    delete this->root; delete[] this->EC3d;
}

void Octree::setEC3d(COMPLEX128_t* EC3dInArray, uint64_t lenEC3dIn) {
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
void Octree::addEC3dToTree(){//把阵列数据加入八叉树
    uint64_t len = lenEC1d*lenEC1d*lenEC1d;
    for (uint64_t idx = 0; idx < len; ++idx) {
        this->root->addPoint(&this->EC3d[idx]);
    }//endfor
}//endFunc
uint64_t Octree::containPointsPtrSize(){
    std::vector<uint64_t> leafMortonCode;
    std::vector<OcTreeCell*> leafVec;
    uint64_t ptNum=0;
    this->root->getLeafNodes(leafMortonCode, leafVec);//装填vector
    for (uint64_t i = 0; i < leafMortonCode.size(); ++i) {
        ptNum+=leafVec[i]->containPointsPtr.size();
    }
    return ptNum;
}
void Octree::addExtraPoint(Point p) {//额外的数据加入八叉树
    if(this->root->contains(&p)){
        this->ECPointVec.push_back(p);
        this->root->addPoint(&this->ECPointVec.back());
    }else{
        printf("Failed addExtraPoint: %lf, %lf, %lf; NOT contained in the octree\n", p.x, p.y, p.z);
    }//endif
}//endFunc
void Octree::subdivide(uint64_t maxDepth, uint64_t minDepth) {
    uint64_t usedMaxDepth = maxDepth <= this->maxDepth ? maxDepth:this->maxDepth;
    uint64_t usedMinDepth = minDepth >= this->minDepth ? minDepth:this->minDepth;
    this->root->subdivide(usedMaxDepth, usedMinDepth);
    }
OcTreeCell* Octree::getNodeFromMortonCode(uint64_t MortonCode, const uint64_t &depth){
    //根据MortonCode获得对应的节点
    //解码序号列表
    uint64_t childID;
    OcTreeCell* node = this->root;//root的深度是0
    for(uint64_t i = 1; i <= depth; ++i){//一直找到目标节点的深度
        if (!node->isLeaf()){
            //右移3*(depth-i)位，取后三位
            childID = (MortonCode >> (3*(depth-i))) & 0b111;//当前depth的编号 
            node = node->childrenPtr[childID];//node指向深度i的节点
        }else{
            //不存在这个深度的子节点，返回这个父节点
            //其实应该也可以直接从这里细分到目标节点？
            return node;
        }//endIF
    }//endFor
    return node;//返回本节点
}//endFunc
void Octree::getNeighborNodes(OcTreeCell* &node, const uint64_t & depth, std::vector<OcTreeCell*>& neighborNodes) {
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
void Octree::subdivideByECcheck(const double ECtolerance, const uint64_t maxDepth, const uint64_t minDepth){
    uint64_t usedMaxDepth = maxDepth <= this->maxDepth ? maxDepth:this->maxDepth;
    uint64_t usedMinDepth = minDepth >= this->minDepth ? minDepth:this->minDepth;
    this->root->divideByECCheck(ECtolerance, usedMaxDepth, usedMinDepth);
    }//endFunc

void Octree::subdivideBalanced(){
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

void Octree::saveToFile_csv(std::string filename){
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