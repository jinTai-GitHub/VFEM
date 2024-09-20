#include "Octree.h"

Point::Point(double x = 0, double y = 0, double z = 0, COMPLEX128_t EC = 1e-9, OcTreeCell* nodePtr = NULL) : x(x), y(y), z(z), EC(EC), nodePtr(nodePtr){};

BinEdge::BinEdge() : startPtr(nullptr), endPtr(nullptr), depth(0), centerPtr(nullptr), childernPtr(nullptr) {};
BinEdge::BinEdge(vec3* startPtr, vec3* endPtr, uint64_t depth) : startPtr(startPtr), endPtr(endPtr), centerPtr(nullptr), depth(depth), childernPtr(nullptr) {};
BinEdge::BinEdge(vec3* startPtr, vec3* endPtr, vec3* centerPtr, uint64_t depth) : startPtr(startPtr), endPtr(endPtr),centerPtr(centerPtr), depth(depth), childernPtr(nullptr) {};
BinEdge::~BinEdge(){delete[] childernPtr; delete centerPtr;};
bool BinEdge::isLeaf(){
    return this->childernPtr == nullptr;
};
void BinEdge::divide(){
    //暂时没有深度检测，因此需要调用前保证深度允许
    if (!this->isLeaf()) return; //不是叶子节点，不需要分解
    if (this->centerPtr == nullptr){
        //没有中心点（有时候创建边时候会输入中心点，但是没有分割边），生成中心点
        this->centerPtr = new vec3((this->startPtr->x + this->endPtr->x) / 2, (this->startPtr->y + this->endPtr->y) / 2, (this->startPtr->z + this->endPtr->z) / 2);
    }//endif
    this->childernPtr = new BinEdge*[2];
    this->childernPtr[0] = new BinEdge(this->startPtr, this->centerPtr, this->depth + 1);
    this->childernPtr[1] = new BinEdge(this->centerPtr, this->endPtr, this->depth + 1);
}
void BinEdge::print()
{   
    printf("_");
    if (this->isLeaf()){
        printf("(%.2f,%.2f,%.2f)->(%.2f,%.2f,%.2f)", this->startPtr->x, this->startPtr->y, this->startPtr->z, this->endPtr->x, this->endPtr->y, this->endPtr->z);
    }
    else{
        if(this->startPtr==nullptr) printf("startPtr is nullptr");
        printf("(%.2f,%.2f,%.2f)->", this->startPtr->x, this->startPtr->y, this->startPtr->z);
        printf("(%.2f,%.2f,%.2f)->", this->centerPtr->x, this->centerPtr->y, this->centerPtr->z);
        printf("(%.2f,%.2f,%.2f)", this->endPtr->x, this->endPtr->y, this->endPtr->z);
    }//endif
    printf("_\n");
};//endFunc

//类静态成员，全部的类成员共享，这是是赋值(copy),会创建新内存
Eigen::Matrix4d OcTreeCell::matA = Eigen::Map<Eigen::Matrix4d, Eigen::RowMajor>(&matA_arr2d[0], 4, 4);
Eigen::Matrix4d OcTreeCell::matB = Eigen::Map<Eigen::Matrix4d, Eigen::RowMajor>(&matB_arr2d[0], 4, 4);//K1.dot(K2) 点乘； K1*K2 矩阵乘法
Eigen::Matrix4d OcTreeCell::matC = Eigen::Map<Eigen::Matrix4d>(&matC_arr2d[0], 4, 4).transpose();//K1.transpose()转置
Eigen::Matrix<double,12,12> OcTreeCell::matMbase = Eigen::Map<Eigen::Matrix<double,12,12>>(&matM_arr2d[0], 12, 12);

OcTreeCell::OcTreeCell(vec3 center, COMPLEX128_t EC, double halfSize, size_t depth, uint64_t mortonCode,  OcTreeCell* parent): center(center), EC(EC), halfSize(halfSize), depth(depth), mortonCode(mortonCode), parent(parent), childrenPtr(NULL), innerEdgePtr(NULL), faceCenterPtr(NULL), faceEdgePtr(NULL) {
    //mortonCode 最好是知道本节点是父节点是第几个子节点,所以最好是生成时由父节点赋值给自己
}
OcTreeCell::OcTreeCell(const std::array<vec3 *, 8> vertexPtr, const std::array<BinEdge*, 12> outerEdgePtr, COMPLEX128_t EC, double halfSize, size_t depth, uint64_t mortonCode, OcTreeCell *parent):EC(EC), halfSize(halfSize), depth(depth), mortonCode(mortonCode), parent(parent), childrenPtr(NULL), vertexPtr(vertexPtr), outerEdgePtr(outerEdgePtr), innerEdgePtr(NULL), faceCenterPtr(NULL), faceEdgePtr(NULL){
    this->center = vec3((vertexPtr[0]->x + vertexPtr[7]->x) / 2,
    (vertexPtr[0]->y + vertexPtr[7]->y) / 2, (vertexPtr[0]->z + vertexPtr[7]->z) / 2);
}; // endFunc

OcTreeCell::OcTreeCell(const std::array<BinEdge*, 12> outerEdgePtr, COMPLEX128_t EC, double halfSize, size_t depth, uint64_t mortonCode, OcTreeCell *parent):EC(EC), halfSize(halfSize), depth(depth), mortonCode(mortonCode), parent(parent), childrenPtr(NULL), outerEdgePtr(outerEdgePtr), innerEdgePtr(NULL), faceCenterPtr(NULL), faceEdgePtr(NULL) {
    this->vertexPtr[0]=outerEdgePtr[0]->startPtr;
    this->vertexPtr[1]=outerEdgePtr[0]->endPtr;
    this->vertexPtr[2]=outerEdgePtr[1]->startPtr;
    this->vertexPtr[3]=outerEdgePtr[1]->endPtr;
    this->vertexPtr[4]=outerEdgePtr[2]->startPtr;
    this->vertexPtr[5]=outerEdgePtr[2]->endPtr;
    this->vertexPtr[6]=outerEdgePtr[3]->startPtr;
    this->vertexPtr[7]=outerEdgePtr[3]->endPtr;
    this->center = vec3((this->vertexPtr[0]->x + this->vertexPtr[7]->x)/2.0,
                        (this->vertexPtr[0]->y + this->vertexPtr[7]->y)/2.0,
                        (this->vertexPtr[0]->z + this->vertexPtr[7]->z)/2.0);
    this->childrenPtr = NULL;
}; // endFunc

OcTreeCell::~OcTreeCell(){
    if (!this->isLeaf()) {
        for (int i = 0; i < 8; ++i) {
            delete this->childrenPtr[i];
        }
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
};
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
        printf("_add:%lld, addPoint:(%.1f,%.1f,%.1f) not in (%.1f~%.1f,%.1f~%.1f,%.1f~%.1f)\n",
        (uint64_t) ptr,
        ptr->x, ptr->y, ptr->z, 
        this->center.x-this->halfSize,this->center.x+this->halfSize,
        this->center.y-this->halfSize,this->center.y+this->halfSize,
        this->center.z-this->halfSize,this->center.z+this->halfSize);
        return false;//不在本节点内
    }//endif
};
// 分割节点 同时满足深度要求
void OcTreeCell::subdivide(const uint64_t maxDepth, const uint64_t minDepth) {
    if (this->depth >= maxDepth) {return;}//已经达到最小单元
    if (!this->isLeaf()) {//本节点已经分割,尝试分割子节点
        for (int i = 0; i < 8; ++i) {
            this->childrenPtr[i]->subdivide(maxDepth, minDepth); //递归分割子节点
        }
        return;
    }else{//没有子节点，分割自己
        double newHalfSize = this->halfSize / 2.0;
        this->childrenPtr = new OcTreeCell*[8]();//new创建子节点
        for (int idx=0; idx<this->outerEdgePtr.size(); idx++) {
            this->outerEdgePtr[idx]->divide();
        }
        
        //检索面中心的点,如果没有则创建，有则指向它，这样就有了12条棱边的中点
        this->faceCenterPtr = new vec3*[6];//6个面，每个面一个点//按顺序的左右前后下上
        this->faceEdgePtr = new BinEdge*[12];//6个面，每个面2条边
        OcTreeCell* neighborCell[6];
        
        this->getNeighborCell(neighborCell, 6);//6个面是withOrder的顺序
        for (int i = 0; i < 6; ++i) {//6个面是withOrder的顺序
            if (neighborCell[i] //不为空，即该面不为边缘，那么必有邻居节点
            && neighborCell[i]->depth==this->depth //深度相同，即邻居节点同级别，可能有面中心
            && neighborCell[i]->faceCenterPtr)
            {
                //如果有邻居且邻居有center, 指向该邻居的 faceCenter
                this->faceCenterPtr[i] = neighborCell[i]->faceCenterPtr[neighBorFaceID[i]];
                this->faceEdgePtr[faceEdgeIndex[2*i]] = neighborCell[i]->faceEdgePtr[faceEdgeNeighborIndex[2*i]];
                this->faceEdgePtr[faceEdgeIndex[2*i+1]] = neighborCell[i]->faceEdgePtr[faceEdgeNeighborIndex[2*i+1]];
            }else{//不是邻居节点，直接指向它的中心点
                this->faceCenterPtr[i] = new vec3(
                    0.5*(this->vertexPtr[faceCenterIndex[2*i]]->x+this->vertexPtr[faceCenterIndex[2*i+1]]->x),
                    0.5*(this->vertexPtr[faceCenterIndex[2*i]]->y+this->vertexPtr[faceCenterIndex[2*i+1]]->y),
                    0.5*(this->vertexPtr[faceCenterIndex[2*i]]->z+this->vertexPtr[faceCenterIndex[2*i+1]]->z) );
                this->faceEdgePtr[faceEdgeIndex[2*i]] = new BinEdge(
                    this->outerEdgePtr[faceEdgeStartIndex[faceEdgeIndex[2*i]]]->centerPtr,
                    this->outerEdgePtr[faceEdgeEndIndex[faceEdgeIndex[2*i]]]->centerPtr,
                    this->faceCenterPtr[i], this->depth);
                this->faceEdgePtr[faceEdgeIndex[2*i+1]] = new BinEdge(
                    this->outerEdgePtr[faceEdgeStartIndex[faceEdgeIndex[2*i+1]]]->centerPtr, 
                    this->outerEdgePtr[faceEdgeEndIndex[faceEdgeIndex[2*i+1]]]->centerPtr, 
                    this->faceCenterPtr[i], this->depth);
                this->faceEdgePtr[faceEdgeIndex[2*i]]->divide();
                this->faceEdgePtr[faceEdgeIndex[2*i+1]]->divide();
            }//endif
        }//endfor
        //创建3条innerEdgePtr,并且细分一次
        this->innerEdgePtr = new BinEdge*[3];//x,y,z轴
        for (int i = 0; i < 3; ++i) {
            this->innerEdgePtr[i] = new BinEdge(this->faceCenterPtr[2*i], this->faceCenterPtr[2*i+1], &this->center, this->depth);
            this->innerEdgePtr[i]->divide();
        }
        //根据所有的边信息，创建子节点
        //装载全部棱边，按顺序，12条 outerEdge, 12条 faceEdge, 3条innerEdgePtr
        std::array<BinEdge*, 54> totalEdgePtr;
        for (int i = 0; i < 12; ++i) {
            totalEdgePtr[2*i] = this->outerEdgePtr[i]->childernPtr[0];
            totalEdgePtr[2*i+1] = this->outerEdgePtr[i]->childernPtr[1];
        }
        
        for (int i = 0; i < 12; ++i) {
            totalEdgePtr[24+2*i] = this->faceEdgePtr[i]->childernPtr[0];
            totalEdgePtr[24+2*i+1] = this->faceEdgePtr[i]->childernPtr[1];
        }
        
        for (int i = 0; i < 3; ++i) {
            totalEdgePtr[48+2*i] = this->innerEdgePtr[i]->childernPtr[0];
            totalEdgePtr[48+2*i+1] = this->innerEdgePtr[i]->childernPtr[1];
        }
        
        //创建子节点
        this->childrenPtr = new OcTreeCell*[8]();//new创建子节点
        std::array<BinEdge*, 12> childrenEdgePtrArr;
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 12; ++j) {
                childrenEdgePtrArr[j] = totalEdgePtr[childEdgeIndex[i][j]];
            }
            this->childrenPtr[i] = new OcTreeCell(childrenEdgePtrArr, this->EC, newHalfSize, this->depth+1, (uint64_t)((this->mortonCode<<3)|i), this);
        }//endfor 生成子节点
        //遍历list，将数据EC分配到子节点中
        if (this->containPointsPtr.size() > 0) {
            for (auto& ptr : this->containPointsPtr) {//输出这个点含有的全部点信息
                this->childrenPtr[this->inWhichChild(ptr)]->addPoint(ptr); //将数据EC分配到子节点中
            }//endfor
        }//if
        this->containPointsPtr.clear(); // 清空当前节点的点列表
        //最小深度检测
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
void OcTreeCell::getNeighborCell(OcTreeCell** neighborNode, size_t Length){
    //获取本节点所有同深度邻居的指针,如果找不到,会返回其父节点，或者空值（本单元在边缘）
    uint64_t neighborMortonCode[6];
    //assign....如果在边缘会返回本单元相同的值
    assignNeighborMortonCode(this->mortonCode,this->depth, neighborMortonCode, withOrder);
    //利用指针从本节点指过去直到其父节点
    for (int i = 0; i < 6; ++i) {
        if (neighborMortonCode[i] == this->mortonCode) {
            //本节点在边缘，没有邻居
            neighborNode[i] =NULL;
            continue;
        }//endif
        //邻居莫顿码不与本节点相同，那必定存在
        //找到公共祖先
        neighborNode[i] = this;//初始化为当前节点
        for (int64_t moveDep = 1; moveDep <= this->depth; ++moveDep){
            if (neighborMortonCode[i] >> (3 * moveDep) == (this->mortonCode >> (3 * moveDep)) ) {
                //移位后相同，说明当前父节点是公共祖先
                neighborNode[i] = neighborNode[i]->parent;
                break;//跳出for
            }else{
                neighborNode[i] = neighborNode[i]->parent;
            }//endif
        }//endfor
        //找到邻居子节点
        uint64_t ancestorDepth = neighborNode[i]->depth;
        for (int64_t curDep = ancestorDepth; curDep < this->depth; ++curDep){
            if (neighborNode[i]->isLeaf()) {
                break;//邻居节点是叶子节点，已经搜索不下去了,跳出for
            }else{
                neighborNode[i] = neighborNode[i]->childrenPtr[neighborMortonCode[i]>>(3*(this->depth-curDep-1)) & 0b111];
            }//endif
        }//endfor
    }//endfor
}//endFunc


Octree::Octree(vec3 center,COMPLEX128_t EC, double halfSize, uint64_t maxDepth, uint64_t minDepth): maxDepth(maxDepth), minDepth(minDepth) {
    //halfSize定义了全区域上是正方形，组装有限元矩阵时候需要拉伸成其他6面体
    //最大深度不要大于2的21次方，因为如果大于21次方，zorder用uint64会溢出
    if (maxDepth > 21) {
        this->maxDepth = 21;
    }else{
        this->maxDepth = maxDepth;
    }
    this->minDepth = minDepth;

    this->minElemSize = 2*halfSize / std::pow(2, maxDepth);
    this->maxElemSize = 2*halfSize / std::pow(2, minDepth);
    this->lenEC1d = 1<<maxDepth;
    this->EC3d = new Point[lenEC1d*lenEC1d*lenEC1d]();
    this->center = center;
    //初始化八个顶点
    for (int idx = 0; idx < 8; ++idx) {
        this->verticesPtr[idx] = new vec3(center.x + halfSize * ((idx & 1) ? 1 : -1), center.y + halfSize * ((idx & 2) ? 1 : -1), center.z + halfSize * ((idx & 4) ? 1 : -1));
    }
    //初始化12条边
    for (int idx = 0; idx < 12; ++idx) {
        this->outerEdgesPtr[idx] =new BinEdge(this->verticesPtr[edgeStartIndex[idx]], this->verticesPtr[edgeEndIndex[idx]], 0ULL);
    }
    this->root = new OcTreeCell(this->verticesPtr, this->outerEdgesPtr, EC, halfSize, 0, (uint64_t) 0, NULL);
    this->root->subdivide(this->maxDepth, this->minDepth);
    printf("Octree initialized");
    for (int idz = 0; idz < lenEC1d; ++idz) {
        for (int idy = 0; idy < lenEC1d; ++idy) {
            for (int idx = 0; idx < lenEC1d; ++idx) {
                this->EC3d[idz*lenEC1d*lenEC1d + idy*lenEC1d + idx] = Point(
                idx*this->minElemSize + this->verticesPtr[0]->x + 0.5*this->minElemSize,
                idy*this->minElemSize  + this->verticesPtr[0]->y + 0.5*this->minElemSize,
                idz*this->minElemSize  + this->verticesPtr[0]->z + 0.5*this->minElemSize, 1e-9, NULL);//zorder(z,y,x)
            }//endfor 1
        }//endfor 2
    }//endfor 3rd
}

Octree::~Octree() {
    delete this->root; delete[] this->EC3d;
    for (int idx = 0; idx < 8; ++idx) {
        delete this->verticesPtr[idx];
    }
    for (int idx = 0; idx < 12; ++idx) {
        delete this->outerEdgesPtr[idx];
    }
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
    assignNeighborMortonCode(node->mortonCode, depth, neighborArr, withoutOrder);
    for (int i = 0; i < 3; ++i) {neighborNodes.push_back(this->getNodeFromMortonCode(neighborArr[i], depth));}
    for (int i = 3; i < 6; ++i) {
        if (neighborArr[i]!=node->mortonCode){
            neighborNodes.push_back(this->getNodeFromMortonCode(neighborArr[i], depth));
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

double distance(vec3 *a, vec3 *b)
{
    return std::sqrt((a->x - b->x) * (a->x - b->x) + (a->y - b->y) * (a->y - b->y) + (a->z - b->z) * (a->z - b->z));
}

int isHexahedral(const std::array<BinEdge *, 12> &outerEdgePtr)
{   //返回-1代表正常
    //返回0-7，表示是第几个顶点对不上
    if(outerEdgePtr[0]->startPtr!=outerEdgePtr[4]->startPtr) return 0;
    if(outerEdgePtr[0]->startPtr!=outerEdgePtr[8]->startPtr) return 1;

    if(outerEdgePtr[0]->endPtr!=outerEdgePtr[6]->startPtr) return 10;
    if(outerEdgePtr[0]->endPtr!=outerEdgePtr[9]->startPtr) return 11;
    if(outerEdgePtr[1]->startPtr!=outerEdgePtr[4]->endPtr)  return 20;
    if(outerEdgePtr[1]->startPtr!=outerEdgePtr[10]->startPtr) return 21;
    if(outerEdgePtr[1]->endPtr!=outerEdgePtr[6]->endPtr) return 30;
    if(outerEdgePtr[1]->endPtr!=outerEdgePtr[11]->startPtr) return 31;

    if(outerEdgePtr[2]->startPtr!=outerEdgePtr[5]->startPtr) return 40;
    if(outerEdgePtr[2]->startPtr!=outerEdgePtr[8]->endPtr) return 41;
    if(outerEdgePtr[2]->endPtr!=outerEdgePtr[7]->startPtr) return 50;
    if(outerEdgePtr[2]->endPtr!=outerEdgePtr[9]->endPtr) return 51;
    if(outerEdgePtr[3]->startPtr!=outerEdgePtr[5]->endPtr) return 60;
    if(outerEdgePtr[3]->startPtr!=outerEdgePtr[10]->endPtr) return 61;
    if(outerEdgePtr[3]->endPtr!=outerEdgePtr[7]->endPtr) return 70;
    if(outerEdgePtr[3]->endPtr!=outerEdgePtr[11]->endPtr) return 71;
    return -1;
}
