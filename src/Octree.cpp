#include "Octree.h"
Point::Point(double x , double y , double z , COMPLEX128_t metrial , OcTreeCell* nodePtr) : x(x), y(y), z(z), metrial(metrial), nodePtr(nodePtr){};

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
    printf(" ");
    if (this->isLeaf()){
        printf("[ %4.1f, %4.1f, %4.1f ]->[ %4.1f, %4.1f, %4.1f ]", this->startPtr->x, this->startPtr->y, this->startPtr->z, this->endPtr->x, this->endPtr->y, this->endPtr->z);
    }
    else{
        if(this->startPtr==nullptr) printf("startPtr is nullptr");
        printf("[ %4.1f, %4.1f, %4.1f ]->", this->startPtr->x, this->startPtr->y, this->startPtr->z);
        printf("[ %4.1f, %4.1f, %4.1f ]->", this->centerPtr->x, this->centerPtr->y, this->centerPtr->z);
        printf("[ %4.1f, %4.1f, %4.1f ]", this->endPtr->x, this->endPtr->y, this->endPtr->z);
    }//endif
    printf(" \n");
}
bool BinEdge::setVersion(const uint64_t &version)
{
    if(this->indexVersion != version){
        this->indexVersion = version;
        return true;
    }else{
        return false;
    }
}
bool BinEdge::setLeafIndex(const uint64_t &Index, std::list<BinEdge *> &edgePtrList, const uint64_t &indexVersion)
{
    if(this->indexVersion != indexVersion && this->isLeaf()){
        //只对leaf编号，同时用indexVersion来区分版本，避免网格更新后编号混乱
        //同一版本，说明已经编号过了
        this->index = Index;
        edgePtrList.push_back(this);
        this->indexVersion = indexVersion;
        return true;//返回true，说明已经编号成功了
    }else{
        return false;
    }//endif
}

bool BinEdge::setLeafIndex_new(const uint64_t &Index, std::list<BinEdge *> &edgePtrList, const uint64_t &indexVersion, bool shouldPushBack)
{//全局编号时按深度调用这个函数！
    if(this->indexVersion != indexVersion){
        //同时用indexVersion来区分版本，避免网格更新后编号混乱
        //一次把本节点下全部的子节点都编号了
        //同一版本，说明已经编号过了，或者从属于父节点编号过了
        this->index = Index;
        if(shouldPushBack) edgePtrList.push_back(this);
        this->indexVersion = indexVersion;
        if(!this->isLeaf()){//如果有子节点，把本节点的index和版本也赋值给子节点
            this->childernPtr[0]->setLeafIndex_new(Index, edgePtrList, indexVersion, false);
            this->childernPtr[1]->setLeafIndex_new(Index, edgePtrList, indexVersion, false);
        }
        return true;//返回true，说明已经编号成功了
    }else{
        //如果是父节点调用后在以shouldPushBack=true调用到这里
        //会因为版本相同而直接返回
        return false;
    }//endif
}

void BinEdge::getFieldCoeff(std::vector<double> &coeffs, std::vector<BinEdge *> &edgePtrs, double scale)
{
    if(this->isLeaf()){
        coeffs.push_back(scale*1.0);
        edgePtrs.push_back(this);
    }else{
        this->childernPtr[0]->getFieldCoeff(coeffs, edgePtrs, 0.5*scale);
        this->childernPtr[1]->getFieldCoeff(coeffs, edgePtrs, 0.5*scale);
    }
}

uint64_t BinEdge::getLeafNum(){
    if(this->isLeaf()){
        return 1;
    }else{
        return this->childernPtr[0]->getLeafNum()+this->childernPtr[1]->getLeafNum();
    }
}

void BinEdge::getLeafIndex(std::vector<uint64_t> &leafIndexList)
{
    if(this->isLeaf()){
        leafIndexList.push_back(this->index);
    }else{
        this->childernPtr[0]->getLeafIndex(leafIndexList);
        this->childernPtr[1]->getLeafIndex(leafIndexList);
    }
}

int64_t BinEdge::getDirection()
{
    if (this->startPtr->x < this->endPtr->x) return 0;
    if (this->startPtr->y < this->endPtr->y) return 1;
    if (this->startPtr->z < this->endPtr->z) return 2;
    return -1;
}

double BinEdge::getLength()
{
    return sqrt(pow(this->startPtr->x - this->endPtr->x, 2) + pow(this->startPtr->y - this->endPtr->y, 2) + pow(this->startPtr->z - this->endPtr->z, 2));
}

//类静态成员，全部的类成员共享，这是是赋值(copy),会创建新内存
Eigen::Matrix4d OcTreeCell::matA = Eigen::Map<Eigen::Matrix4d, Eigen::RowMajor>(&matA_arr2d[0], 4, 4);
Eigen::Matrix4d OcTreeCell::matB = Eigen::Map<Eigen::Matrix4d, Eigen::RowMajor>(&matB_arr2d[0], 4, 4);//K1.dot(K2) 点乘； K1*K2 矩阵乘法
Eigen::Matrix4d OcTreeCell::matC = Eigen::Map<Eigen::Matrix4d>(&matC_arr2d[0], 4, 4).transpose();//K1.transpose()转置
Eigen::Matrix<double,12,12> OcTreeCell::matMbase = Eigen::Map<Eigen::Matrix<double,12,12>>(&matM_arr2d[0], 12, 12);
const int OcTreeCell::xi[12] = {0,0,0,0, -1,-1,1,1, -1,1,-1,1};
const int OcTreeCell::eta[12] ={-1,1,-1,1, 0,0,0,0, -1,-1,1,1};
const int OcTreeCell::zeta[12] ={-1,-1,1,1, -1,1,-1,1, 0,0,0,0};

OcTreeCell::OcTreeCell(vec3 center, COMPLEX128_t metrial, vec3 halfSize, size_t depth, uint64_t mortonCode,  OcTreeCell* parent): center(center), metrial(metrial), halfSize(halfSize), depth(depth), mortonCode(mortonCode), parent(parent), childrenPtr(NULL), innerEdgePtr(NULL), faceCenterPtr(NULL), faceEdgePtr(NULL) {
    //mortonCode 最好是知道本节点是父节点是第几个子节点,所以最好是生成时由父节点赋值给自己
}
OcTreeCell::OcTreeCell(const std::array<vec3 *, 8> vertexPtr, const std::array<BinEdge*, 12> outerEdgePtr, COMPLEX128_t metrial, vec3 halfSize, size_t depth, uint64_t mortonCode, OcTreeCell *parent):metrial(metrial), halfSize(halfSize), depth(depth), mortonCode(mortonCode), parent(parent), childrenPtr(NULL), vertexPtr(vertexPtr), outerEdgePtr(outerEdgePtr), innerEdgePtr(NULL), faceCenterPtr(NULL), faceEdgePtr(NULL){
    this->center = vec3((vertexPtr[0]->x + vertexPtr[7]->x) / 2,
    (vertexPtr[0]->y + vertexPtr[7]->y) / 2, (vertexPtr[0]->z + vertexPtr[7]->z) / 2);
}; // endFunc

OcTreeCell::OcTreeCell(const std::array<BinEdge*, 12> outerEdgePtr, COMPLEX128_t metrial, vec3 halfSize, size_t depth, uint64_t mortonCode, OcTreeCell *parent):metrial(metrial), halfSize(halfSize), depth(depth), mortonCode(mortonCode), parent(parent), childrenPtr(NULL), outerEdgePtr(outerEdgePtr), innerEdgePtr(NULL), faceCenterPtr(NULL), faceEdgePtr(NULL) {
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
    return std::abs(ptr->x - this->center.x) <= this->halfSize.x && std::abs(ptr->y - this->center.y) <= this->halfSize.y && std::abs(ptr->z - this->center.z) <= this->halfSize.z;
}
bool OcTreeCell::contains(double *inLocPtr, uint64_t locLen)
{
    // 判断点是否在节点内
    return std::abs(inLocPtr[0] - this->center.x) <= this->halfSize.x && std::abs(inLocPtr[1] - this->center.y) <= this->halfSize.y && std::abs(inLocPtr[2] - this->center.z) <= this->halfSize.z;
};
int OcTreeCell::inWhichChild(const Point* ptr) {
    // 查找点属于哪个子节点
    int boolx = (ptr->x >= this->center.x) ? 1 : 0;
    int booly = (ptr->y >= this->center.y) ? 1 : 0;
    int boolz = (ptr->z >= this->center.z) ? 1 : 0;
    return (boolz<<2) | (booly<<1) | boolx;
}
int OcTreeCell::inWhichChild(double *inLocPtr, uint64_t locLen)
{
    int boolx = (inLocPtr[0] >= this->center.x) ? 1 : 0;
    int booly = (inLocPtr[1] >= this->center.y) ? 1 : 0;
    int boolz = (inLocPtr[2] >= this->center.z) ? 1 : 0;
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
        this->center.x-this->halfSize.x,this->center.x+this->halfSize.x,
        this->center.y-this->halfSize.y,this->center.y+this->halfSize.y,
        this->center.z-this->halfSize.z,this->center.z+this->halfSize.z);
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
        vec3 newHalfSize(this->halfSize.x/2.0, this->halfSize.y/2.0, this->halfSize.z/2.0);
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
            this->childrenPtr[i] = new OcTreeCell(childrenEdgePtrArr, this->metrial, newHalfSize, this->depth+1, (uint64_t)((this->mortonCode<<3)|i), this);
        }//endfor 生成子节点
        //遍历list，将数据metrial分配到子节点中
        if (this->containPointsPtr.size() > 0) {
            for (auto& ptr : this->containPointsPtr) {//输出这个点含有的全部点信息
                this->childrenPtr[this->inWhichChild(ptr)]->addPoint(ptr); //将数据metrial分配到子节点中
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
    //检查本节点是否只含有相同的metrial,若有不同metrial则分割
    //本节点所有点都相同(各个子节点内部相同)，不需要分割
    if (!this->isLeaf()) {//有子节点，检查子节点是否全部相同
        for (int i = 0; i < 8; ++i) {
            this->childrenPtr[i]->divideByECCheck(ECtolerance, maxDepth, minDepth);
        }//endfor
    }else{//本节点没有子节点，检查本节点是否只含有相同的metrial
        if (this->containPointsPtr.size() <= 1) {return;}
        COMPLEX128_t metrial = this->containPointsPtr.front()->metrial;
        for (auto& ptr : this->containPointsPtr) {
            if (std::abs(metrial - ptr->metrial) > ECtolerance) {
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
}
void OcTreeCell::setMetrialWithFunc(std::function<COMPLEX128_t(double, double, double)> metrialFunc)
{
    if (this->isLeaf()) {
        this->metrial = metrialFunc(this->center.x, this->center.y, this->center.z);
    }else{
        for (int i = 0; i < 8; ++i) {
            this->childrenPtr[i]->setMetrialWithFunc(metrialFunc);
        }//endfor
    }//endif
}

void OcTreeCell::divideWithMetralFunc(uint64_t &MaxDepth, uint64_t &innerDepth, uint64_t &minDepth, COMPLEX128_t metrial,double *inRangePtr, uint64_t rangeLen, std::function<double(double, double, double)> lenToOuterFace)
{
    // lenToOuterFace 调用返回值小于0即该点位于内部，大于0即该点位于外部
    //objRangePtr 为物体范围数组[xmin,xmax,ymin,ymax,zmin,zmax]，
    //len为长度，用一个六面体包围该物体,输入
    //什么情况下需要剖分：八个子节点有在内部也有在外部的
    //判断inRangePtr指定的区域和本单元是否相交，不相交直接跳过对本单元的处理
    // if(this->depth >= MaxDepth) return;//若本单元深度已经达到最大深度且8个节点全处于内部，则不再细分直接返回
    if(!this->isLeaf()){//如果不是叶子，处理子节点，然后返回
        for (int i = 0; i < 8; ++i) {
            this->childrenPtr[i]->divideWithMetralFunc(MaxDepth,innerDepth, minDepth, metrial, inRangePtr, rangeLen, lenToOuterFace);
        }//endfor
        return;//本单元已经细分，直接返回
    }//endif
    //本单元是叶子，需要判断是否需要细分
    if(inRangePtr[0] > this->center.x + this->halfSize.x || inRangePtr[1] < this->center.x - this->halfSize.x ||
    inRangePtr[2] > this->center.y + this->halfSize.y || inRangePtr[3] < this->center.y - this->halfSize.y || inRangePtr[4] > this->center.z + this->halfSize.z || inRangePtr[5] < this->center.z - this->halfSize.z){
        return;
    }else{
        //可能相交，该区域至少一个角点在本单元内部，最多就是全部在单元内部
        if(this->depth >= MaxDepth && lenToOuterFace(this->center.x, this->center.y, this->center.z) < 0.0){
            this->metrial = metrial;
            return;
        }else{
            //不细分的条件，本单元8个子节点完全处于内部； 
            //部分处于内部，则细分以细化边界，若全部处于外部，则细分以找到边界
            //如果已经达到最大深度，直接判断是否赋值
            bool isInside[8];
            bool shouldDivide = false; 
            for (int i = 0; i < 8; ++i) {
                isInside[i] = lenToOuterFace(this->center.x + this->halfSize.x * ((i & 1) ? 1 : -1),this->center.y + this->halfSize.y * ((i & 2) ? 1 : -1),this->center.z + this->halfSize.z * ((i & 4) ? 1 : -1)) < 0.0;
                //只要有一个子节点不在内部，则需要细分
                if(!isInside[i]) shouldDivide = true; 
            }//endfor
            if(shouldDivide && this->depth < MaxDepth){//需要细分
                this->subdivide(MaxDepth, minDepth);
                for (int i = 0; i < 8; ++i) {
                    this->childrenPtr[i]->divideWithMetralFunc(MaxDepth,innerDepth, minDepth, metrial, inRangePtr, rangeLen, lenToOuterFace);
                }//endfor
            }else{//不需要细分
                //本单元的8个子节点都在内部，直接赋值
                this->metrial = metrial;
                this->subdivide(MaxDepth, innerDepth);//(内部细分到指定深度？)
            }//endif
        }
    }//endif
}
void OcTreeCell::subdivideWithDepthConstraint(uint64_t &maxDepth, uint64_t &minDepth,
std::function<double(double, double, double)> depthOfLoc)
{
    if(this->isLeaf()){
        if(this->depth<maxDepth){
            uint64_t NodeDepth = (uint64_t) floor(depthOfLoc(this->center.x, this->center.y, this->center.z));
            bool subdivide = false;
            if(NodeDepth> this->depth){
                subdivide = true;
            }else{//若中心不满足细化条件，检查8个顶点处是否深度更大，若是则细化本单元
                for (int i = 0; i < 8; ++i) {
                    NodeDepth = (uint64_t) floor(depthOfLoc(this->center.x + this->halfSize.x * ((i & 1) ? 1 : -1), this->center.y + this->halfSize.y * ((i & 2) ? 1 : -1), this->center.z + this->halfSize.z * ((i & 4) ? 1 : -1)));
                    if (NodeDepth > this->depth) break;//endif
                }//endfor
            }//endif
            if(subdivide){//处理细化并递归调用子节点
                this->subdivide(maxDepth, minDepth);
                for (int i = 0; i < 8; ++i) {
                    this->childrenPtr[i]->subdivideWithDepthConstraint(maxDepth, minDepth, depthOfLoc);
                }//endfor
            }//endif
        }//endif
    }else{
        for (int i = 0; i < 8; ++i) {
            this->childrenPtr[i]->subdivideWithDepthConstraint(maxDepth, minDepth, depthOfLoc);
        }//endfor
    }//endif
}
// endfunc

void OcTreeCell::getTransFromMat(Eigen::SparseMatrix<double> &modifiedMat, std::vector<BinEdge *> &totalEdgesPtr)
{
    // // 检测邻接单元以及其状态
    // assert(totalEdgesPtr.size()==0);
    // OcTreeCell* neighborCell[6];
    // this->getNeighborCell(neighborCell, 6);
    // bool isAddedFace[6]; //本单元是否添加过面中心,记载了6个面是否有增加面棱边
    // std::array<BinEdge*, 12> addEdgesPtr;
    // int addedCount=0;
    // //检查面上是否有棱边
    // //因为只有叶子节点会调用这个函数，所以本单元必定不含有面中心，
    // //但是邻居可能进行了细分导致面上有棱边
    // for (int i = 0; i < 6; ++i) {
    //     if (neighborCell[i] //不为空，即该面不为边缘，那么必有邻居节点
    //         && neighborCell[i]->depth==this->depth //深度相同，即邻居节点同级别，可能有面中心
    //         && neighborCell[i]->faceCenterPtr){
    //         isAddedFace[i]=true;
    //         addEdgesPtr[faceEdgeIndex[2*i]] = neighborCell[i]->faceEdgePtr[faceEdgeNeighborIndex[2*i]];
    //         addEdgesPtr[faceEdgeIndex[2*i+1]] = neighborCell[i]->faceEdgePtr[faceEdgeNeighborIndex[2*i+1]];
    //         addedCount+=2;
    //     }else{
    //         isAddedFace[i]=false;
    //         addEdgesPtr[faceEdgeIndex[2*i]] = nullptr;
    //         addEdgesPtr[faceEdgeIndex[2*i+1]] = nullptr;
    //     }
    // }
    // int addEdgeIndex[12];
    // Eigen::SparseMatrix<double> matF;
    // matF.resize(12, 12+addedCount);
    // addedCount=0;
    // for(int idx=0; idx<12; idx++){
    //     if (addEdgesPtr[idx]){
    //         addEdgeIndex[idx]=addedCount;
    //         addedCount++;
    //     }else{
    //         addEdgeIndex[idx]=-1;
    //     }
    // }//endfor
    // //根据标记的棱边，计算变换矩阵F
    // for(int idx=0;idx<12;idx++){
    //     switch(
    //         (((int) isAddedFace[transFlag[idx][1]])<<1) | (int) isAddedFace[transFlag[idx][0]]
    //         ){
    //     case 0:
    //         matF.coeffRef(idx, idx)=1;
    //         break;
    //     case 1://仅标记的第一条边变换
    //         matF.coeffRef(idx, cellBorEdge[idx][0]) = -1;
    //         matF.coeffRef(idx, 12+addEdgeIndex[addEdgeOfEi[idx][0]]) = 2;
    //         break;
    //     case 2://仅标记的第2条边变换
    //         matF.coeffRef(idx, cellBorEdge[idx][1]) = -1;
    //         matF.coeffRef(idx, 12+addEdgeIndex[addEdgeOfEi[idx][1]]) = 2;
    //         break;
    //     case 3:
    //         matF.coeffRef(idx, cellBorEdge[idx][0]) = -0.5;
    //         matF.coeffRef(idx, 12+addEdgeIndex[addEdgeOfEi[idx][0]]) = 1;
    //         matF.coeffRef(idx, cellBorEdge[idx][1]) = -0.5;
    //         matF.coeffRef(idx, 12+addEdgeIndex[addEdgeOfEi[idx][1]]) = 1;
    //         break;
    //     }//endswitch
    // }//endfor
        // 检测邻接单元以及其状态
    assert(totalEdgesPtr.size()==0);
    OcTreeCell* neighborCell[6];
    this->getNeighborCell(neighborCell, 6);
    bool isAddedFace[6]; //本单元是否添加过面中心,记载了6个面是否有增加面棱边
    //每个单元12条边，如果棱边是悬挂边，则取面上两条边的平均值
    //检查6个面，哪个面的邻居是比本单元更大的单元
    
    bool isBiggerCell[6];//6个面
    uint64_t selfChildID = this->mortonCode & 0b111;
    //不为空，即该面不为边缘，那么必有邻居节点
    //深度更小,说明邻居节点比本单元大
    for (int i = 0; i < 6; ++i) {
        if (neighborCell[i] && neighborCell[i]->depth<this->depth ){
            isBiggerCell[i]=true;
        }else{
            isBiggerCell[i]=false;
        }
    }
    //对应的面，自己的childID*2, 对应的同胞棱边，对应的邻居棱边
    static const int transFlag120[12][10] = {
        {BOTTOM, 2, 3, 1, 2, FRONT, 4, 5, 2, 1},
        {BOTTOM, 0, 1, 0, 3, BACK, 6, 7, 3, 0},
        {FRONT, 0, 1, 0, 3, TOP, 6, 7, 3, 0},
        {BACK, 2, 3, 1, 2, TOP, 4, 5, 2, 1},
        {LEFT, 4, 6, 5, 6, BOTTOM, 1, 3, 6, 5},
        {LEFT, 0, 2, 4, 7, TOP, 5, 7, 7, 4},
        {BOTTOM, 0, 2, 4, 7, RIGHT, 5, 7, 7, 4},
        {TOP, 4, 6, 5, 6, RIGHT, 1, 3, 6, 5},
        {FRONT, 1, 5, 9, 10, LEFT, 2, 6, 10, 9},
        {FRONT, 0, 4, 8, 11, RIGHT, 3, 7, 11, 8},
        {LEFT, 0, 4, 8, 11, BACK, 3, 7, 11, 8},
        {RIGHT, 1, 5, 9, 10, BACK, 2, 6, 10, 9}
        }; // 记载了12条棱边各自相关的面
    Eigen::SparseMatrix<double> matF;
    matF.resize(12, 12);
    matF.setZero();
    std::vector<BinEdge *> edgeForMatF;
    edgeForMatF.reserve(12);
    int edgeChild;
    for (int i = 0; i < 12; ++i) {
        if(isBiggerCell[transFlag120[i][0]] && (selfChildID==transFlag120[i][1] || selfChildID==transFlag120[i][2])
        )
        {//第一个面
            edgeChild = (int)(selfChildID==transFlag120[i][2]);
            edgeForMatF.push_back(neighborCell[transFlag120[i][0]]->outerEdgePtr[transFlag120[i][4]]->childernPtr[edgeChild]);
            matF.coeffRef(i, transFlag120[i][3]) += 0.5;
            matF.coeffRef(i, i) += 0.5;
            // this->outerEdgePtr[i]->index = neighborCell[transFlag120[i][0]]->outerEdgePtr[transFlag120[i][4]]->index;
        }else if(isBiggerCell[transFlag120[i][5]] && (selfChildID==transFlag120[i][6] || selfChildID==transFlag120[i][7]))
        {//第2个面
            edgeChild = (int)(selfChildID==transFlag120[i][7]);
            edgeForMatF.push_back(neighborCell[transFlag120[i][5]]->outerEdgePtr[transFlag120[i][9]]->childernPtr[edgeChild]);
            matF.coeffRef(i, transFlag120[i][8]) += 0.5;
            matF.coeffRef(i, i) += 0.5;
            // this->outerEdgePtr[i]->index = neighborCell[transFlag120[i][5]]->outerEdgePtr[transFlag120[i][9]]->index;
        }else{//不需要变换
            edgeForMatF.push_back(this->outerEdgePtr[i]);
            matF.coeffRef(i, i) += 1;
        }//endif
    }//endfor
    matF.makeCompressed();    
    //统计细分后棱边总数
    int addedCount=0;
    for(int idx=0; idx<12; ++idx){
        addedCount += edgeForMatF[idx]->getLeafNum();
    }
    Eigen::SparseMatrix<double> matT;
    matT.resize(matF.cols(), addedCount);
    std::vector<double> coeffs;
    int colCount =0;
    int coeffLen =0;
    for(int idx=0; idx<matF.cols(); ++idx){
        if(idx<12){
            edgeForMatF[idx]->getFieldCoeff(coeffs, totalEdgesPtr, 1.0);
        }
        coeffLen = coeffs.size();
        for(int idCol=0;idCol<coeffLen;idCol++){
            matT.coeffRef(idx, colCount+idCol)=coeffs[idCol];
        }
        colCount+=coeffs.size();
        coeffs.clear();
    }//endFor
    modifiedMat.resize(matF.rows(), matT.cols());
    modifiedMat = matF*matT;
    modifiedMat.makeCompressed();
}
void OcTreeCell::getTransFromMat_new(Eigen::SparseMatrix<double> &modifiedMat, std::vector<BinEdge *> &totalEdgesPtr)
{
        // 检测邻接单元以及其状态
    assert(totalEdgesPtr.size()==0);
    OcTreeCell* neighborCell[6];
    this->getNeighborCell(neighborCell, 6);
    bool isAddedFace[6]; //本单元是否添加过面中心,记载了6个面是否有增加面棱边
    std::array<BinEdge*, 12> addEdgesPtr;
    int addedCount=0;
    //每个单元12条边，如果棱边是悬挂边，则取面上两条边的平均值
    //检查6个面，哪个面的邻居是比本单元更大的单元
    
    bool isBiggerCell[6];//6个面
    uint64_t selfChildID = this->mortonCode & 0b111;
    //不为空，即该面不为边缘，那么必有邻居节点
    //深度更小,说明邻居节点比本单元大
    for (int i = 0; i < 6; ++i) {
        if (neighborCell[i] && neighborCell[i]->depth<this->depth ){
            isBiggerCell[i]=true;
        }else{
            isBiggerCell[i]=false;
        }
    }
    //对应的面，自己的childID*2, 对应的同胞棱边，对应的邻居棱边
    static const int transFlag120[12][10] = {
        {BOTTOM, 2, 3, 1, 2, FRONT, 4, 5, 2, 1},
        {BOTTOM, 0, 1, 0, 3, BACK, 6, 7, 3, 0},
        {FRONT, 0, 1, 0, 3, TOP, 6, 7, 3, 0},
        {BACK, 2, 3, 1, 2, TOP, 4, 5, 2, 1},
        {LEFT, 4, 6, 5, 6, BOTTOM, 1, 3, 6, 5},
        {LEFT, 0, 2, 4, 7, TOP, 5, 7, 7, 4},
        {BOTTOM, 0, 2, 4, 7, RIGHT, 5, 7, 7, 4},
        {TOP, 4, 6, 5, 6, RIGHT, 1, 3, 6, 5},
        {FRONT, 1, 5, 9, 10, LEFT, 2, 6, 10, 9},
        {FRONT, 0, 4, 8, 11, RIGHT, 3, 7, 11, 8},
        {LEFT, 0, 4, 8, 11, BACK, 3, 7, 11, 8},
        {RIGHT, 1, 5, 9, 10, BACK, 2, 6, 10, 9}
        }; // 记载了12条棱边各自相关的面
    modifiedMat.resize(12, 12);
    modifiedMat.setZero();
    for (int i = 0; i < 12; ++i) {
        if(isBiggerCell[transFlag120[i][0]] && (selfChildID==transFlag120[i][1] || selfChildID==transFlag120[i][2])
        )
        {//第一个面
            totalEdgesPtr.push_back(neighborCell[transFlag120[i][0]]->outerEdgePtr[transFlag120[i][4]]);
            modifiedMat.coeffRef(i, transFlag120[i][3]) += 0.5;
            modifiedMat.coeffRef(i, i) += 0.5;
            // this->outerEdgePtr[i]->index = neighborCell[transFlag120[i][0]]->outerEdgePtr[transFlag120[i][4]]->index;
        }else if(isBiggerCell[transFlag120[i][5]] && (selfChildID==transFlag120[i][6] || selfChildID==transFlag120[i][7]))
        {//第2个面
            // assert(neighborCell[transFlag120[i][5]]!=nullptr);
            totalEdgesPtr.push_back(neighborCell[transFlag120[i][5]]->outerEdgePtr[transFlag120[i][9]]);
            modifiedMat.coeffRef(i, transFlag120[i][8]) += 0.5;
            modifiedMat.coeffRef(i, i) += 0.5;
            // this->outerEdgePtr[i]->index = neighborCell[transFlag120[i][5]]->outerEdgePtr[transFlag120[i][9]]->index;
        }else{//不需要变换
            totalEdgesPtr.push_back(this->outerEdgePtr[i]);
            modifiedMat.coeffRef(i, i) += 1;
        }//endif
    }//endfor
    modifiedMat.makeCompressed();
}
void OcTreeCell::locateCell(double *inLocPtr, uint64_t locLen, OcTreeCell *&outCellPtr)
{
    if(this->contains(inLocPtr, locLen)){
        if(this->isLeaf()){
            outCellPtr = this;
            return;
        }else{
            this->childrenPtr[this->inWhichChild(inLocPtr, locLen)]->locateCell(inLocPtr, locLen, outCellPtr);
            return;
        }//endif
    }else{
        outCellPtr = nullptr;
        return;
    }//endif
}// endFunc
void OcTreeCell::getNaturalCoord(double *inLocPtr, double *outLocNaturalPtr)
{
    outLocNaturalPtr[0] = (inLocPtr[0]-this->center.x)/this->halfSize.x;
    outLocNaturalPtr[1] = (inLocPtr[1]-this->center.y)/this->halfSize.y;
    outLocNaturalPtr[2] = (inLocPtr[2]-this->center.z)/this->halfSize.z;
}

void OcTreeCell::baseFunc(double *inLocPtr, double *outVecFunsPtr)
{//inLocPtr size3, outArray, size 12*3
    double xi  = inLocPtr[0];
    double eta = inLocPtr[1];
    double zeta = inLocPtr[2];
    //self.edges[edgeID].ptA.y,选取对应棱边某一点的对应坐标，整个棱边该坐标值相等
    double naturalCoord[3];
    for (int edgeID=0;edgeID<=4-1;edgeID++){
        naturalCoord[0]=OcTreeCell::xi[edgeID];
        naturalCoord[1]=OcTreeCell::eta[edgeID];
        naturalCoord[2]=OcTreeCell::zeta[edgeID];
        outVecFunsPtr[edgeID*3+0] = 1.0/4.0*(1+ naturalCoord[1]*eta)*(1+naturalCoord[2]*zeta);
        outVecFunsPtr[edgeID*3+1] = 0;
        outVecFunsPtr[edgeID*3+2] = 0;
    }
    for (int edgeID=4;edgeID<=8-1;edgeID++){
        naturalCoord[0]=OcTreeCell::xi[edgeID];
        naturalCoord[1]=OcTreeCell::eta[edgeID];
        naturalCoord[2]=OcTreeCell::zeta[edgeID];
        outVecFunsPtr[edgeID*3+0] = 0;
        outVecFunsPtr[edgeID*3+1] = 1.0/4.0*(1+naturalCoord[0]*xi)*(1+naturalCoord[2]*zeta);
        outVecFunsPtr[edgeID*3+2] = 0;
    }
    for (int edgeID=8;edgeID<=12-1;edgeID++){
        naturalCoord[0]=OcTreeCell::xi[edgeID];
        naturalCoord[1]=OcTreeCell::eta[edgeID];
        naturalCoord[2]=OcTreeCell::zeta[edgeID];
        outVecFunsPtr[edgeID*3+0] = 0;
        outVecFunsPtr[edgeID*3+1] = 0;
        outVecFunsPtr[edgeID*3+2] = 1.0/4.0*(1+naturalCoord[0]*xi)*(1+naturalCoord[1]*eta);
    }
}

void OcTreeCell::baseFunc_curl(double *inLocPtr, double *outVecFunsPtr)
{
    double xi  = inLocPtr[0];
    double eta = inLocPtr[1];
    double zeta = inLocPtr[2];
    double lx = this->halfSize.x*2.0;
    double ly = this->halfSize.y*2.0;
    double lz = this->halfSize.z*2.0;
    double naturalCoord[3];
    for (int edgeID=0;edgeID<=4-1;edgeID++){
        naturalCoord[0]=OcTreeCell::xi[edgeID];
        naturalCoord[1]=OcTreeCell::eta[edgeID];
        naturalCoord[2]=OcTreeCell::zeta[edgeID];
        double vec0[] = {0.125*0.0,
                        0.125*2.0/ly*(naturalCoord[1]+ naturalCoord[1]*naturalCoord[2]*zeta),    
                        0.125*2.0/lz*(naturalCoord[2]+ naturalCoord[1]*naturalCoord[2]*eta)};
        double vec1[] = {2.0/lx, 0.0, 0.0};
        outVecFunsPtr[edgeID*3+0] = vec0[1]*vec1[2]-vec0[2]*vec1[1];
        outVecFunsPtr[edgeID*3+1] = vec0[2]*vec1[0]-vec0[0]*vec1[2];
        outVecFunsPtr[edgeID*3+2] = vec0[0]*vec1[1]-vec0[1]*vec1[0];
    }
    for (int edgeID=4;edgeID<=8-1;edgeID++){
        naturalCoord[0]=OcTreeCell::xi[edgeID];
        naturalCoord[1]=OcTreeCell::eta[edgeID];
        naturalCoord[2]=OcTreeCell::zeta[edgeID];
        double vec0[] = {0.125*2.0/lx*(naturalCoord[0]+ naturalCoord[0]*naturalCoord[2]*zeta),
                        0.125*0.0,
                        0.125*2.0/lz*(naturalCoord[2]+ naturalCoord[0]*naturalCoord[2]*xi)};
        double vec1[] = {0.0, 2.0/ly, 0.0};
        outVecFunsPtr[edgeID*3+0] = vec0[1]*vec1[2]-vec0[2]*vec1[1];
        outVecFunsPtr[edgeID*3+1] = vec0[2]*vec1[0]-vec0[0]*vec1[2];
        outVecFunsPtr[edgeID*3+2] = vec0[0]*vec1[1]-vec0[1]*vec1[0];
    }
    for (int edgeID=8;edgeID<=12-1;edgeID++){
        naturalCoord[0]=OcTreeCell::xi[edgeID];
        naturalCoord[1]=OcTreeCell::eta[edgeID];
        naturalCoord[2]=OcTreeCell::zeta[edgeID];
        double vec0[] = {0.125*2.0/lx*(naturalCoord[0]+ naturalCoord[0]*naturalCoord[1]*eta),
                        0.125*2.0/ly*(naturalCoord[1]+ naturalCoord[0]*naturalCoord[1]*xi),
                        0.125*0.0};
        double vec1[] = {0.0, 0.0, 2.0/lz};
        outVecFunsPtr[edgeID*3+0] = vec0[1]*vec1[2]-vec0[2]*vec1[1];
        outVecFunsPtr[edgeID*3+1] = vec0[2]*vec1[0]-vec0[0]*vec1[2];
        outVecFunsPtr[edgeID*3+2] = vec0[0]*vec1[1]-vec0[1]*vec1[0];
    }
}

Octree::Octree(vec3 center,COMPLEX128_t metrial, vec3 halfSize, uint64_t maxDepth, uint64_t minDepth): maxDepth(maxDepth), minDepth(minDepth) {
    //halfSize定义了全区域上是正方形，组装有限元矩阵时候需要拉伸成其他6面体
    //最大深度不要大于2的21次方，因为如果大于21次方，zorder用uint64会溢出
    if (maxDepth > 21) {
        this->maxDepth = 21;
    }else{
        this->maxDepth = maxDepth;
    }
    this->totalEdgesPtr = nullptr;
    this->edgeIndexVersion = 0;
    this->minDepth = minDepth;
    this->halfSize = halfSize;
    printf("halfSize: %.4f, %.4f, %.4f\n", this->halfSize.x, this->halfSize.y, this->halfSize.z);
    this->center = center;
    //初始化八个顶点
    for (int idx = 0; idx < 8; ++idx) {
        this->verticesPtr[idx] = new vec3(center.x + halfSize.x * ((idx & 1) ? 1 : -1), center.y + halfSize.y * ((idx & 2) ? 1 : -1), center.z + halfSize.z * ((idx & 4) ? 1 : -1));
    }
    //初始化12条边
    for (int idx = 0; idx < 12; ++idx) {
        this->outerEdgesPtr[idx] =new BinEdge(this->verticesPtr[edgeStartIndex[idx]], this->verticesPtr[edgeEndIndex[idx]], 0ULL);
    }
    this->root = new OcTreeCell(this->verticesPtr, this->outerEdgesPtr, metrial, this->halfSize, 0, (uint64_t) 0, NULL);
    this->root->subdivide(this->maxDepth, this->minDepth);
    //初始化刚度矩阵序列
    this->matK_depth.resize(this->maxDepth+1);
    this->matM_depth.resize(this->maxDepth+1);
    double lx,ly,lz;
    for (int idx = 0; idx < this->maxDepth+1; ++idx) {
        lx = 2*this->halfSize.x / std::pow(2, idx);
        ly = 2*this->halfSize.y / std::pow(2, idx);
        lz = 2*this->halfSize.z / std::pow(2, idx);
        this->matK_depth[idx] << OcTreeCell::matA/(lz*lz)+OcTreeCell::matB/(ly*ly),
                                OcTreeCell::matC.transpose()/(ly*lx),
                                OcTreeCell::matC/(lz*lx),
                                OcTreeCell::matC/(ly*lx),
                                OcTreeCell::matA/(lx*lx)+OcTreeCell::matB/(lz*lz),
                                OcTreeCell::matC.transpose()/(lz*ly),
                                OcTreeCell::matC.transpose()/(lx*lz),
                                OcTreeCell::matC/(ly*lz),
                                OcTreeCell::matA/(ly*lz)+OcTreeCell::matB/(lx*lx);
        this->matK_depth[idx] *= (lx*ly*lz)/6;
        this->matM_depth[idx] = OcTreeCell::matMbase*(lx*ly*lz)/36;
    }//endfor
}

Octree::~Octree() {
    delete this->root;
    for (int idx = 0; idx < 8; ++idx) {
        delete this->verticesPtr[idx];
    }
    for (int idx = 0; idx < 12; ++idx) {
        delete this->outerEdgesPtr[idx];
    }
}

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
void Octree::setMetrialWithFunc(std::function<COMPLEX128_t(double, double, double)> metrialFunc){
    this->root->setMetrialWithFunc(metrialFunc);
}
void Octree::addExtraPoint(Point p) {//额外的数据加入八叉树
    if(this->root->contains(&p)){
        this->addedPointVec.push_back(p);
        this->root->addPoint(&this->addedPointVec.back());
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
}
void Octree::subdivideWithMetralFunc(uint64_t MaxDepth,uint64_t innerDepth, COMPLEX128_t metrial, double *inRangePtr, uint64_t rangeLen, std::function<double(double, double, double)> lenToOuterFace)
{
    MaxDepth = MaxDepth <= this->maxDepth ? MaxDepth:this->maxDepth;
    this->root->divideWithMetralFunc(MaxDepth, innerDepth, this->minDepth, metrial, inRangePtr, rangeLen,  lenToOuterFace);
}
void Octree::subdivideWithDepthConstraint(std::function<double(double, double, double)> depthOfLoc)
{
    this->root->subdivideWithDepthConstraint(this->maxDepth, this->minDepth, depthOfLoc);
}
// endFunc

void Octree::saveToFile_csv(std::string filename){
    //把网格的信息输出到csv文件里
    std::vector<uint64_t> leafMortonCode;
    std::vector<OcTreeCell*> leafVec;
    this->root->getLeafNodes(leafMortonCode, leafVec);//装填vector
    //把全部的叶子节点信息输出到csv文件里
    std::ofstream file(filename);
    if (file.is_open()){
        file << "x,y,z,depth,pointsLen,metrial\n";
        for (uint64_t i = 0; i < leafMortonCode.size(); ++i) {//遍历全部叶子节点
            file << leafVec[i]->center.x << ", " << leafVec[i]->center.y << ", " << leafVec[i]->center.z << ", " << leafVec[i]->depth <<", "<<leafVec[i]->containPointsPtr.size() <<", " << leafVec[i]->metrial.real()<< "\n";
        }//endFor
        file.close();
    }
}
void Octree::updateTotalLeafEdgeIndex()
{
    if(this->totalLeafCellPtr.size()!=0){
        this->totalLeafCellMortonCode.clear();
        this->totalLeafCellPtr.clear();
    }//endif 如果已经有，说明编码过，重新来，清空
    this->root->getLeafNodes(this->totalLeafCellMortonCode, this->totalLeafCellPtr);
    this->totalIndexEdgeNum=0;
    this->totalVertexNum=0;
    this->edgeIndexVersion++;
    std::list<BinEdge*> edgePtrList;
    std::list<vec3*> vertexPtrList;
    for(auto leafCellPtr : this->totalLeafCellPtr){
        //遍历全部棱边
        for(int idx=0; idx<12; idx++){
            if(leafCellPtr->outerEdgePtr[idx]->setLeafIndex(this->totalIndexEdgeNum, edgePtrList, this->edgeIndexVersion)){
                this->totalIndexEdgeNum++;
            }//endif
        }//endfor
        //遍历全部顶点
        for(int idx=0; idx<8; idx++){
            //如果不是当前版本，加入到顶点列表中，并更新版本号和index
            if(leafCellPtr->vertexPtr[idx]->indexVersion != this->edgeIndexVersion){
                leafCellPtr->vertexPtr[idx]->indexVersion = this->edgeIndexVersion;
                leafCellPtr->vertexPtr[idx]->index = this->totalVertexNum;
                vertexPtrList.push_back(leafCellPtr->vertexPtr[idx]);
                this->totalVertexNum++;
            }//endif
        }//endfor
    }//endfor
    //删除已有的上个版本的指针
    if (this->totalEdgesPtr){//若存在，则清空
        delete[] this->totalEdgesPtr;
        delete[] this->totalVertexPtr;
    }
    //设置新的棱边指针数组
    this->totalEdgesPtr = new BinEdge*[edgePtrList.size()];
    uint64_t addID=0;
    for(auto edgePtr : edgePtrList){//因为是用list存贮的，变成数组
        this->totalEdgesPtr[addID] = edgePtr;
        addID++;
    }
    edgePtrList.clear();
    printf("grid totalCell Num: %lld\n", this->totalLeafCellPtr.size());
    printf("finished set edge Index, total Edge num: %lld\n", this->totalIndexEdgeNum);
    //设置新的顶点指针数组
    this->totalVertexPtr = new vec3*[vertexPtrList.size()];
    addID=0;
    for(auto vertexPtr : vertexPtrList){//因为是用list存贮的，变成数组
        this->totalVertexPtr[addID] = vertexPtr;
        addID++;
    }
    vertexPtrList.clear();
    printf("finished set vertex Index, total vertex num: %lld\n", this->totalVertexNum);
}

void Octree::setEdgeConstrainType(uint64_t edgeConstrainType){
    assert(edgeConstrainType==EDGEINDEX_COMPLEX || edgeConstrainType==EDGEINDEX_SIMPLE);
    this->edgeConstrainType = edgeConstrainType;
}

void Octree::locateCell(double *inLocPtr, uint64_t locLen, OcTreeCell *outCellPtr)
{
    assert(locLen==3);
    this->root->locateCell(inLocPtr,locLen, outCellPtr);
}

void Octree::collectCells(std::vector<OcTreeCell *> &cellsVec, double xIntRange_min, double xIntRange_max, double yIntRange_min, double yIntRange_max, double zIntRange_min, double zIntRange_max)
{
    std::vector<OcTreeCell*> leafVec;
    std::vector<uint64_t> leafMortonCode;
    this->root->getLeafNodes(leafMortonCode, leafVec);
    for(auto leafCellPtr : leafVec){
        if(leafCellPtr->center.x>=xIntRange_min && leafCellPtr->center.x<=xIntRange_max && leafCellPtr->center.y>=yIntRange_min && leafCellPtr->center.y<=yIntRange_max && leafCellPtr->center.z>=zIntRange_min && leafCellPtr->center.z<=zIntRange_max){
            cellsVec.push_back(leafCellPtr);
        }//endif
    }//endfor
}

void Octree::toVTKFile(const char *filename)
{
    // 把网格的信息输出到.vtk文件里
    FILE *file = fopen(filename, "w");//打开文件
    //检查是否成功打开
    if (file == NULL) {
        printf("Error opening file!\n");
        return;
    }
    fprintf(file, "# vtk DataFile Version 3.0\n");//必须这样写
    fprintf(file, "octreeGrid data\n");//文件信息，最大256字符
    fprintf(file, "ASCII\n");//ASCII 或者BINARY
    fprintf(file, "DATASET UNSTRUCTURED_GRID\n");//数据集类型
    fprintf(file, "POINTS %lld double\n", this->totalVertexNum);//顶点数量
    for (uint64_t i = 0; i < this->totalVertexNum; ++i) {//遍历全部顶点
        fprintf(file, "%lf %lf %lf\n", this->totalVertexPtr[i]->x, this->totalVertexPtr[i]->y, this->totalVertexPtr[i]->z);
    }
    //单元数量，单元数量*9
    fprintf(file, "CELLS %lld %lld\n", this->totalLeafCellPtr.size(), this->totalLeafCellPtr.size() * 9); 
    for(auto leafCellPtr : this->totalLeafCellPtr){
        fprintf(file, "%lld %lld %lld %lld %lld %lld %lld %lld %lld\n",
        8,
        leafCellPtr->vertexPtr[0]->index, leafCellPtr->vertexPtr[1]->index, 
        leafCellPtr->vertexPtr[2]->index, leafCellPtr->vertexPtr[3]->index, 
        leafCellPtr->vertexPtr[4]->index, leafCellPtr->vertexPtr[5]->index, 
        leafCellPtr->vertexPtr[6]->index, leafCellPtr->vertexPtr[7]->index);
    }
    fprintf(file, "CELL_TYPES %lld\n", this->totalLeafCellPtr.size());//单元类型数量
    for (uint64_t i = 0; i < this->totalLeafCellPtr.size(); ++i) {//遍历全部单元
        fprintf(file, "%d\n", 11);//单元类型，本代码顶点顺序与11代表单元编码方式一致
    }
    fprintf(file, "CELL_DATA %lld\n", this->totalLeafCellPtr.size());
    fprintf(file, "SCALARS cell_depth int 1\n");//标量数据，名称，类型，每点数据数量
    fprintf(file, "LOOKUP_TABLE default\n");//查找表，默认
    for(auto leafCellPtr : this->totalLeafCellPtr){
        fprintf(file, "%lld\n", leafCellPtr->depth);//输出标量数据
    }
    fprintf(file, "SCALARS cell_EC double 1\n");//标量数据，名称，类型，每点数据数量
    fprintf(file, "LOOKUP_TABLE default\n");//查找表，默认
    for(auto leafCellPtr : this->totalLeafCellPtr){
        fprintf(file, "%.8e\n", leafCellPtr->metrial.real());//输出标量数据
    }
    // 关闭文件
    fclose(file);
}
// endFunc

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

OctreeVFEM::OctreeVFEM(vec3 center, COMPLEX128_t metrial, vec3 halfSize, uint64_t maxDepth, uint64_t minDepth):Octree(center, metrial, halfSize, maxDepth, minDepth){
    this->ElecFieldPrimary= nullptr;
    this->ElecFieldSecondary= nullptr;
}
OctreeVFEM::~OctreeVFEM(){
}

void OctreeVFEM::setSource(const Eigen::Vector3d &sourceDipoleLoc,const Eigen::Vector3d &sourceDipoleDir,const double &magMoment,const bool &isMagDipole, const std::vector<double> &sourceFreqs)
{
    this->sourceDipoleLoc = sourceDipoleLoc;
    this->sourceDipoleDir = sourceDipoleDir;
    this->magMoment = magMoment;
    this->isMagDipole = isMagDipole;
    this->sourceFreqs = sourceFreqs;
}
void OctreeVFEM::setFrequencys(const std::vector<double> &sourceFreqs)
{
    this->sourceFreqs = sourceFreqs;
}
void OctreeVFEM::setReceiver(Eigen::Vector3d receiverLoc, Eigen::Vector3d receiverDir)
{
    this->receiverLoc = receiverLoc;
    this->receiverDir = receiverDir;
}

void OctreeVFEM::setBackgroundEC(COMPLEX128_t backgroundEC)
{
    this->backgroundEC = backgroundEC;
    // std::cout<<"this->backgroundEC:"<<this->backgroundEC<<std::endl;
}

void OctreeVFEM::applyBoundaryCondition()
{
    Eigen::Vector3d minHalfSize;
    this->unZipSize = this->totalIndexEdgeNum;
    this->edgeIndexZip.reserve(this->unZipSize);
    this->edgeIndexUnZip.reserve(this->unZipSize);//预分配多一点内存，避免多次分配
    
    minHalfSize<< this->halfSize.x/std::pow(2.0, this->maxDepth),
                    this->halfSize.y/std::pow(2.0, this->maxDepth),
                    this->halfSize.z/std::pow(2.0, this->maxDepth);
    //边界留一点余量，免得因为浮点类型比较大小导致问题；
    double xBoundLoc[2] = {this->center.x - this->halfSize.x + 0.5*minHalfSize[0],
                            this->center.x + this->halfSize.x - 0.5*minHalfSize[0]};
    double yBoundLoc[2] = {this->center.y - this->halfSize.y + 0.5*minHalfSize[1],
                            this->center.y + this->halfSize.y - 0.5*minHalfSize[1]};
    double zBoundLoc[2] = {this->center.z - this->halfSize.z + 0.5*minHalfSize[2],
                            this->center.z + this->halfSize.z - 0.5*minHalfSize[2]};
    this->zipSize = 0;
    for (uint64_t i=0; i<this->unZipSize; i++){
        if(
        (this->totalEdgesPtr[i]->startPtr->x < xBoundLoc[0] && this->totalEdgesPtr[i]->endPtr->x < xBoundLoc[0])
        ||(this->totalEdgesPtr[i]->startPtr->x > xBoundLoc[1] && this->totalEdgesPtr[i]->endPtr->x > xBoundLoc[1])
        ||(this->totalEdgesPtr[i]->startPtr->y < yBoundLoc[0] && this->totalEdgesPtr[i]->endPtr->y < yBoundLoc[0])
        ||(this->totalEdgesPtr[i]->startPtr->y > yBoundLoc[1] && this->totalEdgesPtr[i]->endPtr->y > yBoundLoc[1])
        ||(this->totalEdgesPtr[i]->startPtr->z < zBoundLoc[0] && this->totalEdgesPtr[i]->endPtr->z < zBoundLoc[0])
        ||(this->totalEdgesPtr[i]->startPtr->z > zBoundLoc[1] && this->totalEdgesPtr[i]->endPtr->z > zBoundLoc[1])
        ){
            this->edgeIndexZip.push_back(ISBOUND);
        }else{
            this->edgeIndexZip.push_back(this->zipSize);
            this->zipSize++;
            this->edgeIndexUnZip.push_back(i);
        }
    }//endfor
    // 删除不用的内存,不一定会减少，根据运行情况确定
    this->edgeIndexUnZip.shrink_to_fit();
}

void OctreeVFEM::evalSystemPrimaryField_MagSource(bool evalMagneticField)
{
    assert(this->totalIndexEdgeNum>0);
    Eigen::Vector3d relaRece_XYZ;
    Eigen::Vector3d edgeDir;
    Eigen::Vector3cd outField3d;
    if(this->ElecFieldPrimary!=nullptr){delete[] this->ElecFieldPrimary;}
    if(this->ElecFieldSecondary!=nullptr){delete[] this->ElecFieldSecondary;}
    this->ElecFieldPrimary = new COMPLEX128_t[this->totalIndexEdgeNum];
    this->ElecFieldSecondary =  new COMPLEX128_t[this->totalIndexEdgeNum];
    for(uint64_t idx=0; idx<this->totalIndexEdgeNum;idx++){
        if(this->edgeIndexZip[idx]==ISBOUND){
            this->ElecFieldPrimary[idx]=0.0;
            this->ElecFieldSecondary[idx]=0.0;
        }else{
            relaRece_XYZ<< 0.5*this->totalEdgesPtr[idx]->startPtr->x
                            +0.5*this->totalEdgesPtr[idx]->endPtr->x
                            -this->sourceDipoleLoc[0],
                            0.5*this->totalEdgesPtr[idx]->startPtr->y
                            +0.5*this->totalEdgesPtr[idx]->endPtr->y
                            -this->sourceDipoleLoc[1],
                            0.5*this->totalEdgesPtr[idx]->startPtr->z
                            +0.5*this->totalEdgesPtr[idx]->endPtr->z
                            -this->sourceDipoleLoc[2],
            edgeDir<<this->totalEdgesPtr[idx]->endPtr->x-this->totalEdgesPtr[idx]->startPtr->x,
                        this->totalEdgesPtr[idx]->endPtr->y-this->totalEdgesPtr[idx]->startPtr->y,
                        this->totalEdgesPtr[idx]->endPtr->z-this->totalEdgesPtr[idx]->startPtr->z;
            edgeDir.normalize();
            greenFuncField(Eigen::Map<Eigen::Vector3d>(&(this->sourceDipoleDir[0])),
                Eigen::Map<Eigen::Vector3d> (&relaRece_XYZ[0]),
                Eigen::Map<Eigen::Vector3cd> (&outField3d[0]),
                this->backgroundEC.real(), this->sourceFreqs.back(),
                this->magMoment, evalMagneticField);
            //必须用标量.dot复数！，查看.dot函数可以知道会取第一个数值的共轭复数，第二个数值的线性值
            this->ElecFieldPrimary[idx] = edgeDir.dot(outField3d);
        }//endif
    }//endfor
}

void OctreeVFEM::assembleSystemMatrx(bool IsSymmetric)
{
    assert(this->totalLeafCellPtr.size()>0);
    Eigen::SparseMatrix<double> cellMatFT;//    std::vector<BinEdge *> cellEdgePtr;
    std::vector<BinEdge *> cellEdgePtr;
    uint64_t sysRhsSize = this->zipSize;
    this->matSystem = new Eigen::SparseMatrix<COMPLEX128_t>(sysRhsSize, sysRhsSize);
    this->matSystem->resize(sysRhsSize, sysRhsSize);
    this->matSystem->reserve(Eigen::VectorXi::Constant(sysRhsSize, 24*4));//预分配内存
    this->rhs = new COMPLEX128_t[sysRhsSize]{0.0};
    Eigen::MatrixXd matM;
    Eigen::Matrix<COMPLEX128_t, Eigen::Dynamic, Eigen::Dynamic> cellMat;
    COMPLEX128_t coeff_m,coeff_rhs;
    uint64_t matSize;
    int indexCell=0;
    uint64_t sysRow,sysCol;
    COMPLEX128_t rhsVal;
    for(auto cellPtr: this->totalLeafCellPtr){
        indexCell++;
        cellEdgePtr.clear();
        cellPtr->getTransFromMat(cellMatFT, cellEdgePtr);
        matSize = cellMatFT.cols();
        double mu = M_mu0*1.0;
        coeff_m = 1.0i*2.0*M_PI*this->sourceFreqs.back()*mu*cellPtr->metrial;
        coeff_rhs = -1.0i*2.0*M_PI*this->sourceFreqs.back()*mu*(cellPtr->metrial - this->backgroundEC);
        matM.resize(matSize, matSize);
        cellMat.resize(matSize, matSize);

        matM = Eigen::SparseMatrix<double>(cellMatFT.transpose())*this->matM_depth[cellPtr->depth]*cellMatFT;
        cellMat = Eigen::SparseMatrix<double>(cellMatFT.transpose())*this->matK_depth[cellPtr->depth]*cellMatFT + coeff_m*matM;
        //遍历矩阵元素上三角并组装到系统矩阵
        for (int idRow=0; idRow<matSize; idRow++){
            if(this->edgeIndexZip[cellEdgePtr[idRow]->index]<0){continue;}//这一行对应删除的棱边，不处理
            sysRow = this->edgeIndexZip[cellEdgePtr[idRow]->index];//有压缩后的棱边序号
            rhsVal=0.0;
            for (int idCol=0; idCol<matSize; idCol++){
                if(this->edgeIndexZip[cellEdgePtr[idCol]->index]<0){ continue;}//这一列对应删除的棱边，不处理
                rhsVal+= matM.coeff(idRow, idCol)*this->ElecFieldPrimary[cellEdgePtr[idCol]->index];
            }//endfor
            this->rhs[sysRow]+=coeff_rhs*rhsVal;
        }//endfor
        //系统矩阵
        for (int idRow=0; idRow<matSize; idRow++){
            if(this->edgeIndexZip[cellEdgePtr[idRow]->index]<0){continue;}//这一行对应删除的棱边，不处理
            sysRow = this->edgeIndexZip[cellEdgePtr[idRow]->index];//有压缩后的棱边序号
            for (int idCol=idRow; idCol<matSize; idCol++){
                //这一列对应删除的棱边，不处理
                if(this->edgeIndexZip[cellEdgePtr[idCol]->index]<0){ continue;}
                sysCol = this->edgeIndexZip[cellEdgePtr[idCol]->index];
                this->matSystem->coeffRef(sysRow, sysCol) +=cellMat.coeff(idRow,idCol);
                if(idRow!=idCol) {
                    //如果不是对角线上并且不生成对称矩阵，把下三角的值也赋值过去
                    this->matSystem->coeffRef(sysCol, sysRow) +=cellMat.coeff(idCol,idRow);
                }//endFor rhs_LowerView
            }//endFor inner
        }//endFor outer
    }//endfor cell
}

void OctreeVFEM::solveWithMUMPS(bool IsSymmetric, bool showInfo, bool isEvalAdjoint)
{
    //slove linSystem in MUMPS START
    COMPLEX128_t *solvedX= new COMPLEX128_t[this->zipSize];//也是降维后的结果
    //############################################  method
    uint64_t nonZeroNum = this->matSystem->nonZeros();
    if(IsSymmetric){
        this->matSystemUpperView = this->matSystem->triangularView<Eigen::Upper>();//取上半，带对角线
        this->matSystemUpperView.makeCompressed();
        MUMPSEigen3(Eigen::Map<Eigen::SparseMatrix<COMPLEX128_t>>(
                this->matSystemUpperView.rows(),this->matSystemUpperView.cols(), 
                this->matSystemUpperView.nonZeros(), this->matSystemUpperView.outerIndexPtr(), this->matSystemUpperView.innerIndexPtr(), this->matSystemUpperView.valuePtr()),
                Eigen::Map<Eigen::VectorXcd>(solvedX, this->zipSize),
                Eigen::Map<Eigen::VectorXcd>(this->rhs, this->zipSize),
                IsSymmetric,
                showInfo);
    }else{
        this->matSystem->makeCompressed();
        MUMPSEigen3(Eigen::Map<Eigen::SparseMatrix<COMPLEX128_t>>(
                this->matSystem->rows(),this->matSystem->cols(), 
                this->matSystem->nonZeros(), this->matSystem->outerIndexPtr(), this->matSystem->innerIndexPtr(), this->matSystem->valuePtr()),
                Eigen::Map<Eigen::VectorXcd>(solvedX, this->zipSize),
                Eigen::Map<Eigen::VectorXcd>(this->rhs, this->zipSize),
                IsSymmetric,
                showInfo);
    }
    Eigen::Map<Eigen::MatrixXcd> EsDimensionReduction(solvedX, this->zipSize, 1);
    Eigen::Map<Eigen::MatrixXcd> EsTotalEdge(this->ElecFieldSecondary, this->unZipSize, 1);
    EsTotalEdge = this->constrainMatrix*EsDimensionReduction;
    //adjoint forward
    if(isEvalAdjoint){
        if (this->rhsAdjoint!=nullptr) delete[] this->rhsAdjoint;
        this->rhsAdjoint = new COMPLEX128_t[this->zipSize]{0.0};
        Eigen::Map<Eigen::MatrixXcd> matRhsAdjoint(this->rhsAdjoint, this->zipSize, 1);
        //this->receiverDir 指定到某一个具体的方向的接收装置
        matRhsAdjoint = this->constrainMatrix.transpose()*this->matIntgralEquationOfEs.transpose()*this->receiverDir;
        COMPLEX128_t *solvedViT= new COMPLEX128_t[this->zipSize];//伴随正演的解
        Eigen::Map<Eigen::MatrixXcd> matSolvedViT(solvedViT, this->zipSize, 1);
        if(IsSymmetric){
            this->matSystemUpperView = this->matSystem->triangularView<Eigen::Upper>();//取上半，带对角线
            this->matSystemUpperView.makeCompressed();
            MUMPSEigen3(Eigen::Map<Eigen::SparseMatrix<COMPLEX128_t>>(
                    this->matSystemUpperView.rows(),this->matSystemUpperView.cols(), 
                    this->matSystemUpperView.nonZeros(), this->matSystemUpperView.outerIndexPtr(), this->matSystemUpperView.innerIndexPtr(), this->matSystemUpperView.valuePtr()),
                    Eigen::Map<Eigen::VectorXcd>(solvedViT, this->zipSize),
                    Eigen::Map<Eigen::VectorXcd>(this->rhsAdjoint, this->zipSize),
                    IsSymmetric,
                    showInfo);
        }else{
            this->matSystem->makeCompressed();
            MUMPSEigen3(Eigen::Map<Eigen::SparseMatrix<COMPLEX128_t>>(
                    this->matSystem->rows(),this->matSystem->cols(), 
                    this->matSystem->nonZeros(), this->matSystem->outerIndexPtr(), this->matSystem->innerIndexPtr(), this->matSystem->valuePtr()),
                    Eigen::Map<Eigen::VectorXcd>(solvedViT, this->zipSize),
                    Eigen::Map<Eigen::VectorXcd>(this->rhsAdjoint, this->zipSize),
                    IsSymmetric,
                    showInfo);
        }
        ///////////////////////////////////////////////////////////////////////////
        //plan A 需要预先计算大型矩阵导数
        //乘上后面的项目
        // Eigen::Map<Eigen::MatrixXcd> matBd_partical_x(this->rhsBd_partical_x, this->zipSize, this->modelSize);//映射成向量先，方便计算
        //确认这里是不是加号（负号包含在矩阵中 matAd_partical_x 了）
        // matBd_partical_x = matBd_partical_x+ (this->matAd_partical_x[0]*EsDimensionReduction).reshaped(this->modelSize,this->zipSize).transpose();//偏导数矩阵需要转置
        // 
        // Eigen::SparseMatrix<COMPLEX128_t> matBd_x_Ad_xEd = this->matRhsBd_partical_x[0] +(this->matAd_partical_x[0]*EsDimensionReduction).reshaped(this->modelSize,this->zipSize).transpose();//偏导数矩阵需要转置
        // 
        // //jacobi_E_vecT size 1 x modelSize
        // this->jacobi_E_vecT = matSolvedViT.transpose()*matBd_x_Ad_xEd;//乘上后面的项目
        // delete[] this->rhsAdjoint;//计算完成后清空
        // this->rhsAdjoint = nullptr;
        ///////////////////////////////////////////////////////////////////////////
        //plan B 直接计算
        
        this->evalAdjoint_Row(Eigen::Map<Eigen::MatrixXcd> (jacobi_E_vecT.data(), 1, this->modelSize), EsDimensionReduction, matSolvedViT);
        
    }//end Adjoint
    delete[] solvedX;
}

void OctreeVFEM::solveWithMUMPS(MUMPSEigenSolver &solver, bool isEvalAdjoint)
{
    //slove linSystem in MUMPS START
    COMPLEX128_t *solvedX= new COMPLEX128_t[this->zipSize];//也是降维后的结果
    //############################################  method
    uint64_t nonZeroNum = this->matSystem->nonZeros();
    solver.solve(Eigen::Map<Eigen::VectorXcd> (solvedX, this->zipSize),
                Eigen::Map<Eigen::VectorXcd> (this->rhs, this->zipSize));
    Eigen::Map<Eigen::MatrixXcd> EsDimensionReduction(solvedX, this->zipSize, 1);
    Eigen::Map<Eigen::MatrixXcd> EsTotalEdge(this->ElecFieldSecondary, this->unZipSize, 1);
    EsTotalEdge = this->constrainMatrix*EsDimensionReduction;//把计算结果赋值到全部的棱边上
    //adjoint forward
    if(isEvalAdjoint){
        if (this->rhsAdjoint!=nullptr) delete[] this->rhsAdjoint;
        this->rhsAdjoint = new COMPLEX128_t[this->zipSize]{0.0};
        Eigen::Map<Eigen::MatrixXcd> matRhsAdjoint(this->rhsAdjoint, this->zipSize, 1);
        //this->receiverDir 指定到某一个具体的方向的接收装置
        matRhsAdjoint = this->constrainMatrix.transpose()*this->matIntgralEquationOfEs.transpose()*this->receiverDir;
        COMPLEX128_t *solvedViT= new COMPLEX128_t[this->zipSize];//伴随正演的解
        Eigen::Map<Eigen::MatrixXcd> matSolvedViT(solvedViT, this->zipSize, 1);
        solver.solve(Eigen::Map<Eigen::VectorXcd> (solvedViT, this->zipSize),
                Eigen::Map<Eigen::VectorXcd> (this->rhsAdjoint, this->zipSize));
        //plan B 直接计算 jacobi.row(i) = vi Gi
        this->evalAdjoint_Row(Eigen::Map<Eigen::MatrixXcd> (jacobi_E_vecT.data(), 1, this->modelSize), EsDimensionReduction, matSolvedViT);
    }//end Adjoint
    delete[] solvedX;
}

void OctreeVFEM::eval_EsCell(double *inLocPtr, uint64_t locLen, COMPLEX128_t *outField, uint64_t outPtrLen, OcTreeCell *&cellPtr)
{
    /*算出elemID*/
    double naturalCoord[3];
    cellPtr->getNaturalCoord(inLocPtr, naturalCoord);
    double Ni_value[12][3];
    cellPtr->baseFunc(naturalCoord, (double*)Ni_value);
    COMPLEX128_t E_orH_NormField_inEdge=0.0;
    for(size_t idx =0;idx<outPtrLen;idx++){
        outField[idx] =0.0;
    }//初始化填充0
    Eigen::SparseMatrix<double> modifiedMat;
    std::vector<BinEdge*> cellEdgePtr;
    cellPtr->getTransFromMat(modifiedMat, cellEdgePtr);
    Eigen::VectorXcd EsEdge(cellEdgePtr.size()), EsCell(12);
    for (int idRow=0; idRow<cellEdgePtr.size(); idRow++){
        EsEdge.coeffRef(idRow) = this->ElecFieldSecondary[cellEdgePtr[idRow]->index];
    }
    EsCell = modifiedMat*EsEdge;
    Eigen::Map<Eigen::MatrixXd> matBaseNi(&Ni_value[0][0], 3, 12);//映射成为3行12列的矩阵
    Eigen::Map<Eigen::VectorXcd> outVec3(outField, 3, 1);//映射成为3行1列的输出
    outVec3 = matBaseNi*EsCell;
}

void OctreeVFEM::eval_Es(double *inLocPtr, uint64_t locLen, COMPLEX128_t *outField, uint64_t outPtrLen)
{
    assert(locLen==3);
    assert(outPtrLen==3);
    OcTreeCell* cellPtr=nullptr;
    this->root->locateCell(inLocPtr, locLen, cellPtr);
    printf("        Find target in Cell(%.2f~%.2f, %.2f~%.2f,%.2f~%.2f)\n", cellPtr->center.x-cellPtr->halfSize.x, cellPtr->center.x+cellPtr->halfSize.x, cellPtr->center.y-cellPtr->halfSize.y, cellPtr->center.y+cellPtr->halfSize.y, cellPtr->center.z-cellPtr->halfSize.z, cellPtr->center.z+cellPtr->halfSize.z);
    if(cellPtr==nullptr){
        printf("Error: eval_Es: location out of analysis area!\n");
        return;
    }else{
        this->eval_EsCell(inLocPtr, locLen, outField, outPtrLen, cellPtr);
    }//end else 
}

void OctreeVFEM::eval_Ep(double *inLocPtr, uint64_t locLen, COMPLEX128_t *outField, uint64_t outPtrLen)
{
    assert(locLen==3);
    assert(outPtrLen==3);
    Eigen::Vector3d relaRece_XYZ;
    relaRece_XYZ<< inLocPtr[0]-this->sourceDipoleLoc[0],
                inLocPtr[1]-this->sourceDipoleLoc[1],
                inLocPtr[2]-this->sourceDipoleLoc[2];
    bool evalMagneticField = false;
    greenFuncField(Eigen::Map<Eigen::Vector3d>(&(this->sourceDipoleDir[0])),
        Eigen::Map<Eigen::Vector3d> (&relaRece_XYZ[0]),
        Eigen::Map<Eigen::Vector3cd> (&outField[0]),
        this->backgroundEC.real(), this->sourceFreqs.back(),
        this->magMoment, evalMagneticField);
}
// end eval_Es
void OctreeVFEM::eval_Hs(double *inLocPtr, uint64_t locLen,
                COMPLEX128_t *outField,uint64_t outPtrLen){
    /*算出elemID*/
    assert(locLen==3);
    assert(outPtrLen==3);
    OcTreeCell* cellPtr;
    this->root->locateCell(inLocPtr, locLen, cellPtr);
    if(cellPtr==nullptr){
        printf("Error: eval_Hs: location out of analysis area!\n");
        return;
    }else{
        /*算出elemID*/
        double naturalCoord[3];
        cellPtr->getNaturalCoord(inLocPtr, naturalCoord);
        double Ni_value[12][3];
        cellPtr->baseFunc_curl(naturalCoord, (double*)Ni_value);
        COMPLEX128_t E_orH_NormField_inEdge;
        for(size_t idx =0;idx<outPtrLen;idx++){
            outField[idx] =0.0;
        }//初始化填充0
        for (int idEdge =0; idEdge<=11; idEdge++){
            E_orH_NormField_inEdge = this->ElecFieldSecondary[cellPtr->outerEdgePtr[idEdge]->index];
            //secdonary field
            outField[0]+=Ni_value[idEdge][0]*E_orH_NormField_inEdge;
            outField[1]+=Ni_value[idEdge][1]*E_orH_NormField_inEdge;
            outField[2]+=Ni_value[idEdge][2]*E_orH_NormField_inEdge;
        }//endfor
    }//end else 
    double pi = 3.141592653589793;
    double omega = 2*pi*this->sourceFreqs.back();
    double mu0 = 4*pi*1e-7;
    double mur = 1.0;//这里以后可以升级到每个单元考虑磁导率 
    //double mur =cellPtr->meteral.mur;
    double mu = mu0*mur;
    outField[0]= outField[0]/(-1i*omega*mu);
    outField[1]=outField[1]/(-1i*omega*mu);
    outField[2]=outField[2]/(-1i*omega*mu);
}
void OctreeVFEM::eval_Hp(double *inLocPtr, uint64_t locLen, COMPLEX128_t *outField, uint64_t outPtrLen)
{
    assert(locLen==3);
    assert(outPtrLen==3);
    Eigen::Vector3d relaRece_XYZ;
    relaRece_XYZ<< inLocPtr[0]-this->sourceDipoleLoc[0],
                inLocPtr[1]-this->sourceDipoleLoc[1],
                inLocPtr[2]-this->sourceDipoleLoc[2];
    bool evalMagneticField = true;
    greenFuncField(Eigen::Map<Eigen::Vector3d>(&(this->sourceDipoleDir[0])),
        Eigen::Map<Eigen::Vector3d> (&relaRece_XYZ[0]),
        Eigen::Map<Eigen::Vector3cd> (&outField[0]),
        this->backgroundEC.real(), this->sourceFreqs.back(),
        this->magMoment, evalMagneticField);
}
void OctreeVFEM::eval_Hs_integral(double *inTargetLoc, size_t locLen, COMPLEX128_t *outField, size_t outPtrLen, double xIntRange_min, double xIntRange_max, double yIntRange_min, double yIntRange_max, double zIntRange_min, double zIntRange_max)
{
    std::vector<OcTreeCell*> cells;
    std::vector<int64_t> cellModIndex;
    this->collectCells(cells, cellModIndex, xIntRange_min, xIntRange_max, yIntRange_min, yIntRange_max, zIntRange_min, zIntRange_max);
    //2点高斯积分
    double xpt[3] = {-sqrt(3.0/5.0), 0.0, sqrt(3.0/5.0)};
    double wpt[3] = {5.0/9.0, 8.0/9.0, 5.0/9.0};        
    size_t len_int = sizeof(xpt)/sizeof(xpt[0]);
    COMPLEX128_t deltaSigma;
    double globalCoord[3];
    COMPLEX128_t Ep_intCoord[3];
    COMPLEX128_t Es_intCoord[3];
    COMPLEX128_t JpAndJs[3];
    COMPLEX128_t greenTensor[3][3];
    COMPLEX128_t addIntHs[3]={0.0,0.0,0.0};
    double detJ;// dx*dy*dz/8
    outField[0]=0.0;outField[1]=0.0;outField[2]=0.0;//初始化填充0
    for(auto cellPtr : cells){
        deltaSigma = cellPtr->metrial-this->backgroundEC;
        detJ = cellPtr->halfSize.x*cellPtr->halfSize.y*cellPtr->halfSize.z;
        addIntHs[0]=0.0; addIntHs[1]=0.0; addIntHs[2]=0.0;
        for (size_t idx =0; idx<len_int; idx++){
            for (size_t idy =0; idy<len_int; idy++){
                for (size_t idz =0; idz<len_int; idz++){
                    globalCoord[0] = cellPtr->center.x+xpt[idx]*cellPtr->halfSize.x;
                    globalCoord[1] = cellPtr->center.y+xpt[idy]*cellPtr->halfSize.y;
                    globalCoord[2] = cellPtr->center.z+xpt[idz]*cellPtr->halfSize.z;
                    this->eval_Ep(globalCoord, 3, Ep_intCoord,3);
                    this->eval_EsCell(globalCoord, 3, Es_intCoord, 3, cellPtr);
                    JpAndJs[0] = deltaSigma*(Ep_intCoord[0]+Es_intCoord[0]);
                    JpAndJs[1] = deltaSigma*(Ep_intCoord[1]+Es_intCoord[1]);
                    JpAndJs[2] = deltaSigma*(Ep_intCoord[2]+Es_intCoord[2]);

                    greenTensorH(globalCoord, 3,
                                inTargetLoc, locLen,
                                (COMPLEX128_t*)greenTensor, 9,
                                this->backgroundEC, this->sourceFreqs.back());
                    addIntHs[0] += wpt[idx]*wpt[idy]*wpt[idz]*(greenTensor[0][0]*JpAndJs[0] \
                                                                +greenTensor[0][1]*JpAndJs[1] \
                                                                +greenTensor[0][2]*JpAndJs[2]);
                    addIntHs[1] += wpt[idx]*wpt[idy]*wpt[idz]*(greenTensor[1][0]*JpAndJs[0] \
                                                                +greenTensor[1][1]*JpAndJs[1] \
                                                                +greenTensor[1][2]*JpAndJs[2]);

                    addIntHs[2] += wpt[idx]*wpt[idy]*wpt[idz]*(greenTensor[2][0]*JpAndJs[0] \
                                                                +greenTensor[2][1]*JpAndJs[1] \
                                                                +greenTensor[2][2]*JpAndJs[2]); 
                }//end int1
            }//end int2
        }//end int3
        outField[0] += addIntHs[0]*detJ;
        outField[1] += addIntHs[1]*detJ;
        outField[2] += addIntHs[2]*detJ;
    }//endfor Cell
}
void OctreeVFEM::eval_PPM(double *inTargetLoc, size_t locLen, COMPLEX128_t *outPPM, size_t outPtrLen, double xIntRange_min, double xIntRange_max, double yIntRange_min, double yIntRange_max, double zIntRange_min, double zIntRange_max)
{
    COMPLEX128_t outField[3],primaryField[3];
    this->eval_Hs_integral(inTargetLoc,locLen, outField,3,xIntRange_min,xIntRange_max,yIntRange_min,yIntRange_max,zIntRange_min,zIntRange_max);
    this->eval_Hp(inTargetLoc, locLen, primaryField, 3);
    for (int i=0; i<3; i++){
        outPPM[i] = 1e6*outField[i]/primaryField[2];
    }
}
void OctreeVFEM::updateIndex()
{
    if(this->totalLeafCellPtr.size()!=0){
        this->totalLeafCellMortonCode.clear();
        this->totalLeafCellPtr.clear();
    }//endif 如果已经有，说明编码过，重新来，清空
    this->root->getLeafNodes(this->totalLeafCellMortonCode, this->totalLeafCellPtr);//获取单元信息
    this->updateMaterialsMatrix();//更新材料矩阵，与单元信息对应
    this->totalIndexEdgeNum=0;
    this->totalVertexNum=0;
    this->edgeIndexVersion++;
    std::list<BinEdge*> edgePtrList;
    std::list<vec3*> vertexPtrList;
    //遍历全部棱边并且按照深度排序
    std::array<std::list<BinEdge*>, 22> edgePtrListByDepth;
    for(auto leafCellPtr : this->totalLeafCellPtr){
        //遍历全部棱边并按深度加入到列表中
        for(int idx=0; idx<12; idx++){
            if(leafCellPtr->outerEdgePtr[idx]->setVersion(this->edgeIndexVersion)){
                // this->totalIndexEdgeNum++;
                edgePtrListByDepth[leafCellPtr->outerEdgePtr[idx]->depth].push_back(leafCellPtr->outerEdgePtr[idx]);
            }//endif
        }//endfor
    }
    //再遍历一次全部的棱边，并设置index
    this->edgeIndexVersion++;
    for(int depth=0; depth<=this->maxDepth; depth++){
        for(auto edgePtr : edgePtrListByDepth[depth]){
            if(edgePtr->setLeafIndex_new(this->totalIndexEdgeNum, edgePtrList, this->edgeIndexVersion, true)){
                this->totalIndexEdgeNum++;
            }//endif
        }
        edgePtrListByDepth[depth].clear();//遍历完就没用了，清空
    }
    for(auto leafCellPtr : this->totalLeafCellPtr){
        //遍历全部顶点
        for(int idx=0; idx<8; idx++){
            //如果不是当前版本，加入到顶点列表中，并更新版本号和index
            if(leafCellPtr->vertexPtr[idx]->indexVersion != this->edgeIndexVersion){
                leafCellPtr->vertexPtr[idx]->indexVersion = this->edgeIndexVersion;
                leafCellPtr->vertexPtr[idx]->index = this->totalVertexNum;
                vertexPtrList.push_back(leafCellPtr->vertexPtr[idx]);
                this->totalVertexNum++;
            }//endif
        }//endfor
    }//endfor

    //删除已有的上个版本的指针
    if (this->totalEdgesPtr){//若存在，则清空
        delete[] this->totalEdgesPtr;
        delete[] this->totalVertexPtr;
    }
    //设置新的棱边指针数组
    this->totalEdgesPtr = new BinEdge*[edgePtrList.size()];
    uint64_t addID=0;
    for(auto edgePtr : edgePtrList){//因为是用list存贮的，变成数组
        this->totalEdgesPtr[addID] = edgePtr;
        addID++;
    }
    edgePtrList.clear();
    printf("grid totalCell Num: %lld\n", this->totalLeafCellPtr.size());
    printf("finished set edge Index, total Edge num: %lld\n", this->totalIndexEdgeNum);
    //设置新的顶点指针数组
    this->totalVertexPtr = new vec3*[vertexPtrList.size()];
    addID=0;
    for(auto vertexPtr : vertexPtrList){//因为是用list存贮的，变成数组
        this->totalVertexPtr[addID] = vertexPtr;
        addID++;
    }
    vertexPtrList.clear();
    printf("finished set vertex Index, total vertex num: %lld\n", this->totalVertexNum);
}

void OctreeVFEM::assembleSystemMatrx_new(bool IsSymmetric, bool isEvalAdjoint)
{
    isEvalAdjoint = false;//暂时不计算伴随
    assert(this->totalLeafCellPtr.size()>0);
    uint64_t sysRhsSize = this->zipSize;
    if(this->matSystem!=nullptr){
        delete this->matSystem;
        delete[] this->rhs;
    }
    this->matSystem = new Eigen::SparseMatrix<COMPLEX128_t>(sysRhsSize, sysRhsSize);
    this->rhs = new COMPLEX128_t[sysRhsSize]{0.0};
    this->matSystem->resize(sysRhsSize, sysRhsSize);
    this->matSystem->reserve(Eigen::VectorXi::Constant(sysRhsSize, 33*4*2));//预分配内存
    std::vector<Eigen::Triplet<COMPLEX128_t>> tripletOrigin;
    std::vector<Eigen::Triplet<COMPLEX128_t>> tripletA_partical_x;
    std::vector<Eigen::Triplet<COMPLEX128_t>> tripletRhsBd_partical_x;
    tripletOrigin.reserve(sysRhsSize*33*4*2);
    if(isEvalAdjoint){
        if(this->matAd_partical_x!=nullptr){
            delete this->matAd_partical_x;
            delete this->matRhsBd_partical_x;
            std::cout<<"delete matAd_partical_x"<<std::endl;
        }
        this->matAd_partical_x = new Eigen::SparseMatrix<COMPLEX128_t>(sysRhsSize*this->modelSize, sysRhsSize);
        this->matRhsBd_partical_x = new Eigen::SparseMatrix<COMPLEX128_t>(sysRhsSize, this->modelSize);
        tripletA_partical_x.reserve(sysRhsSize*33*4*2);
        tripletRhsBd_partical_x.reserve(sysRhsSize*33*4*2);
    }
    //处理每个单元时候需要用到的中间变量
    Eigen::SparseMatrix<double> cellMatFT;//棱边变换
    std::vector<BinEdge *> cellEdgePtr;//变换后的棱边
    Eigen::MatrixXd matM;//单元质量矩阵，刚度矩阵全是一样的，不储存在这里
    Eigen::Matrix<COMPLEX128_t, Eigen::Dynamic, Eigen::Dynamic> cellMat;//单元矩阵
    COMPLEX128_t coeff_m, coeff_rhs, coeff_rhsAdjoint;
    uint64_t matSize;
    
    uint64_t sysRow,sysCol;
    COMPLEX128_t rhsVal, rhsValAdjoint;
    double mu = M_mu0*1.0;//暂时mu全部单元统一，后续可以更新在material中
    COMPLEX128_t cellEC;// 单元电导率EC
    int64_t indexCell=0;
    int64_t indexMod;//可能是负数
    
    for(auto cellPtr: this->totalLeafCellPtr){
        cellEC  = this->materials[0][indexCell]; //电导率被设置在了material中0号指针
        indexMod = this->index_cellToMod[indexCell];// 负数表示这个单元不是模型单元（空气等）
        indexCell++;
        cellEdgePtr.clear();
        cellPtr->getTransFromMat_new(cellMatFT, cellEdgePtr);
        matSize = cellMatFT.cols();
        coeff_m = 1.0i*2.0*M_PI*this->sourceFreqs.back()*mu*cellEC;
        coeff_rhs = -1.0i*2.0*M_PI*this->sourceFreqs.back()*mu*(cellEC - this->backgroundEC);
        coeff_rhsAdjoint = -1.0i*2.0*M_PI*this->sourceFreqs.back()*mu;
        matM.resize(matSize, matSize);
        cellMat.resize(matSize, matSize);
        matM = Eigen::SparseMatrix<double>(cellMatFT.transpose())*this->matM_depth[cellPtr->depth]*cellMatFT;
        cellMat = Eigen::SparseMatrix<double>(cellMatFT.transpose())*this->matK_depth[cellPtr->depth]*cellMatFT + coeff_m*matM;
        //遍历矩阵元素上三角并组装到右端项目
        for (int idRow=0; idRow<matSize; idRow++){
            assert(cellEdgePtr[idRow]->indexVersion==this->edgeIndexVersion);
            //这一行对应删除的棱边，不处理
            if(this->edgeIndexZip[cellEdgePtr[idRow]->index]<0){continue;}
            sysRow = this->edgeIndexZip[cellEdgePtr[idRow]->index];//有压缩后的棱边序号
            rhsVal=0.0;
            for (int idCol=0; idCol<matSize; idCol++){
                assert(cellEdgePtr[idCol]->indexVersion==this->edgeIndexVersion);
                //这一列对应删除的棱边，不处理
                if(this->edgeIndexZip[cellEdgePtr[idCol]->index]<0){ continue;}
                rhsVal+= matM.coeff(idRow, idCol)*this->ElecFieldPrimary[cellEdgePtr[idCol]->index];
            }//endfor
            this->rhs[sysRow]+=coeff_rhs*rhsVal;
            if(isEvalAdjoint && indexMod>=0){//若需要计算伴随，并且为模型单元，则计算伴随
                //应该是等于，因为每个单元只会被遍历一遍，只会赋值一次
                tripletRhsBd_partical_x.push_back(Eigen::Triplet<COMPLEX128_t>(sysRow, indexMod, coeff_rhsAdjoint*rhsVal));
                // this->rhsBd_partical_x[indexMod*sysRhsSize +sysRow] = coeff_rhsAdjoint*rhsVal;//列优先
            }
        }//endfor
        //系统矩阵
        for (int idRow=0; idRow<matSize; idRow++){
            if(this->edgeIndexZip[cellEdgePtr[idRow]->index]<0){continue;}//这一行对应删除的棱边，不处理
            sysRow = this->edgeIndexZip[cellEdgePtr[idRow]->index];//有压缩后的棱边序号
            for (int idCol=idRow; idCol<matSize; idCol++){
                //这一列对应删除的棱边，不处理
                if(this->edgeIndexZip[cellEdgePtr[idCol]->index]<0){ continue;}
                sysCol = this->edgeIndexZip[cellEdgePtr[idCol]->index];
                tripletOrigin.push_back(Eigen::Triplet<COMPLEX128_t>(sysRow, sysCol, cellMat.coeff(idRow,idCol)));
                if(idRow!=idCol) {
                    //如果不是对角线上并且不生成对称矩阵，把下三角的值也赋值过去
                    tripletOrigin.push_back(Eigen::Triplet<COMPLEX128_t>(sysCol,sysRow, cellMat.coeff(idCol, idRow)));
                }//endFor rhs_LowerView
                if(isEvalAdjoint && indexMod>=0){//若需要计算伴随，并且为模型单元，则计算伴随
                    // assert(sysRow*this->modelSize+indexMod> this->modelSize*sysRhsSize);
                    tripletA_partical_x.push_back(Eigen::Triplet<COMPLEX128_t>(sysRow*this->modelSize+indexMod, sysCol, coeff_rhsAdjoint*matM.coeff(idRow,idCol)));
                    if(idRow!=idCol) {
                        //注意行列号，不是这里不是完全的对称，因为行现在是没展开的向量（矩阵的子矩阵）
                        tripletA_partical_x.push_back(Eigen::Triplet<COMPLEX128_t>(sysCol*this->modelSize+indexMod, sysRow, coeff_rhsAdjoint*matM.coeff(idCol,idRow)));
                    }//end if adjoint
                }//end if adjoint
            }//endFor inner
        }//endFor outer
    }//endfor cell
    //设置元素
    this->matSystem->setFromTriplets(tripletOrigin.begin(), tripletOrigin.end());
    this->matSystem->makeCompressed();
    tripletOrigin.clear();
    
    if(isEvalAdjoint){
        this->matAd_partical_x->setFromTriplets(tripletA_partical_x.begin(), tripletA_partical_x.end());
        this->matRhsBd_partical_x->setFromTriplets(tripletRhsBd_partical_x.begin(), tripletRhsBd_partical_x.end());
        this->matAd_partical_x->makeCompressed();
        this->matRhsBd_partical_x->makeCompressed();
        tripletA_partical_x.clear();
        tripletRhsBd_partical_x.clear();
    }//end if adjoint
}

void OctreeVFEM::assembleSystemMatrix_Brhs()
{
    assert(this->totalLeafCellPtr.size()>0);
    uint64_t sysRhsSize = this->zipSize;
    if(this->matSystem!=nullptr){
        delete[] this->rhs;
    }
    this->rhs = new COMPLEX128_t[sysRhsSize]{0.0};
    //处理每个单元时候需要用到的中间变量
    Eigen::SparseMatrix<double> cellMatFT;//棱边变换
    std::vector<BinEdge *> cellEdgePtr;//变换后的棱边
    Eigen::MatrixXd matM;//单元质量矩阵，刚度矩阵全是一样的，不储存在这里
    Eigen::Matrix<COMPLEX128_t, Eigen::Dynamic, Eigen::Dynamic> cellMat;//单元矩阵
    COMPLEX128_t coeff_m, coeff_rhs, coeff_rhsAdjoint;
    uint64_t matSize;
    uint64_t sysRow,sysCol;
    COMPLEX128_t rhsVal, rhsValAdjoint;
    double mu = M_mu0*1.0;//暂时mu全部单元统一，后续可以更新在material中
    COMPLEX128_t cellEC;// 单元电导率EC
    int64_t indexCell=0;
    int64_t indexMod;//可能是负数
    evalTimeInfoChrono("travelXXXXCellsXXXXX");
    Eigen::SparseMatrix<double> systemTransMatrix;//单元变换矩阵
    systemTransMatrix.resize(sysRhsSize, sysRhsSize);
    // systemTransMatrix.reserve(Eigen::VectorXi::Constant(sysRhsSize, 33*4*2));//预分配内存
    std::vector<Eigen::Triplet<COMPLEX128_t>> tripletFTmat;

    for(auto cellPtr: this->totalLeafCellPtr){
        cellEC  = this->materials[0][indexCell]; //电导率被设置在了material中0号指针
        indexMod = this->index_cellToMod[indexCell];// 负数表示这个单元不是模型单元（空气等）
        indexCell++;
        cellEdgePtr.clear();
        cellPtr->getTransFromMat_new(cellMatFT, cellEdgePtr);
        matSize = cellMatFT.cols();
        coeff_rhs = -1.0i*2.0*M_PI*this->sourceFreqs.back()*mu*(cellEC - this->backgroundEC);
        matM.resize(matSize, matSize);
        matM = Eigen::SparseMatrix<double>(cellMatFT.transpose())*this->matM_depth[cellPtr->depth]*cellMatFT;
        //遍历矩阵元素上三角并组装到右端项目
        for (int idRow=0; idRow<matSize; idRow++){
            assert(cellEdgePtr[idRow]->indexVersion==this->edgeIndexVersion);
            //这一行对应删除的棱边，不处理
            if(this->edgeIndexZip[cellEdgePtr[idRow]->index]<0){continue;}
            sysRow = this->edgeIndexZip[cellEdgePtr[idRow]->index];//有压缩后的棱边序号
            rhsVal=0.0;
            for (int idCol=0; idCol<matSize; idCol++){
                assert(cellEdgePtr[idCol]->indexVersion==this->edgeIndexVersion);
                //这一列对应删除的棱边，不处理
                if(this->edgeIndexZip[cellEdgePtr[idCol]->index]<0){ continue;}
                rhsVal+= matM.coeff(idRow, idCol)*this->ElecFieldPrimary[cellEdgePtr[idCol]->index];
            }//endfor
            this->rhs[sysRow]+=coeff_rhs*rhsVal;
        }//endfor
    }//endfor cells
    evalTimeInfoChrono("travelXXXXCellsXXXXX");
}

void OctreeVFEM::assembleSystemMatrix_Amat()
{
    assert(this->totalLeafCellPtr.size()>0);
    uint64_t sysRhsSize = this->zipSize;
    if(this->matSystem!=nullptr){
        delete this->matSystem;
        this->matSystemUpperView.resize(0,0);
    }
    this->matSystem = new Eigen::SparseMatrix<COMPLEX128_t>(sysRhsSize, sysRhsSize);
    this->matSystem->resize(sysRhsSize, sysRhsSize);
    this->matSystem->reserve(Eigen::VectorXi::Constant(sysRhsSize, 33*4*2));//预分配内存
    std::vector<Eigen::Triplet<COMPLEX128_t>> tripletOrigin;
    tripletOrigin.reserve(sysRhsSize*33*4*2);
    //处理每个单元时候需要用到的中间变量
    Eigen::SparseMatrix<double> cellMatFT;//棱边变换
    std::vector<BinEdge *> cellEdgePtr;//变换后的棱边
    Eigen::MatrixXd matM;//单元质量矩阵，刚度矩阵全是一样的，不储存在这里
    Eigen::Matrix<COMPLEX128_t, Eigen::Dynamic, Eigen::Dynamic> cellMat;//单元矩阵
    COMPLEX128_t coeff_m;
    uint64_t matSize;
    uint64_t sysRow, sysCol;
    double mu = M_mu0*1.0;//暂时mu全部单元统一，后续可以更新在material中
    COMPLEX128_t cellEC;// 单元电导率EC
    int64_t indexCell=0;
    int64_t indexMod;//可能是负数
    for(auto cellPtr: this->totalLeafCellPtr){
        cellEC  = this->materials[0][indexCell]; //电导率被设置在了material中0号指针
        indexMod = this->index_cellToMod[indexCell];// 负数表示这个单元不是模型单元（空气等）
        indexCell++;
        cellEdgePtr.clear();
        cellPtr->getTransFromMat_new(cellMatFT, cellEdgePtr);
        matSize = cellMatFT.cols();
        coeff_m = 1.0i*2.0*M_PI*this->sourceFreqs.back()*mu*cellEC;
        matM.resize(matSize, matSize);
        cellMat.resize(matSize, matSize);
        matM = Eigen::SparseMatrix<double>(cellMatFT.transpose())*this->matM_depth[cellPtr->depth]*cellMatFT;
        cellMat = Eigen::SparseMatrix<double>(cellMatFT.transpose())*this->matK_depth[cellPtr->depth]*cellMatFT + coeff_m*matM;
        //系统矩阵
        for (int idRow=0; idRow<matSize; idRow++){
            if(this->edgeIndexZip[cellEdgePtr[idRow]->index]<0){continue;}//这一行对应删除的棱边，不处理
            sysRow = this->edgeIndexZip[cellEdgePtr[idRow]->index];//有压缩后的棱边序号
            for (int idCol=idRow; idCol<matSize; idCol++){
                //这一列对应删除的棱边，不处理
                if(this->edgeIndexZip[cellEdgePtr[idCol]->index]<0){ continue;}
                sysCol = this->edgeIndexZip[cellEdgePtr[idCol]->index];
                tripletOrigin.push_back(Eigen::Triplet<COMPLEX128_t>(sysRow, sysCol, cellMat.coeff(idRow,idCol)));
                if(idRow!=idCol) {
                    //如果不是对角线上并且不生成对称矩阵，把下三角的值也赋值过去
                    tripletOrigin.push_back(Eigen::Triplet<COMPLEX128_t>(sysCol,sysRow, cellMat.coeff(idCol, idRow)));
                }//endFor rhs_LowerView
            }//endFor inner
        }//endFor outer
    }//endfor cell
    //设置元素
    this->matSystem->setFromTriplets(tripletOrigin.begin(), tripletOrigin.end());
    this->matSystem->makeCompressed();
    tripletOrigin.clear();
    this->matSystemUpperView = this->matSystem->triangularView<Eigen::Upper>();//取上半，带对角线
    this->matSystemUpperView.makeCompressed();
}

void OctreeVFEM::assembleSystemMatrx_twoPart(bool IsSymmetric, bool isEvalTwoComponents)
{
    assert(this->totalLeafCellPtr.size()>0);
    uint64_t sysRhsSize = this->zipSize;
    if(this->matSystem!=nullptr){
        delete this->matSystem;
        delete[] this->rhs;
    }
    //释放内存
    if(isEvalTwoComponents){
        this->matSystem_K.resize(sysRhsSize,sysRhsSize);
        this->matSystem_M_NotModel.resize(sysRhsSize,sysRhsSize);
        this->matSystem_M_NotModel_RHS.resize(sysRhsSize,sysRhsSize);
        this->matSystem_K.data().squeeze();
        this->matSystem_M_NotModel.data().squeeze();
        this->matSystem_M_NotModel_RHS.data().squeeze();
    }
    this->matSystem_M_Model.resize(sysRhsSize,sysRhsSize);
    this->matSystem_M_Model_RHS.resize(sysRhsSize,sysRhsSize);
    this->matSystem_M_Model.data().squeeze();
    this->matSystem_M_Model_RHS.data().squeeze();

    //prepare parameters
    std::vector<Eigen::Triplet<COMPLEX128_t>> triplet_matK;//adjoint
    std::vector<Eigen::Triplet<COMPLEX128_t>> triplet_matM_notModel;//非模型单元
    std::vector<Eigen::Triplet<COMPLEX128_t>> triplet_matM_Model;//模型单元
    std::vector<Eigen::Triplet<COMPLEX128_t>> triplet_matM_notModel_RHS;//非模型单元
    std::vector<Eigen::Triplet<COMPLEX128_t>> triplet_matM_Model_RHS;//模型单元
    triplet_matK.reserve(sysRhsSize*33*4*2);
    triplet_matM_notModel.reserve(sysRhsSize*33*4*2);
    triplet_matM_Model.reserve(sysRhsSize*33*4*2);
    triplet_matM_notModel_RHS.reserve(sysRhsSize*33*4*2);
    triplet_matM_Model_RHS.reserve(sysRhsSize*33*4*2);
    std::vector<Eigen::Triplet<COMPLEX128_t>> *triplet_matM_ptr, *triplet_matM_ptr_RHS;//引用，前面的某一个
    //处理每个单元时候需要用到的中间变量
    Eigen::SparseMatrix<double> cellMatFT;//棱边变换
    std::vector<BinEdge *> cellEdgePtr;//变换后的棱边
    Eigen::MatrixXd matM;//单元质量矩阵(不包含频率项 coeff_mEC )
    Eigen::MatrixXd cellMat_CtKC;//单元刚度矩阵,转化后的；刚度矩阵全是一样的
    Eigen::Matrix<COMPLEX128_t, Eigen::Dynamic, Eigen::Dynamic> cellMat_KandM;//单元矩阵
    COMPLEX128_t coeff_mEC, coeff_rhsEC;
    uint64_t matSize;
    uint64_t sysRow,sysCol;
    COMPLEX128_t rhsVal, rhsValAdjoint;
    double mu = M_mu0*1.0;//暂时mu全部单元统一，后续可以更新在material中
    COMPLEX128_t cellEC;// 单元电导率EC
    // COMPLEX128_t coeff_mFreq, coeff_rhsFreq;//频率项
    // coeff_mFreq = 1.0i*2.0*M_PI*this->sourceFreqs.back();//非单元信息（源信息）
    // coeff_rhsFreq = -1.0i*2.0*M_PI*this->sourceFreqs.back();//非单元信息（源信息）

    int processLoop;//分几次处理单元
    if(isEvalTwoComponents){//两个都要算，应该是源移动到了新的位置，全部要重新算
        processLoop = 2;
    }else{
        processLoop = 1;
    }
    std::vector<OcTreeCell *> *processCellVec_ptr;//处理单元列表的引用
    for(int loop=0;loop<processLoop;loop++){
        //预处理
        if(processLoop==2 && loop==0){//处理全部单元，这是模型单元部分
            processCellVec_ptr = &this->modCellsPtr;//称为模型单元
            triplet_matM_ptr = &triplet_matM_Model;
            triplet_matM_ptr_RHS = &triplet_matM_Model_RHS;
        }else if(processLoop==2 && loop==1){//处理全部单元，这是非模型单元部分
            processCellVec_ptr = &this->nonModCellsPtr;//非模型单元
            triplet_matM_ptr = &triplet_matM_notModel;
            triplet_matM_ptr_RHS = &triplet_matM_notModel_RHS;
        }else{//只处理模型单元部分()，只是更新求解系统
            processCellVec_ptr = &this->modCellsPtr;//称为模型单元
            triplet_matM_ptr = &triplet_matM_Model;
            triplet_matM_ptr_RHS = &triplet_matM_Model_RHS;
        }
        //开始处理
        for(auto cellPtr: processCellVec_ptr[0]){
            cellEC  = this->materials[this->TOTAL][cellPtr->totalIndex];// 单元电导率EC
            cellEdgePtr.clear();
            cellPtr->getTransFromMat_new(cellMatFT, cellEdgePtr);
            matSize = cellMatFT.cols();
            coeff_mEC = mu*cellEC;//单元信息
            coeff_rhsEC = mu*(cellEC - this->backgroundEC);//单元信息
            matM.resize(matSize, matSize);
            // cellMat_KandM.resize(matSize, matSize);
            matM = Eigen::SparseMatrix<double>(cellMatFT.transpose())*this->matM_depth[cellPtr->depth]*cellMatFT;
            cellMat_CtKC = cellMatFT.transpose()*this->matK_depth[cellPtr->depth]*cellMatFT;
            // cellMat_KandM = cellMat_CtKC + coeff_mFreq*coeff_mEC*matM;
            //matCTKC matCTMC_part
            for (int idRow=0; idRow<matSize; idRow++){
                if(this->edgeIndexZip[cellEdgePtr[idRow]->index]<0){continue;}//这一行对应删除的棱边，不处理
                sysRow = this->edgeIndexZip[cellEdgePtr[idRow]->index];//有压缩后的棱边序号
                for (int idCol=idRow; idCol<matSize; idCol++){
                    if(this->edgeIndexZip[cellEdgePtr[idCol]->index]<0){continue;}//这一列对应删除的棱边，不处理
                    sysCol = this->edgeIndexZip[cellEdgePtr[idCol]->index];
                    if(isEvalTwoComponents){triplet_matK.push_back(Eigen::Triplet<COMPLEX128_t>(sysRow, sysCol, cellMat_CtKC.coeff(idRow,idCol)));}
                    triplet_matM_ptr->push_back(Eigen::Triplet<COMPLEX128_t>(sysRow, sysCol, coeff_mEC*matM.coeff(idRow,idCol)));
                    triplet_matM_ptr_RHS->push_back(Eigen::Triplet<COMPLEX128_t>(sysRow, sysCol, coeff_rhsEC*matM.coeff(idRow,idCol)));
                    if(idRow!=idCol) {
                        //如果不是对角线上并且不生成对称矩阵，把下三角的值也赋值过去
                        if(isEvalTwoComponents){triplet_matK.push_back(Eigen::Triplet<COMPLEX128_t>(sysCol,sysRow, cellMat_CtKC.coeff(idCol,idRow)));}
                        triplet_matM_ptr->push_back(Eigen::Triplet<COMPLEX128_t>(sysCol, sysRow, coeff_mEC*matM.coeff(idCol, idRow)));
                        triplet_matM_ptr_RHS->push_back(Eigen::Triplet<COMPLEX128_t>(sysCol, sysRow, coeff_rhsEC*matM.coeff(idCol, idRow)));
                    }//endFor rhs_LowerView
                }//endFor inner
            }//endFor outer
        }//endfor cell
        
    }//loop processCellType

    //矩阵设置元素
    if (isEvalTwoComponents){//非模型项目
        this->matSystem_K.setFromTriplets(triplet_matK.begin(), triplet_matK.end());
        this->matSystem_M_NotModel.setFromTriplets(triplet_matM_notModel.begin(), triplet_matM_notModel.end());
        this->matSystem_M_NotModel_RHS.setFromTriplets(triplet_matM_notModel_RHS.begin(), triplet_matM_notModel_RHS.end());

        this->matSystem_K.makeCompressed();
        this->matSystem_M_NotModel.makeCompressed();
        this->matSystem_M_NotModel_RHS.makeCompressed();

        triplet_matK.clear();      
        triplet_matM_notModel.clear();
        triplet_matM_notModel_RHS.clear();
    }
    this->matSystem_M_Model.setFromTriplets(triplet_matM_Model.begin(), triplet_matM_Model.end());
    this->matSystem_M_Model_RHS.setFromTriplets(triplet_matM_Model_RHS.begin(), triplet_matM_Model_RHS.end());
    this->matSystem_M_Model.makeCompressed();
    this->matSystem_M_Model_RHS.makeCompressed();
    triplet_matM_Model.clear();
    triplet_matM_Model_RHS.clear();

    //设置系统矩阵信息 assembleSystemMatrx_twoPart_Amat
    // this->matSystem = new Eigen::SparseMatrix<COMPLEX128_t>(sysRhsSize, sysRhsSize);
    // this->matSystem[0] = this->matSystem_K + coeff_mFreq*(this->matSystem_M_Model + this->matSystem_M_NotModel);
    // this->matSystem->makeCompressed();

    //设置右端项信息 assembleSystemMatrx_twoPart_Brhs
    // this->rhs = new COMPLEX128_t[sysRhsSize]{0.0};
    // Eigen::Map<Eigen::MatrixXcd> matRHS(this->rhs, this->zipSize, 1);
    // Eigen::Map<Eigen::MatrixXcd> Ep_total(this->ElecFieldPrimary, this->unZipSize, 1);
    // matRHS.setZero();
    // matRHS = coeff_rhsFreq*(this->matSystem_M_NotModel_RHS + this->matSystem_M_Model_RHS)*this->constrainMatrix.transpose()*Ep_total;
}

void OctreeVFEM::assembleSystemMatrx_twoPart_Amat(double &Frequency)
{
    assert(this->totalLeafCellPtr.size()>0);
    uint64_t sysRhsSize = this->zipSize;
    if(this->matSystem!=nullptr){
        delete this->matSystem;
        this->matSystemUpperView.resize(0,0);
    }
    COMPLEX128_t coeff_mFreq = 1.0i*2.0*M_PI*Frequency;//非单元信息（源信息）
    //设置系统矩阵信息
    this->matSystem = new Eigen::SparseMatrix<COMPLEX128_t>(sysRhsSize, sysRhsSize);
    this->matSystem[0] = this->matSystem_K + coeff_mFreq*(this->matSystem_M_Model + this->matSystem_M_NotModel);
    this->matSystem->makeCompressed();
    this->matSystemUpperView = this->matSystem->triangularView<Eigen::Upper>();//取上半，带对角线
    this->matSystemUpperView.makeCompressed();
}

void OctreeVFEM::assembleSystemMatrx_twoPart_Brhs(double &Frequency)
{
    assert(this->totalLeafCellPtr.size()>0);
    uint64_t sysRhsSize = this->zipSize;
    if(this->matSystem!=nullptr){
        delete[] this->rhs;
    }
    COMPLEX128_t coeff_rhsFreq = -1.0i*2.0*M_PI*Frequency;//非单元信息（源信息）
    this->rhs = new COMPLEX128_t[sysRhsSize]{0.0};
    Eigen::Map<Eigen::MatrixXcd> matRHS(this->rhs, this->zipSize, 1);
    Eigen::Map<Eigen::MatrixXcd> Ep_total(this->ElecFieldPrimary, this->unZipSize, 1);
    matRHS.setZero();
    matRHS = coeff_rhsFreq*(this->matSystem_M_NotModel_RHS + this->matSystem_M_Model_RHS)*this->constrainMatrix.transpose()*Ep_total;
}

void OctreeVFEM::evalAdjoint_Row(Eigen::Map<Eigen::MatrixXcd> jacobi_E_vecT, Eigen::Map<Eigen::MatrixXcd> solvedEsd, Eigen::Map<Eigen::MatrixXcd> solvedvT)
{
    assert(this->totalLeafCellPtr.size()>0);
    jacobi_E_vecT.setZero();//伴随矩阵的某一个行。初始化为0
    uint64_t sysRhsSize = this->zipSize;
    //只存储一列，因为整个矩阵是稠密的，只能这样才能算得了,本函数结束时候清空
    Eigen::MatrixXcd rhsBd_partical_x_col(sysRhsSize, 1);
    Eigen::MatrixXcd matA_partical_xi_dotEs(sysRhsSize, 1);//矩阵对xi的导数乘以Es

    //处理每个单元时候需要用到的中间变量
    Eigen::SparseMatrix<double> cellMatFT;//棱边变换
    std::vector<BinEdge *> cellEdgePtr;//变换后的棱边
    Eigen::MatrixXd matM;//单元质量矩阵，刚度矩阵全是一样的，不储存在这里
    COMPLEX128_t coeff_m, coeff_rhs, coeff_rhsAdjoint;
    uint64_t matSize;
    uint64_t sysRow,sysCol;
    COMPLEX128_t rhsVal;
    COMPLEX128_t cellEC;// 单元电导率EC
    int64_t indexMod=0;
    double mu = M_mu0*1.0;//暂时mu全部单元统一，后续可以更新在material中
    //遍历模型单元
    for(auto cellPtr: this->modCellsPtr){
        cellEC  = this->materials[this->MODEL][indexMod];//模型单元电导率被设置在了material中this->MODEL(or ->TOTAL)中
        cellEdgePtr.clear();
        cellPtr->getTransFromMat_new(cellMatFT, cellEdgePtr);
        matSize = cellMatFT.cols();
        coeff_m = 1.0i*2.0*M_PI*this->sourceFreqs.back()*mu*cellEC;
        coeff_rhs = -1.0i*2.0*M_PI*this->sourceFreqs.back()*mu*(cellEC - this->backgroundEC);//移动到右边后多了个负号
        coeff_rhsAdjoint = -1.0i*2.0*M_PI*this->sourceFreqs.back()*mu;
        matM.resize(matSize, matSize);
        matM = Eigen::SparseMatrix<double>(cellMatFT.transpose())*this->matM_depth[cellPtr->depth]*cellMatFT;
        
        // 右端项对于单元参数的导数
        rhsBd_partical_x_col.setZero();
        for (int idRow=0; idRow<matSize; idRow++){
            assert(cellEdgePtr[idRow]->indexVersion==this->edgeIndexVersion);
            if(this->edgeIndexZip[cellEdgePtr[idRow]->index]<0){continue;}//这一行对应删除的棱边，不处理
            sysRow = this->edgeIndexZip[cellEdgePtr[idRow]->index];//有压缩后的棱边序号
            rhsVal=0.0;
            for (int idCol=0; idCol<matSize; idCol++){
                assert(cellEdgePtr[idCol]->indexVersion==this->edgeIndexVersion);
                if(this->edgeIndexZip[cellEdgePtr[idCol]->index]<0){ continue;}//这一列对应删除的棱边，不处理
                rhsVal+= matM.coeff(idRow, idCol)*this->ElecFieldPrimary[cellEdgePtr[idCol]->index];
                //这里的ElecFieldPrimary是未压缩的，所以不能直接用sysCol来计算
            }//endfor
            //应该是等于，因为每个单元只会被遍历一遍，只会赋值一次
            rhsBd_partical_x_col.coeffRef(sysRow, 0) = coeff_rhsAdjoint*rhsVal;
        }//endfor
        // 系统矩阵对单元参数的导数
        matA_partical_xi_dotEs.setZero();//初始化为0
        for (int idRow=0; idRow<matSize; idRow++){
            if(this->edgeIndexZip[cellEdgePtr[idRow]->index]<0){continue;}//这一行对应删除的棱边，不处理
            sysRow = this->edgeIndexZip[cellEdgePtr[idRow]->index];//有压缩后的棱边序号
            for (int idCol=idRow; idCol<matSize; idCol++){
                //这一列对应删除的棱边，不处理
                if(this->edgeIndexZip[cellEdgePtr[idCol]->index]<0){ continue;}
                sysCol = this->edgeIndexZip[cellEdgePtr[idCol]->index];
                matA_partical_xi_dotEs.coeffRef(sysRow) += coeff_rhsAdjoint*matM.coeff(idRow,idCol)*solvedEsd.coeff(sysCol);
                if(idRow!=idCol){
                    matA_partical_xi_dotEs.coeffRef(sysCol) += coeff_rhsAdjoint*matM.coeff(idCol,idRow)*solvedEsd.coeff(sysRow);
                }// 对称的
            }//endFor inner
        }//endFor outer
        //移动到右边后多了个负号，没加在这里，负号加在coeff_rhs里了
        jacobi_E_vecT.coeffRef(0, indexMod) =(solvedvT.transpose()*(rhsBd_partical_x_col+matA_partical_xi_dotEs)).coeff(0, 0);
        indexMod++;//模型单元序号
    }//endfor cell
}

void OctreeVFEM::eval_Es_new(double * inLocPtr, uint64_t locLen, COMPLEX128_t * outField, uint64_t outPtrLen)
{
    assert(locLen==3);
    assert(outPtrLen==3);
    OcTreeCell* cellPtr=nullptr;
    this->root->locateCell(inLocPtr, locLen, cellPtr);
    printf("        Find target in Cell(%.2f~%.2f, %.2f~%.2f,%.2f~%.2f)\n", cellPtr->center.x-cellPtr->halfSize.x, cellPtr->center.x+cellPtr->halfSize.x, cellPtr->center.y-cellPtr->halfSize.y, cellPtr->center.y+cellPtr->halfSize.y, cellPtr->center.z-cellPtr->halfSize.z, cellPtr->center.z+cellPtr->halfSize.z);
    if(cellPtr==nullptr){
        printf("Error: eval_Es: location out of analysis area!\n");
        return;
    }else{
        this->eval_EsCell_new(inLocPtr, locLen, outField, outPtrLen, cellPtr);
    }//end else 
}
void OctreeVFEM::eval_EsCell_new(double *inLocPtr, uint64_t locLen, COMPLEX128_t *outField, uint64_t outPtrLen, OcTreeCell *&cellPtr)
{
    double naturalCoord[3];
    cellPtr->getNaturalCoord(inLocPtr, naturalCoord);
    double Ni_value[12][3];
    cellPtr->baseFunc(naturalCoord, (double*)Ni_value);
    // COMPLEX128_t E_orH_NormField_inEdge=0.0;
    for(size_t idx =0;idx<outPtrLen;idx++){
        outField[idx] =0.0;
    }//初始化填充0
    std::vector<double> coeffs;
    std::vector<BinEdge*> edgePtrs;
    uint64_t subEdgeSize;
    Eigen::SparseMatrix<double> modifiedMat;
    std::vector<BinEdge*> cellEdgePtr;
    cellPtr->getTransFromMat_new(modifiedMat, cellEdgePtr);
    Eigen::VectorXcd EsEdge(12), EsCell(12);
    for (int idRow=0; idRow<12; idRow++){
        EsEdge.coeffRef(idRow) = this->ElecFieldSecondary[cellEdgePtr[idRow]->index];
    }
    EsCell = modifiedMat*EsEdge;
    Eigen::Map<Eigen::MatrixXd> matBaseNi(&Ni_value[0][0], 3, 12);//映射成为3行12列的矩阵
    Eigen::Map<Eigen::VectorXcd> outVec3(outField, 3, 1);//映射成为3行1列的输出
    outVec3 = matBaseNi*EsCell;
}

void OctreeVFEM::eval_EsCell_IntegralEquationMatrix(Eigen::Map<Eigen::SparseMatrix<double>> IEMat, double *inLocPtr, uint64_t locLen, OcTreeCell* &cellPtr)
{
    double naturalCoord[3];
    cellPtr->getNaturalCoord(inLocPtr, naturalCoord);
    double Ni_value[12][3];
    cellPtr->baseFunc(naturalCoord, (double*)Ni_value);
    Eigen::Map<Eigen::MatrixXd> matBaseNi(&Ni_value[0][0], 3, 12);//映射成为3行12列的矩阵

    Eigen::SparseMatrix<double> modifiedMat;
    std::vector<BinEdge*> cellEdgePtr;
    cellPtr->getTransFromMat_new(modifiedMat, cellEdgePtr);
    Eigen::MatrixXd IEmatSmall = matBaseNi*modifiedMat;//3*m, m=cellEdgePtr.size()
    Eigen::SparseMatrix<double> IEmat;
    IEmat.resize(3, this->unZipSize);
    IEmat.reserve(3*modifiedMat.cols());
    for (int idRow=0; idRow<3; idRow++){
        for(int idCol=0; idCol<modifiedMat.cols(); idCol++){
            IEmat.coeffRef(idRow, cellEdgePtr[idCol]->index) = IEmatSmall.coeff(idRow, idCol);
        }
    }
}

void OctreeVFEM::eval_Hs_integral_new(double *inTargetLoc, size_t locLen, COMPLEX128_t *outField, size_t outPtrLen, double xIntRange_min, double xIntRange_max, double yIntRange_min, double yIntRange_max, double zIntRange_min, double zIntRange_max)
{
    std::vector<OcTreeCell*> cells;
    std::vector<int64_t> cellModIndex;
    this->collectCells(cells, cellModIndex, xIntRange_min, xIntRange_max, yIntRange_min, yIntRange_max, zIntRange_min, zIntRange_max);
    //2点高斯积分
    double xpt[3] = {-sqrt(3.0/5.0), 0.0, sqrt(3.0/5.0)};
    double wpt[3] = {5.0/9.0, 8.0/9.0, 5.0/9.0};        
    size_t len_int = sizeof(xpt)/sizeof(xpt[0]);
    COMPLEX128_t deltaSigma;
    double globalCoord[3];
    COMPLEX128_t Ep_intCoord[3];
    COMPLEX128_t Es_intCoord[3];
    COMPLEX128_t JpAndJs[3];
    COMPLEX128_t greenTensor[3][3];
    COMPLEX128_t addIntHs[3]={0.0,0.0,0.0};
    double detJ;// dx*dy*dz/8
    outField[0]=0.0;outField[1]=0.0;outField[2]=0.0;//初始化填充0
    for(auto cellPtr : cells){
        deltaSigma = cellPtr->metrial-this->backgroundEC;
        detJ = cellPtr->halfSize.x*cellPtr->halfSize.y*cellPtr->halfSize.z;
        addIntHs[0]=0.0; addIntHs[1]=0.0; addIntHs[2]=0.0;
        for (size_t idx =0; idx<len_int; idx++){
            for (size_t idy =0; idy<len_int; idy++){
                for (size_t idz =0; idz<len_int; idz++){
                    globalCoord[0] = cellPtr->center.x+xpt[idx]*cellPtr->halfSize.x;
                    globalCoord[1] = cellPtr->center.y+xpt[idy]*cellPtr->halfSize.y;
                    globalCoord[2] = cellPtr->center.z+xpt[idz]*cellPtr->halfSize.z;
                    this->eval_Ep(globalCoord, 3, Ep_intCoord,3);
                    this->eval_EsCell_new(globalCoord, 3, Es_intCoord, 3, cellPtr);
                    JpAndJs[0] = deltaSigma*(Ep_intCoord[0]+Es_intCoord[0]);
                    JpAndJs[1] = deltaSigma*(Ep_intCoord[1]+Es_intCoord[1]);
                    JpAndJs[2] = deltaSigma*(Ep_intCoord[2]+Es_intCoord[2]);

                    greenTensorH(globalCoord, 3,
                                inTargetLoc, locLen,
                                (COMPLEX128_t*)greenTensor, 9,
                                this->backgroundEC, this->sourceFreqs.back());
                    addIntHs[0] += wpt[idx]*wpt[idy]*wpt[idz]*(greenTensor[0][0]*JpAndJs[0] \
                                                                +greenTensor[0][1]*JpAndJs[1] \
                                                                +greenTensor[0][2]*JpAndJs[2]);
                    addIntHs[1] += wpt[idx]*wpt[idy]*wpt[idz]*(greenTensor[1][0]*JpAndJs[0] \
                                                                +greenTensor[1][1]*JpAndJs[1] \
                                                                +greenTensor[1][2]*JpAndJs[2]);

                    addIntHs[2] += wpt[idx]*wpt[idy]*wpt[idz]*(greenTensor[2][0]*JpAndJs[0] \
                                                                +greenTensor[2][1]*JpAndJs[1] \
                                                                +greenTensor[2][2]*JpAndJs[2]); 
                }//end int1
            }//end int2
        }//end int3
        outField[0] += addIntHs[0]*detJ;
        outField[1] += addIntHs[1]*detJ;
        outField[2] += addIntHs[2]*detJ;
    }//endfor Cell
}

void OctreeVFEM::eval_IntegralEquationMatrix(double *inTargetLoc, size_t locLen, double xIntRange_min, double xIntRange_max,double yIntRange_min, double yIntRange_max,double zIntRange_min, double zIntRange_max){
    std::vector<OcTreeCell*> cells;
    std::vector<int64_t> cellModIndex;
    this->collectCells(cells, cellModIndex, xIntRange_min, xIntRange_max, yIntRange_min, yIntRange_max, zIntRange_min, zIntRange_max);
    //3pt-gaussPoint
    // double xpt[3] = {-sqrt(3.0/5.0), 0.0, sqrt(3.0/5.0)};
    // double wpt[3] = {5.0/9.0, 8.0/9.0, 5.0/9.0};
    //2pt-gaussPoint
    double xpt[2] = {-1.0/sqrt(3.0), 1.0/sqrt(3.0)};
    double wpt[2] = {1.0, 1.0};
    size_t len_int = sizeof(xpt)/sizeof(xpt[0]);
    double Ni_value[27][12][3]; //3点高斯积分有27个积分点。
    COMPLEX128_t deltaSigma;
    double globalCoord[3];
    COMPLEX128_t greenTensor[3][3];
    double detJ;// dx*dy*dz/8
    //secondary Component
    Eigen::SparseMatrix<COMPLEX128_t> IE_EsMatBase(3, 12);
    //每个单元的积分点，采用的积分矩阵是相同的
    double naturalCoord[3];//每个单元的积分点，采用的积分矩阵是相同的
    std::vector<Eigen::Map<Eigen::MatrixXd>> matBaseNiVec;
    for (size_t idx =0; idx<len_int; idx++){
        naturalCoord[0] = xpt[idx];
        for (size_t idy =0; idy<len_int; idy++){
            naturalCoord[1] = xpt[idy];
            for (size_t idz =0; idz<len_int; idz++){
                naturalCoord[2] = xpt[idz];
                cells[0]->baseFunc(naturalCoord, (double*)&Ni_value[idx*len_int*len_int+idy*len_int+idz][0][0]);
                //映射成为3行12列的矩阵
                matBaseNiVec.push_back(Eigen::Map<Eigen::MatrixXd>(&Ni_value[idx*len_int*len_int+idy*len_int+idz][0][0], 3, 12));
            }
        }
    }
    //对于每个单元，填充到对应稀疏矩阵中去
    Eigen::MatrixXcd IE_EsMatCell;
    Eigen::SparseMatrix<double> modifiedMat;
    std::vector<BinEdge*> cellEdgePtr;
    //稀疏矩阵的赋值时间复杂度非常高，因此，采用 triplet_IEmat 来存储，最后再一次性赋值
    //同一位置的也可以分别加入Triplet，最后会自动相加
    std::vector<Eigen::Triplet<COMPLEX128_t>> triplet_IEmat, triplet_IEmat_partical_x;
    triplet_IEmat.reserve(cells.size()*len_int*len_int*len_int*3*12);
    triplet_IEmat_partical_x.reserve(cells.size()*len_int*len_int*len_int*3*12);
    size_t modifiedMatColsNum;
    int64_t modIndex;
    int64_t loopIndex = 0;
    for(auto cellPtr : cells){
        modIndex = cellModIndex[loopIndex];
        loopIndex++;
        deltaSigma = cellPtr->metrial-this->backgroundEC;
        detJ = cellPtr->halfSize.x*cellPtr->halfSize.y*cellPtr->halfSize.z;
        cellPtr->getTransFromMat_new(modifiedMat, cellEdgePtr);
        modifiedMatColsNum = modifiedMat.cols();
        IE_EsMatCell.resize(3, modifiedMatColsNum);
        for (size_t idx =0; idx<len_int; idx++){
            for (size_t idy =0; idy<len_int; idy++){
                for (size_t idz =0; idz<len_int; idz++){
                    globalCoord[0] = cellPtr->center.x+xpt[idx]*cellPtr->halfSize.x;
                    globalCoord[1] = cellPtr->center.y+xpt[idy]*cellPtr->halfSize.y;
                    globalCoord[2] = cellPtr->center.z+xpt[idz]*cellPtr->halfSize.z;
                    greenTensorH(globalCoord, 3,
                                inTargetLoc, locLen,
                                (COMPLEX128_t*)greenTensor, 9,
                                this->backgroundEC, this->sourceFreqs.back());
                    Eigen::Map<Eigen::Matrix<COMPLEX128_t, 3, 3>> Green_JH_Trans(&greenTensor[0][0]);//映射成为3行3列的矩阵,注意列优先存储,greenTensor是行优先计算的，使用时候需要转置
                    IE_EsMatCell = Green_JH_Trans.transpose()*matBaseNiVec[idx*len_int*len_int+idy*len_int+idz]*modifiedMat;
                    IE_EsMatCell *=wpt[idx]*wpt[idy]*wpt[idz]*deltaSigma*detJ;
                    //赋值到三元组
                    for (int idRow=0; idRow<3; idRow++){
                        for(int idCol=0; idCol<modifiedMatColsNum; idCol++){
                            triplet_IEmat.push_back(Eigen::Triplet<COMPLEX128_t>(idRow, cellEdgePtr[idCol]->index, IE_EsMatCell.coeff(idRow, idCol)));
                            triplet_IEmat_partical_x.push_back(Eigen::Triplet<COMPLEX128_t>(idRow*this->modelSize+modIndex, cellEdgePtr[idCol]->index, IE_EsMatCell.coeff(idRow, idCol)/deltaSigma));
                        }//endfor idCol
                    }//endfor idRow
                } //end idz
            }//end idy
        }//end idx
        cellEdgePtr.clear();
    }//endfor auto
    this->matIntgralEquationOfEs.resize(3, this->unZipSize);
    this->matIntgralEquationOfEs.setZero();
    this->matIntgralEquationOfEs.setFromTriplets(triplet_IEmat.begin(), triplet_IEmat.end());
    this->matIE_partical_x.resize(3*this->modelSize, this->unZipSize);
    this->matIE_partical_x.setZero();
    this->matIE_partical_x.setFromTriplets(triplet_IEmat_partical_x.begin(), triplet_IEmat_partical_x.end());
    this->evalLocOfIEmat.resize(3, 1);
    this->evalLocOfIEmat.setZero();
    this->evalLocOfIEmat<<inTargetLoc[0], inTargetLoc[1], inTargetLoc[2];
    cells.clear();
    cellModIndex.clear();
    triplet_IEmat.clear();
    triplet_IEmat_partical_x.clear();
}

void OctreeVFEM::eval_Hs_withIEmat(COMPLEX128_t *outField, size_t outPtrLen)
{
    Eigen::Map<Eigen::MatrixXcd> Hs(outField, outPtrLen, 1);
    Eigen::Map<Eigen::MatrixXcd> EsTotal(this->ElecFieldSecondary, this->unZipSize, 1);
    Eigen::Map<Eigen::MatrixXcd> EpTotal(this->ElecFieldPrimary, this->unZipSize, 1);
    //这里其实是算的不准的，因为这里把一次场也用积分插值了，其实一次场是可以直接计算的
    // Hs = this->matIntgralEquationOfEs*(EsTotal+EpTotal);
    // planB。
    // Hs = (matIE_partical_x*(ElecFieldSecondary+ElecFieldPrimary)).reshaped(3, modelSize).transpose()*delta_x
    Eigen::Map<Eigen::MatrixXcd> vecModSigma(this->materials[this->MODEL], this->modelSize, 1);
    COMPLEX128_t *bgEC = new COMPLEX128_t[this->modelSize]{this->backgroundEC};
    Eigen::Map<Eigen::MatrixXcd> bgModSigma(bgEC, this->modelSize, 1);
    Eigen::MatrixXcd vecDeltaSigma = vecModSigma - bgModSigma;
    if(this->isEvalAdjoint){
        Eigen::MatrixXcd matIE_jacobi = (this->matIE_partical_x*(EsTotal+EpTotal)).reshaped(this->modelSize, 3).transpose();
        this->jacobi_L_vecT = this->receiverDir.transpose()*matIE_jacobi;
        Hs = matIE_jacobi*vecDeltaSigma;
    }else{
        Hs = (this->matIE_partical_x*(EsTotal+EpTotal)).reshaped(this->modelSize, 3).transpose()*vecDeltaSigma;
    }
    delete[] bgEC;
}

void OctreeVFEM::eval_PPM_withIEmat(COMPLEX128_t *outPPM, COMPLEX128_t *outHs, COMPLEX128_t *outHp, size_t outPtrLen)
{
    assert(outPtrLen == 3);
    this->eval_Hs_withIEmat(outHs, 3);
    this->eval_Hp(this->evalLocOfIEmat.data(), 3, outHp, 3);
    for (int i=0; i<3; i++){
        outPPM[i] = 1e6*outHs[i]/outHp[2].real();
    }
}

void OctreeVFEM::eval_PPM_new(double *inTargetLoc, size_t locLen, COMPLEX128_t *outPPM, size_t outPtrLen, double xIntRange_min, double xIntRange_max, double yIntRange_min, double yIntRange_max, double zIntRange_min, double zIntRange_max)
{
    COMPLEX128_t outField[3],primaryField[3];
    this->eval_Hs_integral_new(inTargetLoc,locLen, outField,3,xIntRange_min,xIntRange_max,yIntRange_min,yIntRange_max,zIntRange_min,zIntRange_max);
    this->eval_Hp(inTargetLoc, locLen, primaryField, 3);
    for (int i=0; i<3; i++){
        outPPM[i] = 1e6*outField[i]/primaryField[2].real();
    }
}

void OctreeVFEM::checkConstrain(){
    //检测出哪些边是边界，然后给这些边标记上边界属性
    Eigen::Vector3d minHalfSize;
    this->unZipSize = this->totalIndexEdgeNum;
    int *edgeType = new int[this->unZipSize];//记录每个棱边是什么状态

    minHalfSize<< this->halfSize.x/std::pow(2.0, this->maxDepth),
                    this->halfSize.y/std::pow(2.0, this->maxDepth),
                    this->halfSize.z/std::pow(2.0, this->maxDepth);
    //边界留一点余量，免得因为浮点类型比较大小导致问题；
    double xBoundLoc[2] = {this->center.x - this->halfSize.x + 0.5*minHalfSize[0],
                            this->center.x + this->halfSize.x - 0.5*minHalfSize[0]};
    double yBoundLoc[2] = {this->center.y - this->halfSize.y + 0.5*minHalfSize[1],
                            this->center.y + this->halfSize.y - 0.5*minHalfSize[1]};
    double zBoundLoc[2] = {this->center.z - this->halfSize.z + 0.5*minHalfSize[2],
                            this->center.z + this->halfSize.z - 0.5*minHalfSize[2]};
    
    for (uint64_t i=0; i<this->unZipSize; i++){
        if(
        (this->totalEdgesPtr[i]->startPtr->x < xBoundLoc[0] && this->totalEdgesPtr[i]->endPtr->x < xBoundLoc[0])
        ||(this->totalEdgesPtr[i]->startPtr->x > xBoundLoc[1] && this->totalEdgesPtr[i]->endPtr->x > xBoundLoc[1])
        ||(this->totalEdgesPtr[i]->startPtr->y < yBoundLoc[0] && this->totalEdgesPtr[i]->endPtr->y < yBoundLoc[0])
        ||(this->totalEdgesPtr[i]->startPtr->y > yBoundLoc[1] && this->totalEdgesPtr[i]->endPtr->y > yBoundLoc[1])
        ||(this->totalEdgesPtr[i]->startPtr->z < zBoundLoc[0] && this->totalEdgesPtr[i]->endPtr->z < zBoundLoc[0])
        ||(this->totalEdgesPtr[i]->startPtr->z > zBoundLoc[1] && this->totalEdgesPtr[i]->endPtr->z > zBoundLoc[1])
        ){
            edgeType[i] = ISBOUND;
        }else{
            edgeType[i] = 0;
        }
    }//endfor
    this->checkHangEdges(edgeType, this->unZipSize);//检查全部棱边是否是悬挂边
    this->zipSize = 0;
    //生成constrain矩阵
    std::vector<Eigen::Triplet<double>> tripletList;
    tripletList.reserve(this->unZipSize);
    for (uint64_t i=0; i<this->unZipSize; i++){
        //不为边界，不为悬挂边，在方程组中存在
        if(edgeType[i]==ISBOUND || edgeType[i] ==-2){
            this->edgeIndexZip.push_back(edgeType[i]);
        }else{
            this->edgeIndexZip.push_back(this->zipSize);
            this->edgeIndexUnZip.push_back(i);
            tripletList.push_back(Eigen::Triplet<double>(i, this->zipSize, 1.0));//填充三元组
            this->zipSize++;
        }
    }//endfor
    // 删除不用的内存,不一定会减少，根据运行情况确定
    this->edgeIndexUnZip.shrink_to_fit();
    //设置矩阵
    this->constrainMatrix.resize(this->unZipSize, this->zipSize);
    this->constrainMatrix.setZero();
    this->constrainMatrix.setFromTriplets(tripletList.begin(), tripletList.end());
    //释放内存
    tripletList.clear();
    delete[] edgeType;
}
void OctreeVFEM::checkHangEdges(int *edgeTypeArr, uint64_t arrLen){
    OcTreeCell* neighborCell[6];//指针数组
    bool isBiggerCell[6];//6个面
    uint64_t selfChildID;
    //对应的面，自己的childID*2, 对应的同胞棱边，对应的邻居棱边
    static int const transFlag120[12][10] = {
        {BOTTOM, 2, 3, 1, 2, FRONT, 4, 5, 2, 1},
        {BOTTOM, 0, 1, 0, 3, BACK, 6, 7, 3, 0},
        {FRONT, 0, 1, 0, 3, TOP, 6, 7, 3, 0},
        {BACK, 2, 3, 1, 2, TOP, 4, 5, 2, 1},
        {LEFT, 4, 6, 5, 6, BOTTOM, 1, 3, 6, 5},
        {LEFT, 0, 2, 4, 7, TOP, 5, 7, 7, 4},
        {BOTTOM, 0, 2, 4, 7, RIGHT, 5, 7, 7, 4},
        {TOP, 4, 6, 5, 6, RIGHT, 1, 3, 6, 5},
        {FRONT, 1, 5, 9, 10, LEFT, 2, 6, 10, 9},
        {FRONT, 0, 4, 8, 11, RIGHT, 3, 7, 11, 8},
        {LEFT, 0, 4, 8, 11, BACK, 3, 7, 11, 8},
        {RIGHT, 1, 5, 9, 10, BACK, 2, 6, 10, 9}
        }; // 记载了12条棱边各自相关的面
    for (auto cellPtr : this->totalLeafCellPtr){
        cellPtr->getNeighborCell(neighborCell, 6);
        selfChildID = cellPtr->mortonCode & 0b111;
        //计算每个面是否是悬挂面
        for (int i = 0; i < 6; ++i) {
            if (neighborCell[i] && neighborCell[i]->depth<cellPtr->depth ){
                isBiggerCell[i]=true;
            }else{
                isBiggerCell[i]=false;
            }
        }//endfor
        for (int i = 0; i < 12; ++i) {//检查12条棱边是不是悬挂边
            if(isBiggerCell[transFlag120[i][0]] && (selfChildID==transFlag120[i][1] || selfChildID==transFlag120[i][2])) {
                edgeTypeArr[cellPtr->outerEdgePtr[i]->index] = -2;
                continue;
            }
            if(isBiggerCell[transFlag120[i][5]] && (selfChildID==transFlag120[i][6] || selfChildID==transFlag120[i][7])) {
                edgeTypeArr[cellPtr->outerEdgePtr[i]->index] = -2;
                continue;
            }
        }//endfor
    }//endfor
}

void OctreeVFEM::updateMaterialsMatrix()
{
    uint64_t cellNum = this->totalLeafCellPtr.size();
    //初始化检测
    if (this->materials.size() != 0){
        for (auto material : this->materials){
            delete[] material;
        }//删除全部属性
        this->materials.clear();//清空全部材料
        this->index_cellToMod.clear();
        this->index_modToCell.clear();
        this->modCellsPtr.clear();
        this->nonModCellsPtr.clear();
    }
    COMPLEX128_t *cellSigmaArr = new COMPLEX128_t[cellNum];
    this->index_cellToMod.reserve(cellNum);
    this->index_modToCell.reserve(cellNum);//多留一些空间，防止resize
    this->modCellsPtr.reserve(cellNum);
    this->nonModCellsPtr.reserve(cellNum);
    // wait for update
    double airSigma = 1e-5;// 如果单元电导率小于这个值，则认为空气单元，不参与反演， 这里有待更新
    std::vector<Eigen::Triplet<double>> tripletList_Model2Total;
    tripletList_Model2Total.reserve(cellNum);
    uint64_t countTotal=0;
    this->modelSize = 0;
    //检测单元分类
    for (auto cellPtr : this->totalLeafCellPtr){
        cellSigmaArr[countTotal] = cellPtr->metrial;
        if(cellPtr->metrial.real()>airSigma){//模型单元
            tripletList_Model2Total.push_back(Eigen::Triplet<double>(countTotal, this->modelSize, 1.0));
            this->index_cellToMod[countTotal] = this->modelSize;
            this->index_modToCell[this->modelSize] = countTotal;
            this->modCellsPtr.push_back(cellPtr);//添加到模型单元
            cellPtr->modIndex = this->modelSize;
            cellPtr->totalIndex = countTotal;
            this->modelSize++;
        }else{//非模型单元
            this->index_cellToMod[countTotal] = -1; //标记空气单元
            this->nonModCellsPtr.push_back(cellPtr);//添加到非模型单元
            cellPtr->modIndex = -1;
            cellPtr->totalIndex = countTotal;
        }
        countTotal++;
    }
    this->index_modToCell.shrink_to_fit(); //释放多余空间, cellToMod不需要释放, 必定填满
    this->modCellsPtr.shrink_to_fit();
    this->nonModCellsPtr.shrink_to_fit();
    this->updateModelMatrix.resize(countTotal, this->modelSize);
    //模型更新矩阵
    this->updateModelMatrix.setFromTriplets(tripletList_Model2Total.begin(), tripletList_Model2Total.end());
    COMPLEX128_t *cellSigmaModelArr = new COMPLEX128_t[this->modelSize];
    COMPLEX128_t *cellSigmaModelArr_Update = new COMPLEX128_t[this->modelSize];
    this->materials.push_back(cellSigmaArr);
    this->materials.push_back(cellSigmaModelArr);
    this->materials.push_back(cellSigmaModelArr_Update);
    Eigen::Map<Eigen::MatrixXcd> celltotalEC(cellSigmaArr, cellNum,1);
    Eigen::Map<Eigen::MatrixXcd> cellModEC(cellSigmaModelArr, this->modelSize,1);
    cellModEC = this->updateModelMatrix.transpose()*celltotalEC;//载入模型参数
    // printf("totalCell = %d == %d, modelSize = %d\n", countTotal, this->totalLeafCellPtr.size(), this->modelSize);
}

void OctreeVFEM::setMultiPointInfo(Eigen::Map<Eigen::MatrixXd> multiSource_Loc, Eigen::Map<Eigen::MatrixXd> multiSource_Dir, Eigen::Map<Eigen::MatrixXd> multiTarget_Loc, Eigen::Map<Eigen::MatrixXd> multiTarget_Dir, Eigen::Map<Eigen::MatrixXi> multiSource_IsMagDipole){
    //源和接受点性质
    //全部复制
    this->multiSource_Loc = multiSource_Loc;
    this->multiSource_Dir = multiSource_Dir;
    this->multiTarget_Loc = multiTarget_Loc;
    this->multiTarget_Dir = multiTarget_Dir;
    this->multiSource_IsMagDipole = multiSource_IsMagDipole;
    this->multiSourceNum = multiSource_IsMagDipole.size();
}
void OctreeVFEM::setInfoForEachSource(Eigen::Map<Eigen::MatrixXd> multi_momentForEachSource,Eigen::Map<Eigen::MatrixXd> multi_freqsForEachSource){
    this->multi_momentForEachSource = multi_momentForEachSource;
    this->multi_freqsForEachSource = multi_freqsForEachSource;
    this->multiFreqNum = multi_freqsForEachSource.size();
}
void OctreeVFEM::setIntegralRangeForMultiPoint(double xIntRange_min, double xIntRange_max, double yIntRange_min, double yIntRange_max, double zIntRange_min, double zIntRange_max)
{
    this->integralRangeForMultiPoint.resize(6,1);
    this->integralRangeForMultiPoint << xIntRange_min, xIntRange_max, yIntRange_min, yIntRange_max, zIntRange_min, zIntRange_max;
}
void OctreeVFEM::runMultiPointSimulation(bool IsSymmetric, bool isEvalAdjoint)
{
    std::vector<double> freqs;
    COMPLEX128_t *outField = new COMPLEX128_t[3];
    COMPLEX128_t *outHs = new COMPLEX128_t[3];
    COMPLEX128_t *outHp = new COMPLEX128_t[3];
    double evalPt_time, total_time; //计算时间
    this->isEvalAdjoint = isEvalAdjoint;
    this->simulationPPM.resize(3, this->multiSourceNum*this->multiFreqNum);
    this->simulationHs.resize(3, this->multiSourceNum*this->multiFreqNum);
    this->simulationHp.resize(3, this->multiSourceNum*this->multiFreqNum);
    this->yPred.resize(this->multiSourceNum*this->multiFreqNum,1);
    if(isEvalAdjoint){
        this->matJacobi_E.resize(this->multiSourceNum*this->multiFreqNum, this->modelSize);
        this->matJacobi_L.resize(this->multiSourceNum*this->multiFreqNum, this->modelSize);
        this->jacobi_E_vecT.resize(1, this->modelSize);
        this->jacobi_L_vecT.resize(1, this->modelSize);
    }
    evalTimeInfoChrono("runTotalSimulation");
    this->checkConstrain();//检查网格约束，生成矩阵。网格不变不需要变
    bool isEvalTwoPart = true;//如果网格更新，需要重新计算两次矩阵true，模型更新，只第一次算两部分true，第二次false
    this->assembleSystemMatrx_twoPart(IsSymmetric, isEvalTwoPart);
    for (uint64_t idFreq = 0; idFreq < this->multiFreqNum; idFreq++){
        freqs.push_back(this->multi_freqsForEachSource.coeff(idFreq));
        this->setFrequencys(freqs);
        // this->assembleSystemMatrix_Amat();//组装系统矩阵
        this->assembleSystemMatrx_twoPart_Amat(freqs.back());
        MUMPSEigenSolver mumpsSolver(IsSymmetric);//创建求解器实例
        evalTimeInfoChrono("mumpsSolver.setMatrixA");
        mumpsSolver.setMatrixA(Eigen::Map<Eigen::SparseMatrix<COMPLEX128_t>>(this->matSystemUpperView.rows(),this->matSystemUpperView.cols(), this->matSystemUpperView.nonZeros(), this->matSystemUpperView.outerIndexPtr(), this->matSystemUpperView.innerIndexPtr(), this->matSystemUpperView.valuePtr()));//设置矩阵,分析,分解
        evalTimeInfoChrono("mumpsSolver.setMatrixA");
        for (uint64_t idPt = 0; idPt < this->multiSourceNum; idPt++){
            evalTimeInfoChrono("run_eval_Pt", false);
            this->setSource(this->multiSource_Loc.col(idPt),
                            this->multiSource_Dir.col(idPt),
                            this->multi_momentForEachSource.coeff(idFreq),
                            (bool) this->multiSource_IsMagDipole.coeff(idPt),
                            freqs);
            this->receiverDir = this->multiTarget_Dir.col(idPt);
            //一次场是电场
            this->evalSystemPrimaryField_MagSource(false);//第四耗时//优化空间少
            // this->assembleSystemMatrix_Brhs();//组装右端项目
            this->assembleSystemMatrx_twoPart_Brhs(freqs.back());
            this->eval_IntegralEquationMatrix(this->multiTarget_Loc.col(idPt).data(), 3,
                this->multiTarget_Loc.coeff(0, idPt)+ this->integralRangeForMultiPoint.coeff(0),
                this->multiTarget_Loc.coeff(0, idPt)+ this->integralRangeForMultiPoint.coeff(1),
                this->multiTarget_Loc.coeff(1, idPt)+ this->integralRangeForMultiPoint.coeff(2),
                this->multiTarget_Loc.coeff(1, idPt)+ this->integralRangeForMultiPoint.coeff(3),
                this->integralRangeForMultiPoint.coeff(4),
                this->integralRangeForMultiPoint.coeff(5));//第二耗时
            this->solveWithMUMPS(mumpsSolver, isEvalAdjoint);//调用求解器求解

            // this->solveWithMUMPS(IsSymmetric, false, isEvalAdjoint); //最耗时//adjoint时候耗时翻数倍（8）
            this->eval_PPM_withIEmat(outField, outHs, outHp, 3);//不耗时
            this->simulationPPM.col(idPt*this->multiFreqNum+idFreq) << outField[0], outField[1], outField[2];
            this->simulationHs.col(idPt*this->multiFreqNum+idFreq) << outHs[0], outHs[1], outHs[2];
            this->simulationHp.col(idPt*this->multiFreqNum+idFreq) << outHp[0], outHp[1], outHp[2];
            this->yPred.coeffRef(idPt*this->multiFreqNum+idFreq) = this->multiTarget_Dir.col(idPt).dot(this->simulationHs.col(idPt*this->multiFreqNum+idFreq));
            if(isEvalAdjoint){
                this->matJacobi_E.row(idPt*this->multiFreqNum+idFreq) << this->jacobi_E_vecT;
                this->matJacobi_L.row(idPt*this->multiFreqNum+idFreq) << this->jacobi_L_vecT;
            }
            evalPt_time= evalTimeInfoChrono("run_eval_Pt", false);
            printf("idPt: %5d, freq: %6.0f, timeCost: %6.3f, Loc:(%7.1f, %7.1f, %7.1f), obsHs(A/m):(%8.5e, %8.5e)\n",
            idPt,this->multi_freqsForEachSource.coeff(idFreq), evalPt_time,
            0.5*this->multiSource_Loc.coeff(0,idPt)+0.5*this->multiTarget_Loc.coeff(0,idPt),
            0.5*this->multiSource_Loc.coeff(1,idPt)+0.5*this->multiTarget_Loc.coeff(1,idPt),
            0.5*this->multiSource_Loc.coeff(2,idPt)+0.5*this->multiTarget_Loc.coeff(2,idPt),
            this->multiTarget_Dir.col(idPt).dot(this->simulationHs.col(idPt*this->multiFreqNum+idFreq)).real(),
            this->multiTarget_Dir.col(idPt).dot(this->simulationHp.col(idPt*this->multiFreqNum+idFreq)).imag()
            );
        }//for pt
        freqs.clear();
        this->sourceFreqs.clear();
    }//for freqs
    evalTimeInfoChrono("runTotalSimulation", true);
}

void OctreeVFEM::getSimulationRes(Eigen::Map<Eigen::MatrixXcd> simulationPPM, bool isDirectional)
{
    if(isDirectional){
        for (uint64_t idPt = 0; idPt < this->multiSourceNum; idPt++){
            for (uint64_t idFreq = 0; idFreq < this->multiFreqNum; idFreq++){
                simulationPPM.coeffRef(idPt*this->multiFreqNum+idFreq, 0) = this->multiTarget_Loc.col(idPt).dot(this->simulationPPM.col(idPt*this->multiFreqNum+idFreq));
            }
        }
    }else{
        assert(simulationPPM.rows() == 3);
        assert(simulationPPM.cols() == this->multiSourceNum*this->multiFreqNum);
        simulationPPM = this->simulationPPM;
    }
}

void OctreeVFEM::runPrediction(bool IsSymmetric, bool isEvalAdjoint){
    std::vector<double> freqs;
    COMPLEX128_t *outField = new COMPLEX128_t[3];
    COMPLEX128_t *outHs = new COMPLEX128_t[3];
    COMPLEX128_t *outHp = new COMPLEX128_t[3];
    double evalPt_time, total_time; //计算时间
    this->isEvalAdjoint = isEvalAdjoint;
    uint64_t totalData = this->multiSourceNum*this->multiFreqNum;
    this->simulationPPM.resize(3, totalData);
    this->simulationHs.resize(3, totalData);
    this->simulationHp.resize(3, totalData);
    this->yPred.resize(totalData);
    if(isEvalAdjoint){
        this->matJacobi_E.resize(totalData, this->modelSize);
        this->matJacobi_L.resize(totalData, this->modelSize);
        this->jacobi_E_vecT.resize(1, this->modelSize);
        this->jacobi_L_vecT.resize(1, this->modelSize);
    }
    evalTimeInfoChrono("runTotalSimulation");
    this->checkConstrain();
    for (uint64_t idData = 0; idData < totalData; idData++){
        evalTimeInfoChrono("run_eval_Pt", false);
        freqs.push_back(this->multi_freqsForEachSource.coeff(idData));
        this->setSource(this->multiSource_Loc.col(idData),
                        this->multiSource_Dir.col(idData),
                        this->multi_momentForEachSource.coeff(idData),
                        (bool) this->multiSource_IsMagDipole.coeff(idData),
                        freqs);
        this->receiverDir = this->multiTarget_Dir.col(idData);
        //一次场是电场
        this->evalSystemPrimaryField_MagSource(false);//第四耗时//优化空间少
        this->assembleSystemMatrx_new(IsSymmetric, isEvalAdjoint);//第三耗时
        this->eval_IntegralEquationMatrix(this->multiTarget_Loc.col(idData).data(), 3,
            this->multiTarget_Loc.coeff(0, idData)+ this->integralRangeForMultiPoint.coeff(0),
            this->multiTarget_Loc.coeff(0, idData)+ this->integralRangeForMultiPoint.coeff(1),
            this->multiTarget_Loc.coeff(1, idData)+ this->integralRangeForMultiPoint.coeff(2),
            this->multiTarget_Loc.coeff(1, idData)+ this->integralRangeForMultiPoint.coeff(3),
            this->integralRangeForMultiPoint.coeff(4),
            this->integralRangeForMultiPoint.coeff(5));//第二耗时
        this->solveWithMUMPS(IsSymmetric, false, isEvalAdjoint); //最耗时//adjoint时候耗时翻数倍（8）
        this->eval_PPM_withIEmat(outField, outHs, outHp, 3);//不耗时
        this->simulationPPM.col(idData) << outField[0], outField[1], outField[2];
        this->simulationHs.col(idData) << outHs[0], outHs[1], outHs[2];
        this->simulationHp.col(idData) << outHp[0], outHp[1], outHp[2];
        this->yPred.coeffRef(idData) = this->multiTarget_Dir.col(idData).dot(this->simulationHs.col(idData));
        if(isEvalAdjoint){
            this->matJacobi_E.row(idData) << this->jacobi_E_vecT;
            this->matJacobi_L.row(idData) << this->jacobi_L_vecT;
        }
        evalPt_time= evalTimeInfoChrono("run_eval_Pt", false);
        printf("idPt: %5d, freq: %6.0f, timeCost: %6.3f, Loc:(%7.1f, %7.1f, %7.1f), obsHs(A/m):(%8.5e, %8.5e)\n",
        idData,this->multi_freqsForEachSource.coeff(idData), evalPt_time,
        0.5*this->multiSource_Loc.coeff(0,idData)+0.5*this->multiTarget_Loc.coeff(0,idData),
        0.5*this->multiSource_Loc.coeff(1,idData)+0.5*this->multiTarget_Loc.coeff(1,idData),
        0.5*this->multiSource_Loc.coeff(2,idData)+0.5*this->multiTarget_Loc.coeff(2,idData),
        this->multiTarget_Dir.col(idData).dot(this->simulationHs.col(idData)).real(),
        this->multiTarget_Dir.col(idData).dot(this->simulationHp.col(idData)).imag()
        );    
        freqs.clear();
        this->sourceFreqs.clear();
    }
    evalTimeInfoChrono("runTotalSimulation", true);
}

void OctreeVFEM::getSimulationHs(Eigen::Map<Eigen::MatrixXcd> simulationHs, bool isDirectional)
{
    if(isDirectional){
        for (uint64_t idPt = 0; idPt < this->multiSourceNum; idPt++){
            for (uint64_t idFreq = 0; idFreq < this->multiFreqNum; idFreq++){
                simulationHs.coeffRef(idPt*this->multiFreqNum+idFreq, 0) = this->multiTarget_Loc.col(idPt).dot(this->simulationHs.col(idPt*this->multiFreqNum+idFreq));
            }
        }
    }else{
        assert(simulationHs.rows() == 3);
        assert(simulationHs.cols() == this->multiSourceNum*this->multiFreqNum);
        simulationHs = this->simulationHs;
    }
}

void OctreeVFEM::saveSimulationRes(const std::string& filename)
{
    //正演结果保存到csv文件里
    //把全部的叶子节点信息输出到csv文件里
    std::ofstream file(filename);
    if (!file) {
        std::cerr << "can not open File: " << filename << std::endl;
        return;
    }
    file << "idPt,sFreq,sMomn,sIsMagDipole,sLocX,sLocY,sLocZ,sDirX,sDirY,sDirZ,rLocX,rLocY,rLocZ,rDirX,rDirY,rDirZ,Hsx(A/m),Hsy(A/m),Hsz(A/m),Hpz(A/m),Hsx(PPM),Hsy(PPM),Hsz(PPM)\n";
    for (uint64_t idPt = 0; idPt < this->multiSourceNum; idPt++){
        for (uint64_t idFreq = 0; idFreq < this->multiFreqNum; idFreq++){
            (//用括号把这个长段落括起来作为一个语句
            file <<idPt<<","<<this->multi_freqsForEachSource.coeff(idFreq)<<","
                <<this->multi_momentForEachSource.coeff(idFreq)<<","
                <<(bool) this->multiSource_IsMagDipole.coeff(idPt)<<","
                <<this->multiSource_Loc.coeff(0,idPt)<<","
                <<this->multiSource_Loc.coeff(1,idPt)<<","
                <<this->multiSource_Loc.coeff(2,idPt)<<","
                <<this->multiSource_Dir.coeff(0,idPt)<<","
                <<this->multiSource_Dir.coeff(1,idPt)<<","
                <<this->multiSource_Dir.coeff(2,idPt)<<","
                <<this->multiTarget_Loc.coeff(0,idPt)<<","
                <<this->multiTarget_Loc.coeff(1,idPt)<<","
                <<this->multiTarget_Loc.coeff(2,idPt)<<","
                <<this->multiTarget_Dir.coeff(0,idPt)<<","
                <<this->multiTarget_Dir.coeff(1,idPt)<<","
                <<this->multiTarget_Dir.coeff(2,idPt)<<","
                <<this->simulationHs.coeff(0,idPt*this->multiFreqNum+idFreq)<<","
                <<this->simulationHs.coeff(1,idPt*this->multiFreqNum+idFreq)<<","
                <<this->simulationHs.coeff(2,idPt*this->multiFreqNum+idFreq)<<","
                <<this->simulationHp.coeff(2,idPt*this->multiFreqNum+idFreq)<<","
                <<this->simulationPPM.coeff(0,idPt*this->multiFreqNum+idFreq)<<","
                <<this->simulationPPM.coeff(1,idPt*this->multiFreqNum+idFreq)<<","
                <<this->simulationPPM.coeff(2,idPt*this->multiFreqNum+idFreq)
                << "\n"
            );
        }//endFreq
    }//endPt
    file.close();
    std::cout << "Saved simulation result to " << filename << std::endl;
}

void OctreeVFEM::updateSimulationModel(const Eigen::VectorXcd &x)
{
    assert(x.size() == this->modelSize);
    int cellNUM = this->totalLeafCellPtr.size();
    this->materials.push_back(this->materials[this->TOTAL]);//把前一个模型指针放到最后
    Eigen::Map<Eigen::VectorXcd> oldTOTAL(this->materials.back(), cellNUM);
    this->materials.push_back(this->materials[this->MODEL]);//把前一个模型指针放到最后
    Eigen::Map<Eigen::VectorXcd> oldMod(this->materials.back(), this->modelSize);

    this->materials[this->TOTAL] = new COMPLEX128_t[cellNUM];//创建新的模型
    this->materials[this->MODEL] = new COMPLEX128_t[this->modelSize];//创建新的模型
    Eigen::Map<Eigen::VectorXcd> newTOTAL(this->materials[this->TOTAL], cellNUM);
    Eigen::Map<Eigen::VectorXcd> newMod(this->materials[this->MODEL], this->modelSize);
    
    newMod = x;
    
    newTOTAL = oldTOTAL + this->updateModelMatrix*(newMod - oldMod);
    
}

void OctreeVFEM::saveObsData(const std::string & filename)
{
    //观测数据保存到csv文件里
    //把全部的叶子节点信息输出到csv文件里
    std::ofstream file(filename);
    if (!file) {
        std::cerr << "can not open File: " << filename << std::endl;
        return;
    }
    file << "#total spatial point number,total frequency number,rows number,columns number"<<std::endl;
    file <<this->multiSourceNum<<","<<this->multiFreqNum<<","<<this->multiSourceNum*this->multiFreqNum<<",33"<< std::endl;
    file << "idPt,idFreq,sFreq,sMomn,sIsMagDipole,sLocX,sLocY,sLocZ,sDirX,sDirY,sDirZ,rLocX,rLocY,rLocZ,rDirX,rDirY,rDirZ,obsHs(A/m)real,obsHs(A/m)imag,Hsx(A/m)real,Hsx(A/m)imag,Hsy(A/m)real,Hsy(A/m)imag,Hsz(A/m)real,Hsz(A/m)imag,Hpz(A/m)real,Hpz(A/m)imag,Hsx(PPM)real,Hsx(PPM)imag,Hsy(PPM)real,Hsy(PPM)imag,Hsz(PPM)real,Hsz(PPM)imag"<<std::endl;
    uint64_t idData;
    for (uint64_t idPt = 0; idPt < this->multiSourceNum; idPt++){
        for (uint64_t idFreq = 0; idFreq < this->multiFreqNum; idFreq++){
            idData = idPt*this->multiFreqNum+idFreq;
            (//用括号把这个长段落括起来作为一个语句
            file <<idPt<<","<<idFreq<<","
                <<this->multi_freqsForEachSource.coeff(idFreq)<<","
                <<this->multi_momentForEachSource.coeff(idFreq)<<","
                <<(bool) this->multiSource_IsMagDipole.coeff(idPt)<<","
                <<this->multiSource_Loc.coeff(0,idPt)<<","
                <<this->multiSource_Loc.coeff(1,idPt)<<","
                <<this->multiSource_Loc.coeff(2,idPt)<<","
                <<this->multiSource_Dir.coeff(0,idPt)<<","
                <<this->multiSource_Dir.coeff(1,idPt)<<","
                <<this->multiSource_Dir.coeff(2,idPt)<<","
                <<this->multiTarget_Loc.coeff(0,idPt)<<","
                <<this->multiTarget_Loc.coeff(1,idPt)<<","
                <<this->multiTarget_Loc.coeff(2,idPt)<<","
                <<this->multiTarget_Dir.coeff(0,idPt)<<","
                <<this->multiTarget_Dir.coeff(1,idPt)<<","
                <<this->multiTarget_Dir.coeff(2,idPt)<<","
                <<this->yPred.coeff(idData).real()<<","
                <<this->yPred.coeff(idData).imag()<<","
                <<this->simulationHs.coeff(0,idData).real()<<","
                <<this->simulationHs.coeff(0,idData).imag()<<","
                <<this->simulationHs.coeff(1,idData).real()<<","
                <<this->simulationHs.coeff(1,idData).imag()<<","
                <<this->simulationHs.coeff(2,idData).real()<<","
                <<this->simulationHs.coeff(2,idData).imag()<<","
                <<this->simulationHp.coeff(2,idData).real()<<","
                <<this->simulationHp.coeff(2,idData).imag()<<","
                <<this->simulationPPM.coeff(0,idData).real()<<","
                <<this->simulationPPM.coeff(0,idData).imag()<<","
                <<this->simulationPPM.coeff(1,idData).real()<<","
                <<this->simulationPPM.coeff(1,idData).imag()<<","
                <<this->simulationPPM.coeff(2,idData).real()<<","
                <<this->simulationPPM.coeff(2,idData).imag()
                <<std::endl);
        }//endFreq
    }//endPt
    file.close();
    std::cout << "Saved simulation result to " << filename << std::endl;
}

void OctreeVFEM::readObsData(const std::string &filename)
{
    std::ifstream file(filename);
    assert(file.is_open());
    std::string line;
    //跳过第一行标题
///////////////////////////////////////////////
    std::getline(file, line);//标题行
    std::getline(file, line);//基本信息
    std::vector<std::string> items;
    std::string item;
    items.clear();
    std::istringstream ssLine(line);
    while (std::getline(ssLine, item, ',')){//必须用单引号，否则会报错
        items.push_back(item);
    }
    assert(items.size() == 4);//这一行应该有4各个数据
    this->multiSourceNum = std::stoul(items[0]);
    this->multiFreqNum = std::stoul(items[1]);
    uint64_t totalDataNum = std::stoul(items[2]);
    assert(std::stoul(items[2]) == this->multiSourceNum*this->multiFreqNum);
    uint64_t itemsNum = std::stoul(items[3]);
///////////////////////////////////////////////
//初始化数据
    this->multiSource_Loc.resize(3, totalDataNum);
    this->multiSource_Dir.resize(3, totalDataNum);
    this->multiTarget_Loc.resize(3, totalDataNum);
    this->multiTarget_Dir.resize(3, totalDataNum);
    this->multiSource_IsMagDipole.resize(totalDataNum,1);
    this->multi_momentForEachSource.resize(totalDataNum,1);
    this->multi_freqsForEachSource.resize(totalDataNum,1);
    this->yObs.resize(totalDataNum);
///////////////////////////////////////////////
//读取数据
    std::getline(file, line);//标题行
    uint64_t idData = 0, dShift=2;
    while (std::getline(file, line)){
        items.clear();
        std::istringstream ssLineData(line);
        while (std::getline(ssLineData, item, ',')){
            items.push_back(item);
        }
        assert(items.size() == itemsNum);//这一行应该有itemsNum个数据
        this->multi_freqsForEachSource.coeffRef(idData) = std::stod(items[dShift+0]);
        this->multi_momentForEachSource.coeffRef(idData)= std::stod(items[dShift+1]);
        this->multiSource_IsMagDipole.coeffRef(idData) = std::stoul(items[dShift+2]);
        this->multiSource_Loc.col(idData) << std::stod(items[dShift+3]), std::stod(items[dShift+4]), std::stod(items[dShift+5]);
        this->multiSource_Dir.col(idData) << std::stod(items[dShift+6]), std::stod(items[dShift+7]), std::stod(items[dShift+8]);
        this->multiTarget_Loc.col(idData) << std::stod(items[dShift+9]), std::stod(items[dShift+10]), std::stod(items[dShift+11]);
        this->multiTarget_Dir.col(idData) << std::stod(items[dShift+12]), std::stod(items[dShift+13]), std::stod(items[dShift+14]);
        this->yObs.coeffRef(idData) = {std::stod(items[dShift+15]), std::stod(items[dShift+16])};
        idData++;
    }
    file.close();
}

void OctreeVFEM::setObsData(const Eigen::VectorXcd& yObs){
    assert(yObs.size() == this->multiSourceNum*this->multiFreqNum);
    this->yObs = yObs;
}

void OctreeVFEM::setRefModel(const Eigen::VectorXcd &xRef){
    assert(xRef.size() == this->modelSize);
    this->xRef = xRef;
}

void OctreeVFEM::setInvInitModel(const Eigen::VectorXcd &xInv){
    assert(xInv.size() == this->modelSize);
    this->xInv = xInv;
}

void OctreeVFEM::getModel(Eigen::VectorXcd & model)
{
    Eigen::Map<Eigen::VectorXcd> modthis(this->materials[this->MODEL], this->modelSize);
    model = modthis;
}

void OctreeVFEM::genConstraintWm()
{
    //遍历全部模型单元
    OcTreeCell* neighborCell[6];//指针数组
    std::vector<Eigen::Triplet<double>> tripletList_x, tripletList_y, tripletList_z;
    tripletList_x.reserve(this->modelSize);
    tripletList_y.reserve(this->modelSize);
    tripletList_z.reserve(this->modelSize);
    for(auto cellPtr : this->modCellsPtr){
        //获取相邻单元
        cellPtr->getNeighborCell(neighborCell, 6);
        //检测三个方向
        //不为空，则本单元不在x方向边界，有相邻单元
        //不为负数说明相邻单元为模型单元
        if(neighborCell[FaceIndex::RIGHT]!=NULL && neighborCell[FaceIndex::RIGHT]->modIndex>=0){
            tripletList_x.push_back(Eigen::Triplet<double>(cellPtr->modIndex, cellPtr->modIndex, -1));
            tripletList_x.push_back(Eigen::Triplet<double>(cellPtr->modIndex, neighborCell[FaceIndex::RIGHT]->modIndex, 1));
        }
        if(neighborCell[FaceIndex::BACK]!=NULL && neighborCell[FaceIndex::BACK]->modIndex>=0){
            tripletList_y.push_back(Eigen::Triplet<double>(cellPtr->modIndex, cellPtr->modIndex, -1));
            tripletList_y.push_back(Eigen::Triplet<double>(cellPtr->modIndex, neighborCell[FaceIndex::BACK]->modIndex, 1));
        }
        if(neighborCell[FaceIndex::TOP]!=NULL && neighborCell[FaceIndex::TOP]->modIndex>=0){
            tripletList_z.push_back(Eigen::Triplet<double>(cellPtr->modIndex, cellPtr->modIndex, -1));
            tripletList_z.push_back(Eigen::Triplet<double>(cellPtr->modIndex, neighborCell[FaceIndex::TOP]->modIndex, 1));
        }
    }
    //生成矩阵
    this->matWmTWm.resize(this->modelSize, this->modelSize);
    this->matWmTWm_diff1_x.resize(this->modelSize, this->modelSize);
    this->matWmTWm_diff1_y.resize(this->modelSize, this->modelSize);
    this->matWmTWm_diff1_z.resize(this->modelSize, this->modelSize);
    this->matWmTWm.setIdentity();
    this->matWmTWm_diff1_x.setZero();
    this->matWmTWm_diff1_y.setZero();
    this->matWmTWm_diff1_z.setZero();
    this->matWmTWm_diff1_x.setFromTriplets(tripletList_x.begin(), tripletList_x.end());
    this->matWmTWm_diff1_y.setFromTriplets(tripletList_y.begin(), tripletList_y.end());
    this->matWmTWm_diff1_z.setFromTriplets(tripletList_z.begin(), tripletList_z.end());
    this->matWmTWm_diff1_x = this->matWmTWm_diff1_x.transpose()*this->matWmTWm_diff1_x;
    this->matWmTWm_diff1_y = this->matWmTWm_diff1_y.transpose()*this->matWmTWm_diff1_y;
    this->matWmTWm_diff1_z = this->matWmTWm_diff1_z.transpose()*this->matWmTWm_diff1_z;
    this->matWmTWm_diff1_x.makeCompressed();
    this->matWmTWm_diff1_y.makeCompressed();
    this->matWmTWm_diff1_z.makeCompressed();
}

void OctreeVFEM::genDataConstraintWy()
{
    this->matWyTWy.resize(this->multiSourceNum*this->multiFreqNum, this->multiSourceNum*this->multiFreqNum);
    this->matWyTWy.setIdentity();
}

void OctreeVFEM::setlambda(double lambda_m, double lambda_diff1_x, double lambda_diff1_y, double lambda_diff1_z)
{
    assert(lambda_m>=0);
    assert(lambda_diff1_x>=0);
    assert(lambda_diff1_y>=0);
    assert(lambda_diff1_z>=0);
    this->lambda_m = lambda_m;
    this->lambda_diff1_x = lambda_diff1_x;
    this->lambda_diff1_y = lambda_diff1_y;
    this->lambda_diff1_z = lambda_diff1_z;
}

double OctreeVFEM::operator()(const Eigen::VectorXcd &x, Eigen::VectorXcd &yPred, Eigen::VectorXcd &yRes, Eigen::SparseMatrix<COMPLEX128_t> &matJacobi, Eigen::VectorXcd &grad_x)
{
    // set model;
    this->updateSimulationModel(x);
    // simulation yPred;
    this->runPrediction(true, true);//
    Eigen::Map<Eigen::MatrixXcd> simulationYpred(yPred.data(), this->multiSourceNum*this->multiFreqNum, 1);
    this->getSimulationHs(simulationYpred, true);
    // simulation yPred;
    yRes = yPred - this->yObs;
    matJacobi = (this->matJacobi_E + this->matJacobi_L).sparseView();
    grad_x = matJacobi.transpose()*this->matWyTWy*yRes;
    double fx = (yRes.squaredNorm() 
            + this->lambda_m*x.squaredNorm()
            + this->lambda_diff1_x*(this->matWmTWm_diff1_x*x).squaredNorm() 
            + this->lambda_diff1_y*(this->matWmTWm_diff1_y*x).squaredNorm() 
            + this->lambda_diff1_z*(this->matWmTWm_diff1_z*x).squaredNorm()
                );
    return fx;
}

int OctreeVFEM::gaussNewtonInversion()
{
    
    this->genDataConstraintWy();
    
    this->genConstraintWm();
    
    std::vector<Eigen::SparseMatrix<double>> listMatWxTWx; 
    std::vector<Eigen::VectorXcd> listVec_xk_xRef;
    std::vector<double> listLambda;
    listMatWxTWx.push_back(this->matWmTWm);
    listMatWxTWx.push_back(this->matWmTWm_diff1_x);
    listMatWxTWx.push_back(this->matWmTWm_diff1_y);
    listMatWxTWx.push_back(this->matWmTWm_diff1_z);
    listVec_xk_xRef.push_back(this->xRef);
    listVec_xk_xRef.push_back(this->xRef);
    listVec_xk_xRef.push_back(this->xRef);
    listVec_xk_xRef.push_back(this->xRef);
    listLambda.push_back(this->lambda_m);
    listLambda.push_back(this->lambda_diff1_x);
    listLambda.push_back(this->lambda_diff1_y);
    listLambda.push_back(this->lambda_diff1_z);
    double fmin;//最小化的目标函数值
    int k; //迭代次数
    
    k = GaussNewtonInvInClass(this, fmin, this->xInv, this->yObs, this->yPred, this->yRes, this->matWyTWy, listMatWxTWx, listVec_xk_xRef, listLambda);
    
    return k;
}

void OctreeVFEM::collectCells(std::vector<OcTreeCell *> &cellsVec, std::vector<int64_t> &cellModIndex, double xIntRange_min, double xIntRange_max, double yIntRange_min, double yIntRange_max, double zIntRange_min, double zIntRange_max)
{
    // std::vector<OcTreeCell*> leafVec;
    // std::vector<uint64_t> leafMortonCode;
    // this->root->getLeafNodes(leafMortonCode, leafVec);
    cellsVec.clear();
    cellModIndex.clear();
    cellsVec.reserve(this->totalLeafCellPtr.size());
    cellModIndex.reserve(this->totalLeafCellPtr.size());
    int64_t cellIndex=0;
    for(auto leafCellPtr : this->totalLeafCellPtr){
        if(leafCellPtr->center.x>=xIntRange_min && leafCellPtr->center.x<=xIntRange_max && leafCellPtr->center.y>=yIntRange_min && leafCellPtr->center.y<=yIntRange_max && leafCellPtr->center.z>=zIntRange_min && leafCellPtr->center.z<=zIntRange_max){
            cellsVec.push_back(leafCellPtr);
            cellModIndex.push_back(this->index_cellToMod[cellIndex]);
        }//endif
        cellIndex++;
    }//endfor
    cellsVec.shrink_to_fit();
    cellModIndex.shrink_to_fit();
}