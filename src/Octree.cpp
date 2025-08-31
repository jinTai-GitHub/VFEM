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

void OcTreeCell::divideWithMetralFunc(uint64_t &MaxDepth, uint64_t &innerDepth, uint64_t &minDepth, COMPLEX128_t metrial,double *inRangePtr, uint64_t rangeLen, std::function<double(double, double, double)> lenToOuterFace, const int& insideMinDepth)
{
    // lenToOuterFace 调用返回值小于0即该点位于内部，大于0即该点位于外部
    //objRangePtr 为物体范围数组[xmin,xmax,ymin,ymax,zmin,zmax]，
    //len为长度，用一个六面体包围该物体,输入
    //什么情况下需要剖分：八个子节点有在内部也有在外部的
    //判断inRangePtr指定的区域和本单元是否相交，不相交直接跳过对本单元的处理
    // if(this->depth >= MaxDepth) return;//若本单元深度已经达到最大深度且8个节点全处于内部，则不再细分直接返回
    if(!this->isLeaf()){//如果不是叶子，处理子节点，然后返回
        for (int i = 0; i < 8; ++i) {
            this->childrenPtr[i]->divideWithMetralFunc(MaxDepth,innerDepth, minDepth, metrial, inRangePtr, rangeLen, lenToOuterFace, insideMinDepth);
        }//endfor
        return;//本单元已经细分，直接返回
    }//endif    

    //本单元是叶子，需要判断是否需要细分
    Eigen::VectorXd myBBox(6);
    myBBox << this->center.x - this->halfSize.x, this->center.x + this->halfSize.x,
              this->center.y - this->halfSize.y, this->center.y + this->halfSize.y,
              this->center.z - this->halfSize.z, this->center.z + this->halfSize.z;
    /*判断本单元与物体，关系: 
    1. 完全不相交，直接返回
    2. 完全包含，直接赋值
    3. 部分相交，细分, 子节点调用*/

    /*完全包含， 赋值并返回, 若设置内部全部剖分到指定深度，就再剖分一下*/
    bool isFullyInside = (inRangePtr[0] <= myBBox(0) && inRangePtr[1] >= myBBox(1) &&
                         inRangePtr[2] <= myBBox(2) && inRangePtr[3] >= myBBox(3) &&
                         inRangePtr[4] <= myBBox(4) && inRangePtr[5] >= myBBox(5));
    if (isFullyInside) {
        this->metrial = metrial;
        if (insideMinDepth>=0 && this->depth < insideMinDepth){//default value is -1
            this->subdivide(MaxDepth, insideMinDepth);/*会自动复制本单元的mertial*/
        }
        return;
    }

    /*完全不相交，直接返回*/
    bool isFullyOutside = (inRangePtr[0] > myBBox(1) || inRangePtr[1] < myBBox(0) ||
                          inRangePtr[2] > myBBox(3) || inRangePtr[3] < myBBox(2) ||
                          inRangePtr[4] > myBBox(5) || inRangePtr[5] < myBBox(4));
    if (isFullyOutside) {
        return;
    }
    /*部分相交，1.如果已经达到了最大剖分深度，判断占比，赋值退出；
    2.没有达到最大深度，细分, 子节点调用*/
    if (this->depth >= MaxDepth) {
        double centerIsInside = lenToOuterFace(this->center.x, this->center.y, this->center.z) < 0.0;
        if (centerIsInside) this->metrial = metrial;
        return;//本单元已经细分，直接返回
    }else{
        this->subdivide(MaxDepth, minDepth);
        for (int i = 0; i < 8; ++i) {
            this->childrenPtr[i]->divideWithMetralFunc(MaxDepth,innerDepth, minDepth, metrial, inRangePtr, rangeLen, lenToOuterFace, insideMinDepth);
        }
    }

#if false
    if(!this->isLeaf()){//如果不是叶子，处理子节点，然后返回
        for (int i = 0; i < 8; ++i) {
            this->childrenPtr[i]->divideWithMetralFunc(MaxDepth,innerDepth, minDepth, metrial, inRangePtr, rangeLen, lenToOuterFace, insideMinDepth);
        }//endfor
        return;//本单元已经细分，直接返回
    }//endif
    //本单元是叶子，需要判断是否需要细分
    if(inRangePtr[0] > this->center.x + this->halfSize.x || inRangePtr[1] < this->center.x - this->halfSize.x ||
    inRangePtr[2] > this->center.y + this->halfSize.y || inRangePtr[3] < this->center.y - this->halfSize.y || inRangePtr[4] > this->center.z + this->halfSize.z || inRangePtr[5] < this->center.z - this->halfSize.z){
        return;
    }else{
        double centerIsInside=lenToOuterFace(this->center.x, this->center.y, this->center.z) < 0.0;
        if(this->depth >= MaxDepth){//该返回了
            if(centerIsInside) this->metrial = metrial;
            return;
        }
        //还能剖分，不到最大深度
        bool childIsInside[8];
        bool shouldDivide = false; 
        for (int i = 0; i < 8; ++i) {
            childIsInside[i] = lenToOuterFace(this->center.x + this->halfSize.x * ((i & 1) ? 1 : -1),this->center.y + this->halfSize.y * ((i & 2) ? 1 : -1),this->center.z + this->halfSize.z * ((i & 4) ? 1 : -1)) < 0.0;
            //只要有一个子节点不在内部，则需要细分
            if(childIsInside[i]!=centerIsInside) {//子节点和中心点情况不一致// 说明他们之间存在界面，而现在又不到最大深度，细化！
                shouldDivide = true; 
                break;//停止遍历子节点
            }
        }//endfor
        if(shouldDivide){//需要细分
            this->subdivide(MaxDepth, minDepth);
            for (int i = 0; i < 8; ++i) {
                this->childrenPtr[i]->divideWithMetralFunc(MaxDepth,innerDepth, minDepth, metrial, inRangePtr, rangeLen, lenToOuterFace, insideMinDepth);
            }//endfor
        }else{//不需要细分
            //本单元的8个子节点都在内部，直接赋值
            if (centerIsInside)this->metrial = metrial;
            //(内部细分到指定深度？)
            if (insideMinDepth>=0 && this->depth < insideMinDepth){//default value is -1
                this->subdivide(MaxDepth, insideMinDepth);
            }
        }//endif
        // //可能相交，该区域至少一个角点在本单元内部，最多就是全部在单元内部
        // if(this->depth >= MaxDepth && lenToOuterFace(this->center.x, this->center.y, this->center.z) < 0.0){
        //     this->metrial = metrial;
        //     return;
        // }else{
        //     //不细分的条件，本单元8个子节点完全处于内部； 
        //     //部分处于内部，则细分以细化边界，若全部处于外部，则细分以找到边界
        //     //如果已经达到最大深度，直接判断是否赋值
        //     bool isInside[8];
        //     bool shouldDivide = false; 
        //     for (int i = 0; i < 8; ++i) {
        //         isInside[i] = lenToOuterFace(this->center.x + this->halfSize.x * ((i & 1) ? 1 : -1),this->center.y + this->halfSize.y * ((i & 2) ? 1 : -1),this->center.z + this->halfSize.z * ((i & 4) ? 1 : -1)) < 0.0;
        //         //只要有一个子节点不在内部，则需要细分
        //         if(!isInside[i]) shouldDivide = true; 
        //     }//endfor
        //     if(shouldDivide && this->depth < MaxDepth){//需要细分
        //         this->subdivide(MaxDepth, minDepth);
        //         for (int i = 0; i < 8; ++i) {
        //             this->childrenPtr[i]->divideWithMetralFunc(MaxDepth,innerDepth, minDepth, metrial, inRangePtr, rangeLen, lenToOuterFace);
        //         }//endfor
        //     }else{//不需要细分
        //         //本单元的8个子节点都在内部，直接赋值
        //         this->metrial = metrial;
        //         // this->subdivide(MaxDepth, innerDepth);//(内部细分到指定深度？)
        //     }//endif
        // }
    }//endif
#endif

}//endfunc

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
    // 获取和本单元相邻的6个单元指针，返回值可能为null(本单元在边界上),否则指向邻居单元,邻居单元可能是比本单元大的单元，不会返回更小的单元
    //也就是说可能返回的不是叶子节点，而是叶子节点的父节点，而这个父节点和本节点的深度相同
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
        }else{//不存在单元，或者邻居单元深度等于本单元。不存在悬挂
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
        {//第2个面/*是面中心的悬挂边*/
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
    Eigen::Map<Eigen::VectorXd> outVecFuns(outVecFunsPtr, 3*12);
    outVecFuns<<        0.25*(1-eta)*(1-zeta), 0., 0.,
                        0.25*(1+eta)*(1-zeta), 0., 0.,
                        0.25*(1-eta)*(1+zeta), 0., 0.,
                        0.25*(1+eta)*(1+zeta), 0., 0.,
                    0., 0.25*(1-xi)*(1-zeta), 0.,
                    0., 0.25*(1-xi)*(1+zeta), 0.,
                    0., 0.25*(1+xi)*(1-zeta), 0.,
                    0., 0.25*(1+xi)*(1+zeta), 0.,
                0., 0., 0.25*(1-xi)*(1-eta),
                0., 0., 0.25*(1+xi)*(1-eta),
                0., 0., 0.25*(1-xi)*(1+eta),
                0., 0., 0.25*(1+xi)*(1+eta) ;
    return;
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
    // 如何检测输入数组大小必须为(3, 12)？
    Eigen::Map<Eigen::VectorXd> outVecFuns(outVecFunsPtr, 3*12);
    outVecFuns<< 0.0, -(1.0-eta)/lz,  (1.0-zeta)/ly,
                 0.0, -(1.0+eta)/lz, -(1.0-zeta)/ly,
                 0.0,  (1.0-eta)/lz,  (1.0+zeta)/ly,
                 0.0,  (1.0+eta)/lz, -(1.0+zeta)/ly,
         (1.0-xi)/lz,           0.0, -(1.0-zeta)/lx,
        -(1.0-xi)/lz,           0.0, -(1.0+zeta)/lx,
         (1.0+xi)/lz,           0.0,  (1.0-zeta)/lx,
        -(1.0+xi)/lz,           0.0,  (1.0+zeta)/lx,
        -(1.0-xi)/ly,  (1.0-eta)/lx,            0.0,
        -(1.0+xi)/ly, -(1.0-eta)/lx,            0.0,
         (1.0-xi)/ly,  (1.0+eta)/lx,            0.0,
         (1.0+xi)/ly, -(1.0+eta)/lx,            0.0 ;
    outVecFuns.array() *= 0.5;
    return;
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
    int rank,flag;
    MPI_Initialized(&flag);//检查MPI是否已经初始化
    if (flag) {
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        if (rank == 0) {
            printf("octree Genetate, halfSize: %.4f, %.4f, %.4f\n", this->halfSize.x, this->halfSize.y, this->halfSize.z);
        }
    }else{
        printf("octree Genetate, halfSize: %.4f, %.4f, %.4f\n", this->halfSize.x, this->halfSize.y, this->halfSize.z);
    }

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
    this->matMBlock_4x4_depth.resize(this->maxDepth+1);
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
        this->matMBlock_4x4_depth[idx] = (lx*ly*lz)/36*OcTreeCell::matMbase_4x4();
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
void Octree::subdivideWithMetralFunc(uint64_t MaxDepth,uint64_t innerDepth, COMPLEX128_t metrial, double *inRangePtr, uint64_t rangeLen, std::function<double(double, double, double)> lenToOuterFace, const int& insideMinDepth)
{
    MaxDepth = MaxDepth <= this->maxDepth ? MaxDepth:this->maxDepth;
    this->root->divideWithMetralFunc(MaxDepth, innerDepth, this->minDepth, metrial, inRangePtr, rangeLen,  lenToOuterFace, insideMinDepth);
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
    //设置新的顶点指针数组
    this->totalVertexPtr = new vec3*[vertexPtrList.size()];
    addID=0;
    for(auto vertexPtr : vertexPtrList){//因为是用list存贮的，变成数组
        this->totalVertexPtr[addID] = vertexPtr;
        addID++;
    }
    vertexPtrList.clear();
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if(rank==0){
        printf("grid totalCell Num: %lld\n", this->totalLeafCellPtr.size());
        printf("finished set edge Index, total Edge num: %lld\n", this->totalIndexEdgeNum);
        printf("finished set vertex Index, total vertex num: %lld\n", this->totalVertexNum);
    }
}

void Octree::setEdgeConstrainType(uint64_t edgeConstrainType){
    assert(edgeConstrainType==EDGEINDEX_COMPLEX || edgeConstrainType==EDGEINDEX_SIMPLE);
    this->edgeConstrainType = edgeConstrainType;
}

void Octree::writeEdgeLoc(const std::string &filename)
{
    if(this->totalEdgesPtr){
        FILE *file = fopen(filename.c_str(), "w");//打开文件
        //检查是否成功打开
        if (file == NULL) {
            printf("Error opening file!\n");
            return;}
        fprintf(file, "EdgeCenterX, EdgeCenterY, EdgeCenterZ, EdgeDirX, EdgeDirY, EdgeDirZ\n");
        for (uint64_t i = 0; i < this->totalIndexEdgeNum; ++i) {//遍历全部顶点
            double lenX = this->totalEdgesPtr[i]->endPtr->x - this->totalEdgesPtr[i]->startPtr->x;
            double lenY = this->totalEdgesPtr[i]->endPtr->y - this->totalEdgesPtr[i]->startPtr->y;
            double lenZ = this->totalEdgesPtr[i]->endPtr->z - this->totalEdgesPtr[i]->startPtr->z;
            double length = std::sqrt(lenX * lenX + lenY * lenY + lenZ * lenZ);
            fprintf(file, "%lf, %lf, %lf, %lf, %lf, %lf\n", 
            this->totalEdgesPtr[i]->centerPtr->x, this->totalEdgesPtr[i]->centerPtr->y, this->totalEdgesPtr[i]->centerPtr->z, lenX / length, lenY / length, lenZ / length);
        }
        fclose(file);
    }
}

void Octree::locateCell(double *inLocPtr, uint64_t locLen, OcTreeCell*& outCellPtr)
{
    assert(locLen==3);
    this->root->locateCell(inLocPtr, locLen, outCellPtr);
    return;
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
    // std::string filenameStr(filename);
    std::filesystem::path filePath(filename);
    if(!std::filesystem::exists(filePath.parent_path())) std::filesystem::create_directories(filePath.parent_path());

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

void Octree::subdividePoints(double* locPts, const uint64_t ptNum, const uint64_t ptDepth){
    static std::shared_ptr<spdlog::logger> _logger = spdlog::get(GLOBAL_LOGGER_JINTAI);
    for(uint64_t i = 0; i < ptNum; ++i){
        OcTreeCell* leafCellPtr =nullptr;/*reset pointer*/
        this->locateCell(locPts+i*3, 3, leafCellPtr);/*寻找该点在本octree中哪个*叶子*单元, 可能不在（nullptr）*/
        if (leafCellPtr == nullptr) continue;/*不在本octree中，跳过*/
        /*一个循环体，不停地剖分直到达到指定深度ptDepth*/
        int startDepth = leafCellPtr->depth;
        while(leafCellPtr->depth < ptDepth){/*如果*叶子*单元的深部没达到给定值，剖分该叶子单元*/
            leafCellPtr->subdivide(this->maxDepth, this->minDepth);
            leafCellPtr->locateCell(locPts+i*3, 3, leafCellPtr);/*寻找该点在本leafCellPtr中哪个*叶子*单元, 必定在*/
            assert(leafCellPtr!=nullptr && "it should be a valid cell, as the point is in the cell");
        }/*此时单元的深度应该达到要求了*/
    }//end for pts
    return;
}