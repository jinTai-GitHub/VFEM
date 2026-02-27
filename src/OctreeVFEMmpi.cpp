#include "OctreeVFEMmpi.h"
#include "OctreeVFEMmpi_auto.cpp"
OctreeVFEMmpi::OctreeVFEMmpi(vec3 center, COMPLEX128_t metrial, vec3 halfSize, uint64_t maxDepth, uint64_t minDepth):Octree(center, metrial, halfSize, maxDepth, minDepth){
    this->ElecFieldPrimary= nullptr;
    this->ElecFieldSecondary= nullptr;
}

OctreeVFEMmpi::~OctreeVFEMmpi(){}

void OctreeVFEMmpi::updateIndex()
{
    if(this->totalLeafCellPtr.size()!=0){
        this->totalLeafCellMortonCode.clear();
        this->totalLeafCellPtr.clear();
    }//endif 如果已经有，说明编码过，重新来，清空
    this->IECells_index_version++;//更新积分方程单元版本号

    this->root->getLeafNodes(this->totalLeafCellMortonCode, this->totalLeafCellPtr);//获取单元信息
    // this->updateMaterialsMatrix();//更新材料矩阵，与单元信息对应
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
    this->analyzePrefix = "mumps_C"+std::to_string(this->totalLeafCellPtr.size())+"E"+std::to_string(this->totalIndexEdgeNum) + "V"+std::to_string(this->totalVertexNum);
    if(rank==0){
        this->logger->info("octree.updateIndex: grid totalCell Num: {}", this->totalLeafCellPtr.size());
        this->logger->info("octree.updateIndex: finished set edge Index, total Edge num: {}", this->totalIndexEdgeNum);
        this->logger->info("octree.updateIndex: finished set vertex Index, total vertex num: {}", this->totalVertexNum);
        this->logger->info("analyzePrefix: {}", this->analyzePrefix);
    }
}

void OctreeVFEMmpi::setMultiPointInfo(Eigen::Map<Eigen::MatrixXd> multiSource_Loc, Eigen::Map<Eigen::MatrixXd> multiSource_Dir, Eigen::Map<Eigen::MatrixXd> multiTarget_Loc, Eigen::Map<Eigen::MatrixXd> multiTarget_Dir, Eigen::Map<Eigen::MatrixXi> multiSource_IsMagDipole){
    //源和接受点性质
    //全部复制
    this->multiSource_Loc = multiSource_Loc;
    this->multiSource_Dir = multiSource_Dir;
    this->multiTarget_Loc = multiTarget_Loc;
    this->multiTarget_Dir = multiTarget_Dir;
    this->multiSource_IsMagDipole = multiSource_IsMagDipole;
    this->multiSourceNum = multiSource_IsMagDipole.size();
}

void OctreeVFEMmpi::setInfoForEachSource(Eigen::Map<Eigen::MatrixXd> multi_momentForEachSource,Eigen::Map<Eigen::MatrixXd> multi_freqsForEachSource){
    this->multi_momentForEachSource = multi_momentForEachSource;
    this->multi_freqsForEachSource = multi_freqsForEachSource;
    this->multiFreqNum = multi_freqsForEachSource.size();
}

void OctreeVFEMmpi::setIntegralRangeForMultiPoint(double xIntRange_min, double xIntRange_max, double yIntRange_min, double yIntRange_max, double zIntRange_min, double zIntRange_max){
    this->integralRangeForMultiPoint.resize(6,1);
    this->integralRangeForMultiPoint << xIntRange_min, xIntRange_max, yIntRange_min, yIntRange_max, zIntRange_min, zIntRange_max;
}


void OctreeVFEMmpi::gatherSimulationInfo()
{
    int rank,size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int root = 0;
    if (rank == 0) {//让其他节点过来这个函数
        int task =3;
        MPI_Bcast(&task, 1, MPI_INT, root, MPI_COMM_WORLD);
        assert(std::abs(this->backgroundEC_Green)>1e-20 && "please check the backgroundEC_Green, is it been set?");
    }
    //定义复数类型
    MPI_Datatype complex_type;
    MPI_Type_contiguous(2, MPI_DOUBLE_PRECISION, &complex_type);
    MPI_Type_commit(&complex_type);
    //将全部节点的信息同步为主节点的信息，7个参数
    MPI_Bcast(&this->multiSourceNum, 1, MPI_UNSIGNED_LONG_LONG, root, MPI_COMM_WORLD);
    MPI_Bcast(&this->multiFreqNum, 1, MPI_UNSIGNED_LONG_LONG, root, MPI_COMM_WORLD);
    MPI_Bcast(&this->backgroundEC_Green, 1, complex_type, root, MPI_COMM_WORLD);
    MPI_Bcast(this->backgroundEC_vec.data(), this->backgroundEC_vec.size(), complex_type, root, MPI_COMM_WORLD);
    if(rank!=0){//初始化
        this->multiSource_Loc.resize(3, this->multiSourceNum);
        this->multiSource_Dir.resize(3, this->multiSourceNum);
        this->multiTarget_Loc.resize(3, this->multiSourceNum);
        this->multiTarget_Dir.resize(3, this->multiSourceNum);
        this->multiSource_IsMagDipole.resize(this->multiSourceNum,1);
        this->multi_momentForEachSource.resize(this->multiFreqNum,1);
        this->multi_freqsForEachSource.resize(this->multiFreqNum,1);
        this->integralRangeForMultiPoint.resize(6,1);//将积分方程法的积分区间同步
    }
    MPI_Bcast(this->multiSource_Loc.data(), 3*this->multiSourceNum, MPI_DOUBLE_PRECISION, root, MPI_COMM_WORLD);
    MPI_Bcast(this->multiSource_Dir.data(), 3*this->multiSourceNum, MPI_DOUBLE_PRECISION, root, MPI_COMM_WORLD);
    MPI_Bcast(this->multiTarget_Loc.data(), 3*this->multiSourceNum, MPI_DOUBLE_PRECISION, root, MPI_COMM_WORLD);
    MPI_Bcast(this->multiTarget_Dir.data(), 3*this->multiSourceNum, MPI_DOUBLE_PRECISION, root, MPI_COMM_WORLD);
    MPI_Bcast(this->multiSource_IsMagDipole.data(), this->multiSourceNum, MPI_INT, root, MPI_COMM_WORLD);
    MPI_Bcast(this->multi_momentForEachSource.data(), this->multiFreqNum, MPI_DOUBLE_PRECISION, root, MPI_COMM_WORLD);
    MPI_Bcast(this->multi_freqsForEachSource.data(), this->multiFreqNum, MPI_DOUBLE_PRECISION, root, MPI_COMM_WORLD);
    MPI_Bcast(this->integralRangeForMultiPoint.data(), 6, MPI_DOUBLE_PRECISION, root, MPI_COMM_WORLD);
    // this->updateMaterialsMatrix();//更新材料矩阵、模型编号
    // if (this->logger!= nullptr && rank==0) this->logger->info("search and updateMaterialsMatrix done! modelsize:{}",this->modelSize);
}

void OctreeVFEMmpi::gatherModelInfo()
{    
    int rank,size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int root = 0;
    if (rank == 0) {//让其他节点过来这个函数
        int task =4;
        MPI_Bcast(&task, 1, MPI_INT, root, MPI_COMM_WORLD);
    }
    MPI_Datatype complex_type;
    MPI_Type_contiguous(2, MPI_DOUBLE_PRECISION, &complex_type);
    MPI_Type_commit(&complex_type);
    //同步模型到各个节点的 mertials[TOTAL] 和 mertials[MODEL]
    //this->mertials在网格生成时候生成，网格更新会更新。先不要考虑太复杂 
    //wait update...
    MPI_Bcast(this->materials[this->TOTAL], this->totalLeafCellPtr.size(), complex_type, root, MPI_COMM_WORLD);
    MPI_Bcast(this->materials[this->MODEL], this->modelSize, complex_type, root, MPI_COMM_WORLD);
    //背景电导率（背景场等计算）
    MPI_Bcast(&this->backgroundEC_Green, 1, complex_type, root, MPI_COMM_WORLD);
    MPI_Bcast(this->backgroundEC_vec.data(), this->backgroundEC_vec.size(), complex_type, root, MPI_COMM_WORLD);
}

void OctreeVFEMmpi::updateMaterialsMatrix()
{
    // assert(this->multiSource_Loc.cols()>0);//已经设置过源信息了
    assert(this->integralRangeForMultiPoint.size()==6);//已经设置过积分方程footPrint了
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
    std::vector<Eigen::Triplet<double>> tripletList_Model2Total;
    tripletList_Model2Total.reserve(cellNum);
    uint64_t countTotal=0;
    this->modelSize = 0;
    //获取积分方程footPrint区域大小
    Eigen::MatrixXd &footPrint = this->integralRangeForMultiPoint;
    double xDistance = (footPrint(0)+footPrint(1))>0? footPrint(1): -footPrint(0);
    double yDistance = (footPrint(2)+footPrint(3))>0? footPrint(3): -footPrint(2);
    double zDistance = (footPrint(4)+footPrint(5))>0? footPrint(5): -footPrint(4);
    double maxDistance2 = xDistance*xDistance + yDistance*yDistance + zDistance*zDistance;
#if LOCK_GROUND_METERIAL
    double groundDepth  = 20;
#else
    double groundDepth  = 0;
#endif

    //检测单元分类
    for (auto cellPtr : this->totalLeafCellPtr){
        cellSigmaArr[countTotal] = cellPtr->metrial;
        if(this->isModCell(cellPtr, maxDistance2) && cellPtr->center.z > groundDepth ){       //模型单元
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
    return;
}

void OctreeVFEMmpi::setBackgroundEC_Green(COMPLEX128_t backgroundEC_Green){
    /*设置全空间背景介质的电导率模型参数，对应一次场使用这个模型参数进行全空间一次场背景*/
    if(std::isnan(this->backgroundEC_Green.real()) || std::isnan(this->backgroundEC_Green.imag()) || std::isinf(this->backgroundEC_Green.real()) || std::isinf(this->backgroundEC_Green.imag())){
        this->logger->error("Error: setBackgroundEC_Green: input BackgroundEC_Green is NaN or Inf");
        throw std::invalid_argument("setBackgroundEC_Green: Input BackgroundEC_Green is NaN or Inf");
    }
    this->backgroundEC_Green = backgroundEC_Green;
    // this->backgroundEC_vec.resize(this->totalLeafCellPtr.size());
    // this->backgroundEC_vec.setConstant(backgroundEC_Green);//初始化
}

void OctreeVFEMmpi::setBackgroundEC_Geometry(std::function<COMPLEX128_t(double, double, double)> EC_geometry){
    /*设置全部单元大小的，一次场计算时候的背景模型参数， 可能是全空间背景，层状背景，或者任意背景，所以需要输入一个函数来定义全部单元的模型参数*/
    assert(this->totalLeafCellPtr.size()>0 && "please update grid infomation first");
    this->backgroundEC_vec.resize(this->totalLeafCellPtr.size());
    this->backgroundEC_vec.setZero();//初始化
    for (auto cellPtr : this->totalLeafCellPtr){
        this->backgroundEC_vec.coeffRef(cellPtr->totalIndex) = EC_geometry(cellPtr->center.x, cellPtr->center.y, cellPtr->center.z);
    }
    if (this->backgroundEC_vec.array().isNaN().any() || this->backgroundEC_vec.array().isInf().any()) {
        this->logger->error("Error: setBackgroundEC_Geometry: generated BackgroundECvec contains NaN or Inf values");
        throw std::invalid_argument("setBackgroundEC_Geometry: generated BackgroundECvec contains NaN or Inf values");
    }
}

void OctreeVFEMmpi::evalLayered_bgEC(const std::vector<double> &bgDepth, const std::vector<double> &bgEC, Eigen::VectorXcd &bgECvec_out){
    if(bgDepth.size() != bgEC.size()-1) this->logger->error("Error: evalLayered_bgEC: 背景电导率层数与深度参数数量不匹配,bgEC应该比bgDepth多一个参数");
    if(bgDepth.size()==0 && bgEC.size()==1){/*均匀全空间*/
        bgECvec_out.resize(this->totalLeafCellPtr.size());
        bgECvec_out.setConstant(bgEC[0]);
        return;
    }
    bgECvec_out.resize(this->totalLeafCellPtr.size());
    bgECvec_out.setZero();//初始化
    double cellEC_bg;
    for (auto cellPtr : this->totalLeafCellPtr){
        cellEC_bg = bgEC.back();//默认是最后一个参数，也就是最深的背景电导率
        for(size_t i=0; i<bgDepth.size(); i++){
            if(cellPtr->center.z < bgDepth[i]){
                cellEC_bg = bgEC[i];
                break;
            }
        }
        bgECvec_out.coeffRef(cellPtr->totalIndex) = cellEC_bg;
    }
}
void OctreeVFEMmpi::getBackgroundEC(Eigen::VectorXcd &ECvec_out){
    ECvec_out = this->backgroundEC_vec;
}
void OctreeVFEMmpi::setBackgroundEC(const Eigen::VectorXcd &ECvec_out){
    if (ECvec_out.size() != this->totalLeafCellPtr.size()){
        this->logger->error("Error: setBackgroundEC: 输入的背景电导率向量大小({})与单元数量({})不匹配", ECvec_out.size(), this->totalLeafCellPtr.size());
    }
    this->backgroundEC_vec = ECvec_out;
}
void OctreeVFEMmpi::setLayered_bgEC(const std::vector<double> &bgDepth, const std::vector<double> &bgEC){
    this->evalLayered_bgEC(bgDepth, bgEC, this->backgroundEC_vec);//计算背景电导率
}

void OctreeVFEMmpi::updateMaterialsFromCells(std::function<bool(double, double, double)> isModelCell_in){
    //更新模型参数
    uint64_t cellNum = this->totalLeafCellPtr.size();
    this->backgroundEC_vec.resize(cellNum);
    //初始化检测, 如果调用这个函数的时候已经有了这些参数，那么删掉重新生成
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
    COMPLEX128_t *cellSigmaArr = new COMPLEX128_t[cellNum]; // for materials[TOTAL]
    this->index_cellToMod.reserve(cellNum);
    this->index_modToCell.reserve(cellNum);//多留一些空间，防止resize
    this->modCellsPtr.reserve(cellNum);
    this->nonModCellsPtr.reserve(cellNum);
    // wait for update
    std::vector<Eigen::Triplet<double>> tripletList_Model2Total;
    tripletList_Model2Total.reserve(cellNum);
    uint64_t countTotal=0;
    this->modelSize = 0;
    //遍历单元，检测是否为模型单元
    for (auto cellPtr : this->totalLeafCellPtr){
        cellSigmaArr[countTotal] = cellPtr->metrial; //获取单元电导率
        if(isModelCell_in(cellPtr->center.x, cellPtr->center.y, cellPtr->center.z)){ //模型单元
            tripletList_Model2Total.push_back(Eigen::Triplet<double>(countTotal, this->modelSize, 1.0));
            this->index_cellToMod[countTotal] = this->modelSize;//记录单元到模型的映射
            this->index_modToCell[this->modelSize] = countTotal;//记录模型到单元的映射
            this->modCellsPtr.push_back(cellPtr);//添加到模型单元,方便以后遍历模型单元
            cellPtr->modIndex = this->modelSize;//给单元编码模型indices
            cellPtr->totalIndex = countTotal; //给单元编码总的index
            this->modelSize++;//模型单元个数加1
        }else{//非模型单元
            this->index_cellToMod[countTotal] = -1; //标记非模型单元，-1表示这个单元没有这个映射
            this->nonModCellsPtr.push_back(cellPtr);//添加到非模型单元，方便以后遍历
            cellPtr->modIndex = -1;//给单元编码模型indices, -1表示这个单元没有这个映射
            cellPtr->totalIndex = countTotal;//记录单元的总的index
        }
        countTotal++;
    }
    //整理动态数组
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
    return;
}

bool OctreeVFEMmpi::isModCell(OcTreeCell *cellptr, double &maxDistance2)
{    
    static const double airSigma = 2e-5;
    // 如果单元电导率小于这个值，则认为空气单元，不参与反演， 这里有待更新
    if(cellptr->metrial.real() < airSigma) {
        return false;
#if MODEL_IS_ONLY_NOT_AIR //如果定义模型是版空间，则不考虑介质单元的状态，直接返回true
    }else{
        return true;
#endif
    }
    //下面的应该基本都是介质单元了，剔除太远的单元
    Eigen::Vector3d cellCenter;
    cellCenter<<cellptr->center.x, cellptr->center.y, cellptr->center.z;
    Eigen::Vector3d sLoc;
    //从两边往中间,可能要快一些
    for(uint64_t left=0,right=this->multiSourceNum-1; left<=right; ){
        //先左
        sLoc = 0.5*(this->multiSource_Loc.col(left) + this->multiTarget_Loc.col(left));
        if((cellCenter - sLoc).squaredNorm() < maxDistance2) return true;
        //再右
        sLoc = 0.5*(this->multiSource_Loc.col(right) + this->multiTarget_Loc.col(right));
        if((cellCenter - sLoc).squaredNorm() < maxDistance2) return true;
        if(left==right) break;
        left++;
        right--;
    }
    return false;
}

void OctreeVFEMmpi::evalSystemPrimaryField_MagSource(AEMSourceInfo &sourceInfo, bool evalMagneticField)
{
    assert(this->totalIndexEdgeNum>0 && "totalIndexEdgeNum must be larger than 0");
    assert(this->edgeIndexZip.size()==this->totalIndexEdgeNum && "edgeIndexZip.size() must be equal to totalIndexEdgeNum");
    sourceInfo.ElecFieldPrimary.resize(this->totalIndexEdgeNum);
    sourceInfo.ElecFieldSecondary.resize(this->totalIndexEdgeNum);
    Eigen::Vector3d relaRece_XYZ;
    Eigen::Vector3d edgeDir;
    Eigen::Vector3cd outField3d;
    for(uint64_t idx=0; idx<this->totalIndexEdgeNum;idx++){
        if(this->edgeIndexZip[idx]==ISBOUND){
            sourceInfo.ElecFieldPrimary.coeffRef(idx)=0.0;
            sourceInfo.ElecFieldSecondary.coeffRef(idx)=0.0;
        }else{
            relaRece_XYZ<< 0.5*this->totalEdgesPtr[idx]->startPtr->x
                            +0.5*this->totalEdgesPtr[idx]->endPtr->x
                            -sourceInfo.sourceLoc[0],
                            0.5*this->totalEdgesPtr[idx]->startPtr->y
                            +0.5*this->totalEdgesPtr[idx]->endPtr->y
                            -sourceInfo.sourceLoc[1],
                            0.5*this->totalEdgesPtr[idx]->startPtr->z
                            +0.5*this->totalEdgesPtr[idx]->endPtr->z
                            -sourceInfo.sourceLoc[2];
            edgeDir<<this->totalEdgesPtr[idx]->endPtr->x-this->totalEdgesPtr[idx]->startPtr->x,
                        this->totalEdgesPtr[idx]->endPtr->y-this->totalEdgesPtr[idx]->startPtr->y,
                        this->totalEdgesPtr[idx]->endPtr->z-this->totalEdgesPtr[idx]->startPtr->z;
            edgeDir.normalize();
            greenFuncField(Eigen::Map<Eigen::Vector3d>(&sourceInfo.sourceDir[0]),
                Eigen::Map<Eigen::Vector3d> (&relaRece_XYZ[0]),
                Eigen::Map<Eigen::Vector3cd> (&outField3d[0]),
                this->backgroundEC_Green.real(), sourceInfo.frequency,
                sourceInfo.moments, evalMagneticField);
            //必须用标量.dot复数！，查看.dot函数可以知道会取第一个数值的共轭复数，第二个数值的线性值
            sourceInfo.ElecFieldPrimary.coeffRef(idx)= edgeDir.dot(outField3d);
        }//endif
    }//endfor
}

void OctreeVFEMmpi::saveObsData(const std::string & filename)
{
    //观测数据保存到csv文件里
    //把全部的叶子节点信息输出到csv文件里
    std::filesystem::path filePath(filename);
    if (!std::filesystem::exists(filePath)) {/*不存在则创建文件夹*/
        std::filesystem::create_directories(filePath.parent_path());
    }
    std::ofstream file(filename, std::ios::out);
    if (!file) {
        std::cerr << "can not open File: " << filename << std::endl;
        return;
    }
    file << "#total spatial point number,total frequency number,rows number,columns number"<<std::endl;
    file <<this->multiSourceNum<<","<<this->multiFreqNum<<","<<this->multiSourceNum*this->multiFreqNum<<",19"<< std::endl;
    file << "idFreq,idPt,sFreq,sMomn,sIsMagDipole,sLocX,sLocY,sLocZ,sDirX,sDirY,sDirZ,rLocX,rLocY,rLocZ,rDirX,rDirY,rDirZ,obsHs(A/m)real,obsHs(A/m)imag"<<std::endl;
    uint64_t idData;
    for (uint64_t idFreq = 0; idFreq < this->multiFreqNum; idFreq++){
        for (uint64_t idPt = 0; idPt < this->multiSourceNum; idPt++){
            idData = idFreq*this->multiSourceNum+idPt;
            (//用括号把这个长段落括起来作为一个语句
            file <<idFreq<<","<<idPt<<","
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
                <<this->yPred.coeff(idData).imag()
                <<std::endl);
        }//endFreq
    }//endPt
    file.close();
    this->logger->info("Saved simulation result to " + filename);
}

void OctreeVFEMmpi::readObsData(const std::string &filename)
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
    this->multiSource_Loc.resize(3, this->multiSourceNum);
    this->multiSource_Dir.resize(3, this->multiSourceNum);
    this->multiTarget_Loc.resize(3, this->multiSourceNum);
    this->multiTarget_Dir.resize(3, this->multiSourceNum);
    this->multiSource_IsMagDipole.resize(this->multiSourceNum,1);
    this->multi_momentForEachSource.resize(this->multiFreqNum,1);
    this->multi_freqsForEachSource.resize(this->multiFreqNum,1);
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
        if(idData%this->multiSourceNum == 0){//每个源各个频率的信息应该是一致的，不是的话先预处理数据
            this->multi_freqsForEachSource.coeffRef((uint64_t)idData/this->multiSourceNum) = std::stod(items[dShift+0]);
            this->multi_momentForEachSource.coeffRef((uint64_t)idData/this->multiSourceNum)= std::stod(items[dShift+1]);
        }
        if(idData<this->multiSourceNum){//前multiSourceNum个数据就已经包含了全部的测点位置
            this->multiSource_IsMagDipole.coeffRef(idData) = std::stoul(items[dShift+2]);
            this->multiSource_Loc.col(idData) << std::stod(items[dShift+3]), std::stod(items[dShift+4]), std::stod(items[dShift+5]);
            this->multiSource_Dir.col(idData) << std::stod(items[dShift+6]), std::stod(items[dShift+7]), std::stod(items[dShift+8]);
            this->multiTarget_Loc.col(idData) << std::stod(items[dShift+9]), std::stod(items[dShift+10]), std::stod(items[dShift+11]);
            this->multiTarget_Dir.col(idData) << std::stod(items[dShift+12]), std::stod(items[dShift+13]), std::stod(items[dShift+14]);
        }
        //测点各个频率的数据是全部都有的
        // yObs 是 Hs 的实部和虚部，共2列
        this->yObs.coeffRef(idData) = {std::stod(items[dShift+15]), std::stod(items[dShift+16])};
        idData++;
    }
    file.close();
}

void OctreeVFEMmpi::setECrange(double maxSigma, double minSigma)
{
    assert(maxSigma > minSigma);
    assert(maxSigma > 0);
    assert(minSigma > 0);
    this->maxSigma = maxSigma;
    this->minSigma = minSigma;
    this->logger->info("Set EC range: minSigma = {}, maxSigma = {}", this->minSigma, this->maxSigma);
}
Eigen::VectorXcd OctreeVFEMmpi::EC2lnEC(const Eigen::VectorXcd &xIn)
{
    double a = this->minSigma;
    double b = this->maxSigma;
    Eigen::ArrayXd xInArray = xIn.array().real();
    Eigen::ArrayXd out = (xInArray - a).log() - (b - xInArray).log();
    return  out.cast<COMPLEX128_t>();
}
Eigen::VectorXcd OctreeVFEMmpi::lnEC2EC(const Eigen::VectorXcd &xIn)
{
    /*检查输入是否合法*/
    if (xIn.array().isNaN().any()) this->logger->error("lnEC2EC: input xIn contains NaN values");
    double a = this->minSigma;
    double b = this->maxSigma;
    Eigen::ArrayXd xInArray = xIn.array().real();
    /*针对x 输入做区分, 对极大的x ,调用极大时的公式*/
    Eigen::ArrayXd out = xInArray.unaryExpr([a,b](double x){
        if(x>700) return b - (b - a)*std::exp(-x); /*分子分母除以exp(x),极大时趋近于 b*/
        else if(x<-700) return a + (b - a)*std::exp(x);
        else return (a + b*(std::exp(x)))/(1 + std::exp(x));
    });
    /*再检查out*/
    if (out.isNaN().any()) this->logger->error("lnEC2EC: output contains NaN values, please check the input xIn");
    if (out.isInf().any()) this->logger->error("lnEC2EC: output contains Inf values, please check the input xIn");

    Eigen::VectorXcd outC = out.cast<COMPLEX128_t>();
    return outC;
}
Eigen::VectorXcd OctreeVFEMmpi::EC_partial_lnEC(const Eigen::VectorXcd &lnEC_in)
{
    double a = this->minSigma;
    double b = this->maxSigma;
    Eigen::ArrayXd xInArray = lnEC_in.array().real();
    Eigen::ArrayXd out = (b - a)*(xInArray.exp())/(  (1+xInArray.exp())*(1+xInArray.exp())  );
    return out.cast<COMPLEX128_t>();
}

void OctreeVFEMmpi::setObsData(const Eigen::VectorXcd& yObs){
    assert(yObs.size() == this->multiSourceNum*this->multiFreqNum);
    this->yObs = yObs;
}

void OctreeVFEMmpi::setlambda(double lambda_m, double lambda_diff1_x, double lambda_diff1_y, double lambda_diff1_z)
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

void OctreeVFEMmpi::setRefModel(const Eigen::VectorXcd &xRef){
    assert(xRef.size() == this->modelSize);
    this->logger->info("setRefModel. convert xRef to ln(xRef) with x in  max:{}, min:{}", this->maxSigma, this->minSigma);
    // this->xRef_ln = xRef.array().log();
    this->xRef_ln = this->EC2lnEC(xRef);
}

void OctreeVFEMmpi::setInvInitModel(const Eigen::VectorXcd &xInv){
    assert(xInv.size() == this->modelSize);
    this->logger->info("setInvInitModel. convert xInv to ln(xInv) with x in  max:{}, min:{}", this->maxSigma, this->minSigma);
    this->xInv_ln = this->EC2lnEC(xInv);
    // this->xInv_ln = xInv.array().log();
}

void OctreeVFEMmpi::getModel(Eigen::VectorXcd & model)
{
    Eigen::Map<Eigen::VectorXcd> modthis(this->materials[this->MODEL], this->modelSize);
    model = modthis;
}

void OctreeVFEMmpi::setObsDataFilename(const std::string &filename){
    this->saveObsDataFilename = filename;
}

void OctreeVFEMmpi::genConstraintWm()
{
    //遍历全部模型单元
    OcTreeCell* neighborCell[6];//指针数组
    std::vector<Eigen::Triplet<double>> tripletList_x, tripletList_y, tripletList_z, tripletList_m;
    tripletList_x.reserve(this->modelSize);
    tripletList_y.reserve(this->modelSize);
    tripletList_z.reserve(this->modelSize);
    tripletList_m.reserve(this->modelSize);
    bool cellisLeaf, cellisModCell;
    uint64_t rowIDx=0, rowIDy=0, rowIDz=0;
    double powerX, powerY, powerZ, volumnCell;
    // 在函数外部声明 funCrecursion，才能实现递归调用
    auto funCrecursion = [](auto self, uint64_t &rowID, OcTreeCell* currentCellPtr, std::vector<Eigen::Triplet<double>> &tripletList, double CurPower)->bool{
        double cellVolumn = std::sqrt(8*currentCellPtr->halfSize.x*currentCellPtr->halfSize.y*currentCellPtr->halfSize.z);
        if (currentCellPtr->isLeaf() && currentCellPtr->modIndex>=0){//是叶子单元，加入体积和当前加权
            tripletList.push_back(Eigen::Triplet<double>(rowID, currentCellPtr->modIndex, 1*CurPower*cellVolumn));
            return true;
        }
        if (!currentCellPtr->isLeaf()){
            int count=0;
            std::vector<Eigen::Triplet<double>> subTripletList;
            for(int idchid = 0; idchid<8; idchid++){
                count += self(self, rowID, currentCellPtr->childrenPtr[idchid], subTripletList, CurPower);
            }
            if(count>0){
                for (auto &triplet : subTripletList){
                    tripletList.push_back(Eigen::Triplet<double>(triplet.row(), triplet.col(), triplet.value()/count));
                }//把元素加到当前三元组中
                return true;
            }// else return false;
        }//end if
        return false; //case 1 不是模型单元，case 2 不包含模型单元， 退出
    }; //end funCrecursion
    auto funcAddDirectTriplet = [&funCrecursion](uint64_t &rowID, std::vector<Eigen::Triplet<double>> &tripletList, OcTreeCell* cellPtr, OcTreeCell* neighborCell[], int DIRECTION, double power)->void{
        bool hasNeighbor=false;

        double thisCellVolunm =  std::sqrt(8*cellPtr->halfSize.x*cellPtr->halfSize.y*cellPtr->halfSize.z); //本单元体积权重
        double neighborCellVolumn = 8*neighborCell[DIRECTION]->halfSize.x*neighborCell[DIRECTION]->halfSize.y*neighborCell[DIRECTION]->halfSize.z; //邻居单元体积权重

        if(neighborCell[DIRECTION]!=NULL){//该方向有相邻单元
            bool cellisLeaf = neighborCell[DIRECTION]->isLeaf();
            bool cellisModCell = neighborCell[DIRECTION]->modIndex>=0;
            //情况1     //本单元和相邻单元都是模型单元
            if(cellisLeaf && cellisModCell){//正常情况大多是这样，内部的叶子单元
                hasNeighbor = true;
                tripletList.push_back(Eigen::Triplet<double>(rowID, cellPtr->modIndex, -1*power*thisCellVolunm));//本单元
                tripletList.push_back(Eigen::Triplet<double>(rowID, neighborCell[DIRECTION]->modIndex, 1*power*neighborCellVolumn));//邻居
            }//end neightbor type
            //情况2
            if(cellisLeaf && !cellisModCell){//叶子节点但是不是模型单元，则退出
                return;
            }//end neightbor type
            //情况3 不是叶子,不是叶子也必定不是模型单元
            if(!cellisLeaf){//不是叶子，检查它的叶子节点，重新分配权重
                OcTreeCell* curDepthCell = neighborCell[DIRECTION]; //当前同级相邻单元
                bool containModCells = funCrecursion(funCrecursion, rowID, curDepthCell, tripletList, power);//如果里面有模型单元，返回true，加上本单元
                if (containModCells){//如果里面有模型单元，返回true，加上本单元
                    hasNeighbor = true;
                    tripletList.push_back(Eigen::Triplet<double>(rowID, cellPtr->modIndex, -1*power*thisCellVolunm));
                }//else 相邻单元的子节点，没有模型单元，则不添加
            }//end neightbor type
        }//end if 该方向有相邻单元
        if (hasNeighbor) rowID++;//本行有元素，行号+1
    };//endFunc
    for(auto cellPtr : this->modCellsPtr){
        //获取相邻**同级别**单元
        cellPtr->getNeighborCell(neighborCell, 6);
        powerX = 1.0/(cellPtr->halfSize.x);
        powerY = 1.0/(cellPtr->halfSize.y);
        powerZ = 1.0/(cellPtr->halfSize.z);
        volumnCell = std::sqrt(8*cellPtr->halfSize.x*cellPtr->halfSize.y*cellPtr->halfSize.z);
        //检测三个方向,不为空，则本单元不在x方向边界，有相邻单元
        //不为负数说明相邻单元为模型单元
        funcAddDirectTriplet(rowIDx, tripletList_x, cellPtr, neighborCell, FaceIndex::RIGHT, powerX);
        funcAddDirectTriplet(rowIDy, tripletList_y, cellPtr, neighborCell, FaceIndex::BACK, powerY);
        funcAddDirectTriplet(rowIDz, tripletList_z, cellPtr, neighborCell, FaceIndex::TOP, powerZ);
        tripletList_m.push_back(Eigen::Triplet<double>(cellPtr->modIndex, cellPtr->modIndex, volumnCell));//应该是单元体积
    }//end travel cells
    //生成矩阵
    //模型最小化约束
    this->matWm.resize(this->modelSize, this->modelSize);
    this->matWm.setZero();
    this->matWm.setFromTriplets(tripletList_m.begin(), tripletList_m.end());//模型最小化
    this->matWmTWm = this->matWm.transpose()*this->matWm;

    //光滑约束 x
    this->matWm_diff1_x.resize(rowIDx, this->modelSize);
    this->matWm_diff1_y.resize(rowIDy, this->modelSize);
    this->matWm_diff1_z.resize(rowIDz, this->modelSize);
    this->matWm_diff1_x.setZero();
    this->matWm_diff1_y.setZero();
    this->matWm_diff1_z.setZero();
    
    this->matWm_diff1_x.setFromTriplets(tripletList_x.begin(), tripletList_x.end());//光滑x
    this->matWm_diff1_y.setFromTriplets(tripletList_y.begin(), tripletList_y.end());//光滑y
    this->matWm_diff1_z.setFromTriplets(tripletList_z.begin(), tripletList_z.end());//光滑z
    this->matWm_diff1_x.makeCompressed();
    this->matWm_diff1_y.makeCompressed();
    this->matWm_diff1_z.makeCompressed();

    this->matWmTWm_diff1_x = this->matWm_diff1_x.transpose()*this->matWm_diff1_x;
    this->matWmTWm_diff1_y = this->matWm_diff1_y.transpose()*this->matWm_diff1_y;
    this->matWmTWm_diff1_z = this->matWm_diff1_z.transpose()*this->matWm_diff1_z;
}

void OctreeVFEMmpi::genDataConstraintWy()
{
    if(this->yObs.size()==0) this->logger->warn("yObs is empty! Need load obsData firstly!!");
    assert(!this->yObs.size()==0);// yObs大小不能为0
    if(this->yObsSigma.size()==0) {
        this->logger->warn("yObsSigma is empty! Use the default sigma, which contains a noise of 0.01*abs(yObs), where yObs is secondary fields");
        this->yObsSigma = 1.0/(1e-2*this->yObs.array().abs());
    }
    this->matWy.resize(this->yObs.size(), this->yObs.size());
    this->matWy = this->yObsSigma.asDiagonal();
}

/*正演计算部分
forward simulation */
void OctreeVFEMmpi::checkConstrain(){
    this->edgeIndexZip.clear();/*先清空*/
    this->edgeIndexUnZip.clear();/*先清空*/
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

void OctreeVFEMmpi::checkHangEdges(int *edgeTypeArr, uint64_t arrLen){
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
        cellPtr->getNeighborCell(neighborCell, 6);//同深度的6个节点。不会返回更小的单元
        selfChildID = cellPtr->mortonCode & 0b111;
        //计算每个面是否是悬挂面
        for (int i = 0; i < 6; ++i) {
            if (neighborCell[i] && neighborCell[i]->depth<cellPtr->depth ){//单元更大
                isBiggerCell[i]=true;
            }else{//单元同级// 不会是更小的
                isBiggerCell[i]=false;
            }
        }//endfor
        for (int i = 0; i < 12; ++i) {//检查12条棱边是不是悬挂边。如果自己是悬挂面上的边对应两条边，标记为-2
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

void OctreeVFEMmpi::updateSimulationModel(const Eigen::VectorXcd &x)
{
    assert(x.size() == this->modelSize);
    int cellNUM = this->totalLeafCellPtr.size();
    Eigen::Map<Eigen::VectorXcd> model(this->materials[this->MODEL], this->modelSize);
    Eigen::VectorXcd oldModCopy = model;//保存旧的模型
    model = x;//更新模型
    Eigen::Map<Eigen::VectorXcd> modelTOTAL(this->materials[this->TOTAL], cellNUM);
    Eigen::VectorXcd oldTotalCopy = modelTOTAL;//保存旧的总模型
    modelTOTAL = oldTotalCopy + this->updateModelMatrix*(model - oldModCopy);//更新总模型
}

void OctreeVFEMmpi::runPredictionParallel(bool IsSymmetric, bool isEvalAdjoint)
{
    int rank,size,task,MPIerr;
    if(MPI_Comm_size(MPI_COMM_WORLD, &size)) std::cout<<"MPI_Comm_size failed\n"<<std::endl;
    if(MPI_Comm_rank(MPI_COMM_WORLD, &rank)) std::cout<<"MPI_Comm_rank failed\n"<<std::endl;
    if(rank==0) this->logger->trace("rank 0 runPredictionParallel...");
    Eigen::MatrixXcd saveEpbin;
    std::string saveEpbinPath = "./outs/AEM/jacobi_saveEp.bin";
    if(rank ==0){//root //请求同通信子的其它节点一起来这个函数 //初始化汇总信息
        task = 1+(int)isEvalAdjoint;
        int tagForThem =0;
        this->logger->trace("call local process in MPI...");
        MPI_Bcast(&task, 1, MPI_INT, 0, MPI_COMM_WORLD);
        this->logger->trace("set matrix init ...");
        this->simulationPPM.resize(3, this->multiSourceNum*this->multiFreqNum);
        this->simulationHs.resize(3, this->multiSourceNum*this->multiFreqNum);
        this->simulationHp.resize(3, this->multiSourceNum*this->multiFreqNum);
        this->yPred.resize(this->multiSourceNum*this->multiFreqNum,1);
        this->logger->trace("set isEvalAdjoint matrix init...");
        if(isEvalAdjoint){
            this->matJacobi_E.resize(this->multiSourceNum*this->multiFreqNum, this->modelSize);
            this->matJacobi_L.resize(this->multiSourceNum*this->multiFreqNum, this->modelSize);
            saveEpbin.resize(this->totalIndexEdgeNum, this->multiSourceNum);
            this->logger->trace("set saveEpbin;({},{})...", saveEpbin.rows(), saveEpbin.cols());
        }
    }
    if (rank==0) evalTimeInfoChrono("runTotalSimulation");
    bool isEvalTwoPart = true;
    MPI_Datatype complex_type;
    MPI_Type_contiguous(2, MPI_DOUBLE_PRECISION, &complex_type);
    MPI_Type_commit(&complex_type);
    // std::ofstream file("./logs/logs.log", std::ios::out);
    if(rank==0) this->logger->trace("NEW_SIMULATION checkConstrain...");
    MPI_Barrier(MPI_COMM_WORLD);
    this->checkConstrain();
    if(rank==0) this->logger->trace("checkConstrain finished, assembleSystemMatrx_twoPart...");
    MPI_Barrier(MPI_COMM_WORLD);
    this->assembleSystemMatrx_twoPart(IsSymmetric, isEvalTwoPart);
    MPI_Barrier(MPI_COMM_WORLD);
    if(rank==0) this->logger->trace("assembleSystemMatrx_twoPart finished, start Loop...");
    for (uint64_t idFreq = 0; idFreq < this->multiFreqNum; idFreq++){
        if(rank==0) this->logger->trace("Loop for frequency: {} with total {} freqs", this->multi_freqsForEachSource.coeff(idFreq), this->multiFreqNum);
        MPI_Barrier(MPI_COMM_WORLD);
        MUMPSEigenSolver mumpsSolver(MPI_COMM_WORLD, IsSymmetric);//创建求解器实例//全部的processor都需要创建
        MPI_Barrier(MPI_COMM_WORLD);
        if(rank==0) this->logger->trace("generated a MUMPS instance finished.");
        MPI_Barrier(MPI_COMM_WORLD);
        mumpsSolver._logger = this->logger;//给实例添加logger
        MPI_Barrier(MPI_COMM_WORLD);
        if(rank==0) this->logger->trace("assembleSystemMatrx_twoPart_Amat...");
        if (rank==0) mumpsSolver.isProvideRhs.reserve(size);//host 增加参数来控制每个进程是否提供RHS
        this->assembleSystemMatrx_twoPart_Amat(mumpsSolver, this->multi_freqsForEachSource.coeff(idFreq));
        if(rank==0) this->logger->trace("mumpsSolver.sparseMatrix nonZeros: {}",mumpsSolver.sparseMatrix.nonZeros());
        MPI_Barrier(MPI_COMM_WORLD);
        if(rank==0) this->logger->trace("analysisAndFactorization...");
//发送到每个进程，执行分解
        mumpsSolver.analysisAndFactorization();
//把多源任务动态发送到每个进程
//统计出多少次循环能计算完
        int LOOP = this->multiSourceNum/size + (this->multiSourceNum%size==0?0:1);
        if(rank==0) this->logger->trace("runPredictionParallel Freq {}, total loop: {:5d} for {:6d} sources states",
            this->multi_freqsForEachSource.coeff(idFreq), LOOP, this->multiSourceNum);
        for (int loop = 0; loop < LOOP; loop++){
            MPI_Barrier(MPI_COMM_WORLD);
            if(rank==0) this->logger->trace("runPredictionParallel Freq:{}, loop: {:5d}/{:5d}",this->multi_freqsForEachSource.coeff(idFreq), loop+1, LOOP);
            //计算本节点应该执行的任务
            int idPt = loop*size + rank;
            if (idPt >= this->multiSourceNum) idPt = 0;//本节点已经计算完，重复计算一个测点0占位吧
            if (rank == 0) {//统计一下哪些线程是有效的
                mumpsSolver.isProvideRhs[0] = true;//主线程提供数据，不提供的话不会进入本LOOP
                for (uint64_t dest = 1; dest < size; dest++){
                    int taskDest = dest+ idPt;
                    if (taskDest < this->multiSourceNum){
                        mumpsSolver.isProvideRhs[dest] = true;//该线程提供数据
                    }else{
                        mumpsSolver.isProvideRhs[dest] = false;//该线程不提供数据
                    }
                }
            }//endRoot isProvideRhs
            MPI_Barrier(MPI_COMM_WORLD);
            // if(rank==0) this->logger->trace("    AEMSourceInfo sourceInfo...");
            if (this->sourceInfoPtr != nullptr) {
                delete this->sourceInfoPtr;
            }//放在每次循环前面，这样计算完成后会留下最后一次的信息。
            this->sourceInfoPtr = new AEMSourceInfo((bool) this->multiSource_IsMagDipole.coeff(idPt),
                                    this->multi_freqsForEachSource.coeff(idFreq),
                                    this->multi_momentForEachSource.coeff(idFreq),
                                    this->multiSource_Loc.col(idPt),this->multiSource_Dir.col(idPt),
                                    this->multiTarget_Loc.col(idPt),this->multiTarget_Dir.col(idPt),
                                    this->integralRangeForMultiPoint);
            AEMSourceInfo &sourceInfo = this->sourceInfoPtr[0];//this->sourceInfoPtr[0]是引用指针指向的对象的引用
            MPI_Barrier(MPI_COMM_WORLD);
            // if(rank==0) this->logger->trace("    computeSingleSource...");
            this->computeSingleSource(sourceInfo, isEvalAdjoint);

            MPI_Barrier(MPI_COMM_WORLD);
            // if(rank==0) this->logger->trace("    solveWithMUMPS...");
            this->solveWithMUMPS(sourceInfo, mumpsSolver);//调用求解器求
            MPI_Barrier(MPI_COMM_WORLD);
            // if(rank==0) this->logger->trace("    eval_PPM_withIEmat...");
            this->eval_PPM_withIEmat(sourceInfo, isEvalAdjoint);//不耗时
            //汇总数据
            MPI_Barrier(MPI_COMM_WORLD);
            // if(rank==0) this->logger->trace("    gatherData...");
            Eigen::VectorXcd gatherData(10);
            gatherData<<sourceInfo.obsPPM3d.coeff(0), sourceInfo.obsPPM3d.coeff(1), sourceInfo.obsPPM3d.coeff(2),
                                sourceInfo.obsHs3d.coeff(0), sourceInfo.obsHs3d.coeff(1), sourceInfo.obsHs3d.coeff(2),
                                sourceInfo.obsHp3d.coeff(0), sourceInfo.obsHp3d.coeff(1), sourceInfo.obsHp3d.coeff(2),
                                sourceInfo.receiverDir.dot(sourceInfo.obsHs3d);///yObs 是观测二次场
            if (rank == 0) {//主线程汇总数据
                Eigen::MatrixXcd gatherDataALL(10, size);
                MPI_Gather(gatherData.data(), gatherData.size(), complex_type, gatherDataALL.data(), gatherData.size(), complex_type, 0, MPI_COMM_WORLD);
                Eigen::Vector3d tempDir_T,tempDir_R;
                for (uint64_t dest = 0; dest < size; dest++){
                    if(!mumpsSolver.isProvideRhs[dest]) break;//如果不提供数据，就不用循环了
                    int dataCol = idFreq*this->multiSourceNum+idPt+dest;
                    int sourceCol = idPt+dest;//第几个源位置
                    assert(gatherDataALL.rows()==10);
                    assert(gatherDataALL.cols()>=dest+1);
                    assert(dataCol<simulationPPM.cols());
                    assert(dataCol<simulationHs.cols());
                    assert(dataCol<simulationHp.cols());
                    assert(dataCol<yPred.size());
                    assert(sourceCol<this->multiSource_Dir.cols());
                    assert(sourceCol<this->multiTarget_Dir.cols());
                    this->simulationPPM.col(dataCol) << gatherDataALL.coeff(0,dest), gatherDataALL.coeff(1,dest), gatherDataALL.coeff(2,dest);
                    this->simulationHs.col(dataCol) << gatherDataALL.coeff(3,dest), gatherDataALL.coeff(4,dest), gatherDataALL.coeff(5,dest);
                    this->simulationHp.col(dataCol) << gatherDataALL.coeff(6,dest), gatherDataALL.coeff(7,dest), gatherDataALL.coeff(8,dest);
                    this->yPred.coeffRef(dataCol) = gatherDataALL.coeff(9,dest);
                }
            }else{//其他线程发送数据
                MPI_Gather(gatherData.data(), gatherData.size(), complex_type, NULL, gatherData.size(), complex_type, 0, MPI_COMM_WORLD);
            }
            
            if(isEvalAdjoint){
                MPI_Barrier(MPI_COMM_WORLD);
                // if(rank==0) this->logger->trace("    solveWithMUMPSAdjoint...");
                this->solveWithMUMPSAdjoint(sourceInfo, mumpsSolver);//调用求解器求解
                MPI_Barrier(MPI_COMM_WORLD);
                // if(rank==0) this->logger->trace("    gatherMatrix...");
                // 接收数据
                Eigen::MatrixXcd gatherMatrix;
                gatherMatrix.resize(this->modelSize, 2);
                gatherMatrix.col(0) = sourceInfo.jacobi_E_vecT.row(0);
                gatherMatrix.col(1) = sourceInfo.jacobi_L_vecT.row(0);
                MPI_Barrier(MPI_COMM_WORLD);
                // if(rank==0) this->logger->trace("    gatherMatrixALL...");
                if (rank == 0) {//主线程汇总数据
                    Eigen::MatrixXcd gatherMatrixALL(this->modelSize, 2*size);
                    MPI_Gather(gatherMatrix.data(), this->modelSize*2, complex_type, gatherMatrixALL.data(), this->modelSize*2, complex_type, 0, MPI_COMM_WORLD);
                    for (uint64_t dest = 0; dest < size; dest++){
                        if(!mumpsSolver.isProvideRhs[dest]) break;//如果不提供数据，就不用循环了
                        int dataRow = idFreq*this->multiSourceNum+idPt+dest;
                        this->matJacobi_E.row(dataRow) = gatherMatrixALL.col(2*dest);
                        this->matJacobi_L.row(dataRow) = gatherMatrixALL.col(2*dest+1);
                    }
                }else{//其他线程发送数据
                    MPI_Gather(gatherMatrix.data(), this->modelSize*2, complex_type, NULL, this->modelSize*2, complex_type, 0, MPI_COMM_WORLD);
                }
                

                /*把Ep保存一下*/
                if (rank == 0) {//主线程汇总数据
                    MPI_Gather(sourceInfo.ElecFieldPrimary.data(), sourceInfo.ElecFieldPrimary.size(), complex_type, saveEpbin.data()+saveEpbin.rows()*idFreq*LOOP*size+saveEpbin.rows()*loop*size, sourceInfo.ElecFieldPrimary.size(), complex_type, 0, MPI_COMM_WORLD);
                }else{
                    MPI_Gather(sourceInfo.ElecFieldPrimary.data(), sourceInfo.ElecFieldPrimary.size(), complex_type, NULL, NULL, complex_type, 0, MPI_COMM_WORLD);
                }
            }//end if(isEvalAdjoint)
        }//end for (int loop = 0; loop < LOOP; loop++)
        if (rank==0) writeMatrix(saveEpbinPath, saveEpbin.data(), saveEpbin.rows(), saveEpbin.cols(), true);
    }//end for (uint64_t idFreq = 0; idFreq < this->multiFreqNum; idFreq++)
    if (rank==0) this->logger->info("runTotalSimulation time cost: {:6.3f} s", evalTimeInfoChrono("runTotalSimulation")/1e6);
}

void OctreeVFEMmpi::simulation_AEM(const MPI_Comm &comm, const std::string &save_dir, const std::string &save_prefix)
{
    static int this_mpi_task= 2025062901;
    int rank, size, MPIerr, mpiRoot=0;
    MPI_Comm_size(comm, &size);
    MPI_Comm_rank(comm, &rank);
    if (rank==0) evalTimeInfoChrono("simulation_AEM");
    bool isOutPutLog = true, IsSymmetric=true, isEvalTwoPart = true;
    /*MPI通信数据类型*/
    MPI_Datatype complex_type;
    MPI_Type_contiguous(2, MPI_DOUBLE_PRECISION, &complex_type);
    MPI_Type_commit(&complex_type);
    if(rank == mpiRoot){//root //请求同通信子的其它节点一起来这个函数 //初始化汇总信息
        /*做一些判断*/
        /*通知子节点，任务类型*/
        this->logger->trace("call local process in MPI...");
        MPI_Bcast(&this_mpi_task, 1, MPI_INT, mpiRoot, comm);
        /*初始化数据*/
        /*现在设置是二次场 Hs*/
        this->yPred.resize(this->multiSourceNum*this->multiFreqNum, 1);
        /*这里是转置后的，便于组装，组装完成后转置回来, matJacobi_E 不一定需要算，matJacobi_L 不在这里算之后算或者存都麻烦*/
        this->matJacobi_L.resize(this->modelSize, this->multiSourceNum*this->multiFreqNum);
        if(isOutPutLog) this->logger->info("yPred size:({},{}), matJacobi_L size: ({},{})", this->yPred.rows(), this->yPred.cols(), this->matJacobi_L.rows(), this->matJacobi_L.cols());
    }
    /*拼接系统矩阵K,M_mod, M_notMod, 应该可以改进到只在主进程拼接*/
    this->checkConstrain();/*检查设置边界*/
    if(isOutPutLog && rank==mpiRoot) this->logger->trace("assembleSystemMatrx_twoPart...");
    this->assembleSystemMatrx_twoPart(IsSymmetric, isEvalTwoPart);
    if(isOutPutLog && rank==mpiRoot) this->logger->trace("assembleSystemMatrx_twoPart finished...");

    Eigen::SparseMatrix<COMPLEX128_t> matSysWFEM_Upper;
    std::filesystem::path save_root_dir(save_dir);
    /*根据测点数量计算需要每个频率里面求解的次数*/
    int LOOP= this->multiSourceNum/size + (this->multiSourceNum%size==0?0:1);
    /*积分方程法计算正演响应，需要用到模型电导率的数组*/
    Eigen::Map<Eigen::MatrixXcd> vecModSigma(this->materials[this->MODEL], this->modelSize, 1);
    Eigen::MatrixXcd vecDeltaSigma = vecModSigma - Eigen::MatrixXcd::Constant(this->modelSize, 1, this->backgroundEC_Green);
    /*积分方程法计算，需要计算积分区域，采用全部测点的foortprint 并集*/
    Eigen::VectorXi outPut_IECellsTotalIndex;
    Eigen::MatrixXd obsPoints_3rows;
    Eigen::VectorXd IE_Range6d;
    if (rank==mpiRoot) {
        assert(this->multiSource_Loc.rows()==this->multiTarget_Loc.rows() && "multiSource_Loc and multiTarget_Loc should have same rows");
        assert(this->multiSource_Loc.cols()==this->multiTarget_Loc.cols() && "multiSource_Loc and multiTarget_Loc should have same cols");
        assert(this->multiSource_Loc.rows()==3 && "multiSource_Loc and multiTarget_Loc should have 3 rows");
        assert(this->integralRangeForMultiPoint.rows()==6 && "integralRangeForMultiPoint should have 6 rows");
        if(isOutPutLog) this->logger->trace("genIECellsInfo...");
        IE_Range6d = this->integralRangeForMultiPoint;
        // obsPoints_3rows = 0.5*(this->multiSource_Loc + this->multiTarget_Loc);
        obsPoints_3rows = this->multiTarget_Loc;//直接用接收点位置计算积分区域，虽然有些过了，但总比用中点位置更准确一些
        this->genIECellsInfo(comm, outPut_IECellsTotalIndex, obsPoints_3rows, IE_Range6d);
    }else{
        this->genIECellsInfo(comm, outPut_IECellsTotalIndex, obsPoints_3rows, IE_Range6d);
    }

    /*获取积分区域单元的电导率差异*/
    Eigen::VectorXcd deltaMod_inIECells(outPut_IECellsTotalIndex.size());
    for (int i = 0; i < this->recored_ECellsTotalIndex.size(); i++) {
        uint64_t cell_totalIndex = this->recored_ECellsTotalIndex[i];
        COMPLEX128_t cellEC = this->materials[this->TOTAL][cell_totalIndex];
        COMPLEX128_t cellEC_bg = this->backgroundEC_vec[cell_totalIndex];
        deltaMod_inIECells(i) = cellEC - cellEC_bg;
    }

    for (uint64_t idFreq = 0; idFreq < this->multiFreqNum; idFreq++){
        evalTimeInfoChrono("time_all_thisFreq");
        /*统计各类操作耗时*/
        double group_MPI_time, group_total_time;/*每组总耗时*/
        double time_evalSysMat, time_AnaFacorize, time_saveMUMPSState, time_SaveEPESJL,time_allSols_oneFreq, time_all_thisFreq;
        /*每组内部耗时*/
        double time_gather_Ep,time_gather_matL,time_scatter_Es,time_gather_jacobi_L,time_gather_yObs_phase;
        double time_getEpAndIE_AEM_RW, time_eval_rhs_phase, time_solve_phase,
        time_eval_jacobi_L, time_eval_yObs_phase, time_check_nan;

        double current_MPI_Frequency = this->multi_freqsForEachSource.coeff(idFreq);
        if (rank==mpiRoot && isOutPutLog) this->logger->info("init mumpsPPSolver...");
        MUMPSpp::ParallelMumpsSolver<COMPLEX128_t> mumpsPPSolver(comm); //MPi并行求解器,同时初始化
        mumpsPPSolver.set_logger(this->logger);
        /*根据当前的频率id,计算出路径, 用来存储mumps矩阵去伴随正演*/
        std::filesystem::path save_freq_dir = save_root_dir / ("freqIndice_" + std::to_string(idFreq));
        Eigen::MatrixXcd writeMatLSingleFreq, writeMatEsSingleFreq, writeMatEpSingleFreq, gatherRHS_Freq;
        Eigen::MatrixXi recvcounts_displs/*用于存储每个节点上单元数量和偏移量*/;
        //forward simulation
        if (rank==mpiRoot) {
            if (rank==mpiRoot) this->logger->trace("simulation_AEM: freq:{}/{}, group_num:{}, genA_AnaFac_save_prepair_Solve...", idFreq+1, this->multiFreqNum, LOOP);
            /*组装本网格本频率的系统矩阵*/
            evalTimeInfoChrono("eval_sysMat_WFEM");
            if (isOutPutLog) this->logger->trace("eval_sysMat_WFEM, though work is AEM...");
            this->eval_sysMat_WFEM(matSysWFEM_Upper, current_MPI_Frequency);
            time_evalSysMat = evalTimeInfoChrono("eval_sysMat_WFEM");
            
            evalTimeInfoChrono("analyzeAndFactorize");
            if (isOutPutLog) this->logger->trace("开始分析分解(analyzeAndFactorize)...");
            mumpsPPSolver.setMatrix(matSysWFEM_Upper);
            mumpsPPSolver.analyzeAndFactorize(save_freq_dir.string(), this->analyzePrefix, (save_root_dir/("Analyze")).string(), this->analyzePrefix); //mpi并行求解器，分析并计算LU分解

            if (isOutPutLog) this->logger->trace("完成分析分解(analyzeAndFactorize)...");
            time_AnaFacorize = evalTimeInfoChrono("analyzeAndFactorize");

            /* 就在这里保存吧，如果求解后保存，也存不下所有的解，因此测点太多需要多次求解 */
            evalTimeInfoChrono("saveState");
            if (isOutPutLog) this->logger->trace("保存矩阵状态(saveState)...");
            mumpsPPSolver.saveState(save_freq_dir.string(), save_prefix);
            time_saveMUMPSState = evalTimeInfoChrono("saveState");

            /*计算前把需要保存的信息初始化*/
            if (isOutPutLog) this->logger->trace("初始化矩阵信息...");
            writeMatLSingleFreq.resize(this->zipSize, this->multiSourceNum);
            writeMatEsSingleFreq.resize(this->zipSize, this->multiSourceNum);
            gatherRHS_Freq.resize(this->zipSize, this->multiSourceNum);
            writeMatEpSingleFreq.resize(this->unZipSize, this->multiSourceNum);
        }else{
            mumpsPPSolver.analyzeAndFactorize(); //mpi并行求解器，分析并计算LU分解
            mumpsPPSolver.saveState(save_freq_dir.string(), save_prefix);
        }/*end if mpiroot*/
        /*各个节点组装右端项目，计算出 求解次数 */
        COMPLEX128_t coeff_rhsFreq = -1.0i*2.0*M_PI*current_MPI_Frequency;//非单元信息（源信息）
        Eigen::SparseMatrix<COMPLEX128_t> spMat_freq_MC_for_rhs_eval = coeff_rhsFreq*(this->matSystem_M_NotModel_RHS + this->matSystem_M_Model_RHS)*this->constrainMatrix.transpose();
        evalTimeInfoChrono("time_allgroup_solve_in_one_freq");
        if (rank==mpiRoot && isOutPutLog) this->logger->trace("开始循环计算每个测点的响应...Loop:{}", LOOP);
        for( int loop = 0; loop < LOOP; loop++){/*计算所有的源位置*/
            evalTimeInfoChrono("total_time_this_group");
            int idPt = loop*size + rank;/*计算本节点应该执行的任务*/
            int remain_Pts = this->multiSourceNum - loop*size;
            /*计算本次循环的右端项目列数*/
            int rhs_cols = (remain_Pts < size) ? remain_Pts : size;
            if ( idPt < this->multiSourceNum ) {
                // if (idPt >= this->multiSourceNum) idPt = 0; 
                // 本节点已经计算完，重复计算一个测点0占位吧
                AEMSourceInfo singleSourceInfo((bool) this->multiSource_IsMagDipole.coeff(idPt),
                                    this->multi_freqsForEachSource.coeff(idFreq),
                                    this->multi_momentForEachSource.coeff(idFreq),
                                    this->multiSource_Loc.col(idPt),this->multiSource_Dir.col(idPt),
                                    this->multiTarget_Loc.col(idPt),this->multiTarget_Dir.col(idPt),
                                    this->integralRangeForMultiPoint);
                /*计算rhs, matL_SingleCol, pLpx*/
                if (rank==mpiRoot && isOutPutLog) this->logger->trace("computeSingleSource...");
                std::string savePrefixEp = "AEMEP_Fq" + std::format("{:0>3}", idFreq) +"_Pt"+ std::format("{:0>6}", idPt);
                std::string savePrefixIE = "AEMIE_Fq" + std::format("{:0>3}", idFreq) +"_Pt"+std::format("{:0>6}", idPt);
                evalTimeInfoChrono("getEpAndIE_AEM_RW");
                
                Eigen::VectorXcd deltaMod_inIECells_triple(3*deltaMod_inIECells.size());
                deltaMod_inIECells_triple << 
                    singleSourceInfo.receiverDir(0)*deltaMod_inIECells,
                    singleSourceInfo.receiverDir(1)*deltaMod_inIECells,
                    singleSourceInfo.receiverDir(2)*deltaMod_inIECells;
                
                /* 获取本测点的一次场和积分方程矩阵*/
                if (rank==mpiRoot && isOutPutLog) this->logger->trace("获取一次场Ep 与积分方程矩阵IE,IEpx...");
                double time_getEp, time_getIE, time_evalL;
                evalTimeInfoChrono("getEp_AEM_RW");
                    this->getEp_AEM_RW(comm, singleSourceInfo, savePrefixEp, (save_root_dir/"AEM_EP_IE").string());
                time_getEp = evalTimeInfoChrono("getEp_AEM_RW");
                
                evalTimeInfoChrono("getIE_AEM_RW");
                    this->getIE_AEM_RW(comm, singleSourceInfo, savePrefixIE, (save_root_dir/"AEM_EP_IE").string());
                time_getIE = evalTimeInfoChrono("getIE_AEM_RW");

                evalTimeInfoChrono("getIEpx_AEM_RW");
                Eigen::VectorXcd matL_SingleCol = this->constrainMatrix.transpose()*singleSourceInfo.matIntgralEquationOfEs.transpose()*deltaMod_inIECells_triple;
                time_evalL = evalTimeInfoChrono("getIEpx_AEM_RW");
                
                time_getEpAndIE_AEM_RW =  evalTimeInfoChrono("getEpAndIE_AEM_RW");
                if (rank==mpiRoot && isOutPutLog) this->logger->trace("获取一次场, 耗时：{:.3f} s, Ep:{:.3f} s, IE: {:.3f} s, L: {:.3f} s", time_getEpAndIE_AEM_RW/1e6, time_getEp/1e6, time_getIE/1e6, time_evalL/1e6);

                /*eval matrix L single col, gather rhs and set to solver*/
                if (rank==mpiRoot) {
                    //计算每个节点上rhs数量和偏移量,基础矩阵，未放大
                    Eigen::MatrixXi recvcounts_displs_base(size, 2);
                    recvcounts_displs_base.setZero();
                    recvcounts_displs_base.block(0, 0, rhs_cols, 1) = Eigen::MatrixXi::Constant(rhs_cols, 1, 1);
                    for (int i = 1; i < size; i++) 
                        recvcounts_displs_base(i, 1) = recvcounts_displs_base(i, 0)+ recvcounts_displs_base(i-1, 1);

                    /*聚合Ep, 用在伴随正演*/
                    if (rank==mpiRoot && isOutPutLog) this->logger->trace("聚合Ep...");
                    evalTimeInfoChrono("gather_Ep");
                    Eigen::MatrixXi recvcounts_displs = singleSourceInfo.ElecFieldPrimary.size()*recvcounts_displs_base;
                    int groupDataShift = loop*size*this->unZipSize;/*放大成棱边数量*/
                    MPI_Gatherv(singleSourceInfo.ElecFieldPrimary.data(), singleSourceInfo.ElecFieldPrimary.size(), complex_type, writeMatEpSingleFreq.data()+groupDataShift, recvcounts_displs.data(), recvcounts_displs.data()+size, complex_type, mpiRoot, comm);
                    time_gather_Ep = evalTimeInfoChrono("gather_Ep");
                    
                    /*不聚合rhs, 使用聚合得到的Ep， 计算出rhs*/
                    evalTimeInfoChrono("simulation_AEM_eval_rhs_phase");
                    singleSourceInfo.rhs = spMat_freq_MC_for_rhs_eval*singleSourceInfo.ElecFieldPrimary;/*计算出本节点的RHS,下一步聚合*/
                    recvcounts_displs = recvcounts_displs_base*singleSourceInfo.rhs.size();/*放大成棱边数量*/
                    groupDataShift = loop*size*singleSourceInfo.rhs.size();/*偏移____压缩后棱边数量*/
                    MPI_Gatherv(singleSourceInfo.rhs.data(), singleSourceInfo.rhs.size(), complex_type, writeMatEsSingleFreq.data()+groupDataShift, recvcounts_displs.data(), recvcounts_displs.data()+size, complex_type, mpiRoot, comm);
                    time_eval_rhs_phase = evalTimeInfoChrono("simulation_AEM_eval_rhs_phase");

                    if (rank==mpiRoot && isOutPutLog) this->logger->trace("使用聚合得到的Ep,计算出rhs. ({},{})x({},{}), nnz:{}, 耗时：{:.3f} s", spMat_freq_MC_for_rhs_eval.rows(), spMat_freq_MC_for_rhs_eval.cols(), writeMatEpSingleFreq.rows(), writeMatEpSingleFreq.cols(), spMat_freq_MC_for_rhs_eval.nonZeros(), time_eval_rhs_phase/1e6);


                    /*设置rhs 右端项并求解获得Es, 把RHS设置到Es，求解之后直接放在Es上*/
                    evalTimeInfoChrono("simulation_AEM_solve_phase");
                    if (rank==mpiRoot && isOutPutLog) this->logger->trace("设置rhs 右端项并求解获得Es...");
                    recvcounts_displs = this->zipSize*recvcounts_displs_base;/*放大成棱边数量*/
                    groupDataShift = loop*size*this->zipSize;/*偏移____压缩后棱边数量*/
                    mumpsPPSolver.setRhs(Eigen::Map<MUMPSpp::ParallelMumpsSolver<COMPLEX128_t>::EigenDenseMatrix>( writeMatEsSingleFreq.data() + groupDataShift, this->zipSize, rhs_cols));

                    if (rank==mpiRoot && isOutPutLog) this->logger->trace("设置RHS完成, 开始求解, mumpsPPSolver.solve()...");
                    mumpsPPSolver.solve(); //求解器求解
                    time_solve_phase = evalTimeInfoChrono("simulation_AEM_solve_phase");
                    
                    /*没用的片段代码，将计算的系统矩阵和右端项存储到一个指定的路径，用来测试其他求解器，求解方法和策略*/
#if false
                    this->logger->trace("start useless, 没用的片段代码，将计算的系统矩阵和右端项存储到一个指定的路径，用来测试其他求解器，求解方法和策略");
                    Eigen::MatrixXcd saveRHS = spMat_freq_MC_for_rhs_eval*writeMatEpSingleFreq.block(0, loop*size, this->unZipSize, rhs_cols);
                    Eigen::Map<Eigen::SparseMatrix<COMPLEX128_t>> save_SYSTEM_MAT_UPPER_map(
                        matSysWFEM_Upper.rows(), matSysWFEM_Upper.cols(),matSysWFEM_Upper.nonZeros(),matSysWFEM_Upper.outerIndexPtr(),matSysWFEM_Upper.innerIndexPtr(),matSysWFEM_Upper.valuePtr());
                    Eigen::MatrixXcd saveX = writeMatEsSingleFreq.block(0, loop*size, this->zipSize, rhs_cols);
                    std::filesystem::path save_SOLVER_TEST("./SOLVER_TEST");
                    if (rank==mpiRoot && !std::filesystem::exists(save_SOLVER_TEST)) std::filesystem::create_directories(save_SOLVER_TEST);
                    std::filesystem::path save_rhs_full_name = save_SOLVER_TEST / "rhs_.mtx";
                    std::filesystem::path save_system_full_name = save_SOLVER_TEST / "system_upper.spmtx";
                    std::string savexName = "x_atFreq_"+std::to_string(int(current_MPI_Frequency))+".mtx";
                    std::filesystem::path save_x_full_name = save_SOLVER_TEST / savexName;
                    writeMatrix(save_rhs_full_name.string(), saveRHS.data(), saveRHS.rows(), saveRHS.cols());/*保存Ep*/
                    writeMatrix(save_x_full_name.string(), saveX.data(), saveX.rows(), saveX.cols());/*保存Es*/
                    auto mmapSPmatrix = std::make_shared<mmapSparseMatrix<COMPLEX128_t>>(); /*创建 MMap 对象*/
                    mmapSPmatrix->write(save_SYSTEM_MAT_UPPER_map, save_system_full_name.string());
                    /*第二种格式, 把频率去掉
                    B = M*Ep, K 刚度矩阵, M 质量矩阵中的几何部分,
                    (K + j*omega*M)*X = -j*omega*B
                    */
                    Eigen::MatrixXcd saveB = (this->matSystem_M_NotModel_RHS + this->matSystem_M_Model_RHS)*this->constrainMatrix.transpose()*writeMatEpSingleFreq.block(0, loop*size, this->unZipSize, rhs_cols);
                    Eigen::SparseMatrix<COMPLEX128_t> save_spMatK = this->matSystem_K;
                    Eigen::SparseMatrix<COMPLEX128_t> save_spMatM = this->matSystem_M_Model + this->matSystem_M_NotModel;
                    std::filesystem::path save_K_full_name = save_SOLVER_TEST / "matK.spmtx";
                    std::filesystem::path save_M_full_name = save_SOLVER_TEST / "matM.spmtx";
                    std::filesystem::path save_B_full_name = save_SOLVER_TEST / "matB.mtx";
                    Eigen::Map<Eigen::SparseMatrix<COMPLEX128_t>> save_spMatK_map = Eigen::Map<Eigen::SparseMatrix<COMPLEX128_t>>(save_spMatK.rows(), save_spMatK.cols(), save_spMatK.nonZeros(), save_spMatK.outerIndexPtr(), save_spMatK.innerIndexPtr(), save_spMatK.valuePtr());
                    Eigen::Map<Eigen::SparseMatrix<COMPLEX128_t>> save_spMatM_map = Eigen::Map<Eigen::SparseMatrix<COMPLEX128_t>>(save_spMatM.rows(), save_spMatM.cols(), save_spMatM.nonZeros(), save_spMatM.outerIndexPtr(), save_spMatM.innerIndexPtr(), save_spMatM.valuePtr());

                    writeMatrix(save_B_full_name.string(), saveB.data(), saveB.rows(), saveB.cols());/*保存B*/
                    auto mmapSPmatrix_K = std::make_shared<mmapSparseMatrix<COMPLEX128_t>>(); /*创建 MMap 对象*/
                    mmapSPmatrix_K->write(save_spMatK_map, save_K_full_name.string());
                    auto mmapSPmatrix_M = std::make_shared<mmapSparseMatrix<COMPLEX128_t>>(); /*创建 MMap 对象*/
                    mmapSPmatrix_M->write(save_spMatM_map, save_M_full_name.string());
                    this->logger->trace("end useless,没用的片段代码，将计算的系统矩阵和右端项存储到一个指定的路径，用来测试其他求解器，求解方法和策略");
                    // 中断程序
                    for (;;){
                        std::this_thread::sleep_for(std::chrono::seconds(1));
                        this->logger->trace("end useless,没用的片段代码,请中断程序");
                    }
#endif

                    /*聚合matL,以供后续计算雅可比 Jacobi_E*/
                    evalTimeInfoChrono("gather_matL");
                    MPI_Gatherv(matL_SingleCol.data(), matL_SingleCol.size(), complex_type,
                    writeMatLSingleFreq.data() + groupDataShift, recvcounts_displs.data(), recvcounts_displs.data()+size, complex_type, mpiRoot, comm);/*聚合matL*/
                    time_gather_matL = evalTimeInfoChrono("gather_matL");

                    /*计算矩阵jacobi_L, 分发Es去每个节点并行计算*/
                    evalTimeInfoChrono("scatter_Es");
                    MPI_Scatterv(writeMatEsSingleFreq.data() + groupDataShift, recvcounts_displs.data(), recvcounts_displs.data()+size, complex_type, singleSourceInfo.rhs.data(), singleSourceInfo.rhs.size(), complex_type, mpiRoot, comm);/*分发Es*/
                    time_scatter_Es = evalTimeInfoChrono("scatter_Es");

                    /*聚合积分方程 雅可比矩阵 jacobi_L 计算jacobi_row*/
                    evalTimeInfoChrono("eval_jacobi_L");
                    singleSourceInfo.ElecFieldSecondary = this->constrainMatrix*singleSourceInfo.rhs;
                    Eigen::VectorXcd EpAndEs_UnZip = singleSourceInfo.ElecFieldSecondary+singleSourceInfo.ElecFieldPrimary;
                    Eigen::MatrixXcd matIE_jacobi = (singleSourceInfo.matIE_partical_x*EpAndEs_UnZip).reshaped(this->modelSize, 3);
                    /* 积分方程雅可比矩阵的一行J_row_L, (modelSize,1) */
                    singleSourceInfo.jacobi_L_vecT.noalias() = matIE_jacobi*singleSourceInfo.receiverDir;
                    time_eval_jacobi_L = evalTimeInfoChrono("eval_jacobi_L");
                    
                    /*聚合积分方程 雅可比矩阵 jacobi_L 聚合*/
                    evalTimeInfoChrono("gather_jacobi_L");
                    recvcounts_displs = this->modelSize*recvcounts_displs_base;/*放大成模型数量*/
                    int obsDataShift = idFreq*this->multiSourceNum + loop*size;
                    MPI_Gatherv(singleSourceInfo.jacobi_L_vecT.data(), this->modelSize, complex_type, 
                        this->matJacobi_L.data() + obsDataShift*this->modelSize, recvcounts_displs.data(), recvcounts_displs.data()+size, complex_type, mpiRoot, comm);/*聚合积分方程雅可比矩阵*/
                    time_gather_jacobi_L = evalTimeInfoChrono("gather_jacobi_L");
                    
                    /*聚合观测数据 观测数据应该是？Hs吧, 计算yObs = L.transpose()*(Ep+Es) */
                    evalTimeInfoChrono("eval_yObs_phase");
                    Eigen::VectorXcd Ep_deDim = this->constrainMatrix.transpose()*singleSourceInfo.ElecFieldPrimary;
                    COMPLEX128_t yObs = matL_SingleCol.dot(Ep_deDim + singleSourceInfo.rhs);/* FE-IE method*/
                    time_eval_yObs_phase = evalTimeInfoChrono("eval_yObs_phase");

                    /*聚合观测数据 观测数据应该是？Hs吧, 聚合*/
                    evalTimeInfoChrono("gather_yObs_phase");
                    recvcounts_displs = recvcounts_displs_base;/*放大成1数量*/
                    MPI_Gatherv(&yObs, 1, complex_type, this->yPred.data() + obsDataShift, recvcounts_displs.data(), recvcounts_displs.data()+size, complex_type, mpiRoot, comm);/*聚合观测数据*/
                    time_gather_yObs_phase = evalTimeInfoChrono("gather_yObs_phase");

                    /*检查nan*/
                    evalTimeInfoChrono("check_nan");
                    bool containNan, containInf;
                    Eigen::Map<Eigen::VectorXcd> yObs_map(this->yPred.data() + obsDataShift, rhs_cols);
                    containNan = yObs_map.array().isNaN().any();
                    containInf = yObs_map.array().isInf().any();
                    assert(!containNan && "yObs in this block has Nan.");
                    assert(!containInf && "yObs in this block has inf.");

                    if(std::isnan(singleSourceInfo.ElecFieldPrimary.norm()))
                        this->logger->error("rank {} has nan in ElecFieldPrimary. nan:{} inf:{}", rank, containNan, containInf);
                    if(std::isnan(singleSourceInfo.ElecFieldSecondary.norm()))
                        this->logger->error("rank {} has nan in ElecFieldSecondary.nan:{} inf:{}", rank,containNan, containInf);
                    if(std::isnan(singleSourceInfo.rhs.norm()))
                        this->logger->error("rank {} has nan in rhs.nan:{} inf:{}", rank,containNan, containInf);
                    if(std::isnan(EpAndEs_UnZip.norm()))
                        this->logger->error("rank {} has nan in EpAndEs_UnZip.", rank);
                    if(std::isnan(matIE_jacobi.norm()))
                        this->logger->error("rank {} has nan in matIE_jacobi.", rank);
                    if(std::isnan(singleSourceInfo.jacobi_L_vecT.norm()))
                        this->logger->error("rank {} has nan in jacobi_L_vecT.", rank);
                    time_check_nan = evalTimeInfoChrono("check_nan");
                }else{
                    /*聚合Ep*/
                    MPI_Gatherv(singleSourceInfo.ElecFieldPrimary.data(), singleSourceInfo.ElecFieldPrimary.size(), complex_type,
                    nullptr, nullptr, nullptr, complex_type, mpiRoot, comm);/*聚合Ep*/
                    /*计算出本节点的RHS,下一步聚合*/
                    singleSourceInfo.rhs = spMat_freq_MC_for_rhs_eval*singleSourceInfo.ElecFieldPrimary;
                    MPI_Gatherv(singleSourceInfo.rhs.data(), singleSourceInfo.rhs.size(), complex_type, nullptr, nullptr, nullptr, complex_type, mpiRoot, comm);
                    /*求解器求解*/
                    mumpsPPSolver.solve();
                    /*聚合matL*/
                    MPI_Gatherv(matL_SingleCol.data(), matL_SingleCol.size(), complex_type,
                    nullptr, nullptr, nullptr, complex_type, mpiRoot, comm);
                    /*分发Es 到 rhs*/
                    singleSourceInfo.rhs.resize(this->zipSize);
                    MPI_Scatterv(nullptr, nullptr, nullptr, complex_type,
                    singleSourceInfo.rhs.data(), singleSourceInfo.rhs.size(), complex_type, mpiRoot, comm);
                    /*聚合积分方程 雅可比矩阵 jacobi_L*/
                    singleSourceInfo.ElecFieldSecondary = this->constrainMatrix*singleSourceInfo.rhs;
                    Eigen::VectorXcd EpAndEs_UnZip = singleSourceInfo.ElecFieldSecondary+singleSourceInfo.ElecFieldPrimary;
                    Eigen::MatrixXcd matIE_jacobi = (singleSourceInfo.matIE_partical_x*EpAndEs_UnZip).reshaped(this->modelSize, 3);/* 积分方程雅可比矩阵的一行J_row_L, (modelSize,1) */
                    singleSourceInfo.jacobi_L_vecT.noalias() = matIE_jacobi*singleSourceInfo.receiverDir;
                    MPI_Gatherv(singleSourceInfo.jacobi_L_vecT.data(), this->modelSize, complex_type,
                    nullptr, nullptr, nullptr, complex_type, mpiRoot, comm);/*聚合积分方程雅可比矩阵*/
                    /*聚合观测数据 观测数据应该是？Hs吧, 计算*/
                    Eigen::VectorXcd Ep_deDim = this->constrainMatrix.transpose()*singleSourceInfo.ElecFieldPrimary;
                    COMPLEX128_t yObs = matL_SingleCol.dot(Ep_deDim + singleSourceInfo.rhs);/* FE-IE method*/
                    /*聚合观测数据 观测数据应该是？Hs吧, 聚合*/
                    MPI_Gatherv(&yObs, 1, complex_type, nullptr, nullptr, nullptr, complex_type, mpiRoot, comm);
                }
            }else{
                // this->logger->warn("rank {} has no data to process.", rank);
                Eigen::VectorXcd null_rhs_L_EpEs(this->zipSize), yPred_null(this->modelSize);
                MPI_Gatherv(null_rhs_L_EpEs.data(), 0, complex_type, nullptr, nullptr, nullptr, complex_type, mpiRoot, comm);/*聚合Ep*/
                MPI_Gatherv(null_rhs_L_EpEs.data(), 0, complex_type, nullptr, nullptr, nullptr, complex_type, mpiRoot, comm);/*聚合RHS*/
                mumpsPPSolver.solve();/*求解*/ 
                MPI_Gatherv(null_rhs_L_EpEs.data(), 0, complex_type, nullptr, nullptr, nullptr, complex_type, mpiRoot, comm);/*聚合matL*/
                MPI_Scatterv(nullptr, nullptr, nullptr, complex_type, null_rhs_L_EpEs.data(), 0, complex_type, mpiRoot, comm);/*分发Es*/
                MPI_Gatherv(null_rhs_L_EpEs.data(), 0, complex_type, nullptr, nullptr, nullptr, complex_type, mpiRoot, comm);/*聚合积分方程雅可比矩阵*/
                MPI_Gatherv(yPred_null.data(), 0, complex_type, nullptr, nullptr, nullptr, complex_type, mpiRoot, comm);/*聚合观测数据 观测数据应该是？Hs吧, 聚合*/
            }/*处理rhs*/

            if(rank == mpiRoot){
                group_MPI_time = time_gather_Ep + time_gather_matL + time_scatter_Es + time_gather_jacobi_L +time_gather_yObs_phase;
                group_total_time = evalTimeInfoChrono("total_time_this_group");
                /*把计算耗时全部输出*/
                this->logger->trace("simuAEM: freq:{}/{}, loop:{}/{}, cols:{}, time:{:.3f} s, MPI:{:.3f}, IEEp:{:.3f}, rhs:{:.3f}, sol:{:.3f}", 
                    idFreq+1, this->multiFreqNum, loop+1, LOOP, rhs_cols, group_total_time/1e6, group_MPI_time/1e6,
                    time_getEpAndIE_AEM_RW/1e6, time_eval_rhs_phase/1e6, time_solve_phase/1e6);
            }//endif outlog
        }//end for loop
        time_allSols_oneFreq = evalTimeInfoChrono("time_allgroup_solve_in_one_freq");
        
        /*计算完成了这个频率，将三个矩阵写入磁盘*/
        if (rank == mpiRoot) {
            evalTimeInfoChrono("time_SaveEPESJL");
            if (isOutPutLog) this->logger->trace("start to write Ep,Es,matL...");
            std::filesystem::path saveMatLFile = save_freq_dir / (save_prefix+"_matL.mtx");
            std::filesystem::path saveMatEsFile = save_freq_dir / (save_prefix+ "_matEs.mtx");
            std::filesystem::path saveMatEpFile = save_freq_dir / (save_prefix+ "_matEp.mtx");
            if (isOutPutLog) this->logger->trace("save Ep   to {}.", saveMatEpFile.string());
            if (isOutPutLog) this->logger->trace("save Es   to {}.", saveMatEsFile.string());
            if (isOutPutLog) this->logger->trace("save matL to {}.", saveMatLFile.string());

            if(!writeMatrix(saveMatLFile.string(), writeMatLSingleFreq.data(), writeMatLSingleFreq.rows(), writeMatLSingleFreq.cols())) this->logger->error("write matL failed!");

            if(!writeMatrix(saveMatEsFile.string(), writeMatEsSingleFreq.data(), writeMatEsSingleFreq.rows(), writeMatEsSingleFreq.cols())) this->logger->error("write matEs failed!");

            if(!writeMatrix(saveMatEpFile.string(), writeMatEpSingleFreq.data(), writeMatEpSingleFreq.rows(), writeMatEpSingleFreq.cols())) this->logger->error("write matEp failed!");
            time_SaveEPESJL = evalTimeInfoChrono("time_SaveEPESJL");
        }
        
        /*输出整个频率正演的耗时等状态*/
        if (rank == mpiRoot) {
            time_all_thisFreq = evalTimeInfoChrono("time_all_thisFreq");
            this->logger->info("simuAEM: freq:{}/{}, time:{:.3f} s: allSols:{:.3f}, AnaFac:{:.3f}, SaveEPESJL:{:.3f}, sysMat: {:.3f}, saveAnaFac:{:.3f}.",
            idFreq+1, this->multiFreqNum, time_all_thisFreq/1e6, time_allSols_oneFreq/1e6, time_AnaFacorize/1e6, time_SaveEPESJL/1e6, time_evalSysMat/1e6, time_saveMUMPSState/1e6);
        }
    }/*end for freqs*/
    /*求解完成全部的频率，将积分方程雅可比矩阵转置*/
    if (rank == mpiRoot) {
        this->matJacobi_L.transposeInPlace();/*转置本身用这个函数*/
        this->logger->info("run simulation_AEM time cost: {:6.3f} s", evalTimeInfoChrono("simulation_AEM")/1e6);
    }
}

void OctreeVFEMmpi::genJacobi_AEM(const MPI_Comm &comm, const std::string &save_dir, const std::string &save_prefix){
    static int this_mpi_task= 2025062902;
    int rank, size, MPIerr, mpiRoot=0;
    MPI_Comm_size(comm, &size);
    MPI_Comm_rank(comm, &rank);
    if (rank==mpiRoot) evalTimeInfoChrono("genJacobi_AEM");
    bool isOutPutLog = true,isEvalTwoPart = true;
    /*MPI通信数据类型*/
    MPI_Datatype complex_type;
    MPI_Type_contiguous(2, MPI_DOUBLE_PRECISION, &complex_type);
    MPI_Type_commit(&complex_type);
    if(rank == mpiRoot){//root //请求同通信子的其它节点一起来这个函数 //初始化汇总信息
        /*做一些判断*/
        /*通知子节点，任务类型*/
        this->logger->trace("call local process in MPI...");
        MPI_Bcast(&this_mpi_task, 1, MPI_INT, mpiRoot, comm);
        /*初始化数据 matJacobi_E */
        this->matJacobi_E.resize(this->multiSourceNum*this->multiFreqNum, this->modelSize);
    }

    /*根据测点数量计算需要每个频率里面求解的次数*/
    std::filesystem::path save_root_dir(save_dir);

    /*并行计算伴随正演用到的矩阵， 计算质量矩阵几何部分对单元电导率的偏导数*/
    if (rank==0 && isOutPutLog) this->logger->info("genDistributedMats_CMCt...");
    this->genDistributedMats_CMCt(comm);

    int LOOP, ROWS, COLS;
    double frequency;
    for (uint64_t idFreq = 0; idFreq < this->multiFreqNum; idFreq++){
        if (rank==mpiRoot && isOutPutLog) this->logger->info("init mumpsPPSolver...");

        /*根据当前的频率id,计算出路径, 用来存储mumps矩阵去伴随正演*/
        std::filesystem::path save_freq_dir = save_root_dir / ("freqIndice_" + std::to_string(idFreq));
        std::filesystem::path saveMatLFile = save_freq_dir / (save_prefix+"_matL.mtx");
        std::filesystem::path saveMatEsFile = save_freq_dir / (save_prefix+ "_matEs.mtx");
        std::filesystem::path saveMatEpFile = save_freq_dir / (save_prefix+ "_matEp.mtx");

        Eigen::MatrixXcd readMatLSingleFreq, readMatEsSingleFreq, readMatEpSingleFreq,matEsAndEpSingleFreq;
        // Eigen::MatrixXi recvcounts_displs/*用于存储每个节点上单元数量和偏移量*/;

        MUMPSpp::ParallelMumpsSolver<COMPLEX128_t> mumpsPPSolver(comm); //MPi并行求解器,同时初始化
        mumpsPPSolver.set_logger(this->logger);
        if (rank==mpiRoot && isOutPutLog) this->logger->trace("restore state from {}", save_freq_dir.string());
        mumpsPPSolver.restoreState(save_freq_dir.string(), save_prefix);/*并行restore文件，一起调用*/

        /*从文件中读取数据 matL matEp matEs, 验证，信息同步*/
        if (rank==mpiRoot){
            if(isOutPutLog) this->logger->trace("read matL from {}", saveMatLFile.string());
            if(!readMatrix(saveMatLFile.string(), readMatLSingleFreq)) this->logger->error("read matL failed!");

            if(isOutPutLog) this->logger->trace("read matEs from {}", saveMatEsFile.string());
            if(!readMatrix(saveMatEsFile.string(), readMatEsSingleFreq)) this->logger->error("read matEs failed!");

            if(isOutPutLog) this->logger->trace("read matEp from {}", saveMatEpFile.string());
            if(!readMatrix(saveMatEpFile.string(), readMatEpSingleFreq)) this->logger->error("read matEp failed!");

            assert(readMatLSingleFreq.cols() == readMatEsSingleFreq.cols() && readMatLSingleFreq.cols() == readMatEpSingleFreq.cols() && "matL matEs matEp cols not equal!");
            assert(readMatLSingleFreq.rows() == readMatEsSingleFreq.rows() && "matL matEs rows not equal!");
            assert(this->constrainMatrix.rows() == readMatEpSingleFreq.rows() && "matL and matC.T*matEp, rows not equal!");

            matEsAndEpSingleFreq = this->constrainMatrix.transpose()*readMatEpSingleFreq+readMatEsSingleFreq;
            readMatEsSingleFreq.resize(0,0);//释放内存
            readMatEpSingleFreq.resize(0,0);//释放内存
            ROWS = readMatLSingleFreq.rows();
            COLS = readMatLSingleFreq.cols();
            frequency = this->multi_freqsForEachSource.coeff(idFreq);
            MPI_Bcast(&ROWS, 1, MPI_INT, mpiRoot, comm);
            MPI_Bcast(&COLS, 1, MPI_INT, mpiRoot, comm);
            MPI_Bcast(&frequency, 1, MPI_DOUBLE, mpiRoot, comm);
        }else{
            MPI_Bcast(&ROWS, 1, MPI_INT, mpiRoot, comm);
            MPI_Bcast(&COLS, 1, MPI_INT, mpiRoot, comm);
            MPI_Bcast(&frequency, 1, MPI_DOUBLE, mpiRoot, comm);
        }

        /*按照数据分组进行求解*/        
        Eigen::MatrixXcd block_Vts, block_EsEp;
        LOOP = COLS/size + (COLS%size==0?0:1);
        
        for (int idLoop = 0; idLoop < LOOP; idLoop++){
            /*计算当前节点上需要计算的测点数量*/
            int colStart = idLoop*size;
            int remaining = COLS - colStart;
            int blockSize = remaining< size ? remaining : size;
            if (rank==mpiRoot){
                /*readMatLSingleFreq 读取进来的时候应该就是转置的状态*/
                block_Vts = readMatLSingleFreq.block(0, colStart, ROWS, blockSize);
                block_EsEp = matEsAndEpSingleFreq.block(0, colStart, ROWS, blockSize);
                mumpsPPSolver.setRhs(Eigen::Map<MUMPSpp::ParallelMumpsSolver<COMPLEX128_t>::EigenDenseMatrix>(block_Vts.data(), block_Vts.rows(), block_Vts.cols()));
            }
            if( rank==mpiRoot && isOutPutLog) this->logger->trace("genJacobi_AEM: freq:{}/{}, loop:{}/{}, rhsSize:{}...",idFreq+1, this->multiFreqNum, idLoop+1, LOOP, blockSize);
            /*求解*/
            if(!mumpsPPSolver.solve()) {
                if (rank==mpiRoot) this->logger->error("solve failed!");}

            
#if false /*检查一下求解器算得对不对*/
            if( rank==mpiRoot){
                COMPLEX128_t coeff_mFreq = 1.0i*2.0*M_PI*frequency;//非单元信息（源信息
                Eigen::SparseMatrix<COMPLEX128_t> matSysAEM;
                matSysAEM = this->matSystem_K + coeff_mFreq*(this->matSystem_M_Model + this->matSystem_M_NotModel);
                Eigen::MatrixXcd reconRHS = matSysAEM*block_Vts;
                Eigen::MatrixXcd orignRHS = readMatLSingleFreq.block(0, colStart, ROWS, blockSize);
                // Eigen::MatrixXcd diffRHS = reconRHS - orignRHS;
                /*检测两个矩阵是否相似*/
                if (!reconRHS.isApprox(orignRHS, 1e-6)) {
                    this->logger->error("reconRHS is not Approx orignRHS, reconRHS.norm:{:.4e}, orignRHS.norm:{:.4e}", reconRHS.norm(), orignRHS.norm());
                }
            }
#endif
            /*计算雅可比矩阵，分块求解。block*/
            if (rank==mpiRoot){
                MPI_Bcast(block_EsEp.data(), ROWS*blockSize, complex_type, mpiRoot, comm);
                MPI_Bcast(block_Vts.data(), ROWS*blockSize, complex_type, mpiRoot, comm);
                // std::filesystem::path save_block_Dir("./outs/AEM/temp");
                // std::filesystem::path save_block_Vts = save_block_Dir / ("block_Vts_AEM_"+std::to_string(idFreq)+"_"+std::to_string(idLoop)+".mtx");
                // writeMatrix(save_block_Vts.string(), block_Vts.data(), ROWS, blockSize, true);
            }else{
                block_EsEp.resize(ROWS, blockSize);
                block_Vts.resize(ROWS, blockSize);
                MPI_Bcast(block_EsEp.data(), ROWS*blockSize, complex_type, mpiRoot, comm);
                MPI_Bcast(block_Vts.data(), ROWS*blockSize, complex_type, mpiRoot, comm);
            }

            /*遍历本进程持有的模型单元，计算雅可比矩阵的block*/
            Eigen::MatrixXcd jacobian_myBlocks(blockSize, this->mats_CMCt.size()); //本节点上所有单元的雅可比矩阵
            COMPLEX128_t jw = -1.0* 1.0i* 2.0* frequency *3.14159265358979323846;
            Eigen::SparseVector<COMPLEX128_t> jw_mat_CMCt_EpEs;
            Eigen::VectorXcd EsEp_col(ROWS), Vts_col(ROWS);
            Eigen::VectorXcd Vt_12(12), EsEp_12(12);

            for (int idrow=0; idrow<blockSize; idrow++) {/*blocl_data_id, row*/
                for (int idcell=0; idcell<this->mats_CMCt.size(); idcell++) {/*模型单元。col*/
                    for (int i=0; i<12; i++) {
                        Vt_12(i)   = block_Vts.coeff(this->indices_C_in_Edges_12.coeff(i, idcell),  idrow);
                        EsEp_12(i) = block_EsEp.coeff(this->indices_C_in_Edges_12.coeff(i, idcell), idrow);
                    }
                    /*planA*/
                    // jacobian_myBlocks.coeffRef(idrow, idcell) = jw*(Vt_12.transpose()*this->mats_CMCt[idcell]*EsEp_12).value();
                    /*planB*/
                    jacobian_myBlocks.coeffRef(idrow, idcell) = jw*this->mag_C_in_myCells.coeff(idcell)*(
                          Vt_12.segment(0,4).transpose()*this->matMBlock_4x4_depth[depth_in_myCells[idcell]]*EsEp_12.segment(0,4)
                        + Vt_12.segment(4,4).transpose()*this->matMBlock_4x4_depth[depth_in_myCells[idcell]]*EsEp_12.segment(4,4)
                        + Vt_12.segment(8,4).transpose()*this->matMBlock_4x4_depth[depth_in_myCells[idcell]]*EsEp_12.segment(8,4)
                    ).value();
                    /*planC*/
                    // jw_mat_CMCt_EpEs = (this->mats_CMCt[idcell]*block_EsEp.col(idrow)).sparseView();
                    // jacobian_myBlocks.coeffRef(idrow, idcell) = jw*(block_Vts.col(idrow).transpose()*jw_mat_CMCt_EpEs).value();
                }   
            }/*end for block Es_Ep_Vt*/
      
            block_EsEp.resize(0, 0);
            block_Vts.resize(0, 0);
            /*将本节点上的雅可比矩阵block发送到对应的节点上*/
            if (rank==mpiRoot){
                Eigen::MatrixXcd jacobian_Host(blockSize, this->modelSize);
                Eigen::VectorXi recvcounts = this->recvcounts_displs.col(0)*blockSize;
                Eigen::VectorXi displs = this->recvcounts_displs.col(1)*blockSize;
                MPI_Gatherv(jacobian_myBlocks.data(), this->mats_CMCt.size() * blockSize, complex_type, jacobian_Host.data(), recvcounts.data(), displs.data(), complex_type, mpiRoot, comm);
                /*把同步的数据复制给this->matJacobi_E*/
                this->matJacobi_E.block(idFreq*this->multiSourceNum + colStart, 0, blockSize, this->modelSize) = jacobian_Host;
            }else{
                MPI_Gatherv(jacobian_myBlocks.data(), this->mats_CMCt.size() * blockSize, complex_type, NULL, NULL, NULL, complex_type, mpiRoot, comm);
            }

        }/*end for idLoop*/
        /*本频率，正演,伴随应该都求过了，可以把文件删除了应该，不知道会不会删掉EpEs之类的*/
        mumpsPPSolver.removeState();
    }/*end for freqs*/
    if (rank==mpiRoot) this->logger->info("genJacobi_AEM time cost: {:6.3f} s", evalTimeInfoChrono("genJacobi_AEM")/1e6);
}

inline void OctreeVFEMmpi::getYpred_AEM(Eigen::VectorXcd &yPreds){
    yPreds = this->yPred;
}

inline void OctreeVFEMmpi::getJacobiE_AEM(Eigen::MatrixXcd &matJacobi_E){
    matJacobi_E = this->matJacobi_E;
}

inline void OctreeVFEMmpi::getJacobiL_AEM(Eigen::MatrixXcd &matJacobi_L){
    matJacobi_L = this->matJacobi_L;
}

void OctreeVFEMmpi::pushBackTriplet(OcTreeCell *cellPtr, std::vector<Eigen::Triplet<COMPLEX128_t>> &triplet_matK, std::vector<Eigen::Triplet<COMPLEX128_t>> &triplet_matM,std::vector<Eigen::Triplet<COMPLEX128_t>> &triplet_matM_RHS, bool isEvalTwoComponents){
    //start 将单元信息pushback到矩阵中, isEvalTwoComponents是否计算两个矩阵, 如果只是更新模型矩阵（只输入模型单元cellPtr）的话，就不需要计算两个矩阵
    Eigen::MatrixXd matM;//单元质量矩阵(不包含频率项 coeff_mEC )
    Eigen::MatrixXd cellMat_CtKC;//单元刚度矩阵,转化后的；刚度矩阵全是一样的
    COMPLEX128_t coeff_mEC, coeff_rhsEC;
    COMPLEX128_t cellEC, cellEC_bg;// 单元电导率EC
    double mu = M_mu0*1.0;//暂时mu全部单元统一，后续可以更新在material中
    std::vector<BinEdge *> cellEdgePtr;//变换后的棱边
    Eigen::SparseMatrix<double> cellMatFT;//棱边变换
    uint64_t matSize;
    uint64_t sysRow,sysCol;
    cellEC  = this->materials[this->TOTAL][cellPtr->totalIndex];
    cellEC_bg = this->backgroundEC_vec[cellPtr->totalIndex];
    assert(cellEC.real()<1e50 && "cellEC is too large, is Error?");
    cellPtr->getTransFromMat_new(cellMatFT, cellEdgePtr);
    matSize = cellMatFT.cols();
    coeff_mEC = mu*cellEC;//单元信息
    coeff_rhsEC = mu*(cellEC - cellEC_bg);//单元信息

    if (std::isnan(coeff_rhsEC.real()) || std::isnan(coeff_rhsEC.imag()) || std::isinf(coeff_rhsEC.real()) || std::isinf(coeff_rhsEC.imag())){
        this->logger->error("cellPtr index {} has error in coeff_rhsEC, cellEC:({}, {}), cellEC_bg:({}, {}), vecID:({},{})", cellPtr->totalIndex, cellEC.real(),cellEC.imag(), cellEC_bg.real(),cellEC_bg.imag(), this->backgroundEC_vec[cellPtr->totalIndex].real(), this->backgroundEC_vec[cellPtr->totalIndex].imag());
        assert(false && "cellPtr has error in coeff_rhsEC");
    }

    matM.resize(matSize, matSize);
    matM = Eigen::SparseMatrix<double>(cellMatFT.transpose())*this->matM_depth[cellPtr->depth]*cellMatFT;
    cellMat_CtKC = cellMatFT.transpose()*this->matK_depth[cellPtr->depth]*cellMatFT;
    for (int idRow=0; idRow<matSize; idRow++){
        if(this->edgeIndexZip[cellEdgePtr[idRow]->index]<0){continue;}//这一行对应删除的棱边，不处理
        sysRow = this->edgeIndexZip[cellEdgePtr[idRow]->index];//有压缩后的棱边序号
        for (int idCol=idRow; idCol<matSize; idCol++){
            if(this->edgeIndexZip[cellEdgePtr[idCol]->index]<0){continue;}//这一列对应删除的棱边，不处理
            sysCol = this->edgeIndexZip[cellEdgePtr[idCol]->index];
            if(isEvalTwoComponents){triplet_matK.push_back(Eigen::Triplet<COMPLEX128_t>(sysRow, sysCol, cellMat_CtKC.coeff(idRow,idCol)));}
            triplet_matM.push_back(Eigen::Triplet<COMPLEX128_t>(sysRow, sysCol, coeff_mEC*matM.coeff(idRow,idCol)));
            triplet_matM_RHS.push_back(Eigen::Triplet<COMPLEX128_t>(sysRow, sysCol, coeff_rhsEC*matM.coeff(idRow,idCol)));
            if(idRow!=idCol) {
                //如果不是对角线上并且不生成对称矩阵，把下三角的值也赋值过去
                if(isEvalTwoComponents){triplet_matK.push_back(Eigen::Triplet<COMPLEX128_t>(sysCol,sysRow, cellMat_CtKC.coeff(idCol,idRow)));}
                triplet_matM.push_back(Eigen::Triplet<COMPLEX128_t>(sysCol, sysRow, coeff_mEC*matM.coeff(idCol, idRow)));
                triplet_matM_RHS.push_back(Eigen::Triplet<COMPLEX128_t>(sysCol, sysRow, coeff_rhsEC*matM.coeff(idCol, idRow)));
            }//endFor rhs_LowerView
        }//endFor inner
    }//endFor outer
    cellEdgePtr.clear();
    cellEdgePtr.shrink_to_fit(); // 释放内存
}

void OctreeVFEMmpi::assembleSystemMatrx_twoPart(bool IsSymmetric, bool isEvalTwoComponents)
{
    int rank, size, logState = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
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

    for(auto cellPtr: this->modCellsPtr){//模型单元
        this->pushBackTriplet(cellPtr, triplet_matK, triplet_matM_Model, triplet_matM_Model_RHS, isEvalTwoComponents);
    }//triplet_matK这里也会装填，但是只在  isEvalTwoComponents 时才会最终装填到matSystem_K中，否则是不会启用的。
    //如果只更新一部分(isEvalTwoComponents==false)的话 ，那么这里虽然也会装填，但是triplet_matK中的数据不会更新，如果更新就出问题了

    if(isEvalTwoComponents){//处理全部单元，就在基础上增加非模型单元
        for(auto cellPtr: this->nonModCellsPtr){
            this->pushBackTriplet(cellPtr, triplet_matK, triplet_matM_notModel, triplet_matM_notModel_RHS, isEvalTwoComponents);
        }
    }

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
}


void OctreeVFEMmpi::assembleSystemMatrx_twoPart_Amat(MUMPSEigenSolver &solver, double Frequency)
{
    assert(this->totalLeafCellPtr.size()>0);
    uint64_t sysRhsSize = this->zipSize;
    solver.sparseMatrix.resize(this->zipSize, this->zipSize);

    COMPLEX128_t coeff_mFreq = 1.0i*2.0*M_PI*Frequency;//非单元信息（源信息）
    //设置系统矩阵信息
    solver.sparseMatrix = (this->matSystem_K + coeff_mFreq*(this->matSystem_M_Model + this->matSystem_M_NotModel)).triangularView<Eigen::Upper>();
    solver.sparseMatrix.makeCompressed();
}

void OctreeVFEMmpi::assembleSystemMatrx_twoPart_Brhs(AEMSourceInfo &sourceInfo)
{
    assert(this->totalLeafCellPtr.size()>0 && "OctreeVFEMmpi::assembleSystemMatrx_twoPart_Brhs: totalLeafCellPtr.size() == 0");
    sourceInfo.rhs.resize(this->zipSize);
    COMPLEX128_t coeff_rhsFreq = -1.0i*2.0*M_PI*sourceInfo.frequency;//非单元信息（源信息）
    Eigen::Map<Eigen::MatrixXcd> matRHS(sourceInfo.rhs.data(), this->zipSize, 1);
    Eigen::Map<Eigen::MatrixXcd> Ep_total(sourceInfo.ElecFieldPrimary.data(), this->unZipSize, 1);
    matRHS.setZero();
    matRHS = coeff_rhsFreq*(this->matSystem_M_NotModel_RHS + this->matSystem_M_Model_RHS)*this->constrainMatrix.transpose()*Ep_total;
    return;
}

void OctreeVFEMmpi::computeSingleSource(AEMSourceInfo &sourceInfo, bool isEvalAdjoint)
{
    int rank, size, mpiRoot = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    /*统计一下时间*/
    double time_evalEp, time_evalRHS, time_evalmatL;
    evalTimeInfoChrono("evalSystemPrimaryField_MagSource");
    this->evalSystemPrimaryField_MagSource(sourceInfo, false);//第四耗时//优化空间少
    time_evalEp = evalTimeInfoChrono("evalSystemPrimaryField_MagSource");
    if(rank==mpiRoot) this->logger->trace("rank {:6d} finish to computeSingleSource evalSystemPrimaryField_MagSource, time {:.6f} s", rank, time_evalEp/1e6);

    /*不组装右端项了，统一组装*/
    // evalTimeInfoChrono("assembleSystemMatrx_twoPart_Brhs");
    // this->assembleSystemMatrx_twoPart_Brhs(sourceInfo);//rhs有一定的稀疏性但是不高50%左右
    // time_evalRHS = evalTimeInfoChrono("assembleSystemMatrx_twoPart_Brhs");
    // if(rank==mpiRoot) this->logger->trace("rank {:6d} finish to computeSingleSource assembleSystemMatrx_twoPart_Brhs, time {:.6f} s", rank, time_evalRHS/1e6);

    evalTimeInfoChrono("eval_IntegralEquationMatrix");
    this->eval_IntegralEquationMatrix(sourceInfo);
    time_evalmatL = evalTimeInfoChrono("eval_IntegralEquationMatrix");
    if(rank==mpiRoot) this->logger->trace("rank {:6d} finish to computeSingleSource eval_IntegralEquationMatrix, time {:.6f} s", rank, time_evalmatL/1e6);

    if(rank==mpiRoot){
        this->logger->trace("mt_IE.shape:({},{}), mt_IE_px.shape({},{})", sourceInfo.matIntgralEquationOfEs.rows(), sourceInfo.matIntgralEquationOfEs.cols(), sourceInfo.matIE_partical_x.rows(), sourceInfo.matIE_partical_x.cols());
        this->logger->trace("mt_IE.NNZ/TOTLE:{}/{}, mt_IE_px.NNZ/TOTLE:{}/{}", sourceInfo.matIntgralEquationOfEs.nonZeros(), sourceInfo.matIntgralEquationOfEs.rows()*sourceInfo.matIntgralEquationOfEs.cols(), sourceInfo.matIE_partical_x.nonZeros(), sourceInfo.matIE_partical_x.rows()*sourceInfo.matIE_partical_x.cols());
    }
    return;
}


void OctreeVFEMmpi::eval_IntegralEquationMatrix(AEMSourceInfo &sourceInfo){
    /*在全部测点footPrint并集中，哪些点是本测点的footprint*/
    std::vector<OcTreeCell*> cells;
    std::vector<double> cellWeight;
    std::vector<bool> cellEnabled;
    std::vector<int64_t> cellModIndex;/*对模型的偏导数需要用到*/
    cellWeight.resize(this->recored_ECellsTotalIndex.size());
    cellEnabled.resize(this->recored_ECellsTotalIndex.size());
    cellModIndex.reserve(this->recored_ECellsTotalIndex.size());
    cells.reserve(this->recored_ECellsTotalIndex.size());
    double Lx = 0.5*(sourceInfo.IE_intRange.coeff(1) - sourceInfo.IE_intRange.coeff(0)),
           Ly = 0.5*(sourceInfo.IE_intRange.coeff(3) - sourceInfo.IE_intRange.coeff(2)),
           Lz = 0.5*(sourceInfo.IE_intRange.coeff(5) - sourceInfo.IE_intRange.coeff(4));
    /*过渡区宽度*/
    double linearZoneRatio = 1.0;
    double linearLx = Lx*linearZoneRatio, linearLy = Ly*linearZoneRatio, linearLz = Lz*linearZoneRatio;

    for (int i = 0; i < this->recored_ECellsTotalIndex.size(); i++) {
        int totalIndex = this->recored_ECellsTotalIndex[i];
        if(totalIndex < 0 || totalIndex >= this->totalLeafCellPtr.size()){
            this->logger->error("计算积分方程矩阵(eval_IntegralEquationMatrix): 下标超出合理范围, totalIndex: {}, totalLeafCellPtr.size(): {}", totalIndex, this->totalLeafCellPtr.size());
        }

        /*判断是否启用本单元*/
        double dx = (std::fabs(this->totalLeafCellPtr[totalIndex]->center.x - sourceInfo.receiverLoc.coeff(0)) -Lx)/linearLx;
        double dy = (std::fabs(this->totalLeafCellPtr[totalIndex]->center.y - sourceInfo.receiverLoc.coeff(1)) -Ly)/linearLy;
        double dz = (std::fabs(this->totalLeafCellPtr[totalIndex]->center.z - sourceInfo.receiverLoc.coeff(2)) -Lz)/linearLz;
        // 直接赋值，不依赖初始值
        cellWeight[i] = (dx < 0 ? 1.0 : (dx < 1 ? 1.0 - dx : 0.0)) *
                        (dy < 0 ? 1.0 : (dy < 1 ? 1.0 - dy : 0.0)) *
                        (dz < 0 ? 1.0 : (dz < 1 ? 1.0 - dz : 0.0));
        cellEnabled[i] = (dx < 1.0 && dy < 1.0 && dz < 1.0);
        cells.push_back(this->totalLeafCellPtr[totalIndex]);
        cellModIndex.push_back(this->totalLeafCellPtr[totalIndex]->modIndex);
    }

    static const double xpts[] = {0.0, -1.0/sqrt(3.0),1.0/sqrt(3.0), -sqrt(3.0/5.0), 0.0, sqrt(3.0/5.0)};
    static const double wpts[] = {2.0, 1.0, 1.0, 5.0/9.0, 8.0/9.0, 5.0/9.0};
    static const int sts[] = {0, 1, 3};
    static const int eds[] = {1, 3, 6};
    static const int matShifts[] = {0,1,9};
    // static const std::vector<int> wanted_gaussRanks={0,1,2};//想要计算的高斯积分类型，0:单点，1:两点，2:三点
    // static std::vector<Eigen::MatrixXd> matBaseNiVecs = OcTreeCell::evalBaseFuncAt_gaussPts(wanted_gaussRanks);/*将n=0~2的高斯积分全部静态存储*/
    std::vector<Eigen::MatrixXd> matBaseNiVecs;
    matBaseNiVecs.clear();
    matBaseNiVecs.reserve(36);/*最多36个积分点，单点1个，两点8个，三点27个*/
    double naturalCoord[3];//每个单元的积分点，采用的积分矩阵是相同的
    Eigen::MatrixXd Ni_value(3,12);
    for(int gaussNum = 0; gaussNum < 3; gaussNum++){//计算三个类型
        int st = sts[gaussNum];
        int ed = eds[gaussNum];
        for (size_t idx =st; idx<ed; idx++){
            naturalCoord[0] = xpts[idx];
            for (size_t idy =st; idy<ed; idy++){
                naturalCoord[1] = xpts[idy];
                for (size_t idz =st; idz<ed; idz++){
                    naturalCoord[2] = xpts[idz];
                    /*调用八成树单元类函数*/
                    OcTreeCell::baseFunc(naturalCoord, Ni_value.data());
                    //映射成为3行12列的矩阵
                    matBaseNiVecs.push_back(Ni_value);
                }//end z
            }//end y
        }//end x
    }//end gaussNum

    int64_t modifiedMatColsNum, gaussNum, modIndex, curCellIndex_inIECells=0;/*单元在模型中的编号以及在积分方程单元中的编号*/
    double detJ, distance, distanceRT=(sourceInfo.receiverLoc -sourceInfo.sourceLoc).norm();//detJ= dx*dy*dz/8

    Eigen::Matrix3cd GemMat;/*并矢格林函数, 由磁偶极子在某处激发的电场*/
    Eigen::Vector3d globalCoord;
    Eigen::MatrixXcd IE_EsMatCell;

    Eigen::SparseMatrix<double> modifiedMat;
    std::vector<BinEdge*> cellEdgePtr;
    //稀疏矩阵的赋值时间复杂度非常高，因此，采用 triplet_IEmat 来存储，最后再一次性赋值
    //同一位置的也可以分别加入Triplet，最后会自动相加
    std::vector<Eigen::Triplet<COMPLEX128_t>> triplet_IEmat, triplet_IEmat_partical_x;

    

    for(size_t idCell=0; idCell<cells.size(); idCell++){
        auto cellPtr = cells[idCell];
        /*判断是否启用本单元,若没有启用，则之间跳过*/
        if (!cellEnabled[idCell]) {continue;}
        /*启用本单元,计算关于本单元的积分矩阵和偏导数矩阵*/
        modIndex = cellModIndex[idCell];
        detJ = cellPtr->halfSize.x*cellPtr->halfSize.y*cellPtr->halfSize.z;
        cellPtr->getTransFromMat_new(modifiedMat, cellEdgePtr);
        modifiedMatColsNum = modifiedMat.cols();
        //计算量太大了不太好，分情况确定积分点数量，较远的点就用单点积分就行了
        globalCoord<<cellPtr->center.x, cellPtr->center.y, cellPtr->center.z;
        distance = (globalCoord-sourceInfo.receiverLoc).norm();
#ifdef MANUAL_GAUSS_INTEGRAL_PTNUM
        gaussNum = MANUAL_GAUSS_INTEGRAL_PTNUM;
#else
        gaussNum=0;
#endif
        int st = sts[gaussNum];
        int ed = eds[gaussNum];
        int gaussLen = ed-st;
        for (size_t idx =st; idx<ed; idx++){
            double xNatural = xpts[idx] ;
            for (size_t idy =st; idy<ed; idy++){
                double yNatural = xpts[idy] ;
                for (size_t idz =st; idz<ed; idz++){
                    double zNatural = xpts[idz] ;
                    globalCoord<<cellPtr->center.x+xNatural*cellPtr->halfSize.x, 
                                cellPtr->center.y+yNatural*cellPtr->halfSize.y, 
                                cellPtr->center.z+zNatural*cellPtr->halfSize.z;
                    greenTensorH(sourceInfo.receiverLoc.data(), 3,globalCoord.data(), 3,
                                GemMat.data(), 9, this->backgroundEC_Green, sourceInfo.frequency);
                    
                    /*基函数编号, matShift是不同高斯点数量的起始点号, */
                    int baseIndex = matShifts[gaussNum] + (idx-st)*gaussLen*gaussLen + (idy-st)*gaussLen + (idz-st);
                    /*因为根据互易定理和对偶性， Gme(r,r') = -Gem(r',r)
                    其中Gem(r',r) 是源点为r时电偶极子在r'点产生的电场，Gme(r,r') 是源点为r'时电偶极子在r点产生的电场。
                    根据对偶性，需要加上负号*/
                    if(baseIndex<0 || baseIndex>=matBaseNiVecs.size()){
                        this->logger->error("baseIndex 不在合理范围内,baseIndex: {}, matBaseNiVecs.size(): {}", baseIndex, matBaseNiVecs.size());
                    }
                    IE_EsMatCell = -GemMat*matBaseNiVecs[baseIndex]*modifiedMat;
                    IE_EsMatCell *= wpts[idx]*wpts[idy]*wpts[idz]*detJ;
                    IE_EsMatCell *= cellWeight[idCell];/*再乘上距离的权重*/
                    //赋值到三元组
                    for (int idRow=0; idRow<3; idRow++){
                        /*IEmat, 与积分区域内全部的单元有关，航空电磁法非模型区域电导率差异不一定为0，所以这样设置*/
                        uint64_t idRowIEmat = idRow*cells.size()+idCell;
                        for(int idCol=0; idCol<modifiedMatColsNum; idCol++){
                            triplet_IEmat.push_back(Eigen::Triplet<COMPLEX128_t>(idRowIEmat, cellEdgePtr[idCol]->index, IE_EsMatCell.coeff(idRow, idCol)));
                            /*IEpx, 与积分区域内全部的模型单元有关。如果modIndex >=0. 是模型单元，则有偏导数*/
                            if (modIndex>=0) triplet_IEmat_partical_x.push_back(Eigen::Triplet<COMPLEX128_t>(idRow*this->modelSize+modIndex, cellEdgePtr[idCol]->index, IE_EsMatCell.coeff(idRow, idCol)));
                        }//endfor idCol
                    }//endfor idRow

                } //end idz
            }//end idy
        }//end idx
        cellEdgePtr.clear();
    }//endfor auto
    //赋值两个矩阵
    sourceInfo.matIntgralEquationOfEs.resize(3*cells.size(), this->unZipSize);
    sourceInfo.matIntgralEquationOfEs.setZero();
    sourceInfo.matIntgralEquationOfEs.setFromTriplets(triplet_IEmat.begin(), triplet_IEmat.end());
    sourceInfo.matIntgralEquationOfEs.makeCompressed();
    sourceInfo.matIE_partical_x.resize(3*this->modelSize, this->unZipSize);
    sourceInfo.matIE_partical_x.setZero();
    sourceInfo.matIE_partical_x.setFromTriplets(triplet_IEmat_partical_x.begin(), triplet_IEmat_partical_x.end());
    sourceInfo.matIE_partical_x.makeCompressed();
    cells.clear();
    cellModIndex.clear();
    triplet_IEmat.clear();
    triplet_IEmat_partical_x.clear();
}


void OctreeVFEMmpi::collectCells(std::vector<OcTreeCell *> &cellsVec, std::vector<int64_t> &cellModIndex, double xIntRange_min, double xIntRange_max, double yIntRange_min, double yIntRange_max, double zIntRange_min, double zIntRange_max)
{
    /* 找到全部在积分区域内的单元，按照单元在模型中的编号顺序排列.
    xIntRange_min <= cell center x <= xIntRange_max
    yIntRange_min <= cell center y <= yIntRange_max
    zIntRange_min <= cell center z <= zIntRange_max
    */
    // std::vector<OcTreeCell*> leafVec;
    // std::vector<uint64_t> leafMortonCode;
    // this->root->getLeafNodes(leafMortonCode, leafVec);
    cellsVec.clear();
    cellModIndex.clear();
    //在全部单元中找
    // this->totalLeafCellPtr
    // cellsVec.reserve(this->totalLeafCellPtr.size());
    // cellModIndex.reserve(this->totalLeafCellPtr.size());
    for(auto leafCellPtr : this->totalLeafCellPtr){
        /* 若不是背景单元，则跳过, 目前，用1e-5作为电导率的阈值，认为小于这个值的单元是背景单元(空气)*/
        // if (this->materials[TOTAL][leafCellPtr->totalIndex].real() <1e-5) continue;
        if( leafCellPtr->center.x>=xIntRange_min && leafCellPtr->center.x<=xIntRange_max 
            && leafCellPtr->center.y>=yIntRange_min && leafCellPtr->center.y<=yIntRange_max 
            && leafCellPtr->center.z>=zIntRange_min && leafCellPtr->center.z<=zIntRange_max){
            cellsVec.push_back(leafCellPtr);
            cellModIndex.push_back(leafCellPtr->modIndex);
        }//endif
    }//endfor
    // cellsVec.shrink_to_fit();
    // cellModIndex.shrink_to_fit();
}

void OctreeVFEMmpi::solveWithMUMPS(AEMSourceInfo &sourceInfo, MUMPSEigenSolver &solver){
    //slove linSystem in MUMPS START
    //############################################  method
    solver.solve(Eigen::Map<Eigen::VectorXcd> (sourceInfo.rhs.data(), this->zipSize), true);
    Eigen::Map<Eigen::MatrixXcd> EsDimensionReduction(sourceInfo.rhs.data(), this->zipSize, 1);
    Eigen::Map<Eigen::MatrixXcd> EsTotalEdge(sourceInfo.ElecFieldSecondary.data(), this->unZipSize, 1);
    EsTotalEdge = this->constrainMatrix*EsDimensionReduction;//把计算结果赋值到全部的棱边上
}

void OctreeVFEMmpi::solveWithMUMPSAdjoint(AEMSourceInfo &sourceInfo, MUMPSEigenSolver &solver)
{
    static int writeCount = 0;
    // COMPLEX128_t* rhsAdjoint = new COMPLEX128_t[this->zipSize]();
    // Eigen::Map<Eigen::MatrixXcd> matRhsAdjoint_solvedViT(rhsAdjoint, this->zipSize, 1);
    Eigen::MatrixXcd matRhsAdjoint_solvedViT(this->zipSize, 1);
    //this->receiverDir 指定到某一个具体的方向的接收装置
    matRhsAdjoint_solvedViT.noalias() = this->constrainMatrix.transpose()*sourceInfo.matIntgralEquationOfEs.transpose()*sourceInfo.receiverDir;
    //求解结果 viT直接保存在rhsAdjoint
    solver.solve(Eigen::Map<Eigen::VectorXcd> (matRhsAdjoint_solvedViT.data(), this->zipSize), true);
#if true
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Datatype complex_type;
    MPI_Type_contiguous(2, MPI_DOUBLE_PRECISION, &complex_type);
    MPI_Type_commit(&complex_type);
    if(rank==0){
        Eigen::MatrixXcd block_Vts(this->zipSize, size);
        std::filesystem::path save_block_Dir("./outs/AEM");
        std::filesystem::path save_block_Vts = save_block_Dir / ("block_Vts_AEM1_"+std::to_string(writeCount)+".mtx");
        MPI_Gather(matRhsAdjoint_solvedViT.data(), this->zipSize, complex_type, block_Vts.data(), this->zipSize, complex_type, 0, MPI_COMM_WORLD);
        writeMatrix(save_block_Vts.string(), block_Vts.data(), this->zipSize, size, true);
        writeCount++;
    }else{
        MPI_Gather(matRhsAdjoint_solvedViT.data(), this->zipSize, complex_type, NULL, 0, complex_type, 0, MPI_COMM_WORLD);
    }
#endif

    //plan B 直接计算 jacobi.row(i) = vi Gi
    // Eigen::Map<Eigen::MatrixXcd> EsDimensionReduction(sourceInfo.rhs.data(), this->zipSize, 1);
    // this->evalAdjoint_Row(Eigen::Map<Eigen::MatrixXcd> (sourceInfo.jacobi_E_vecT.data(), 1, this->modelSize), EsDimensionReduction, matRhsAdjoint_solvedViT, sourceInfo.frequency);
    this->evalAdjoint_Row(sourceInfo, Eigen::Map<Eigen::MatrixXcd> (matRhsAdjoint_solvedViT.data(), this->zipSize, 1));//究极耗时间
    // delete[] rhsAdjoint;
}

void OctreeVFEMmpi::evalAdjoint_Row(AEMSourceInfo &sourceInfo, Eigen::Map<Eigen::MatrixXcd> solvedvT){
    assert(this->totalLeafCellPtr.size()>0);
    sourceInfo.jacobi_E_vecT.resize(1, this->modelSize);
    sourceInfo.jacobi_E_vecT.setZero();//伴随矩阵的某一个行。初始化为0
    Eigen::Map<Eigen::MatrixXcd> solvedEsd(sourceInfo.rhs.data(), this->zipSize, 1);
    double Frequency = sourceInfo.frequency;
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
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    // sourceInfo.ElecFieldPrimary.setOnes();
    for(auto cellPtr: this->modCellsPtr){
        cellEC  = this->materials[this->MODEL][indexMod];//模型单元电导率被设置在了material中this->MODEL(or ->TOTAL)中
        cellEdgePtr.clear();
        cellPtr->getTransFromMat_new(cellMatFT, cellEdgePtr);
        matSize = cellMatFT.cols();
        // coeff_m = 1.0i*2.0*M_PI*Frequency*mu*cellEC;
        // coeff_rhs = -1.0i*2.0*M_PI*Frequency*mu*(cellEC - CellbackgroundEC);//移动到右边后多了个负号
        coeff_rhsAdjoint = -1.0i*2.0*M_PI*Frequency*mu;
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
                rhsVal+= matM.coeff(idRow, idCol)*sourceInfo.ElecFieldPrimary[cellEdgePtr[idCol]->index];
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
        //移动到右边后多了个负号，没加在这里，负号加在 coeff_rhs 里了
        sourceInfo.jacobi_E_vecT.coeffRef(0, indexMod) =(solvedvT.transpose()*(rhsBd_partical_x_col+matA_partical_xi_dotEs)).coeff(0, 0);
        indexMod++;//模型单元序号
    }//endfor cell
}

void OctreeVFEMmpi::eval_Es_new(double * inLocPtr, uint64_t locLen, COMPLEX128_t * outField, uint64_t outPtrLen)
{
    assert(locLen==3);
    assert(outPtrLen==3);
    OcTreeCell* cellPtr=nullptr;
    this->root->locateCell(inLocPtr, locLen, cellPtr);
    this->logger->info("Find target in Cell{:.2f}~{:.2f}, {:.2f}~{:.2f}, {:.2f}~{:.2f}", 
    cellPtr->center.x-cellPtr->halfSize.x, cellPtr->center.x+cellPtr->halfSize.x, cellPtr->center.y-cellPtr->halfSize.y, cellPtr->center.y+cellPtr->halfSize.y, cellPtr->center.z-cellPtr->halfSize.z, cellPtr->center.z+cellPtr->halfSize.z);
    if(cellPtr==nullptr){
        printf("Error: eval_Es: location out of analysis area!\n");
        return;
    }else{
        this->eval_EsCell_new(inLocPtr, locLen, outField, outPtrLen, cellPtr);
    }//end else 
}
void OctreeVFEMmpi::eval_EsCell_new(double *inLocPtr, uint64_t locLen, COMPLEX128_t *outField, uint64_t outPtrLen, OcTreeCell *&cellPtr)
{
    double naturalCoord[3];
    cellPtr->getNaturalCoord(inLocPtr, naturalCoord);
    this->logger->trace("eval_EsCell_new: inLoc={:.2f}, {:.2f}, {:.2f}", inLocPtr[0], inLocPtr[1], inLocPtr[2]);
    this->logger->trace("eval_EsCell_new: cell={:.2f}~{:.2f}, {:.2f}~{:.2f}, {:.2f}~{:.2f}", 
    cellPtr->center.x-cellPtr->halfSize.x, cellPtr->center.x+cellPtr->halfSize.x, cellPtr->center.y-cellPtr->halfSize.y, cellPtr->center.y+cellPtr->halfSize.y, cellPtr->center.z-cellPtr->halfSize.z, cellPtr->center.z+cellPtr->halfSize.z
    );
    this->logger->trace("eval_EsCell_new: naturalCoord={:.2f}, {:.2f}, {:.2f}", naturalCoord[0], naturalCoord[1], naturalCoord[2]);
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
    this->logger->trace("eval EsCell = modifiedMat*EsEdge;");
    EsCell = modifiedMat*EsEdge;
    Eigen::Map<Eigen::MatrixXd> matBaseNi(&Ni_value[0][0], 3, 12);//映射成为3行12列的矩阵
    Eigen::Map<Eigen::VectorXcd> outVec3(outField, 3, 1);//映射成为3行1列的输出
    this->logger->trace("eval outVec3 = matBaseNi*EsCell;");
    outVec3 = matBaseNi*EsCell;
}

void OctreeVFEMmpi::eval_Hs_withIEmat(AEMSourceInfo &sourceInfo, bool &isEvalAdjoint)
{
    Eigen::Map<Eigen::MatrixXcd> Hs(sourceInfo.obsHs3d.data(), 3, 1);
    Eigen::Map<Eigen::MatrixXcd> EsTotal(sourceInfo.ElecFieldSecondary.data(), this->unZipSize, 1);
    Eigen::Map<Eigen::MatrixXcd> EpTotal(sourceInfo.ElecFieldPrimary.data(), this->unZipSize, 1);
    //这里其实是算的不准的，因为这里把一次场也用积分插值了，其实一次场是可以直接计算的
    Hs = sourceInfo.matIntgralEquationOfEs*(EsTotal+EpTotal);
    // planB。
    // Hs = (matIE_partical_x*(ElecFieldSecondary+ElecFieldPrimary)).reshaped(3, modelSize).transpose()*delta_x
    // Eigen::Map<Eigen::MatrixXcd> vecModSigma(this->materials[this->MODEL], this->modelSize, 1);
    // Eigen::MatrixXcd vecDeltaSigma = vecModSigma - Eigen::MatrixXcd::Constant(this->modelSize, 1, this->backgroundEC_Green);
    // Eigen::SparseMatrix<COMPLEX128_t> spViewDeltaSigma = vecDeltaSigma.sparseView();
    // uint64_t cellsNonZero = spViewDeltaSigma.nonZeros();
    // if(isEvalAdjoint){
    //     Eigen::MatrixXcd matIE_jacobi = (sourceInfo.matIE_partical_x*(EsTotal+EpTotal)).reshaped(this->modelSize, 3).transpose();
    //     sourceInfo.jacobi_L_vecT.noalias() = sourceInfo.receiverDir.transpose()*matIE_jacobi;
    //     Hs.noalias() = matIE_jacobi*vecDeltaSigma;
    // }else{
    //     Hs.noalias() = (sourceInfo.matIE_partical_x*(EsTotal+EpTotal)).reshaped(this->modelSize, 3).transpose()*vecDeltaSigma;
    // }
}

void OctreeVFEMmpi::eval_Hs_FEM(Eigen::VectorXd &outVecL_geom, const Eigen::VectorXd &inLoc, const Eigen::VectorXd& inDir)
{
    if (inLoc.size()!=3) this->logger->error("eval_Hs_FEM: input location size is not 3!");
    if (inDir.size()!=3) this->logger->error("eval_Hs_FEM: input direction size is not 3!");
    assert(inLoc.size()==3 && "eval_Hs_FEM: input location size is not 3!");
    assert(inDir.size()==3 && "eval_Hs_FEM: input direction size is not 3!");
    Eigen::Vector3d inLoc3d = inLoc, naturalCoord3d;
    OcTreeCell *cellPtr;
    this->root->locateCell(inLoc3d.data(), 3, cellPtr);
    cellPtr->getNaturalCoord(inLoc3d.data(), naturalCoord3d.data());
    Eigen::MatrixXd Ni_mat(3, 12);
    /*计算基函数旋度*/
    cellPtr->baseFunc_curl(naturalCoord3d.data(), (double*)Ni_mat.data());
    std::vector<double> coeffs;
    std::vector<BinEdge*> edgePtrs;
    uint64_t subEdgeSize;
    Eigen::SparseMatrix<double> modifiedMat;
    std::vector<BinEdge*> cellEdgePtr;
    cellPtr->getTransFromMat_new(modifiedMat, cellEdgePtr);
    Eigen::VectorXcd EsEdge(12), EsCell(12);
    Eigen::SparseMatrix<double> diagonal_EsZiped_sampled(12, this->unZipSize);//unZipSize
    std::vector<Eigen::Triplet<double>> triplet_sp;
    for (int idRow=0; idRow<12; idRow++){
        // int64_t usedIndex =  this->edgeIndexZip[cellEdgePtr[idRow]->index];
        int64_t usedIndex = cellEdgePtr[idRow]->index;
        if (usedIndex <0) continue;
        triplet_sp.push_back(Eigen::Triplet<double>(idRow, usedIndex, 1.0));
    }
    diagonal_EsZiped_sampled.setFromTriplets(triplet_sp.begin(), triplet_sp.end());
    outVecL_geom = inDir.transpose()*Ni_mat*modifiedMat*diagonal_EsZiped_sampled;
}

void OctreeVFEMmpi::eval_PPM_withIEmat(AEMSourceInfo &sourceInfo, bool &isEvalAdjoint)
{
    this->eval_Hp(sourceInfo);
    this->eval_Hs_withIEmat(sourceInfo, isEvalAdjoint);
    for (int i=0; i<3; i++){
        sourceInfo.obsPPM3d.coeffRef(i) = 1e6*sourceInfo.obsHs3d.coeffRef(i)/(sourceInfo.sourceDir.dot(sourceInfo.obsHp3d));
    }
}

void OctreeVFEMmpi::eval_Hp(AEMSourceInfo &sourceInfo)
{
    Eigen::Vector3d relaRece_XYZ;
    relaRece_XYZ<< sourceInfo.receiverLoc.coeff(0)-sourceInfo.sourceLoc.coeff(0),
                sourceInfo.receiverLoc.coeff(1)-sourceInfo.sourceLoc.coeff(1),
                sourceInfo.receiverLoc.coeff(2)-sourceInfo.sourceLoc.coeff(2);
    bool evalMagneticField = true;
    greenFuncField(Eigen::Map<Eigen::Vector3d>(sourceInfo.sourceDir.data()),
        Eigen::Map<Eigen::Vector3d> (&relaRece_XYZ[0]),
        Eigen::Map<Eigen::Vector3cd> (sourceInfo.obsHp3d.data()),
        this->backgroundEC_Green.real(), sourceInfo.frequency,
        sourceInfo.moments, evalMagneticField);
}

void OctreeVFEMmpi::saveSteps(const std::vector<Eigen::VectorXcd> &xInvLogs, const int &invStps, const int &methodType)
{
    std::vector<Eigen::VectorXcd> xInvLogs_EC;
    assert(xInvLogs.size() ==(invStps+1) && "x0 to x_invStps");
    for (auto xInv: xInvLogs) {
        xInvLogs_EC.push_back(this->lnEC2EC(xInv));
    }
    this->saveInvModels(xInvLogs_EC, invStps);//单独输出到txt
    std::string obsThisStep = this->saveObsDataFilename.substr(0, this->saveObsDataFilename.find_last_of("."));
    std::string numberStr = (invStps>=100? "":(invStps>=10?"0":"00"))+std::to_string(invStps);
    obsThisStep = obsThisStep + "_"+numberStr+ ".csv";

    /*路径文件夹是否存在，不存在则创建*/
    std::filesystem::path obsPath(obsThisStep);
    if (!std::filesystem::exists(obsPath.parent_path())) {
        std::filesystem::create_directories(obsPath.parent_path());
        this->logger->info("Created directory: {}", obsPath.parent_path().string());
    }
    if (methodType==0){
        this->logger->info("Saved inversion steps to: {}, method flag: AEM method", obsThisStep);
        this->saveObsData(obsThisStep);
    }else if (methodType==1){
        this->logger->info("Saved inversion steps to: {}, method flag: WFEM method", obsThisStep);
        this->write_yPreds_WFEM(obsThisStep);
    }else{
        this->logger->error("OctreeVFEMmpi::saveSteps, methodType error! input is {}, but should be 0 or 1", methodType);
        return;
    }
    
    // this->write_yPreds_WFEM(obsThisStep);
    
    // 把网格的信息输出到.vtk文件里
    FILE *file = fopen(this->invVtkFile, "w");//打开文件
    //检查是否成功打开
    if (file == NULL) {
        this->logger->error("Error opening file!, 打不开.vtk文件:{}", this->invVtkFile);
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
    for (int idv=0; idv<xInvLogs_EC.size(); idv++) {
        fprintf(file, "SCALARS cell_xInv_%02d double 1\n", idv);//标量数据，名称，类型，每点数据数量
        fprintf(file, "LOOKUP_TABLE default\n");//查找表，默认
        for(auto leafCellPtr : this->totalLeafCellPtr){
            //不是模型单元
            if(leafCellPtr->modIndex==-1) {
                fprintf(file, "%.8e\n", this->materials[this->TOTAL][leafCellPtr->totalIndex].real());
            }else{//是模型单元
                fprintf(file, "%.8e\n", xInvLogs_EC[idv](leafCellPtr->modIndex).real());
            }
        }
    }
    // 关闭文件
    fclose(file);
    this->logger->info("Saved inversion models to: {}", this->invVtkFile);
}

void OctreeVFEMmpi::saveSteps(const std::vector<Eigen::VectorXcd> &xHistory, const std::vector<Eigen::VectorXcd> &gradHistory, const std::vector<Eigen::VectorXcd> &dxHistory, const int &invStps, const int &methodType)
{
    /*
    把反演中每一步的模型参数, 梯度，和更新量保存到文件中
    */
    std::vector<Eigen::VectorXcd> xInvLogs_EC;
    assert(xInvLogs.size() ==(invStps+1) && "x0 to x_invStps");
    for (auto xInv: xHistory) {
        xInvLogs_EC.push_back(this->lnEC2EC(xInv));
    }
    std::string obsThisStep = this->saveObsDataFilename.substr(0, this->saveObsDataFilename.find_last_of("."));
    std::string numberStr = (invStps>=100? "":(invStps>=10?"0":"00"))+std::to_string(invStps);
    obsThisStep = obsThisStep + "_"+numberStr+ ".csv";

    /*路径文件夹是否存在，不存在则创建*/
    std::filesystem::path obsPath(obsThisStep);
    if (!std::filesystem::exists(obsPath.parent_path())) {
        std::filesystem::create_directories(obsPath.parent_path());
        this->logger->info("Created directory: {}", obsPath.parent_path().string());
    }
    /*把现在的预测数据写入文件*/
    if (methodType==0){
        this->logger->info("Saved inversion steps to: {}, method flag: AEM method", obsThisStep);
        this->saveObsData(obsThisStep);
    }else if (methodType==1){
        this->logger->info("Saved inversion steps to: {}, method flag: WFEM method", obsThisStep);
        this->write_yPreds_WFEM(obsThisStep);
    }else if (methodType==20260213){
        this->logger->info("Saved inversion steps to: {}, method flag: joint (WFEM and AEM) method", obsThisStep);
        std::string obsThisStepAEM = obsThisStep + "_AEM.csv";
        std::string obsThisStepWFEM = obsThisStep + "_WFEM.csv";
        this->saveObsData(obsThisStepAEM);
        this->write_yPreds_WFEM(obsThisStepWFEM);
    }else{
        this->logger->error("OctreeVFEMmpi::saveSteps, methodType error! input is {}, but should be 0 or 1", methodType);
        return;
    }
    
    /*输出网格数据到文件中*/
    FILE *file = fopen(this->invVtkFile, "w");//打开文件
    //检查是否成功打开
    if (file == NULL) {
        this->logger->error("Error opening file!, 打不开.vtk文件:{}", this->invVtkFile);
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
    fprintf(file, "SCALARS cell_halfZ double 1\n");//标量数据，名称，类型，每点数据数量
    fprintf(file, "LOOKUP_TABLE default\n");//查找表，默认
    for(auto leafCellPtr : this->totalLeafCellPtr){
        fprintf(file, "%.4f\n", leafCellPtr->halfSize.z);//输出标量数据
    }
    /*单元真实属性（不一定准就是了）*/
    fprintf(file, "SCALARS cellSizeX double 1\n");//标量数据，名称，类型，每点数据数量
    fprintf(file, "LOOKUP_TABLE default\n");//查找表，默认
    for(auto leafCellPtr : this->totalLeafCellPtr){
        fprintf(file, "%.2f\n", 2*leafCellPtr->halfSize.x);//输出标量数据
    }    

    /*单元真实属性（不一定准就是了）*/
    fprintf(file, "SCALARS cell_EC double 1\n");//标量数据，名称，类型，每点数据数量
    fprintf(file, "LOOKUP_TABLE default\n");//查找表，默认
    for(auto leafCellPtr : this->totalLeafCellPtr){
        fprintf(file, "%.8e\n", leafCellPtr->metrial.real());//输出标量数据
    }

    /*单元属性(输入的三个数组)*/
    if (xHistory.size()>0) {
        for (int idv=0; idv<xInvLogs_EC.size(); idv++) {
            fprintf(file, "SCALARS lg(X)%03d double 1\n", idv);//标量数据，名称，类型，每点数据数量
            fprintf(file, "LOOKUP_TABLE default\n");//查找表，默认
            for(auto leafCellPtr : this->totalLeafCellPtr){
                //不是模型单元
                if(leafCellPtr->modIndex==-1) {
                    fprintf(file, "%.8e\n", std::log10(this->materials[this->TOTAL][leafCellPtr->totalIndex].real()));
                }else{//是模型单元
                    fprintf(file, "%.8e\n", std::log10(xInvLogs_EC[idv](leafCellPtr->modIndex).real()));
                }
            }
        }
    }//end modx
    if (gradHistory.size()>0) {
        for (int idv=0; idv<gradHistory.size(); idv++) {
            // double C = 1e-3* gradHistory[idv].abs().maxCoeff();
            double C = 1.0;
            fprintf(file, "SCALARS grad%03d double 1\n", idv);//标量数据，名称，类型，每点数据数量
            fprintf(file, "LOOKUP_TABLE default\n");//查找表，默认
            for(auto leafCellPtr : this->totalLeafCellPtr){
                //不是模型单元
                if(leafCellPtr->modIndex==-1) {
                    fprintf(file, "0\n");
                }else{//是模型单元
                    double data = gradHistory[idv](leafCellPtr->modIndex).real();
                    double signData = (data>0.0) ? 1.0 : -1.0;
                    double fillData = signData*std::log10(1.0+std::abs(data)/C);
                    fprintf(file, "%.8e\n", fillData);
                }
            }
        }
    }
    if (dxHistory.size()>0) {
        for (int idv=0; idv<dxHistory.size(); idv++) {
            // double C = 1e-3* gradHistory[idv].abs().maxCoeff();
            double C = 1.0;
            fprintf(file, "SCALARS dlg(X)%03d double 1\n", idv);//标量数据，名称，类型，每点数据数量
            fprintf(file, "LOOKUP_TABLE default\n");//查找表，默认
            for(auto leafCellPtr : this->totalLeafCellPtr){
                //不是模型单元
                if(leafCellPtr->modIndex==-1) {
                    fprintf(file, "0\n");
                }else{//是模型单元
                    double data = dxHistory[idv](leafCellPtr->modIndex).real();
                    fprintf(file, "%.8e\n", data);
                }
            }
        }
    }

    // 关闭文件
    fclose(file);
    this->logger->info("Saved inversion models to: {}", this->invVtkFile);
}

void OctreeVFEMmpi::saveInvModels(const std::vector<Eigen::VectorXcd> &xInvLogs, const int &invStps)
{
    Eigen::MatrixXcd xInvLogsReal(this->modelSize, invStps+1);
    assert(xInvLogs.size() == xInvLogsReal.cols());
    for (int idv=0; idv<xInvLogsReal.cols(); idv++) {
        xInvLogsReal.col(idv) = xInvLogs[idv];
    }
    std::string filename(this->invVtkFile);
    filename = filename.substr(0, filename.find_last_of('.')) + "_models.txt";
    std::ofstream file(filename, std::ios::out);
    if (file.is_open()) {
        file << xInvLogsReal;
        file.close();
        this->logger->info("Saved inversion models to: {}", filename);
    } else {
        this->logger->error("Failed to save inversion models to: {}", filename);
    }
}

void OctreeVFEMmpi::setFreqsWFEM(const Eigen::VectorXd &freqs){
    this->freqsWFEM = freqs;
}

void OctreeVFEMmpi::setReceLocsWFEM(const Eigen::MatrixXd &receLocs, const Eigen::MatrixXi& receFields){
    assert(receLocs.rows()==3 && "Error: receLocsWFEM is not a 3xN matrix");
    assert(receFields.rows()==6 && "Error: receFieldsWFEM is not a 6xN matrix, each row is [Esx, Esy, Esz, Hsx, Hsy. Hsz]");
    assert(receFields.cols()==receLocs.cols() && "Error: receLocsWFEM and receFieldsWFEM have different number of columns");
    this->receLocsWFEM = receLocs;
    this->receFieldsWFEM = receFields;
}

void OctreeVFEMmpi::setBackgroundECvec(const Eigen::VectorXcd &ECvec){
    assert(ECvec.size()==this->totalLeafCellPtr.size() && "Error: input ECvec's size is not equal to the number of all cells");
    if (ECvec.array().isNaN().any() || ECvec.array().isInf().any()) {
        this->logger->error("Error: setBackgroundECvec: input BackgroundECvec contains NaN or Inf values");
        throw std::invalid_argument("setBackgroundECvec: Input BackgroundECvec contains NaN or Inf values");
    }
    this->backgroundEC_vec = ECvec;
}

void OctreeVFEMmpi::getYpredWFEM(Eigen::VectorXcd &yPreds){
    int rows = this->yPredWFEM_matFormat.rows(), cols = this->yPredWFEM_matFormat.cols();
    yPreds.resize(rows*cols);
    yPreds = this->yPredWFEM_matFormat.reshaped(rows*cols, 1);
}

void OctreeVFEMmpi::getJacobiWFEM(Eigen::MatrixXcd &jacobi){
    jacobi = this->jacobiWFEM;
}

void OctreeVFEMmpi::write_PrimaryField_WFEM(const std::string &filename)
{
    Eigen::Vector3d edgeDir, edgeCenter;
    double freq;
    std::ofstream file(filename, std::ios::out);
    if (!file.is_open()) {
        this->logger->error("can not open File: " + filename);
        return;
    }
    file<<"EdgeCenterX,EdgeCenterY,EdgeCenterZ,EdgeDirX,EdgeDirY,EdgeDirZ"<<std::endl;
    this->logger->info("Write WFEM edges to file: {}, eddeNum: {}", filename, this->totalIndexEdgeNum);
    for(uint64_t ide=0; ide<this->totalIndexEdgeNum;ide++){
        edgeDir<<this->totalEdgesPtr[ide]->endPtr->x - this->totalEdgesPtr[ide]->startPtr->x,
                    this->totalEdgesPtr[ide]->endPtr->y - this->totalEdgesPtr[ide]->startPtr->y,
                    this->totalEdgesPtr[ide]->endPtr->z - this->totalEdgesPtr[ide]->startPtr->z;
        edgeCenter<<0.5*(this->totalEdgesPtr[ide]->endPtr->x + this->totalEdgesPtr[ide]->startPtr->x),
                    0.5*(this->totalEdgesPtr[ide]->endPtr->y + this->totalEdgesPtr[ide]->startPtr->y),
                    0.5*(this->totalEdgesPtr[ide]->endPtr->z + this->totalEdgesPtr[ide]->startPtr->z);
        edgeDir.normalize();
        file<<edgeCenter.coeff(0)<<","<<edgeCenter.coeff(1)<<","<<edgeCenter.coeff(2)<<","
            <<edgeDir.coeff(0)<<","<<edgeDir.coeff(1)<<","<<edgeDir.coeff(2)<<std::endl;
    }//endfor
}

void OctreeVFEMmpi::write_yPreds_WFEM(const std::string &filename){
    assert(this->receFieldsWFEM.rows()==6 && "Error: receFieldsWFEM is not a 6xN matrix, each row is [Esx, Esy, Esz, Hsx, Hsy. Hsz]");
    std::ofstream file(filename, std::ios::out);
    if (!file) {
        this->logger->error("can not open File: " + filename);
        return;
    }
    Eigen::VectorXi isContainField = this->receFieldsWFEM.col(0);
    file<<"freqNum,LocNum,isContainEx,isContainEy,isContainEz,isContainHx,isContainHy,isContainHz"<<std::endl;
    file<<this->freqsWFEM.size()<<","<<this->receLocsWFEM.cols()<<","<<isContainField(0)<<","<<isContainField(1)<<","<<isContainField(2)<<","<<isContainField(3)<<","<<isContainField(4)<<","<<isContainField(5)<<std::endl;
    file<<"freq,locx,locy,locz";
    if (isContainField(0)==1) file<<",Exr,Exi";
    if (isContainField(1)==1) file<<",Eyr,Eyi";
    if (isContainField(2)==1) file<<",Ezr,Ezi";
    if (isContainField(3)==1) file<<",Hxr,Hxi";
    if (isContainField(4)==1) file<<",Hyr,Hyi";
    if (isContainField(5)==1) file<<",Hzr,Hzi";
    file<<std::endl;
    for (int idFreq = 0; idFreq < this->freqsWFEM.size(); idFreq++) {
        int RowShift=0;
        for (int idRece = 0; idRece < this->receLocsWFEM.cols(); idRece++) {
            file<<this->freqsWFEM[idFreq]<<","
            <<this->receLocsWFEM(0,idRece)<<","
            <<this->receLocsWFEM(1,idRece)<<","
            <<this->receLocsWFEM(2,idRece);
            for (int idv=0; idv<6; idv++){
                if (isContainField(idv)==1){
                    file<<","<<this->yPredWFEM_matFormat.coeff(RowShift, idFreq).real()
                    <<","<<this->yPredWFEM_matFormat.coeff(RowShift, idFreq).imag();
                    RowShift++;
                }//endif
            }//endfor
            file<<std::endl;
        }//endfor pt
    }//endfor freq
    return;
}

bool OctreeVFEMmpi::read_PrimaryField_WFEM(Eigen::MatrixXcd& FieldPri,Eigen::MatrixXcd& FieldSec, const std::string &filename){
    assert(this->totalIndexEdgeNum>0);
    assert(this->freqsWFEM.size()>0 && "Error: freqsWFEM is empty");
    FieldPri.resize(this->totalIndexEdgeNum, this->freqsWFEM.size());
    FieldSec.resize(this->totalIndexEdgeNum, this->freqsWFEM.size());
    FieldPri.setZero();
    FieldSec.setZero();
    std::string line,item;
    std::vector<std::string> items;
    std::ifstream file(filename, std::ios::in);

    if (!file){
        this->logger->error("can not open File: " + filename);
        return false;
    }
    
    std::getline(file, line);//跳过第一行(head)
    std::istringstream issHead(line);
    items.clear();
    while (std::getline(issHead, item, ',')){
        items.push_back(item);
    }//读取列
    int shouldBeHowMany = 6+ this->freqsWFEM.size()*2;
    if (items.size()!=shouldBeHowMany){
        this->logger->error("Error: WFEM读取的数据列数不对, 期望: {}, 实际: {}",shouldBeHowMany, items.size());
        assert(items.size()==shouldBeHowMany && "Error: the number of columns in the file is not correct");
    }
    this->logger->info("读取背景场, 从该文件: {}, edge: {}, freqNum: {}", filename, this->totalIndexEdgeNum, this->freqsWFEM.size());
    // EdgeCenterX,EdgeCenterY,EdgeCenterZ,EdgeDirX,EdgeDirY,EdgeDirZ, PrimaryFieldReal,PrimaryFieldImag
    for(uint64_t ide=0; ide<this->totalIndexEdgeNum;ide++){
        std::getline(file, line);
        std::istringstream issLine(line);
        items.clear();
        while (std::getline(issLine, item, ',')){
            items.push_back(item);
        }//读取每列
        for (uint64_t idFreq = 0; idFreq < this->freqsWFEM.size(); idFreq++){
            //读取实部和虚部
            FieldPri.coeffRef(ide, idFreq) = std::stod(items[6+2*idFreq])+1.0i*std::stod(items[6+1+2*idFreq]); 
        }
    }
    this->logger->info("读取完成: {}, eddeNum: {}, freqNum: {}", filename, this->totalIndexEdgeNum, this->freqsWFEM.size());
    return true;
}

void OctreeVFEMmpi::read_yObs_WFEM(Eigen::VectorXcd &yObs, const std::string &filename){
    std::ifstream file(filename);
    if (!file) {
        this->logger->error("can not open File: " + filename);
        return;
    }
    std::string line,item;
    std::vector<std::string> items;
//基本信息
    std::getline(file, line);/*跳过第一行(head)*/
    std::getline(file, line);
    items.clear();
    std::istringstream iss(line);
    while (std::getline(iss, item, ',')){
        items.push_back(item);
    }
    assert(items.size()==8 && "Error: the number of baseInfo is not correct!");
    int nFreq = std::stoi(items[0]);
    int nLoc = std::stoi(items[1]);
    Eigen::VectorXi isContainField(12);
    isContainField<<std::stoi(items[2]), std::stoi(items[2]), std::stoi(items[3]), std::stoi(items[3]), std::stoi(items[4]), std::stoi(items[4]), std::stoi(items[5]), std::stoi(items[5]), std::stoi(items[6]), std::stoi(items[6]), std::stoi(items[7]), std::stoi(items[7]);
    int dataCols = isContainField.sum()/*观测数据有多少列*/;
    int itemsNum = 4+dataCols;
    int FieldCols = dataCols/2;
    int idData =0;
    yObs.resize(nFreq*nLoc*FieldCols);
    this->freqsWFEM.resize(nFreq);
    this->receLocsWFEM.resize(3,nLoc);
    this->receFieldsWFEM.resize(6,nLoc);
    this->receFieldsWFEM.setZero();
    for (int idField=0; idField<6; idField++){
        if (isContainField(2*idField)==1){
            this->receFieldsWFEM.row(idField).setOnes();
        }
    }
    //读取数据
    std::getline(file, line);//跳过第一行(head)
    //start read
    while (std::getline(file, line)){
        items.clear();
        std::istringstream ssLineData(line);
        while (std::getline(ssLineData, item, ',')){
            items.push_back(item);
        }
        assert(items.size() == itemsNum);//这一行应该有itemsNum个数据
        int idFreq = idData/nLoc;
        int idLoc = idData%nLoc;
        int fieldShift = idFreq*nLoc*FieldCols + idLoc*FieldCols;
        if(idLoc == 0){//每个频率第一个数据
            this->freqsWFEM.coeffRef(idData/nLoc)= std::stod(items[0]);}
        if(idFreq == 0){//前nLoc个数据就已经包含了全部的测点位置
            this->receLocsWFEM.col(idData)<<std::stod(items[1]), std::stod(items[2]), std::stod(items[3]);}
        for(int idField=0; idField<FieldCols; idField++){
            yObs.coeffRef(fieldShift+idField) = {std::stod(items[4+2*idField]), std::stod(items[4+1+2*idField])};
        }
        idData++;
    }
    return;
}

void OctreeVFEMmpi::eval_Rhs_WFEM(Eigen::MatrixXcd &matRhsWFEM, const Eigen::MatrixXcd &matPrimaryFieldWFEM, Eigen::VectorXd freqsWFEM){
    assert(matPrimaryFieldWFEM.cols()==freqsWFEM.size() && "Error: the size of matPrimaryFieldWFEM is not equal to zipSize!");
    matRhsWFEM.resize(this->zipSize, freqsWFEM.size());
    matRhsWFEM.setZero();
    Eigen::MatrixXcd rolMatP_right = (-1.0i*2.0*M_PI*freqsWFEM).cast<COMPLEX128_t>().asDiagonal();// 右端乘，对列放缩
    matRhsWFEM = (this->matSystem_M_NotModel_RHS + this->matSystem_M_Model_RHS)*this->constrainMatrix.transpose()*matPrimaryFieldWFEM*rolMatP_right;
}

void OctreeVFEMmpi::eval_sysMat_WFEM(Eigen::SparseMatrix<COMPLEX128_t> &matSysWFEM_Upper, const double &freqsWFEM){
    matSysWFEM_Upper.resize(this->zipSize, this->zipSize);
    matSysWFEM_Upper.setZero();
    COMPLEX128_t coeff_mFreq = 1.0i*2.0*M_PI*freqsWFEM;//非单元信息（源信息）
    matSysWFEM_Upper = (this->matSystem_K + coeff_mFreq*(this->matSystem_M_Model + this->matSystem_M_NotModel)).triangularView<Eigen::Upper>();
    matSysWFEM_Upper.makeCompressed();
}

void OctreeVFEMmpi::evalMatrixL_Loc_WFEM(const Eigen::MatrixXd &receLocs, const Eigen::MatrixXi& receFieldsWFEM, Eigen::SparseMatrix<double> &matLLocWFEM, const auto logFlag){
    assert(receLocs.cols()==receFieldsWFEM.cols() && "Error: the size of receLocs and receFieldsWFEM is not equal!");
    assert(receLocs.rows() == 3 && "Error: the size of receLocs is not equal to 3!");
    assert(receFieldsWFEM.rows()==6 && "Error: the size of receFieldsWFEM is not equal to 6!");
    static Eigen::SparseMatrix<double> evaluated_L_LocMatrix;
    static Eigen::MatrixXd evaluated_receLocs;

    if (evaluated_receLocs.rows()== receLocs.rows() 
    && evaluated_receLocs.cols()==receLocs.cols() 
    && receLocs.isApprox(evaluated_receLocs, 1e-6)){
        matLLocWFEM = evaluated_L_LocMatrix;
        matLLocWFEM.makeCompressed();
        if(logFlag) this->logger->info("evalMatrixL_Loc_WFEM: The receLocs is not changed, so the matLLocWFEM is not changed! reloaded!");
        return;
    }else{
        if(logFlag) this->logger->info("evalMatrixL_Loc_WFEM: evaluating matLLocWFEM...");
        evaluated_receLocs = receLocs;
    }

    // 计算全部测点的6个分量二次场： Exs,Eys,Ezs, Hxs,Hys,Hzs的矩阵
    int nLocs = receLocs.cols();/*观测位置总量*/
    int yRows = receFieldsWFEM.sum(), rowShiftL=0/*用来标记填充的行*/;/*观测数据总量， receFieldsWFEM每列记录了每个位置观测哪些量, Exyz,Hxyz */
    matLLocWFEM.resize(yRows, this->unZipSize);
    Eigen::Vector3d naturalCoord,receLoc;
    Eigen::VectorXi receFields(6);
    OcTreeCell* cellPtr=nullptr;
    Eigen::MatrixXd matNi(3,12), matNi_Curl(3,12), matNiAndNiCurl(6,12); //单元形函数的值
    Eigen::SparseMatrix<double> getEsCell_from_EsTotal(12, this->unZipSize), spMatLForOnePt;
    // spMatLForOnePt.resize(6, this->unZipSize)
    std::vector<Eigen::Triplet<double>> triplet_EsT_2_EsCell, triple_matL;
    Eigen::SparseMatrix<double> modifiedMat;
    std::vector<BinEdge*> cellEdgePtr;
    for (int idRece = 0; idRece < nLocs; idRece++){
        receFields = receFieldsWFEM.col(idRece);
        
        int matNiAndNiCurl_rows = receFields.sum();
        if (matNiAndNiCurl_rows == 0) continue;/*如果该位置没有观测数据，则跳过*/
        bool evalElecField = receFields(Eigen::seqN(0,3)).sum()>0;
        bool evalMagField = receFields(Eigen::seqN(3,3)).sum()>0;
        //init for each pt
        triplet_EsT_2_EsCell.clear();
        cellEdgePtr.clear();
        getEsCell_from_EsTotal.setZero();
        spMatLForOnePt.setZero();
        //start for each pt
        receLoc = receLocs.col(idRece);
        cellPtr=nullptr;
        this->root->locateCell(receLoc.data(), 3, cellPtr);
        assert(cellPtr!=nullptr && "Error: cellPtr is out of the tree!");
        cellPtr->getNaturalCoord(receLoc.data(), naturalCoord.data());
        cellPtr->getTransFromMat_new(modifiedMat, cellEdgePtr);

        /*生成从Es映射到Ep的矩阵*/
        for (int idRow=0; idRow<modifiedMat.cols(); idRow++){//cellEdgePtr.size ==12
            triplet_EsT_2_EsCell.push_back(Eigen::Triplet<double>(idRow, cellEdgePtr[idRow]->index, 1.0));}
        getEsCell_from_EsTotal.setFromTriplets(triplet_EsT_2_EsCell.begin(), triplet_EsT_2_EsCell.end());

        matNiAndNiCurl.resize(matNiAndNiCurl_rows, 12);
        matNiAndNiCurl.setZero();
        int rowShiftA = 0;
        if(evalElecField){
            cellPtr->baseFunc(naturalCoord.data(), matNi.data());//电场用
            if (receFields(0)==1) matNiAndNiCurl.row(rowShiftA++) = matNi.row(0);
            if (receFields(1)==1) matNiAndNiCurl.row(rowShiftA++) = matNi.row(1);
            if (receFields(2)==1) matNiAndNiCurl.row(rowShiftA++) = matNi.row(2);
        }
        if(evalMagField){
            cellPtr->baseFunc_curl(naturalCoord.data(), matNi_Curl.data());//磁场用
            /*是不是磁化率可以乘在这里？复磁化率会让这里变成复数*/
            if (receFields(3)==1) matNiAndNiCurl.row(rowShiftA++) = matNi_Curl.row(0);
            if (receFields(4)==1) matNiAndNiCurl.row(rowShiftA++) = matNi_Curl.row(1);
            if (receFields(5)==1) matNiAndNiCurl.row(rowShiftA++) = matNi_Curl.row(2);
        }

        spMatLForOnePt = (matNiAndNiCurl*(modifiedMat*getEsCell_from_EsTotal)).sparseView();
        spMatLForOnePt.makeCompressed();
        //将spMatLForOnePt 的每一列分别赋值给matLWFEM的6列
        for (int idCol=0; idCol<spMatLForOnePt.outerSize(); idCol++){
            for (Eigen::SparseMatrix<double>::InnerIterator it(spMatLForOnePt, idCol); it; ++it){
                triple_matL.push_back(Eigen::Triplet<double>(rowShiftL+it.row(), it.col(), it.value()));
            }
        }//end pt
        rowShiftL += matNiAndNiCurl_rows;
    }//end all pt
    matLLocWFEM.setFromTriplets(triple_matL.begin(), triple_matL.end());
    matLLocWFEM.makeCompressed();
    evaluated_L_LocMatrix = matLLocWFEM;
    evaluated_L_LocMatrix.makeCompressed();
}

void OctreeVFEMmpi::evalMatrixL_Freq_WFEM(const Eigen::MatrixXd &receLocs, const Eigen::MatrixXi& receFieldsWFEM, const Eigen::VectorXd &freqsWFEM, Eigen::MatrixXcd &matLfreqWFEM){
    assert(receLocs.cols()==receFieldsWFEM.cols() && "Error: the size of receLocs and receFieldsWFEM is not equal!");
    assert(receLocs.rows() == 3 && "Error: the size of receLocs is not equal to 3!");
    assert(receFieldsWFEM.rows()==6 && "Error: the size of receFieldsWFEM is not equal to 6!");
    int dataNUM_singleFreq = receFieldsWFEM.sum();
    matLfreqWFEM.resize(dataNUM_singleFreq, freqsWFEM.size());
    matLfreqWFEM.setZero();
    double pi = 3.141592653589793;
    double mu0 = 4*pi*1e-7;
    double mur = 1.0;//这里以后可以升级到每个单元考虑磁导率 
    //double mur =cellPtr->meteral.mur;
    double mu = mu0*mur;
    for (int idFreq = 0; idFreq < freqsWFEM.size(); idFreq++){
        double freq = freqsWFEM[idFreq];
        double omega = 2*pi*freq;
        /*这里mu需要更新到单元属性中 wait_update...*/
        COMPLEX128_t freqCoeff_H_field = -1.0/(1.0i*omega*mu);
        int indice_row =0;
        for(int idRece = 0; idRece < receLocs.cols(); idRece++){
            if (receFieldsWFEM.col(idRece).sum()==0) continue;/*如果该位置没有观测数据，跳过*/
            if (receFieldsWFEM(0, idRece)) matLfreqWFEM(indice_row++, idFreq) = 1.0;
            if (receFieldsWFEM(1, idRece)) matLfreqWFEM(indice_row++, idFreq) = 1.0;
            if (receFieldsWFEM(2, idRece)) matLfreqWFEM(indice_row++, idFreq) = 1.0;
            if (receFieldsWFEM(3, idRece)) matLfreqWFEM(indice_row++, idFreq) = freqCoeff_H_field;
            if (receFieldsWFEM(4, idRece)) matLfreqWFEM(indice_row++, idFreq) = freqCoeff_H_field;
            if (receFieldsWFEM(5, idRece)) matLfreqWFEM(indice_row++, idFreq) = freqCoeff_H_field;
        }//end for each pt
    }//end for each freq
}

void OctreeVFEMmpi::evalMatrixL_WFEM(Eigen::SparseMatrix<COMPLEX128_t> &matLWFEM, const Eigen::SparseMatrix<double> &matLLocWFEM, const Eigen::VectorXcd &matLfreqWFEM_col)
{
    assert(matLfreqWFEM_col.size()==matLLocWFEM.rows() && "Error: the size of matLfreqWFEM_col and matLLocWFEM is not equal!");
    matLWFEM.resize(matLLocWFEM.rows(), matLLocWFEM.cols());
    matLWFEM.setZero();
    matLWFEM = matLfreqWFEM_col.asDiagonal()*matLLocWFEM.cast<COMPLEX128_t>();/*左乘对角，行缩放*/
    matLWFEM.makeCompressed();
}

void OctreeVFEMmpi::simulation_WFEM(const MPI_Comm& comm, const bool& isEvalAdjoint){
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    if (rank==0) evalTimeInfoChrono("simulation_WFEM");
    //MPI通信类型
    MPI_Datatype complex_type;
    MPI_Type_contiguous(2, MPI_DOUBLE_PRECISION, &complex_type);
    MPI_Type_commit(&complex_type);
    bool IsSymmetric = true, isEvalTwoPart = true;
    //定义需要同步的信息
    int mpiBcastRoot=0, freqsSize;
    if (rank==0){
        assert(this->freqsWFEM.size()>0 && "Error: freqsWFEM is empty");
        assert(this->receLocsWFEM.cols()>0 && "Error: receLocsWFEM is empty");
        assert(this->matPrimaryFieldWFEM.rows()>0 && "Error: matPrimaryFieldWFEM is empty");
        assert(this->matPrimaryFieldWFEM.cols()==this->freqsWFEM.size() && "Error: matPrimaryFieldWFEM's size is not correct");
        assert(this->receFieldsWFEM.cols()==this->receLocsWFEM.cols() && "Error: receFieldsWFEM's size is not correct");
        assert(this->receFieldsWFEM.rows()==6 && "Error: receFieldsWFEM's size is not correct");
        int task = 1+(int)isEvalAdjoint;
        MPI_Bcast(&task, 1, MPI_INT, mpiBcastRoot, comm);//广播任务类型，让本通信子的其他节点来这个函数。
        this->yPredWFEM_matFormat.resize(this->receFieldsWFEM.sum(), this->freqsWFEM.size());
        this->logger->info("checkConstrain...");
        this->checkConstrain();//检查约束条件
        this->logger->info("assembleSystemMatrx_twoPart...");
        this->assembleSystemMatrx_twoPart(IsSymmetric, isEvalTwoPart);//矩阵的主要计算量
        this->logger->info("eval_Rhs_WFEM...");
        eval_Rhs_WFEM(this->matRhsWFEM, this->matPrimaryFieldWFEM, this->freqsWFEM);//计算全部频率下的WFEM的右端项

        this->logger->info("evalMatrixL_Loc_WFEM...");
        evalMatrixL_Loc_WFEM(this->receLocsWFEM, this->receFieldsWFEM, this->matLLocWFEM, false);//计算全部接收点下的WFEM的矩阵L_right_mat
        this->logger->info("evalMatrixL_Freq_WFEM...");
        evalMatrixL_Freq_WFEM(this->receLocsWFEM, this->receFieldsWFEM, this->freqsWFEM, this->matLfreqWFEM);//计算全部频率下的WFEM的矩阵L_left_vec

        //同步信息
        freqsSize = this->freqsWFEM.size();
        MPI_Bcast(&freqsSize, 1, MPI_INT, 0, comm);//广播频率数量

        if (isEvalAdjoint){
            this->jacobiWFEM.resize(this->yPredWFEM_matFormat.rows()*this->yPredWFEM_matFormat.cols(), this->modelSize);
            /*计算质量矩阵几何部分对单元电导率的偏导数*/
            this->logger->info("genDistributedMats_CMCt...");
            this->genDistributedMats_CMCt(comm);
        }

    }else{//其余节点
        this->checkConstrain();//检查约束条件
        // this->assembleSystemMatrx_twoPart(IsSymmetric, isEvalTwoPart);//矩阵的主要计算量 这个好像其余节点不需要计算？除非改进到并行组装矩阵
        //同步信息
        MPI_Bcast(&freqsSize, 1, MPI_INT, mpiBcastRoot, comm);//广播频率数量
        if (isEvalAdjoint) this->genDistributedMats_CMCt(comm);
    }

    // 计算WFEM的解
    Eigen::SparseMatrix<COMPLEX128_t> matLWFEM, matSysWFEM_Upper;
    for (int idFreq = 0; idFreq < freqsSize; idFreq++){
        if (rank==0) this->logger->info("init mumpsPPSolver...");
        MUMPSpp::ParallelMumpsSolver<COMPLEX128_t> mumpsPPSolver(comm); //MPi并行求解器,同时初始化
        mumpsPPSolver.set_logger(this->logger);
        //forward simulation
        if (rank==0) {
            double freq = this->freqsWFEM[idFreq];
            this->logger->info("WFEM simulation for freq: {}", freq);
            //计算系统矩阵A（计算量小
            this->logger->trace("eval_sysMat_WFEM...");
            this->eval_sysMat_WFEM(matSysWFEM_Upper, freq); //计算WFEM的系统矩阵到 matSysWFEM_Upper
            this->logger->trace("setMatrix...");
            mumpsPPSolver.setMatrix(matSysWFEM_Upper);
            this->logger->trace("setRhs...");
            mumpsPPSolver.setRhs(Eigen::Map<MUMPSpp::ParallelMumpsSolver<COMPLEX128_t>::EigenDenseMatrix>(this->matRhsWFEM.data() + idFreq*this->matRhsWFEM.rows(), this->matRhsWFEM.rows(), 1));
            this->logger->trace("analyzeAndFactorize...");
            mumpsPPSolver.analyzeAndFactorize(); //mpi并行求解器，分析并计算LU分解

            this->logger->trace("solve...");
            bool isSolveSuccess = mumpsPPSolver.solve();//mpi并行求解
            if (!isSolveSuccess) this->logger->error("WFEM solve failed");
            assert(isSolveSuccess && "WFEM solve failed");

            this->logger->trace("evalMatrixL_WFEM...");// 计算矩阵L
            evalMatrixL_WFEM(matLWFEM, this->matLLocWFEM, this->matLfreqWFEM.col(idFreq));
            // 计算WFEM的解
            this->logger->trace("yPredWFEM_matFormat...");// 计算矩阵L
            this->logger->info("yPred_col_{} ({}, 1) = matL*matC*matEs_col_{} ({},{})*({},{})* ({}, 1)", 
                idFreq, this->yPredWFEM_matFormat.rows(),
                idFreq, matLWFEM.rows(), matLWFEM.cols(), this->constrainMatrix.rows(), this->constrainMatrix.cols(), this->matRhsWFEM.rows());
            this->yPredWFEM_matFormat.col(idFreq) = matLWFEM*(this->constrainMatrix*this->matRhsWFEM.col(idFreq)).sparseView();
            }else{
            mumpsPPSolver.analyzeAndFactorize(); //mpi并行求解器，分析并计算LU分解
            bool isSolveSuccess = mumpsPPSolver.solve(); //mpi并行求解
        }

        // 计算WFEM的Jacobi矩阵 伴随正演
        if (isEvalAdjoint){
            int adjoint_eval_num, rhs_rows, rhs_cols;
            Eigen::MatrixXcd matVt_cols;/*每次mpi求解出来的多列Vt_cols*/
            AEMSourceInfo adjointInfo;
            adjointInfo.rhs.resize(this->zipSize);
            adjointInfo.ElecFieldPrimary.resize(this->totalIndexEdgeNum);

            if (rank==0) {
                this->logger->info("eval adjoint__ jacobi");
                /*统计计算列数量， WFEM_L.t.cols()*/
                Eigen::MatrixXcd matLWFEM_transpose = (matLWFEM*this->constrainMatrix).transpose();
                /* MPI_Bcast*/
                rhs_cols = matLWFEM_transpose.cols();
                rhs_rows= matLWFEM_transpose.rows();
                int once_eval_cols = 2*size; //每次求解的列数,太大可能mumps算得慢，或者内存不够用？太小则通信频繁
                adjoint_eval_num = rhs_cols / once_eval_cols + ((rhs_cols % once_eval_cols) ? 1 : 0); /* 余数不为0，则多一次求解, 根据rank_size 计算需要求解的次数 */ 
                MPI_Bcast(&rhs_rows, 1, MPI_INT, mpiBcastRoot, comm);/*广播矩阵行数*/
                MPI_Bcast(&adjoint_eval_num, 1, MPI_INT, mpiBcastRoot, comm);/*广播需要求解的次数*/
                
                for (int idAdjoint = 0; idAdjoint < adjoint_eval_num; idAdjoint++){
                    int start_col = idAdjoint * once_eval_cols;
                    int try_endCols = start_col + once_eval_cols;
                    if (try_endCols > rhs_cols) try_endCols = rhs_cols; //如果超过了总列数，则只取到总列数
                    int solvec_col= try_endCols - start_col; //实际求解的列数
                    this->logger->info("adjoint: solve total cols:{:6d}, adjoint_eval_num:{:4d}/{:4d}, cols:{:4d}", rhs_cols, idAdjoint+1,  adjoint_eval_num, solvec_col);

                    //直接求解在matLWFEM_transpose上
                    //设置右端项 /*每次mpi求解输入的多列稀疏 matVt_cols_spIn, 稠密输入 or 输出 matVt_cols*/
                    matVt_cols.resize(rhs_rows, solvec_col);//分配空间,本次求解出来的多列Vt_cols
                    // matVt_cols = matLWFEM_transpose.block(0, start_col, rhs_rows, solvec_col);
                    // mumpsPPSolver.setRhs(Eigen::Map<MUMPSpp::ParallelMumpsSolver<COMPLEX128_t>::EigenDenseMatrix>(matVt_cols.data(), rhs_rows, solvec_col)); /*稠密输入输出*/

                    MUMPSpp::ParallelMumpsSolver<COMPLEX128_t>::EigenSparseMatrix matVt_cols_spIn = matLWFEM_transpose.block(0, start_col, rhs_rows, solvec_col).sparseView();
                    mumpsPPSolver.set_logger(this->logger);
                    mumpsPPSolver.setSpRhs(matVt_cols_spIn, Eigen::Map<MUMPSpp::ParallelMumpsSolver<COMPLEX128_t>::EigenDenseMatrix>(matVt_cols.data(), rhs_rows, solvec_col));/*稀疏输入, 稠密输出*/

                    bool isSolveSuccess = mumpsPPSolver.solve(); //mpi并行求解
                    if (!isSolveSuccess) this->logger->error("adjoint solve failed");
                    assert(isSolveSuccess && "adjoint solve failed");

                    // 广播列数
                    Eigen::MatrixXcd jacobi_rowHost;
                    double frequency = this->freqsWFEM[idFreq];
                    Eigen::MatrixXcd EpEs_sum = this->matRhsWFEM.col(idFreq)+ this->constrainMatrix.transpose()*this->matPrimaryFieldWFEM.col(idFreq);
                    MPI_Bcast(&solvec_col, 1, MPI_INT, mpiBcastRoot, comm);
                    // 将全部列发送到其他节点, 本节点不会发送
                    MPI_Bcast(matVt_cols.data(), rhs_rows*solvec_col, complex_type, mpiBcastRoot, comm);
                    MPI_Bcast(&frequency, 1, MPI_DOUBLE, mpiBcastRoot, comm);
                    MPI_Bcast(EpEs_sum.data(), EpEs_sum.size(), complex_type, mpiBcastRoot, comm);
                    evalDistributedJacobian(jacobi_rowHost, matVt_cols, comm, frequency, EpEs_sum,1);

                    this->jacobiWFEM.block(start_col, 0, solvec_col, this->modelSize) = jacobi_rowHost;
                }//end for Loop eval adjoint
            }else{
                MPI_Bcast(&rhs_rows, 1, MPI_INT, mpiBcastRoot, comm);/*广播矩阵行数*/
                MPI_Bcast(&adjoint_eval_num, 1, MPI_INT, mpiBcastRoot, comm);/*广播需要求解的次数*/
                for (int idAdjoint = 0; idAdjoint < adjoint_eval_num; idAdjoint++){
                    bool isSolveSuccess = mumpsPPSolver.solve(); //mpi并行求解

                    // 广播列数
                    int solvec_col;
                    double frequency;
                    Eigen::MatrixXcd EpEs_sum(this->zipSize,1);
                    Eigen::MatrixXcd jacobi_rowHost;//没有，不要初始化，直接赋值到host
                    MPI_Bcast(&solvec_col, 1, MPI_INT, mpiBcastRoot, comm);
                    matVt_cols.resize(rhs_rows, solvec_col);//分配空间,本次求解出来的多列Vt_cols
                    // 将全部列发送到其他节点, 本节点不会发送
                    MPI_Bcast(matVt_cols.data(), rhs_rows*solvec_col, complex_type, mpiBcastRoot, comm);
                    MPI_Bcast(&frequency, 1, MPI_DOUBLE, mpiBcastRoot, comm);
                    MPI_Bcast(EpEs_sum.data(), EpEs_sum.size(), complex_type, mpiBcastRoot, comm);
                    evalDistributedJacobian(jacobi_rowHost,matVt_cols, comm, frequency, EpEs_sum,1);
                }//end for Loop eval adjoint
            }//end mpi_bcast adjoint_eval_num
        }//end if isEvalAdjoint
        if (rank==0) this->logger->info("WFEM simulation for freq: {} done", this->freqsWFEM[idFreq]);
    }//end for Loop eval freq
    if (rank==0) this->logger->info("WFEM simulation done in {:6.3f} s", evalTimeInfoChrono("simulation_WFEM")/1e6);
    return;
}
void OctreeVFEMmpi::simulation_WFEM(const MPI_Comm &comm, const std::string &save_dir, const std::string &save_prefix){
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    bool isOutPutLog = false;
    if (rank==0) evalTimeInfoChrono("simulation_WFEM");
    //MPI通信类型
    MPI_Datatype complex_type;
    MPI_Type_contiguous(2, MPI_DOUBLE_PRECISION, &complex_type);
    MPI_Type_commit(&complex_type);
    bool IsSymmetric = true, isEvalTwoPart = true;
    //定义需要同步的信息
    int mpiBcastRoot=0, freqsSize;
    if (rank==0){
        /*做一些判断*/
        assert(this->freqsWFEM.size()>0 && "Error: freqsWFEM is empty");
        assert(this->receLocsWFEM.cols()>0 && "Error: receLocsWFEM is empty");
        assert(this->matPrimaryFieldWFEM.rows()>0 && "Error: matPrimaryFieldWFEM is empty");
        assert(this->matPrimaryFieldWFEM.cols()==this->freqsWFEM.size() && "Error: matPrimaryFieldWFEM's size is not correct");
        assert(this->receFieldsWFEM.cols()==this->receLocsWFEM.cols() && "Error: receFieldsWFEM's size is not correct");
        assert(this->receFieldsWFEM.rows()==6 && "Error: receFieldsWFEM's size is not correct");

        /*通知子节点，任务类型*/
        int this_mpi_task_call = 2025061601;
        //广播任务类型，让本通信子的其他节点来这个函数。
        MPI_Bcast(&this_mpi_task_call, 1, MPI_INT, mpiBcastRoot, comm);

        /* 初始化数据 */
        this->yPredWFEM_matFormat.resize(this->receFieldsWFEM.sum(), this->freqsWFEM.size());
        if (isOutPutLog) this->logger->info("checkConstrain...");
        this->checkConstrain();//检查约束条件
        if (isOutPutLog) this->logger->info("assembleSystemMatrx_twoPart...");
        this->assembleSystemMatrx_twoPart(IsSymmetric, isEvalTwoPart);//矩阵的主要计算量
        if (isOutPutLog) this->logger->info("eval_Rhs_WFEM...");
        eval_Rhs_WFEM(this->matRhsWFEM, this->matPrimaryFieldWFEM, this->freqsWFEM);//计算全部频率下的WFEM的右端项

        if (isOutPutLog) this->logger->info("evalMatrixL_Loc_WFEM...");
        evalMatrixL_Loc_WFEM(this->receLocsWFEM, this->receFieldsWFEM, this->matLLocWFEM, true);//计算全部接收点下的WFEM的矩阵L_right_mat
        if (isOutPutLog) this->logger->info("evalMatrixL_Freq_WFEM...");
        evalMatrixL_Freq_WFEM(this->receLocsWFEM, this->receFieldsWFEM, this->freqsWFEM, this->matLfreqWFEM);//计算全部频率下的WFEM的矩阵L_left_vec

        // 同步信息
        freqsSize = this->freqsWFEM.size();
        // 广播频率数量
        MPI_Bcast(&freqsSize, 1, MPI_INT, 0, comm);

    }else{//其余节点
        this->checkConstrain();//检查约束条件
        //同步信息
        MPI_Bcast(&freqsSize, 1, MPI_INT, mpiBcastRoot, comm);//广播频率数量
        if (isEvalAdjoint) this->genDistributedMats_CMCt(comm);
    }

    // 计算WFEM的解
    Eigen::SparseMatrix<COMPLEX128_t> matLWFEM, matSysWFEM_Upper;
    for (int idFreq = 0; idFreq < freqsSize; idFreq++){
        if (rank==0 && isOutPutLog) this->logger->info("init mumpsPPSolver...");
        MUMPSpp::ParallelMumpsSolver<COMPLEX128_t> mumpsPPSolver(comm); //MPi并行求解器,同时初始化
        mumpsPPSolver.set_logger(this->logger);

        /*根据当前的频率id,计算出路径*/
        std::filesystem::path save_root_dir(save_dir);
        std::filesystem::path save_freq_dir = save_root_dir / ("freqIndice_" + std::to_string(idFreq));
        //forward simulation
        if (rank==0) {
            double freq = this->freqsWFEM[idFreq];
            if (isOutPutLog) this->logger->info("WFEM simulation for freq: {}", freq);
            //计算系统矩阵A（计算量小
            if (isOutPutLog) this->logger->trace("eval_sysMat_WFEM...");
            this->eval_sysMat_WFEM(matSysWFEM_Upper, freq); //计算WFEM的系统矩阵到 matSysWFEM_Upper

            if (isOutPutLog) this->logger->trace("setMatrix...");
            mumpsPPSolver.setMatrix(matSysWFEM_Upper);

            if (isOutPutLog) this->logger->trace("analyzeAndFactorize...");
            mumpsPPSolver.analyzeAndFactorize(save_freq_dir.string(), this->analyzePrefix, (save_root_dir/("Analyze")).string(), this->analyzePrefix); //mpi并行求解器，分析并计算LU分解


            if (isOutPutLog) this->logger->trace("saveState to {}", save_freq_dir.string());
            mumpsPPSolver.saveState(save_freq_dir.string(), save_prefix);

            if (isOutPutLog) this->logger->trace("setRhs...");
            mumpsPPSolver.setRhs(Eigen::Map<MUMPSpp::ParallelMumpsSolver<COMPLEX128_t>::EigenDenseMatrix>(this->matRhsWFEM.data() + idFreq*this->matRhsWFEM.rows(), this->matRhsWFEM.rows(), 1));

            if (isOutPutLog) this->logger->trace("solve...");
            bool isSolveSuccess = mumpsPPSolver.solve();//mpi并行求解
            if (!isSolveSuccess) this->logger->error("WFEM solve failed");
            assert(isSolveSuccess && "WFEM solve failed");

            if (isOutPutLog) this->logger->trace("evalMatrixL_WFEM...");// 计算矩阵L
            evalMatrixL_WFEM(matLWFEM, this->matLLocWFEM, this->matLfreqWFEM.col(idFreq));
            // 计算WFEM的解
            if (isOutPutLog) this->logger->trace("yPredWFEM_matFormat...");// 计算矩阵L
            if (isOutPutLog) this->logger->info("yPred_col_{} ({}, 1) = matL*matC*matEs_col_{} ({},{})*({},{})* ({}, 1)", 
                idFreq, this->yPredWFEM_matFormat.rows(),
                idFreq, matLWFEM.rows(), matLWFEM.cols(), this->constrainMatrix.rows(), this->constrainMatrix.cols(), this->matRhsWFEM.rows());
            this->yPredWFEM_matFormat.col(idFreq) = matLWFEM*(this->constrainMatrix*this->matRhsWFEM.col(idFreq)).sparseView();
        }else{
            mumpsPPSolver.analyzeAndFactorize(); //mpi并行求解器，分析并计算LU分解
            mumpsPPSolver.saveState(save_freq_dir.string(), save_prefix);
            bool isSolveSuccess = mumpsPPSolver.solve(); //mpi并行求解
        }
        if (rank==0) this->logger->info("WFEM simulation for freq: {} done", this->freqsWFEM[idFreq]);
    }//end for Loop eval freq
    if (rank==0) this->logger->info("WFEM simulation done in {:6.3f} s", evalTimeInfoChrono("simulation_WFEM")/1e6);
    return;
}

void OctreeVFEMmpi::genGradient_WFEM(Eigen::VectorXcd &residualError, Eigen::VectorXcd &outGradient, const MPI_Comm &comm, const std::string &save_dir, const std::string &save_prefix){
    int this_mpi_task_call = 20260119; //任务类型
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    bool isOutPutLog = false;
    if (rank==0) 
        evalTimeInfoChrono("genGradient_WFEM");
    //MPI通信类型
    MPI_Datatype complex_type;
    MPI_Type_contiguous(2, MPI_DOUBLE_PRECISION, &complex_type);
    MPI_Type_commit(&complex_type);
    bool IsSymmetric = true, isEvalTwoPart = true;
    int mpiBcastRoot=0, freqsSize;//定义需要同步的信息
    Eigen::MatrixXcd residualErrorMatrix;
    /*--------------初始化基本信息 -------------- */
    if (rank==0){
        MPI_Bcast(&this_mpi_task_call, 1, MPI_INT, mpiBcastRoot, comm);//广播任务类型，让本通信子的其他节点来这个函数。
        /*初始化数据*/
        freqsSize = this->freqsWFEM.size();
        if (residualError.size() != this->yPredWFEM_matFormat.rows()*this->yPredWFEM_matFormat.cols()){
            this->logger->error("genGradient_WFEM error: 残差尺寸 与上次正演获得的响应尺寸不匹配");
            assert(residualError.size() == this->yPredWFEM_matFormat.rows()*this->yPredWFEM_matFormat.cols() && "genGradient_WFEM error: 残差尺寸 与上次正演获得的响应尺寸不匹配");
        }
        residualErrorMatrix = Eigen::Map<const Eigen::MatrixXcd>(residualError.data(), this->yPredWFEM_matFormat.rows(), this->yPredWFEM_matFormat.cols());
        outGradient.resize(this->modelSize);/*初始化梯度*/
        outGradient.setZero();/*必须设置0，后面是+=加进来的*/
    }

    /*广播频率数量,确定后续计算量*/
    MPI_Bcast(&freqsSize, 1, MPI_INT, mpiBcastRoot, comm);

    /*并行计算组装后的各个单元的质量矩阵的位置  CMCt */
    if (rank==0 && isOutPutLog) this->logger->info("genDistributedMats_CMCt...");
    this->genDistributedMats_CMCt(comm);

    /*并行计算伴随正演*/
    int LOOPS, LtROWS, LtCOLS, COLS_THIS_LOOP, once_eval_cols=size;
    double frequency;
    Eigen::MatrixXcd matVt_cols, matLWFEM_dense, matLWFEM_adjoint; /*每次mpi求解出来的多列Vt_cols  A @ Vt = Lt */
    Eigen::MatrixXcd EsEp_sum(this->zipSize,1), A_Lt_Res(this->zipSize,1); /* EpEs 的和 */
    Eigen::SparseMatrix<COMPLEX128_t> matLWFEM;
    for (int idFreq = 0; idFreq < freqsSize; idFreq++){
        /*  获取插值矩阵L，以及一些相关信息  */
        if (rank==mpiBcastRoot) {
            if(isOutPutLog) this->logger->trace("eval adjoint for freq_indice:{}...", idFreq);
            if(isOutPutLog) this->logger->trace("evalMatrixL_WFEM...");
            /*不在之前保存 matLWFEM ，重新算一下吧，应该计算量不大的*/
            frequency = this->freqsWFEM[idFreq];
            this->evalMatrixL_WFEM(matLWFEM, this->matLLocWFEM, this->matLfreqWFEM.col(idFreq));
            /*统计计算列数量， WFEM_L.t.cols()*/
            matLWFEM_dense = matLWFEM*this->constrainMatrix;
            matLWFEM_adjoint = matLWFEM_dense.adjoint();
            EsEp_sum = this->matRhsWFEM.col(idFreq)+ this->constrainMatrix.transpose()*this->matPrimaryFieldWFEM.col(idFreq);
        }

        /*初始化mumps求解器*/
        if (rank==mpiBcastRoot&& isOutPutLog) this->logger->info("并行初始化mumps求解器...");
        MUMPSpp::ParallelMumpsSolver<COMPLEX128_t> mumpsPPSolver(comm); 
        mumpsPPSolver.set_logger(this->logger);

        /*根据当前的频率id,计算出路径， load state from save_dir and prefix*/
        std::filesystem::path save_root_dir(save_dir);
        std::filesystem::path save_freq_dir = save_root_dir / ("freqIndice_" + std::to_string(idFreq));
        if (rank==mpiBcastRoot&& isOutPutLog) this->logger->trace("从路径恢复MUMPS 的 LU 信息: {}", save_freq_dir.string());
        mumpsPPSolver.restoreState(save_freq_dir.string(), save_prefix);

        /*求解右端项 L.T, 子节点简单，摆在前面*/
        if(isOutPutLog && rank==mpiBcastRoot) this->logger->info("WFEM伴随正演: frequency:{:.2f}", frequency);
        if(rank==mpiBcastRoot){
            /*每个频率只需要求解一次右端项, 有段项是插值矩阵和残差(观测二次场)的乘积*/
            /*shape: (Ne, Nd), (Nd, 1)=> (Ne, 1)*/
            /* 这里，计算 R.H @ L, 然后拿去解 Ax = (R.H @ L).T */
            A_Lt_Res = (residualErrorMatrix.col(idFreq).adjoint()*matLWFEM_dense).transpose();
            /*稠密输入输出*/
            mumpsPPSolver.setRhs(Eigen::Map<MUMPSpp::ParallelMumpsSolver<COMPLEX128_t>::EigenDenseMatrix>(A_Lt_Res.data(), A_Lt_Res.rows(), 1)); 
        }

        bool isSolveSuccess = mumpsPPSolver.solve();//mpi并行求解
        if (!isSolveSuccess && rank==mpiBcastRoot) {
            this->logger->error("WFEM solve failed");
            assert(isSolveSuccess && "WFEM solve failed");
        }
        /*计算梯度
        重新利用evalDistributedJacobian, 它的本质是计算  Vt @ CMCt @ EpEs,
        我们现在的目的是计算 EpEs.T @ CMCt.T @ A_Lt_Res, 也就是 (A_Lt_Res.T @ CMCt @ EpEs).T,
        这里, 把 A_Lt_Res 当作 Vt 传入, EsEp 正常传入即可. 返回的 gradient_row_onHost 就是 gradient.T.是一个行向量
        */
        MPI_Bcast(EsEp_sum.data(), EsEp_sum.size(), complex_type, mpiBcastRoot, comm);
        MPI_Bcast(A_Lt_Res.data(), A_Lt_Res.size(), complex_type, mpiBcastRoot, comm);
        MPI_Bcast(&frequency, 1, MPI_DOUBLE, mpiBcastRoot, comm);
        Eigen::MatrixXcd gradient_row_onHost;
        evalDistributedJacobian(gradient_row_onHost, A_Lt_Res, comm, frequency, EsEp_sum  , 1);
        if (rank==0) outGradient += gradient_row_onHost.transpose();
        /*本频率，正演,伴随应该都求过了，可以把文件删除了应该*/
        mumpsPPSolver.removeState();
    }//endfor freqs
    if (rank==0) this->logger->info("getGradient_WFEM done in {:6.3f} s", evalTimeInfoChrono("genGradient_WFEM")/1e6);
    return;
}

void OctreeVFEMmpi::genJacobi_WFEM(const MPI_Comm &comm, const std::string &save_dir, const std::string &save_prefix){
    int this_mpi_task_call = 2025061602; //任务类型
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    bool isOutPutLog = false;
    if (rank==0){
        this->logger->info("你确定你需要计算雅可比矩阵,而不是直接计算梯度...");
        evalTimeInfoChrono("getJacobi_WFEM");
    }
    //MPI通信类型
    MPI_Datatype complex_type;
    MPI_Type_contiguous(2, MPI_DOUBLE_PRECISION, &complex_type);
    MPI_Type_commit(&complex_type);
    bool IsSymmetric = true, isEvalTwoPart = true;
    int mpiBcastRoot=0, freqsSize;//定义需要同步的信息

    /*--------------初始化基本信息 -------------- */
    if (rank==0){
        MPI_Bcast(&this_mpi_task_call, 1, MPI_INT, mpiBcastRoot, comm);//广播任务类型，让本通信子的其他节点来这个函数。
        /*初始化数据*/
        freqsSize = this->freqsWFEM.size();
        /*预先分配雅可比矩阵*/
        this->jacobiWFEM.resize(this->yPredWFEM_matFormat.rows()*this->yPredWFEM_matFormat.cols(), this->modelSize);
    }

    /*广播频率数量,确定后续计算量*/
    MPI_Bcast(&freqsSize, 1, MPI_INT, mpiBcastRoot, comm);

    /*并行计算组装后的各个单元的质量矩阵的位置  CMCt */
    if (rank==0 && isOutPutLog) this->logger->info("genDistributedMats_CMCt...");
    this->genDistributedMats_CMCt(comm);

    /*并行计算伴随正演*/
    int LOOPS, LtROWS, LtCOLS, COLS_THIS_LOOP, once_eval_cols=size;
    double frequency;
    Eigen::MatrixXcd matVt_cols,matLWFEM_transpose; /*每次mpi求解出来的多列Vt_cols  A @ Vt = Lt */
    Eigen::SparseMatrix<COMPLEX128_t> matLWFEM;
    for (int idFreq = 0; idFreq < freqsSize; idFreq++){
        /*  获取插值矩阵L，以及一些相关信息  */
        if (rank==0) {
            if(isOutPutLog) this->logger->trace("伴随正演第{}个频率", idFreq);
            if(isOutPutLog) this->logger->trace("evalMatrixL_WFEM...");
            /*不在之前保存 matLWFEM ，重新算一下吧，应该计算量不大的*/
            this->evalMatrixL_WFEM(matLWFEM, this->matLLocWFEM, this->matLfreqWFEM.col(idFreq));
            /*统计计算列数量， WFEM_L.t.cols()*/
            matLWFEM_transpose = (matLWFEM*this->constrainMatrix).transpose();
            /* MPI_Bcast Lt 的大小， ROWS 需要广播，COLS 不需要，广播COLS_THIS_LOOP */
            LtCOLS = matLWFEM_transpose.cols();
            LtROWS= matLWFEM_transpose.rows();
            frequency = this->freqsWFEM[idFreq];
            /*每次求解的列数,太大可能mumps算得慢，或者内存不够用？太小则通信频繁*/
            /*余数不为0，则多一次求解, 根据rank_size 计算需要求解的次数 */ 
            LOOPS = LtCOLS/once_eval_cols + ((LtCOLS % once_eval_cols) ? 1 : 0);
            MPI_Bcast(&LtROWS, 1, MPI_INT, mpiBcastRoot, comm);/*广播矩阵行数*/
            MPI_Bcast(&LOOPS, 1, MPI_INT, mpiBcastRoot, comm);/*广播需要求解的次数*/
            MPI_Bcast(&frequency, 1, MPI_DOUBLE, mpiBcastRoot, comm);/*广播频率*/
        }else{
            MPI_Bcast(&LtROWS, 1, MPI_INT, mpiBcastRoot, comm);/*广播矩阵行数*/
            MPI_Bcast(&LOOPS, 1, MPI_INT, mpiBcastRoot, comm);/*广播需要求解的次数*/
            MPI_Bcast(&frequency, 1, MPI_DOUBLE, mpiBcastRoot, comm);/*广播频率*/
        }

        /*初始化mumps求解器*/
        if (rank==0&& isOutPutLog) this->logger->info("并行初始化mumps求解器...");
        MUMPSpp::ParallelMumpsSolver<COMPLEX128_t> mumpsPPSolver(comm); 
        mumpsPPSolver.set_logger(this->logger);

        /*根据当前的频率id,计算出路径， load state from save_dir and prefix*/
        std::filesystem::path save_root_dir(save_dir);
        std::filesystem::path save_freq_dir = save_root_dir / ("freqIndice_" + std::to_string(idFreq));
        if (rank==0&& isOutPutLog) this->logger->trace("从路径恢复MUMPS 的 LU 信息: {}", save_freq_dir.string());
        mumpsPPSolver.restoreState(save_freq_dir.string(), save_prefix);

        /*求解右端项 L.T, 子节点简单，摆在前面*/
        if (rank!=0){
            for (int idAdjoint = 0; idAdjoint < LOOPS; idAdjoint++){
                bool isSolveSuccess = mumpsPPSolver.solve(); //mpi并行求解
                Eigen::MatrixXcd EpEs_sum(this->zipSize,1);
                Eigen::MatrixXcd jacobi_rowHost;//没有，不要初始化，直接赋值到host
                MPI_Bcast(&COLS_THIS_LOOP, 1, MPI_INT, mpiBcastRoot, comm);
                matVt_cols.resize(LtROWS, COLS_THIS_LOOP);//分配空间,本次求解出来的多列Vt_cols
                // 将全部列发送到其他节点, 本节点不会发送
                MPI_Bcast(matVt_cols.data(), LtROWS*COLS_THIS_LOOP, complex_type, mpiBcastRoot, comm);
                MPI_Bcast(EpEs_sum.data(), EpEs_sum.size(), complex_type, mpiBcastRoot, comm);
                evalDistributedJacobian(jacobi_rowHost,matVt_cols, comm, frequency, EpEs_sum,1);
            }//end for Loop eval adjoint
        }else{    
            for (int idAdjoint = 0; idAdjoint < LOOPS; idAdjoint++){
                /* 计算出本次迭代的计算量*/
                int start_col = idAdjoint * once_eval_cols;
                int try_endCols = start_col + once_eval_cols;
                if (try_endCols > LtCOLS) try_endCols = LtCOLS; //如果超过了总列数，则只取到总列数
                COLS_THIS_LOOP= try_endCols - start_col; //实际求解的列数
                
                /* log出一些必要的信息 */
                if(isOutPutLog) this->logger->info("伴随正演: total cols:{:6d}, eval_iter:{:4d}/{:4d}, cols:{:4d}", LtCOLS, idAdjoint+1,  LOOPS, COLS_THIS_LOOP);

                //直接求解在matLWFEM_transpose上
                //设置右端项 /*每次mpi求解输入的多列稀疏 matVt_cols_spIn, 稠密输入 or 输出 matVt_cols*/
                matVt_cols.resize(LtROWS, COLS_THIS_LOOP);//分配空间,本次求解出来的多列Vt_cols

                MUMPSpp::ParallelMumpsSolver<COMPLEX128_t>::EigenSparseMatrix matVt_cols_spIn = matLWFEM_transpose.block(0, start_col, LtROWS, COLS_THIS_LOOP).sparseView();


                mumpsPPSolver.setSpRhs(matVt_cols_spIn, Eigen::Map<MUMPSpp::ParallelMumpsSolver<COMPLEX128_t>::EigenDenseMatrix>(matVt_cols.data(), LtROWS, COLS_THIS_LOOP));/*稀疏输入, 稠密输出*/

                bool isSolveSuccess = mumpsPPSolver.solve();//mpi并行求解
                if (!isSolveSuccess) this->logger->error("WFEM solve failed");
                assert(isSolveSuccess && "WFEM solve failed");

                /*----- 根据求解得到的 Vt @(pApx +pBpx) */
                Eigen::MatrixXcd jacobi_rowHost;
                Eigen::MatrixXcd EpEs_sum = this->matRhsWFEM.col(idFreq)+ this->constrainMatrix.transpose()*this->matPrimaryFieldWFEM.col(idFreq);
                // 广播列数
                MPI_Bcast(&COLS_THIS_LOOP, 1, MPI_INT, mpiBcastRoot, comm);
                // 将全部列发送到其他节点, 本节点不会发送
                MPI_Bcast(matVt_cols.data(), LtROWS*COLS_THIS_LOOP, complex_type, mpiBcastRoot, comm);
                MPI_Bcast(EpEs_sum.data(), EpEs_sum.size(), complex_type, mpiBcastRoot, comm);
                evalDistributedJacobian(jacobi_rowHost, matVt_cols, comm, frequency, EpEs_sum, 1);
                
                this->jacobiWFEM.block(start_col+idFreq*LtCOLS, 0, COLS_THIS_LOOP, this->modelSize) = jacobi_rowHost;

            }//end for Loop eval adjoint
        }
        mumpsPPSolver.removeState();
    }//endfor freqs
    if (rank==0) this->logger->info("getJacobi_WFEM done in {:6.3f} s", evalTimeInfoChrono("getJacobi_WFEM")/1e6);
    return;
}//endfunc

void OctreeVFEMmpi::genDistributedMats_CMCt(const MPI_Comm &comm)
{   /*将模型单元分组，在各个节点上生成mats_CMCt*/
    int rank, size;
    int blockSize_base, remainSize, myBlockSize, myCell_start;
    this->mats_CMCt.clear(); //清空之前的mats_CMCt
    // int mats_CMCt_size = this->zipSize;//是不是压缩后的？
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    blockSize_base = this->modelSize/size; //每个节点分配的最少单元数量
    remainSize = this->modelSize%size; //剩余的单元数量
    myBlockSize = blockSize_base; //每个节点分配的单元数量
    if (rank < remainSize) myBlockSize += 1; //前remainSize个节点多分配一个单元,把剩余的单元分配给前面的节点
    myCell_start = rank * blockSize_base + (std::min)(rank, remainSize); //每个节点的起始单元编号
    indices_C_in_Edges_12.resize(12,myBlockSize); //每个单元的12个棱边的索引
    mag_C_in_myCells.resize(myBlockSize); //每个单元的磁导率
    depth_in_myCells.resize(myBlockSize); //每个单元的深度
    //将本节点初始的单元编号和本节点单元数量聚合到根节点
    //聚合recvcounts_displs
    // this->logger->info("rank {} start to generate recvcounts_displs", rank);
    if (rank==0) {
        this->recvcounts_displs.resize(size, 2);
        MPI_Gather(&myBlockSize, 1, MPI_INT, this->recvcounts_displs.data(), 1, MPI_INT, 0, comm);
        MPI_Gather(&myCell_start, 1, MPI_INT, this->recvcounts_displs.data()+size, 1, MPI_INT, 0, comm);
    }else{
        MPI_Gather(&myBlockSize, 1, MPI_INT, NULL, 1, MPI_INT, 0, comm);
        MPI_Gather(&myCell_start, 1, MPI_INT, NULL, 1, MPI_INT, 0, comm);
    }
    // this->logger->info("rank {} start to generate CMC", rank);
    //遍历自己的单元，生成mats_CMCt，填入 mats_CMCt
    Eigen::SparseMatrix<double> cellMatFT;//棱边变换
    std::vector<BinEdge *> cellEdgePtr;//变换后的棱边
    Eigen::SparseMatrix<double> mat_CMCt, matC, matM_sp;//单元质量矩阵,大小应该是12*12的稠密矩阵,但是存储为稀疏矩阵
    std::vector<Eigen::Triplet<double>> triplets_matC;
    int cellMatSize, zipedEdgeIndex; //压缩后的棱边序号
    double mu0 = 4.0 * M_PI * 1e-7; //真空磁导率
    int myCellID = 0; //单元编号
    for (auto cellPtr : std::span(this->modCellsPtr).subspan(myCell_start, myBlockSize)) {
        cellEdgePtr.clear();
        triplets_matC.clear();
        cellPtr->getTransFromMat_new(cellMatFT, cellEdgePtr);//获取单元的变换矩阵
        cellMatSize = cellMatFT.cols();
        double cellm0mur = 1.0*mu0;//单元磁导率, 暂时设置为1
        mag_C_in_myCells.coeffRef(myCellID) = cellm0mur; //记录单元的磁导率
        depth_in_myCells.coeffRef(myCellID) = cellPtr->depth; //记录单元的深度
        /*遍历本单元全部楞边，生成triplet_matC*/
        assert(cellMatFT.cols() == 12 && "cellEdgePtr.size() != 12, 这个单元不是12棱边的单元/叶子单元?");
        for (int idCol=0; idCol<cellMatSize; idCol++){
            assert(cellEdgePtr[idCol]->indexVersion==this->edgeIndexVersion);
            if(this->edgeIndexZip[cellEdgePtr[idCol]->index]<0) continue; //如果棱边被压缩删除掉了，则跳过
            zipedEdgeIndex = this->edgeIndexZip[cellEdgePtr[idCol]->index];//压缩后的棱边序号
            triplets_matC.push_back(Eigen::Triplet<double>(zipedEdgeIndex, idCol, 1.0));//压缩后的棱边序号
            //记录压缩后的棱边索引
            indices_C_in_Edges_12(idCol,  myCellID) = zipedEdgeIndex;
        }//endfor
        
        matM_sp.resize(cellMatSize, cellMatSize);
        matC.resize(this->zipSize, cellMatFT.cols());
        matC.setZero();
        mat_CMCt.resize(this->zipSize, this->zipSize); //单元质量矩阵几何部分
        assert(cellMatFT.rows() == 12 && "cellMatFT.rows() != 12");
        assert(cellMatFT.cols() == 12 && "cellMatFT.cols() != 12");

        matC.setFromTriplets(triplets_matC.begin(), triplets_matC.end());
        
        matM_sp = (cellm0mur*cellMatFT.transpose()*this->matM_depth[cellPtr->depth]*cellMatFT).sparseView();
        mat_CMCt = matM_sp; //计算单元的质量矩阵几何部分
        // mat_CMCt = matC*matM_sp*matC.transpose(); //计算单元的质量矩阵几何部分

        mat_CMCt.makeCompressed(); //压缩矩阵
        this->mats_CMCt.push_back(mat_CMCt);
        myCellID++;
    }
}
void OctreeVFEMmpi::evalDistributedJacobian(Eigen::MatrixXcd& jacobian_Hostout, const Eigen::MatrixXcd &matVt_cols, const MPI_Comm &comm, const double &frequency, const Eigen::MatrixXcd &Ep_plus_Es, const int& workType){
    /*计算雅可比矩阵的多行，在各个节点上分别计算，然后汇总到主节点
    计算的步骤是 out = -jw L @ A^-1 @ pM/px @ (Es+Ep)
    分成三个部分 out = blockA @ blockB @ blockC
    处理方式是对 pM/pxi, mpi并行处理，每个节点计算一部分行, 最后out 是 Ncell * EsEp.cols() 的矩阵
    输入：
    matVt_cols = blockA.T 是矩阵 A^-1 @ L, 输入是第一部分的转置. 应该是Nedge * NdataBlock的矩阵
    Ep_plus_Es: blockC 是 (Es+Ep), 输入是第三部分，应该是 Nedge * NdataBlock的矩阵

    输出：
    jacobian_Hostout: out. 应该是一个多列的矩阵, NdataBlock * Ncell

    而对于WFEM, 用这个可以用来计算梯度而不是雅可比矩阵。
    J = -jw L @ A^-1 @ pM/px @ (Es+Ep), 其中(Es+Ep)是一个列向量.
    out = gradient = J.H @Residual, 其中Residual 是残差.
    那么:
    gradient = -jw * (Es+Ep).H @ pM/px.H @ A^-1.H @ L.H @ Residual
    分为三个板块：
    gradient = blockA.H @ blockB.H @ blockC.H @ Residual
    输入:
    matVt_cols: blockA = Es+Ep, 输入是Es+Ep, 应该是一个列向量, Nedges * 1
    Ep_plus_Es: blockC = blockC.H @ Residual = A^-1.H @ L.H @ Residual = A^-1 @L.T @ Residual, 
                输入是A^-1 @L.T @ Residual, 也就是把RHS= L.T@Resdiual 拿去求解 Ax=RHS 的结果,
                应该是一个列向量, Nedges * 1
    输出:
    jacobian_Hostout: 应该是一个行向量： NdataBlock(==1) * Ncell
    */
    if (Ep_plus_Es.rows() != matVt_cols.rows()) {
        this->logger->error("matVt_cols.rows() != Ep_plus_Es.rows()");
        assert(Ep_plus_Es.rows() != matVt_cols.rows() && "matVt_cols.rows() != Ep_plus_Es.rows()");
    }

    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    
    int myCellNum = this->mats_CMCt.size();
    double piVal = 3.14159265358979323846;
    COMPLEX128_t jw = -1.0* 1.0i* frequency *2.0* piVal; //角频率相关系数， 磁导率在matM中已经乘入了
    Eigen::SparseVector<COMPLEX128_t> jw_mat_CMCt;
    Eigen::MatrixXcd jacobian_myBlocks(matVt_cols.cols(), myCellNum); //本节点上所有单元的雅可比矩阵
    Eigen::VectorXcd Vt_12(12), EsEp_12(12);
    int blockSize = matVt_cols.cols(), idRow_used_for_EpEs; //对应的多大的雅可比矩阵块

    for (int idrow=0; idrow<blockSize; idrow++) {/*blocl_data_id, row*/
        if (workType == 0){
            idRow_used_for_EpEs = idrow;
        }else{
            idRow_used_for_EpEs = 0;
        }
        /*遍历本节点上全部的模型单元。col*/
        for (int idcell=0; idcell<this->mats_CMCt.size(); idcell++) {
            /*其实每个单元质量矩阵都只有12个边，
            所以只需要计算12个边组成的EpEs与Vt,
            首先从Vt,和EpEs中截取出本单元对应的12个边*/
            for (int i=0; i<12; i++) {
                Vt_12(i)   = matVt_cols.coeff(this->indices_C_in_Edges_12.coeff(i, idcell),  idrow);
                EsEp_12(i) = Ep_plus_Es.coeff(this->indices_C_in_Edges_12.coeff(i, idcell), idRow_used_for_EpEs);
            }
            /*A,B中只有质量矩阵对模型有偏导数, 质量矩阵本质是4x4的块对角阵
            所以只需要分三次计算求和就行，然后在与本单元的磁导率，
            this->mag_C_in_myCells.coeff(idcell), indices_C_in_Edges_12 
            在函数 genDistributedMats_CMCt 中生成了, 相乘即可, 这个函数应该也可以优化一下, 有一些废弃的代码
            */
            jacobian_myBlocks.coeffRef(idrow, idcell) = jw*this->mag_C_in_myCells.coeff(idcell)*(
                Vt_12.segment(0,4).transpose()*this->matMBlock_4x4_depth[depth_in_myCells[idcell]]*EsEp_12.segment(0,4)
                + Vt_12.segment(4,4).transpose()*this->matMBlock_4x4_depth[depth_in_myCells[idcell]]*EsEp_12.segment(4,4)
                + Vt_12.segment(8,4).transpose()*this->matMBlock_4x4_depth[depth_in_myCells[idcell]]*EsEp_12.segment(8,4)
            ).value();
        }   
    }/*end for block Es_Ep_Vt*/
    //每个节点只有一部分cols，需要汇总到主节点
    //MPI通信类型
    MPI_Datatype complex_type;
    MPI_Type_contiguous(2, MPI_DOUBLE_PRECISION, &complex_type);
    MPI_Type_commit(&complex_type);
    
    if (rank==0){
        jacobian_Hostout.resize(matVt_cols.cols(), this->modelSize);
        Eigen::VectorXi recvcounts = this->recvcounts_displs.col(0)*matVt_cols.cols();
        Eigen::VectorXi displs = this->recvcounts_displs.col(1)*matVt_cols.cols();
        MPI_Gatherv(jacobian_myBlocks.data(), myCellNum * jacobian_myBlocks.rows(), complex_type, jacobian_Hostout.data(), recvcounts.data(), displs.data(), complex_type, 0, comm);
    }else{
        MPI_Gatherv(jacobian_myBlocks.data(), myCellNum * jacobian_myBlocks.rows(), complex_type, NULL, NULL, NULL, complex_type, 0, comm);
    }
}

void OctreeVFEMmpi::genConstraintWm(std::vector<Eigen::SparseMatrix<double>> &modelConstraints)
{
    //遍历全部模型单元
    OcTreeCell* neighborCell[6], *borPtr/*同胞指针*/;//指针数组
    // {LEFT=0, RIGHT, FRONT, BACK, BOTTOM, TOP}
    int neighborCell_bitAnd, neighborCell_bitAnd_equal;
    std::vector<Eigen::Triplet<double>> tripletList_x, tripletList_y, tripletList_z, *pcsTripletPtr/*当前处理的triplet引用*/, tripletList_m;
    
    tripletList_x.reserve(this->modelSize);
    tripletList_y.reserve(this->modelSize);
    tripletList_z.reserve(this->modelSize);
    tripletList_m.reserve(this->modelSize);
    bool cellisLeaf, cellisModCell;
    
    double powerX, powerY, powerZ, sqrtVolumn, processHalfSize/*当前处理的单元方向半边长*/;
    
    int rowIDx=0, rowIDy=0, rowIDz=0, *pcsRowIDPtr;/*每个矩阵Wm, 大小(rowCount,modelSize), row会逐渐增加*/
    Eigen::VectorXd volumnCells(this->modelSize)/*全部单元的体积*/;
    for(auto cellPtr : this->modCellsPtr){
        //获取相邻**同级别**单元
        cellPtr->getNeighborCell(neighborCell, 6);/*同胞同深度、空（本单元在边界），可能同胞有字节点*/
        volumnCells.coeffRef(cellPtr->modIndex) = 8*cellPtr->halfSize.x*cellPtr->halfSize.y*cellPtr->halfSize.z;
        for (int idSurface = 0; idSurface<6; idSurface++){
            borPtr = neighborCell[idSurface];
            if (borPtr==nullptr) continue;//如果相邻单元没有（在模型边界上）或者不是模型单元，跳过，否则有同胞
            /*应该装载处理到哪个triplet*/
            if (idSurface==FaceIndex::RIGHT || idSurface==FaceIndex::LEFT) {
                pcsTripletPtr = &tripletList_x;
                pcsRowIDPtr = &rowIDx;
                processHalfSize = cellPtr->halfSize.x;
                neighborCell_bitAnd = 0b001;
            }else if (idSurface== FaceIndex::FRONT || idSurface==FaceIndex::BACK) {
                pcsTripletPtr = &tripletList_y;
                pcsRowIDPtr = &rowIDy;
                processHalfSize = cellPtr->halfSize.y;
                neighborCell_bitAnd = 0b010;
            }else {
                pcsTripletPtr = &tripletList_z;
                pcsRowIDPtr = &rowIDz;
                processHalfSize = cellPtr->halfSize.z;
                neighborCell_bitAnd = 0b100;
            }
            /*将该面的信息更新到triplet*/
            if (borPtr->isLeaf()){/*若同胞是叶子节点并且是模型单元，最简单的情形。同级别两个单元相邻*/
                
                if (borPtr->modIndex<0) continue;/*虽然是叶子单元，但是可能不是模型单元，跳过*/
                pcsTripletPtr->push_back(Eigen::Triplet<double>(pcsRowIDPtr[0], cellPtr->modIndex,  -1.0/processHalfSize));
                pcsTripletPtr->push_back(Eigen::Triplet<double>(pcsRowIDPtr[0], borPtr->modIndex,  1.0/processHalfSize));
                pcsRowIDPtr[0]++;

            }else{/*如果不是叶子节点，该面上相邻单元只能比本单元深度+1，因为八叉树网格需要满足平衡八叉树条件*/
                neighborCell_bitAnd_equal = (idSurface == FaceIndex::LEFT 
                                        || idSurface == FaceIndex::FRONT 
                                        || idSurface == FaceIndex::BOTTOM)? neighborCell_bitAnd:0b000;

                int child_validty_count = 0, borChdsIndexs[8];/*记录有效子节点个数*/
                /*先把需要装填的数据放到borChdsIndexs中*/
                for (int idchid = 0; idchid<8; idchid++){
                    if (borPtr->childrenPtr[idchid]->modIndex>=0) {/*子节点是模型单元，处理*/
                        if ( (idchid&neighborCell_bitAnd) == neighborCell_bitAnd_equal){/*是同胞子节点*/
                            borChdsIndexs[child_validty_count] = borPtr->childrenPtr[idchid]->modIndex;
                            child_validty_count++;
                        }/*endif_是同胞子节点*/
                    }/*如果子节点不是模型单元，跳过*/
                }/*endfor遍历8个子节点*/
                /*然后把borChdsIndexs中的数据push进去pcsTripletPtr*/
                if (child_validty_count>0){/*如果存在有效子节点，更新当前处理triplet最后child_validty_count个元素,取平均值*/
                    assert(child_validty_count<=8 && "child_validty_count>8");
                    for (int idchid = 0; idchid<child_validty_count; idchid++){
                        pcsTripletPtr->push_back(Eigen::Triplet<double>(pcsRowIDPtr[0], borChdsIndexs[idchid], 2.0/(3*child_validty_count*processHalfSize)));
                    }/*end for validity childs*/
                    pcsTripletPtr->push_back(Eigen::Triplet<double>(pcsRowIDPtr[0], cellPtr->modIndex, -2.0/(3.0*processHalfSize)));
                    pcsRowIDPtr[0]++;// 如果存在有效子节点，则再push本单元的权重
                }/*endif_存在有效子节点*/
            }//endif
        }
    }//end travel cells

    Eigen::SparseMatrix<double> Wmx_geo, Wmy_geo, Wmz_geo, Wm_vol;
    Wmx_geo.resize(rowIDx, this->modelSize);
    Wmy_geo.resize(rowIDy, this->modelSize);
    Wmz_geo.resize(rowIDz, this->modelSize);
    
    Wm_vol =volumnCells.array().sqrt().matrix().asDiagonal(); /*sqrt(v)*/
    // Wm_vol =volumnCells.array().matrix().asDiagonal();
    Wmx_geo.setFromTriplets(tripletList_x.begin(), tripletList_x.end());
    Wmy_geo.setFromTriplets(tripletList_y.begin(), tripletList_y.end());
    Wmz_geo.setFromTriplets(tripletList_z.begin(), tripletList_z.end());

    modelConstraints.clear();
    modelConstraints.push_back(Wmx_geo*Wm_vol);
    modelConstraints.push_back(Wmy_geo*Wm_vol);
    modelConstraints.push_back(Wmz_geo*Wm_vol);
    modelConstraints.push_back(Wm_vol);
}
void OctreeVFEMmpi::genIECellsInfo(const MPI_Comm& comm, Eigen::VectorXi& outPut_IECellsTotalIndex, Eigen::MatrixXd& obsPoints_3rows, Eigen::VectorXd& IE_Range6d){
    /*并行获取全部测点积分区域的并集*/
    int rank, size, mpiRoot=0;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    if (this->recoded_IECells_index_version == this->IECells_index_version){
        outPut_IECellsTotalIndex = recored_ECellsTotalIndex;
        if (rank==mpiRoot) this->logger->info("积分区域编号版本未改变，直接返回记录的积分区域编号");
        return;
    }else{
        if (rank==mpiRoot) this->logger->info("积分区域编号版本已改变，重新计算积分区域编号, IErange=[{}, {}, {}, {}, {}, {}], 扩充两倍搜索.", IE_Range6d(0), IE_Range6d(1), IE_Range6d(2), IE_Range6d(3), IE_Range6d(4), IE_Range6d(5));
    }

    int ptSize, neighborsSize;
    /*将obs数据规模同步*/
    if(rank==mpiRoot){
        assert(obsPoints_3rows.rows()==3 && "obsPoints_3rows should have 3 rows");
        assert(obsPoints_3rows.cols()>0 && "obsPoints_3rows should have more than 0 columns");
        assert(IE_Range6d.size()==6 && "IE_Range6d should have 6 elements");
        ptSize = obsPoints_3rows.cols();
        //如果邻居数量大于点数量-1，则取点数量,相当于同步全部相邻节点
        MPI_Bcast(&ptSize, 1, MPI_INT, mpiRoot, comm);
        MPI_Bcast(obsPoints_3rows.data(), 3*ptSize, MPI_DOUBLE, mpiRoot, comm);
        MPI_Bcast(IE_Range6d.data(), 6, MPI_DOUBLE, mpiRoot, comm);
    }else{
        MPI_Bcast(&ptSize, 1, MPI_INT, mpiRoot, comm);
        obsPoints_3rows.resize(3, ptSize);
        IE_Range6d.resize(6);
        MPI_Bcast(obsPoints_3rows.data(), 3*ptSize, MPI_DOUBLE, mpiRoot, comm);
        MPI_Bcast(IE_Range6d.data(), 6, MPI_DOUBLE, mpiRoot, comm);
    }

    /*遍历全部的单元，计算每个单元的IE单元信息*/
    int travelCellsSize = this->totalLeafCellPtr.size();
    int blockSize_min = travelCellsSize/size;
    int blockSize_remain = travelCellsSize%size;
    int myBlockSize = rank < blockSize_remain ? blockSize_min + 1 : blockSize_min; //每个节点分配的单元数量
    int myBlockStart = rank* blockSize_min + (std::min)(rank, blockSize_remain); //每个节点的起始单元编号
    
    std::vector<int> cellsTotalIndex;
    for (auto cellPtr : std::span(this->totalLeafCellPtr).subspan(myBlockStart, myBlockSize)) {
        /*如果电导率小于某个值，应该是空气，不积分*/
        if (this->materials[TOTAL][cellPtr->totalIndex].real() <1e-5) continue;
        /*不是空气，那么，检查是否在每个测点的积分区间*/

        // Eigen::VectorXi isInIE_of_pts(ptSize);
        // isInIE_of_pts.setZero();

        /*计算出 能包含本单元的测点坐标范围
        Ptx + IEx0 <= cX <= Ptx + IEx1 ==> cX - IEx0 >= Ptx  && cX - IEx1 <= Ptx, 
        cX - IEx1 <= Ptx <= cX - IEx0
        */
        const double ptXMax = cellPtr->center.x -2*IE_Range6d(0), ptXMin = cellPtr->center.x - 2*IE_Range6d(1),
                     ptYMax = cellPtr->center.y -2*IE_Range6d(2), ptYMin = cellPtr->center.y - 2*IE_Range6d(3),
                     ptZMax = cellPtr->center.z -2*IE_Range6d(4), ptZMin = cellPtr->center.z - 2*IE_Range6d(5);
        
        for (int idpt = 0; idpt < ptSize; idpt++) {
            if (obsPoints_3rows(0, idpt) > ptXMin && obsPoints_3rows(0, idpt) < ptXMax &&
                obsPoints_3rows(1, idpt) > ptYMin && obsPoints_3rows(1, idpt) < ptYMax &&
                obsPoints_3rows(2, idpt) > ptZMin && obsPoints_3rows(2, idpt) < ptZMax) {
                cellsTotalIndex.push_back(cellPtr->totalIndex);
                break; // 只要在一个点的积分区间内, 就加入IE单元, 跳出检查测点
            }
        }//endfor idpt
    }
    cellsTotalIndex.shrink_to_fit();

    Eigen::VectorXi rece_counts(size), rece_shifts(size);
    /*统计每个节点收集到的单元数量, 并同步到全部节点*/
    int collected_cells_num = cellsTotalIndex.size();
    MPI_Allgather(&collected_cells_num, 1, MPI_INT, rece_counts.data(), 1, MPI_INT, comm);
    rece_shifts.setZero();
    for (int i=1; i<size; i++) rece_shifts(i) = rece_counts(i-1) + rece_shifts(i-1);
    
    /*收集全部的单元编号，并同步到全部节点*/
    this->recored_ECellsTotalIndex.resize(rece_counts.sum());
    MPI_Allgatherv(cellsTotalIndex.data(), cellsTotalIndex.size(), MPI_INT, this->recored_ECellsTotalIndex.data(), rece_counts.data(), rece_shifts.data(), MPI_INT, comm);

    /*记录一下版本*/
    this->recoded_IECells_index_version = this->IECells_index_version;
    outPut_IECellsTotalIndex = this->recored_ECellsTotalIndex;
    return;
}

// end simulation_WFEM