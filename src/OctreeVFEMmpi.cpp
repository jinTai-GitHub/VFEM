#include "OctreeVFEMmpi.h"
OctreeVFEMmpi::OctreeVFEMmpi(vec3 center, COMPLEX128_t metrial, vec3 halfSize, uint64_t maxDepth, uint64_t minDepth):Octree(center, metrial, halfSize, maxDepth, minDepth){
    this->ElecFieldPrimary= nullptr;
    this->ElecFieldSecondary= nullptr;
}

OctreeVFEMmpi::~OctreeVFEMmpi()
{
}

void OctreeVFEMmpi::setSource(const Eigen::Vector3d &sourceDipoleLoc,const Eigen::Vector3d &sourceDipoleDir,const double &magMoment,const bool &isMagDipole, const std::vector<double> &sourceFreqs)
{
    this->sourceDipoleLoc = sourceDipoleLoc;
    this->sourceDipoleDir = sourceDipoleDir;
    this->magMoment = magMoment;
    this->isMagDipole = isMagDipole;
    this->sourceFreqs = sourceFreqs;
}
void OctreeVFEMmpi::setFrequencys(const std::vector<double> &sourceFreqs)
{
    this->sourceFreqs = sourceFreqs;
}
void OctreeVFEMmpi::setReceiver(Eigen::Vector3d receiverLoc, Eigen::Vector3d receiverDir)
{
    this->receiverLoc = receiverLoc;
    this->receiverDir = receiverDir;
}

void OctreeVFEMmpi::setBackgroundEC(COMPLEX128_t backgroundEC)
{
    this->backgroundEC = backgroundEC;
    // std::cout<<"this->backgroundEC:"<<this->backgroundEC<<std::endl;
}

void OctreeVFEMmpi::applyBoundaryCondition()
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

void OctreeVFEMmpi::evalSystemPrimaryField_MagSource(bool evalMagneticField)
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


void OctreeVFEMmpi::assembleSystemMatrx(bool IsSymmetric)
{
    assert(this->totalLeafCellPtr.size()>0);
    Eigen::SparseMatrix<double> cellMatFT;//    std::vector<BinEdge *> cellEdgePtr;
    std::vector<BinEdge *> cellEdgePtr;
    uint64_t sysRhsSize = this->zipSize;
    this->matSystem = new Eigen::SparseMatrix<COMPLEX128_t>(sysRhsSize, sysRhsSize);
    this->matSystem->resize(sysRhsSize, sysRhsSize);
    this->matSystem->reserve(Eigen::VectorXi::Constant(sysRhsSize, 24*4));//预分配内存
    this->rhs = new COMPLEX128_t[sysRhsSize]();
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

void OctreeVFEMmpi::solveWithMUMPS(bool IsSymmetric, bool showInfo, bool isEvalAdjoint)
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
        this->rhsAdjoint = new COMPLEX128_t[this->zipSize]();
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
        
        this->evalAdjoint_Row(Eigen::Map<Eigen::MatrixXcd> (this->jacobi_E_vecT.data(), 1, this->modelSize), EsDimensionReduction, matSolvedViT, this->sourceFreqs.back());
        
    }//end Adjoint
    delete[] solvedX;
}

void OctreeVFEMmpi::solveWithMUMPS(MUMPSEigenSolver &solver, bool isEvalAdjoint)
{
    //slove linSystem in MUMPS START
    //############################################  method
    uint64_t nonZeroNum = this->matSystem->nonZeros();
    solver.solve(Eigen::Map<Eigen::VectorXcd> (this->rhs, this->zipSize));
    Eigen::Map<Eigen::MatrixXcd> EsDimensionReduction(this->rhs, this->zipSize, 1);
    Eigen::Map<Eigen::MatrixXcd> EsTotalEdge(this->ElecFieldSecondary, this->unZipSize, 1);
    EsTotalEdge = this->constrainMatrix*EsDimensionReduction;//把计算结果赋值到全部的棱边上
    //adjoint forward
    if(isEvalAdjoint){
        this->rhsAdjoint = new COMPLEX128_t[this->zipSize]();
        Eigen::Map<Eigen::MatrixXcd> matRhsAdjoint_solvedViT(this->rhsAdjoint, this->zipSize, 1);
        //this->receiverDir 指定到某一个具体的方向的接收装置
        matRhsAdjoint_solvedViT = this->constrainMatrix.transpose()*this->matIntgralEquationOfEs.transpose()*this->receiverDir;
        //求解结果 viT直接保存在rhsAdjoint
        solver.solve(Eigen::Map<Eigen::VectorXcd> (this->rhsAdjoint, this->zipSize));
        //plan B 直接计算 jacobi.row(i) = vi Gi
        this->evalAdjoint_Row(Eigen::Map<Eigen::MatrixXcd> (this->jacobi_E_vecT.data(), 1, this->modelSize), EsDimensionReduction, matRhsAdjoint_solvedViT, this->sourceFreqs.back());
        delete[] this->rhsAdjoint;
    }//end Adjoint
}

void OctreeVFEMmpi::eval_EsCell(double *inLocPtr, uint64_t locLen, COMPLEX128_t *outField, uint64_t outPtrLen, OcTreeCell *&cellPtr)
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

void OctreeVFEMmpi::eval_Es(double *inLocPtr, uint64_t locLen, COMPLEX128_t *outField, uint64_t outPtrLen)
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

void OctreeVFEMmpi::eval_Ep(double *inLocPtr, uint64_t locLen, COMPLEX128_t *outField, uint64_t outPtrLen)
{
    assert(locLen==3);
    assert(outPtrLen==3);
    Eigen::Vector3d relaRece_XYZ;
    // relaRece_XYZ<< inLocPtr[0]-this->sourceDipoleLoc[0],
    //             inLocPtr[1]-this->sourceDipoleLoc[1],
    //             inLocPtr[2]-this->sourceDipoleLoc[2];
    relaRece_XYZ<< inLocPtr[0]-this->sourceInfoPtr->sourceLoc[0],
                inLocPtr[1]-this->sourceInfoPtr->sourceLoc[1],
                inLocPtr[2]-this->sourceInfoPtr->sourceLoc[2];            
    bool evalMagneticField = false;
    greenFuncField(Eigen::Map<Eigen::Vector3d>(&(this->sourceDipoleDir[0])),
        Eigen::Map<Eigen::Vector3d> (&relaRece_XYZ[0]),
        Eigen::Map<Eigen::Vector3cd> (&outField[0]),
        this->backgroundEC.real(), this->sourceInfoPtr->frequency,
        this->sourceInfoPtr->moments, evalMagneticField);
}
// end eval_Es
void OctreeVFEMmpi::eval_Hs(double *inLocPtr, uint64_t locLen,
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
void OctreeVFEMmpi::eval_Hp(double *inLocPtr, uint64_t locLen, COMPLEX128_t *outField, uint64_t outPtrLen)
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
void OctreeVFEMmpi::eval_Hs_integral(double *inTargetLoc, size_t locLen, COMPLEX128_t *outField, size_t outPtrLen, double xIntRange_min, double xIntRange_max, double yIntRange_min, double yIntRange_max, double zIntRange_min, double zIntRange_max)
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
void OctreeVFEMmpi::eval_PPM(double *inTargetLoc, size_t locLen, COMPLEX128_t *outPPM, size_t outPtrLen, double xIntRange_min, double xIntRange_max, double yIntRange_min, double yIntRange_max, double zIntRange_min, double zIntRange_max)
{
    COMPLEX128_t outField[3],primaryField[3];
    this->eval_Hs_integral(inTargetLoc,locLen, outField,3,xIntRange_min,xIntRange_max,yIntRange_min,yIntRange_max,zIntRange_min,zIntRange_max);
    this->eval_Hp(inTargetLoc, locLen, primaryField, 3);
    for (int i=0; i<3; i++){
        outPPM[i] = 1e6*outField[i]/primaryField[2];
    }
}
void OctreeVFEMmpi::updateIndex()
{
    if(this->totalLeafCellPtr.size()!=0){
        this->totalLeafCellMortonCode.clear();
        this->totalLeafCellPtr.clear();
    }//endif 如果已经有，说明编码过，重新来，清空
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
    if(rank==0){
        printf("grid totalCell Num: %lld\n", this->totalLeafCellPtr.size());
        printf("finished set edge Index, total Edge num: %lld\n", this->totalIndexEdgeNum);
        printf("finished set vertex Index, total vertex num: %lld\n", this->totalVertexNum); 
    }
}

void OctreeVFEMmpi::assembleSystemMatrx_new(bool IsSymmetric, bool isEvalAdjoint)
{
    isEvalAdjoint = false;//暂时不计算伴随
    assert(this->totalLeafCellPtr.size()>0);
    uint64_t sysRhsSize = this->zipSize;
    if(this->matSystem!=nullptr){
        delete this->matSystem;
        delete[] this->rhs;
    }
    this->matSystem = new Eigen::SparseMatrix<COMPLEX128_t>(sysRhsSize, sysRhsSize);
    this->rhs = new COMPLEX128_t[sysRhsSize]();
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

void OctreeVFEMmpi::assembleSystemMatrix_Brhs()
{
    assert(this->totalLeafCellPtr.size()>0);
    uint64_t sysRhsSize = this->zipSize;
    if(this->matSystem!=nullptr){
        delete[] this->rhs;
    }
    this->rhs = new COMPLEX128_t[sysRhsSize]();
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
}

void OctreeVFEMmpi::assembleSystemMatrix_Amat()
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

void OctreeVFEMmpi::pushBackTriplet(OcTreeCell *cellPtr, std::vector<Eigen::Triplet<COMPLEX128_t>> &triplet_matK, std::vector<Eigen::Triplet<COMPLEX128_t>> &triplet_matM,std::vector<Eigen::Triplet<COMPLEX128_t>> &triplet_matM_RHS, bool isEvalTwoComponents){
    //start 将单元信息pushback到矩阵中, isEvalTwoComponents是否计算两个矩阵, 如果只是更新模型矩阵（只输入模型单元cellPtr）的话，就不需要计算两个矩阵
    Eigen::MatrixXd matM;//单元质量矩阵(不包含频率项 coeff_mEC )
    Eigen::MatrixXd cellMat_CtKC;//单元刚度矩阵,转化后的；刚度矩阵全是一样的
    COMPLEX128_t coeff_mEC, coeff_rhsEC;
    COMPLEX128_t cellEC;// 单元电导率EC
    double mu = M_mu0*1.0;//暂时mu全部单元统一，后续可以更新在material中
    std::vector<BinEdge *> cellEdgePtr;//变换后的棱边
    Eigen::SparseMatrix<double> cellMatFT;//棱边变换
    uint64_t matSize;
    uint64_t sysRow,sysCol;
    cellEC  = this->materials[this->TOTAL][cellPtr->totalIndex];
    assert(cellEC.real()<1e50 || "cellEC is too large, is Error?");
    cellPtr->getTransFromMat_new(cellMatFT, cellEdgePtr);
    matSize = cellMatFT.cols();
    coeff_mEC = mu*cellEC;//单元信息
    coeff_rhsEC = mu*(cellEC - this->backgroundEC);//单元信息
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
    MPI_Barrier(MPI_COMM_WORLD);
    if(rank==0) this->logger->trace("Delete matSystem and rhs");
    MPI_Barrier(MPI_COMM_WORLD);

    //释放内存
    if(isEvalTwoComponents){
        this->matSystem_K.resize(sysRhsSize,sysRhsSize);
        this->matSystem_M_NotModel.resize(sysRhsSize,sysRhsSize);
        this->matSystem_M_NotModel_RHS.resize(sysRhsSize,sysRhsSize);
        this->matSystem_K.data().squeeze();
        this->matSystem_M_NotModel.data().squeeze();
        this->matSystem_M_NotModel_RHS.data().squeeze();
    }
    if(rank==0) this->logger->trace("Delete matSystem K and M ,M_NOTMODEL");
    MPI_Barrier(MPI_COMM_WORLD);

    this->matSystem_M_Model.resize(sysRhsSize,sysRhsSize);
    this->matSystem_M_Model_RHS.resize(sysRhsSize,sysRhsSize);
    this->matSystem_M_Model.data().squeeze();
    this->matSystem_M_Model_RHS.data().squeeze();
    
    if(rank==0) this->logger->trace("Delete matSystem M_Model and M_Model_RHS");
    MPI_Barrier(MPI_COMM_WORLD);

    //prepare parameters
    std::vector<Eigen::Triplet<COMPLEX128_t>> triplet_matK;//adjoint
    std::vector<Eigen::Triplet<COMPLEX128_t>> triplet_matM_notModel;//非模型单元
    std::vector<Eigen::Triplet<COMPLEX128_t>> triplet_matM_Model;//模型单元
    std::vector<Eigen::Triplet<COMPLEX128_t>> triplet_matM_notModel_RHS;//非模型单元
    std::vector<Eigen::Triplet<COMPLEX128_t>> triplet_matM_Model_RHS;//模型单元
    // uint64_t reserveSize = sysRhsSize*33*4*2;
    // triplet_matK.reserve(reserveSize);
    // triplet_matM_notModel.reserve(reserveSize);
    // triplet_matM_Model.reserve(reserveSize);
    // triplet_matM_notModel_RHS.reserve(reserveSize);
    // triplet_matM_Model_RHS.reserve(reserveSize);

    if(rank==0) this->logger->trace("Init triplets......");
    MPI_Barrier(MPI_COMM_WORLD);
    if(rank==0) this->logger->trace(" travel cells pushBackTriplet for modCellsPtr .....");
    MPI_Barrier(MPI_COMM_WORLD);
    for(auto cellPtr: this->modCellsPtr){//模型单元
        this->pushBackTriplet(cellPtr, triplet_matK, triplet_matM_Model, triplet_matM_Model_RHS, isEvalTwoComponents);
    }//triplet_matK这里也会装填，但是只在  isEvalTwoComponents 时才会最终装填到matSystem_K中，否则是不会启用的。
    //如果只更新一部分(isEvalTwoComponents==false)的话 ，那么这里虽然也会装填，但是triplet_matK中的数据不会更新，如果更新就出问题了

    if(rank==0) this->logger->trace(" travel cells pushBackTriplet for nonModCellsPtr .....");
    MPI_Barrier(MPI_COMM_WORLD);
    if(isEvalTwoComponents){//处理全部单元，就在基础上增加非模型单元
        for(auto cellPtr: this->nonModCellsPtr){
            this->pushBackTriplet(cellPtr, triplet_matK, triplet_matM_notModel, triplet_matM_notModel_RHS, isEvalTwoComponents);
        }
    }

    if(rank==0) this->logger->trace("SET matrix from triplets NotModel.....");
    MPI_Barrier(MPI_COMM_WORLD);

    //矩阵设置元素
    if (isEvalTwoComponents){//非模型项目

        this->matSystem_K.setFromTriplets(triplet_matK.begin(), triplet_matK.end());
        if(rank==0) this->logger->trace("SET matrix from triplets matSystem_K.....");
        MPI_Barrier(MPI_COMM_WORLD);

        this->matSystem_M_NotModel.setFromTriplets(triplet_matM_notModel.begin(), triplet_matM_notModel.end());
        if(rank==0) this->logger->trace("SET matrix from triplets matSystem_M_NotModel.....");
        MPI_Barrier(MPI_COMM_WORLD);

        this->matSystem_M_NotModel_RHS.setFromTriplets(triplet_matM_notModel_RHS.begin(), triplet_matM_notModel_RHS.end());
        if(rank==0) this->logger->trace("SET matrix from triplets matSystem_M_NotModel_RHS.....");
        MPI_Barrier(MPI_COMM_WORLD);

        this->matSystem_K.makeCompressed();
        this->matSystem_M_NotModel.makeCompressed();
        this->matSystem_M_NotModel_RHS.makeCompressed();

        triplet_matK.clear();      
        triplet_matM_notModel.clear();
        triplet_matM_notModel_RHS.clear();
    }

    if(rank==0) this->logger->trace("SET matrix from triplets nonModel items .....");
    MPI_Barrier(MPI_COMM_WORLD);
    this->matSystem_M_Model.setFromTriplets(triplet_matM_Model.begin(), triplet_matM_Model.end());
    if(rank==0) this->logger->trace("SET matrix from triplets triplet_matM_Model.....");
    MPI_Barrier(MPI_COMM_WORLD);
    this->matSystem_M_Model_RHS.setFromTriplets(triplet_matM_Model_RHS.begin(), triplet_matM_Model_RHS.end());
    if(rank==0) this->logger->trace("SET matrix from triplets triplet_matM_Model_RHS.....");
    MPI_Barrier(MPI_COMM_WORLD);

    this->matSystem_M_Model.makeCompressed();
    this->matSystem_M_Model_RHS.makeCompressed();
    if(rank==0) this->logger->trace("SET matrix makeCompressed.....");
    MPI_Barrier(MPI_COMM_WORLD);

    triplet_matM_Model.clear();
    triplet_matM_Model_RHS.clear();
    if(rank==0) this->logger->trace("Finished FUNCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC");
    MPI_Barrier(MPI_COMM_WORLD);

}

void OctreeVFEMmpi::assembleSystemMatrx_twoPart_Amat(double &Frequency)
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

void OctreeVFEMmpi::assembleSystemMatrx_twoPart_Brhs(double &Frequency)
{
    assert(this->totalLeafCellPtr.size()>0);
    uint64_t sysRhsSize = this->zipSize;
    if(this->matSystem!=nullptr){
        delete[] this->rhs;
    }
    COMPLEX128_t coeff_rhsFreq = -1.0i*2.0*M_PI*Frequency;//非单元信息（源信息）
    this->rhs = new COMPLEX128_t[sysRhsSize]();
    Eigen::Map<Eigen::MatrixXcd> matRHS(this->rhs, this->zipSize, 1);
    Eigen::Map<Eigen::MatrixXcd> Ep_total(this->ElecFieldPrimary, this->unZipSize, 1);
    matRHS.setZero();
    matRHS = coeff_rhsFreq*(this->matSystem_M_NotModel_RHS + this->matSystem_M_Model_RHS)*this->constrainMatrix.transpose()*Ep_total;
}

void OctreeVFEMmpi::evalAdjoint_Row(Eigen::Map<Eigen::MatrixXcd> jacobi_E_vecT, Eigen::Map<Eigen::MatrixXcd> solvedEsd, Eigen::Map<Eigen::MatrixXcd> solvedvT, double &Frequency)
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
        // coeff_m = 1.0i*2.0*M_PI*Frequency*mu*cellEC;
        // coeff_rhs = -1.0i*2.0*M_PI*Frequency*mu*(cellEC - this->backgroundEC);//移动到右边后多了个负号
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



void OctreeVFEMmpi::eval_EsCell_IntegralEquationMatrix(Eigen::Map<Eigen::SparseMatrix<double>> IEMat, double *inLocPtr, uint64_t locLen, OcTreeCell* &cellPtr)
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

void OctreeVFEMmpi::eval_Hs_integral_new(double *inTargetLoc, size_t locLen, COMPLEX128_t *outField, size_t outPtrLen, double xIntRange_min, double xIntRange_max, double yIntRange_min, double yIntRange_max, double zIntRange_min, double zIntRange_max)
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

void OctreeVFEMmpi::eval_IntegralEquationMatrix(double *inTargetLoc, size_t locLen, double xIntRange_min, double xIntRange_max,double yIntRange_min, double yIntRange_max,double zIntRange_min, double zIntRange_max){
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
    for(auto cellPtr : cells){
        modIndex = cellPtr->modIndex;
        // deltaSigma = cellPtr->metrial-this->backgroundEC;
        deltaSigma = this->materials[this->MODEL][modIndex]-this->backgroundEC;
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

void OctreeVFEMmpi::eval_Hs_withIEmat(COMPLEX128_t *outField, size_t outPtrLen)
{
    Eigen::Map<Eigen::MatrixXcd> Hs(outField, outPtrLen, 1);
    Eigen::Map<Eigen::MatrixXcd> EsTotal(this->ElecFieldSecondary, this->unZipSize, 1);
    Eigen::Map<Eigen::MatrixXcd> EpTotal(this->ElecFieldPrimary, this->unZipSize, 1);
    //这里其实是算的不准的，因为这里把一次场也用积分插值了，其实一次场是可以直接计算的
    // Hs = this->matIntgralEquationOfEs*(EsTotal+EpTotal);
    // planB。
    // Hs = (matIE_partical_x*(ElecFieldSecondary+ElecFieldPrimary)).reshaped(3, modelSize).transpose()*delta_x
    Eigen::Map<Eigen::MatrixXcd> vecModSigma(this->materials[this->MODEL], this->modelSize, 1);
    Eigen::MatrixXcd vecDeltaSigma = vecModSigma - Eigen::MatrixXcd::Constant(this->modelSize, 1, this->backgroundEC);
    if(this->isEvalAdjoint){
        Eigen::MatrixXcd matIE_jacobi = (this->matIE_partical_x*(EsTotal+EpTotal)).reshaped(this->modelSize, 3).transpose();
        this->jacobi_L_vecT = this->receiverDir.transpose()*matIE_jacobi;
        Hs = matIE_jacobi*vecDeltaSigma;
    }else{
        Hs = (this->matIE_partical_x*(EsTotal+EpTotal)).reshaped(this->modelSize, 3).transpose()*vecDeltaSigma;
    }
}

void OctreeVFEMmpi::eval_PPM_withIEmat(COMPLEX128_t *outPPM, COMPLEX128_t *outHs, COMPLEX128_t *outHp, size_t outPtrLen)
{
    assert(outPtrLen == 3);
    this->eval_Hs_withIEmat(outHs, 3);
    this->eval_Hp(this->evalLocOfIEmat.data(), 3, outHp, 3);
    for (int i=0; i<3; i++){
        outPPM[i] = 1e6*outHs[i]/outHp[2].real();
    }
}

void OctreeVFEMmpi::eval_PPM_new(double *inTargetLoc, size_t locLen, COMPLEX128_t *outPPM, size_t outPtrLen, double xIntRange_min, double xIntRange_max, double yIntRange_min, double yIntRange_max, double zIntRange_min, double zIntRange_max)
{
    COMPLEX128_t outField[3],primaryField[3];
    this->eval_Hs_integral_new(inTargetLoc,locLen, outField,3,xIntRange_min,xIntRange_max,yIntRange_min,yIntRange_max,zIntRange_min,zIntRange_max);
    this->eval_Hp(inTargetLoc, locLen, primaryField, 3);
    for (int i=0; i<3; i++){
        outPPM[i] = 1e6*outField[i]/primaryField[2].real();
    }
}

void OctreeVFEMmpi::checkConstrain(){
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

void OctreeVFEMmpi::updateMaterialsMatrix()
{
    assert(this->multiSource_Loc.cols()>0);//已经设置过源信息了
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
    // printf("totalCell = %d == %d, modelSize = %d\n", countTotal, this->totalLeafCellPtr.size(), this->modelSize);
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

void OctreeVFEMmpi::saveField(const char *filename)
{
    this->toVTKFile(filename);
    FILE *file = fopen(filename, "a");//打开文件
    //检查是否成功打开
    if (file == NULL) {
        printf("Error opening file!\n");
        return;
    }
    // fprintf(file, "SCALARS cell_EC double 1\n");//标量数据，名称，类型，每点数据数量
    // fprintf(file, "LOOKUP_TABLE default\n");//查找表，默认
    // for(auto leafCellPtr : this->totalLeafCellPtr){
    //     fprintf(file, "%.8e\n", leafCellPtr->metrial.real());//输出标量数据
    // }
    // 关闭文件
    fclose(file);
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
void OctreeVFEMmpi::setIntegralRangeForMultiPoint(double xIntRange_min, double xIntRange_max, double yIntRange_min, double yIntRange_max, double zIntRange_min, double zIntRange_max)
{
    this->integralRangeForMultiPoint.resize(6,1);
    this->integralRangeForMultiPoint << xIntRange_min, xIntRange_max, yIntRange_min, yIntRange_max, zIntRange_min, zIntRange_max;
}
void OctreeVFEMmpi::runMultiPointSimulation(bool IsSymmetric, bool isEvalAdjoint)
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
        printf("%40s time cost: %6.3f s\n", "mumpsSolver.setMatrixA", evalTimeInfoChrono("mumpsSolver.setMatrixA")/1e6);
        for (uint64_t idPt = 0; idPt < this->multiSourceNum; idPt++){
            evalTimeInfoChrono("run_eval_Pt");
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
            evalPt_time= evalTimeInfoChrono("run_eval_Pt")/1e6;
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
    printf("%40s time cost: %6.3f s\n", "runTotalSimulation", evalTimeInfoChrono("runTotalSimulation")/1e6);
}


void OctreeVFEMmpi::getSimulationRes(Eigen::Map<Eigen::MatrixXcd> simulationPPM, bool isDirectional)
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

void OctreeVFEMmpi::runPrediction(bool IsSymmetric, bool isEvalAdjoint){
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
        evalTimeInfoChrono("run_eval_Pt");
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
        evalPt_time= evalTimeInfoChrono("run_eval_Pt")/1e6;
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
    printf("%40s time cost: %6.3f s\n", "runTotalSimulation", evalTimeInfoChrono("runTotalSimulation")/1e6);
}

void OctreeVFEMmpi::getSimulationHs(Eigen::Map<Eigen::MatrixXcd> simulationHs, bool isDirectional)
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

void OctreeVFEMmpi::saveSimulationRes(const std::string& filename)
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

void OctreeVFEMmpi::setObsDataFilename(const std::string &filename)
{
    this->saveObsDataFilename = filename;
}

void OctreeVFEMmpi::updateSimulationModel(const Eigen::VectorXcd &x)
{
    assert(x.size() == this->modelSize);
    int cellNUM = this->totalLeafCellPtr.size();
    Eigen::Map<Eigen::VectorXcd> model(this->materials[this->MODEL], this->modelSize);
    Eigen::VectorXcd oldModCopy = model;
    model = x;
    Eigen::Map<Eigen::VectorXcd> modelTOTAL(this->materials[this->TOTAL], cellNUM);
    Eigen::VectorXcd oldTotalCopy = modelTOTAL;
    modelTOTAL = oldTotalCopy + this->updateModelMatrix*(model - oldModCopy);

    // this->materials.push_back(this->materials[this->TOTAL]);//把前一个模型指针放到最后
    // Eigen::Map<Eigen::VectorXcd> oldTOTAL(this->materials.back(), cellNUM);
    // this->materials.push_back(this->materials[this->MODEL]);//把前一个模型指针放到最后
    // Eigen::Map<Eigen::VectorXcd> oldMod(this->materials.back(), this->modelSize);

    // this->materials[this->TOTAL] = new COMPLEX128_t[cellNUM];//创建新的模型
    // this->materials[this->MODEL] = new COMPLEX128_t[this->modelSize];//创建新的模型
    // Eigen::Map<Eigen::VectorXcd> newTOTAL(this->materials[this->TOTAL], cellNUM);
    // Eigen::Map<Eigen::VectorXcd> newMod(this->materials[this->MODEL], this->modelSize);
    // newMod = x;
    // newTOTAL = oldTOTAL + this->updateModelMatrix*(newMod - oldMod);
}

void OctreeVFEMmpi::saveObsData(const std::string & filename)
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
    file << "idFreq,idPt,sFreq,sMomn,sIsMagDipole,sLocX,sLocY,sLocZ,sDirX,sDirY,sDirZ,rLocX,rLocY,rLocZ,rDirX,rDirY,rDirZ,obsHs(A/m)real,obsHs(A/m)imag,Hsx(A/m)real,Hsx(A/m)imag,Hsy(A/m)real,Hsy(A/m)imag,Hsz(A/m)real,Hsz(A/m)imag,Hp(A/m)real,Hp(A/m)imag,Hsx(PPM)real,Hsx(PPM)imag,Hsy(PPM)real,Hsy(PPM)imag,Hsz(PPM)real,Hsz(PPM)imag"<<std::endl;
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
                <<this->yPred.coeff(idData).imag()<<","
                <<this->simulationHs.coeff(0,idData).real()<<","
                <<this->simulationHs.coeff(0,idData).imag()<<","
                <<this->simulationHs.coeff(1,idData).real()<<","
                <<this->simulationHs.coeff(1,idData).imag()<<","
                <<this->simulationHs.coeff(2,idData).real()<<","
                <<this->simulationHs.coeff(2,idData).imag()<<","
#if ALWAYSE_USE_HPZ_TO_NOMALIZE
                <<this->simulationHp.coeff(2,idData).real()<<","//这里用Hpz,
                <<this->simulationHp.coeff(2,idData).imag()<<","
#else
                <<this->multiSource_Dir.col(idPt).dot(this->simulationHp.col(idData)).real()<<"," //用和源同方向的场做Hp
                <<this->multiSource_Dir.col(idPt).dot(this->simulationHp.col(idData)).real()<<","
#endif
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

void OctreeVFEMmpi::setObsData(const Eigen::VectorXcd& yObs){
    assert(yObs.size() == this->multiSourceNum*this->multiFreqNum);
    this->yObs = yObs;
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
        double cellVolumn = 8*currentCellPtr->halfSize.x*currentCellPtr->halfSize.y*currentCellPtr->halfSize.z;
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

        double thisCellVolunm =  8*cellPtr->halfSize.x*cellPtr->halfSize.y*cellPtr->halfSize.z; //本单元体积权重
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
        volumnCell = 8*cellPtr->halfSize.x*cellPtr->halfSize.y*cellPtr->halfSize.z;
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

double OctreeVFEMmpi::operator()(const Eigen::VectorXcd& x,const std::vector<Eigen::VectorXcd> &xRefVec,const std::vector<double> &lambdas, Eigen::VectorXcd& yPred, Eigen::VectorXcd& yRes,  Eigen::SparseMatrix<COMPLEX128_t> &matJacobi, Eigen::VectorXcd &grad_x, Eigen::SparseMatrix<double> &matWy, std::vector<Eigen::SparseMatrix<double>> &listMatWxTWx, std::vector<double> &phiOfEachObjFunc, std::vector<Eigen::VectorXcd> &grad_xOfEachObjFunc)
{
    assert(lambdas.size()==4);//4个正则化因子
    //将模型ln(X)转化为x
    this->logger->info("convert Model ln(x) to x...");
    Eigen::VectorXcd vecEC = this->lnEC2EC(x);
//check vecEC, should be in range 
    for(int i=0;i<this->modelSize;i++){
        if (vecEC(i).real()<this->minSigma) this->logger->warn("vecEC({}) is less than minSigma({})", i, this->minSigma);
        if(vecEC(i).real()>this->maxSigma) this->logger->warn("vecEC({}) is greater than maxSigma({})", i, this->maxSigma);
        assert(!vecEC(i).real()<this->minSigma || "vecEC is less than minSigma");
        assert(!vecEC(i).real()>this->maxSigma || "vecEC is greater than maxSigma");
    }
    Eigen::VectorXcd vec_EC_partial_lnEC = this->EC_partial_lnEC(x);
    // set model;
    this->logger->info("set new model...");
    this->updateSimulationModel(vecEC);//更新到materials
    this->logger->info("gatherModelInfo to all nodes...");
    this->gatherModelInfo();//更新模型参数到全部节点

    // simulation yPred;
    this->logger->info("runPredictionParallel...");
    this->runPredictionParallel(true, true);//并行正演
    Eigen::Map<Eigen::MatrixXcd> simulationYpred(yPred.data(), this->multiSourceNum*this->multiFreqNum, 1);
    this->getyPred(simulationYpred);
    yRes = yPred - this->yObs; //数据残差 yRes = yPred- yObs = F(x)-yObs

    ///Jacobi Matrix 
    // matJacobi = ((this->matJacobi_E + this->matJacobi_L)*vec_EC_partial_lnEC.asDiagonal()).sparseView();// 对数化的模型需要作用到雅可比矩阵中
    matJacobi = ((this->matJacobi_E + this->matJacobi_L)*vec_EC_partial_lnEC.asDiagonal()).sparseView();
    // matJacobi = (this->matJacobi_L*vec_EC_partial_lnEC.asDiagonal()).sparseView();
    matJacobi.makeCompressed();
    //目标函数对模型参数的梯度
    // grad_x = Jt @ Wyt @Wy @ yRes + \sum_{lambda} lambda_i @WmT @Wm @ (x-xRefVec[0]);
    grad_xOfEachObjFunc.clear();
    grad_xOfEachObjFunc.push_back(matJacobi.adjoint()*matWy.transpose()*matWy*yRes);
    grad_xOfEachObjFunc.push_back(lambdas[0]*listMatWxTWx[0]*(x-xRefVec[0]));
    grad_xOfEachObjFunc.push_back(lambdas[1]*listMatWxTWx[1]*(x-xRefVec[1]));
    grad_xOfEachObjFunc.push_back(lambdas[2]*listMatWxTWx[2]*(x-xRefVec[2]));
    grad_xOfEachObjFunc.push_back(lambdas[3]*listMatWxTWx[3]*(x-xRefVec[3]));
    grad_x = grad_xOfEachObjFunc[0] + grad_xOfEachObjFunc[1] + grad_xOfEachObjFunc[2] + grad_xOfEachObjFunc[3] + grad_xOfEachObjFunc[4];


    /// 目标函数， 这个0.5是因为每个二范数前面都乘了一个1/2,方便后来的处理
    /// fx = 0.5||yRes||^2 + 0.5\sum_{lambda} lambda_i||Wm @ (x-xRefVec[0])||^2
    ///||Wm @ (x-xRefVec[0])||^2 = xRes^T @ Wm^T @ Wm @ xRes
    ///因为x可能是复数，需要转置的时候做hermitian转置，厄米特转置，也就是eigen里的共轭转置.adjoint。不是.conjugate()，因为.conjugate()只是取共轭，不是转置
    ///eigen3 cpVec.dot()会自动计算共轭后然后计算内积
    phiOfEachObjFunc.clear();
    phiOfEachObjFunc.push_back(0.5*yRes.dot(matWy.transpose()*matWy*yRes).real());
    phiOfEachObjFunc.push_back(0.5*lambdas[0] * (x - xRefVec[0]).dot(listMatWxTWx[0] *(x - xRefVec[0])).real());//eigen3 cpVec.dot()会自动计算共轭后然后计算内积
    phiOfEachObjFunc.push_back(0.5*lambdas[1] * (x - xRefVec[1]).dot(listMatWxTWx[1] *(x - xRefVec[1])).real());//这个取实部应该不会影响值，因为复数的共轭转置和转置乘积是实数
    phiOfEachObjFunc.push_back(0.5*lambdas[2] * (x - xRefVec[2]).dot(listMatWxTWx[2] *(x - xRefVec[2])).real());
    phiOfEachObjFunc.push_back(0.5*lambdas[3] * (x - xRefVec[3]).dot(listMatWxTWx[3] *(x - xRefVec[3])).real());
    double fx = phiOfEachObjFunc[0] + phiOfEachObjFunc[1] + phiOfEachObjFunc[2] + phiOfEachObjFunc[3] + phiOfEachObjFunc[4];

    return fx;
}


void OctreeVFEMmpi::collectCells(std::vector<OcTreeCell *> &cellsVec, std::vector<int64_t> &cellModIndex, double xIntRange_min, double xIntRange_max, double yIntRange_min, double yIntRange_max, double zIntRange_min, double zIntRange_max)
{
    // std::vector<OcTreeCell*> leafVec;
    // std::vector<uint64_t> leafMortonCode;
    // this->root->getLeafNodes(leafMortonCode, leafVec);
    cellsVec.clear();
    cellModIndex.clear();
    //在模型单元中找//而不是在全部单元中找
    cellsVec.reserve(this->modCellsPtr.size());
    cellModIndex.reserve(this->modCellsPtr.size());
    for(auto leafCellPtr : this->modCellsPtr){
        if(leafCellPtr->center.x>=xIntRange_min && leafCellPtr->center.x<=xIntRange_max && leafCellPtr->center.y>=yIntRange_min && leafCellPtr->center.y<=yIntRange_max && leafCellPtr->center.z>=zIntRange_min && leafCellPtr->center.z<=zIntRange_max){
            cellsVec.push_back(leafCellPtr);
            cellModIndex.push_back(leafCellPtr->modIndex);
        }//endif
    }//endfor
    cellsVec.shrink_to_fit();
    cellModIndex.shrink_to_fit();
}


void OctreeVFEMmpi::evalSystemPrimaryField_MagSource(AEMSourceInfo &sourceInfo, bool evalMagneticField)
{
    assert(this->totalIndexEdgeNum>0);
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
                this->backgroundEC.real(), sourceInfo.frequency,
                sourceInfo.moments, evalMagneticField);
            //必须用标量.dot复数！，查看.dot函数可以知道会取第一个数值的共轭复数，第二个数值的线性值
            sourceInfo.ElecFieldPrimary.coeffRef(idx)= edgeDir.dot(outField3d);
        }//endif
    }//endfor
}



void OctreeVFEMmpi::assembleSystemMatrx_twoPart_Brhs(AEMSourceInfo &sourceInfo)
{
    assert(this->totalLeafCellPtr.size()>0);
    sourceInfo.rhs.resize(this->zipSize);
    COMPLEX128_t coeff_rhsFreq = -1.0i*2.0*M_PI*sourceInfo.frequency;//非单元信息（源信息）
    Eigen::Map<Eigen::MatrixXcd> matRHS(sourceInfo.rhs.data(), this->zipSize, 1);
    Eigen::Map<Eigen::MatrixXcd> Ep_total(sourceInfo.ElecFieldPrimary.data(), this->unZipSize, 1);
    matRHS.setZero();
    matRHS = coeff_rhsFreq*(this->matSystem_M_NotModel_RHS + this->matSystem_M_Model_RHS)*this->constrainMatrix.transpose()*Ep_total;
}

void OctreeVFEMmpi::eval_IntegralEquationMatrix(AEMSourceInfo &sourceInfo){
    std::vector<OcTreeCell*> cells;
    std::vector<int64_t> cellModIndex;
    
    this->collectCells(cells, cellModIndex, 
                        sourceInfo.receiverLoc.coeff(0) +sourceInfo.IE_intRange.coeff(0), 
                        sourceInfo.receiverLoc.coeff(0) +sourceInfo.IE_intRange.coeff(1), 
                        sourceInfo.receiverLoc.coeff(1) +sourceInfo.IE_intRange.coeff(2), 
                        sourceInfo.receiverLoc.coeff(1) +sourceInfo.IE_intRange.coeff(3), 
                        sourceInfo.receiverLoc.coeff(2) +sourceInfo.IE_intRange.coeff(4), 
                        sourceInfo.receiverLoc.coeff(2) +sourceInfo.IE_intRange.coeff(5));

    static double xpts[] = {0.0, -1.0/sqrt(3.0),1.0/sqrt(3.0), -sqrt(3.0/5.0), 0.0, sqrt(3.0/5.0)};
    static double wpts[] = {2.0, 1.0, 1.0, 5.0/9.0, 8.0/9.0, 5.0/9.0};
    static int sts[] = {0, 1, 3};
    static int eds[] = {1, 3, 6};
    static int matShifts[] = {0,1,9};
    static int maxGaussNum=3;
    std::vector<Eigen::MatrixXd> matBaseNiVecs;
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
                    cells[0]->baseFunc(naturalCoord, Ni_value.data());
                    //映射成为3行12列的矩阵
                    matBaseNiVecs.push_back(Ni_value);
                }//end z
            }//end y
        }//end x
    }//end gaussNum
    Eigen::MatrixXcd IE_EsMatCell;
    Eigen::SparseMatrix<double> modifiedMat;
    std::vector<BinEdge*> cellEdgePtr;
    //稀疏矩阵的赋值时间复杂度非常高，因此，采用 triplet_IEmat 来存储，最后再一次性赋值
    //同一位置的也可以分别加入Triplet，最后会自动相加
    std::vector<Eigen::Triplet<COMPLEX128_t>> triplet_IEmat, triplet_IEmat_partical_x;
    triplet_IEmat.reserve(cells.size()*maxGaussNum*maxGaussNum*maxGaussNum*3*12);
    triplet_IEmat_partical_x.reserve(cells.size()*maxGaussNum*maxGaussNum*maxGaussNum*3*12);
    size_t modifiedMatColsNum;
    int64_t modIndex, loopIndex=0;
    COMPLEX128_t deltaSigma,greenTensor[3][3];
    double detJ,distance,distanceRT;//detJ= dx*dy*dz/8
    Eigen::Vector3d globalCoord;
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    distanceRT = (sourceInfo.receiverLoc -sourceInfo.sourceLoc).norm();
    int gaussNum;
    for(auto cellPtr : cells){
        modIndex = cellModIndex[loopIndex];
        loopIndex++;
        deltaSigma = cellPtr->metrial-this->backgroundEC;
        detJ = cellPtr->halfSize.x*cellPtr->halfSize.y*cellPtr->halfSize.z;
        cellPtr->getTransFromMat_new(modifiedMat, cellEdgePtr);
        modifiedMatColsNum = modifiedMat.cols();
        IE_EsMatCell.resize(3, modifiedMatColsNum);
        //计算量太大了不太好，分情况确定积分点数量，较远的点就用单点积分就行了
        globalCoord<<cellPtr->center.x, cellPtr->center.y, cellPtr->center.z;
        distance = (globalCoord-sourceInfo.receiverLoc).norm();

#if MANUAL_GAUSS_INTEGRAL_PTNUM
        gaussNum=MANUAL_GAUSS_INTEGRAL_PTNUM-1;
#else
        if(distance > 10*distanceRT){
            gaussNum=0;
        }else if (distance > 5*distanceRT){
            gaussNum=1;
        }else{
            gaussNum=2;
        }
#endif
        int st = sts[gaussNum];
        int ed = eds[gaussNum];
        for (size_t idx =st; idx<ed; idx++){
            for (size_t idy =st; idy<ed; idy++){
                for (size_t idz =st; idz<ed; idz++){greenTensorH(globalCoord.data(), 3,
                                sourceInfo.receiverLoc.data(), 3,
                                (COMPLEX128_t*)greenTensor, 9,
                                this->backgroundEC, sourceInfo.frequency);
                    globalCoord<<cellPtr->center.x+xpts[idx]*cellPtr->halfSize.x, cellPtr->center.y+xpts[idy]*cellPtr->halfSize.y, cellPtr->center.z+xpts[idz]*cellPtr->halfSize.z;
                    
                    Eigen::Map<Eigen::Matrix<COMPLEX128_t, 3, 3>> Green_JH_Trans(&greenTensor[0][0]);//映射成为3行3列的矩阵,注意列优先存储,greenTensor是行优先计算的，使用时候需要转置
                    // IE_EsMatCell = Green_JH_Trans.transpose()*matBaseNiVec[idx*len_int*len_int+idy*len_int+idz]*modifiedMat;
                    IE_EsMatCell = Green_JH_Trans.transpose()*matBaseNiVecs[matShifts[gaussNum]+(idx-st)*(ed-st)*(ed-st)+(idy-st)*(ed-st)+(idz-st)]*modifiedMat;
                    IE_EsMatCell *=wpts[idx]*wpts[idy]*wpts[idz]*detJ;
                    //赋值到三元组
                    for (int idRow=0; idRow<3; idRow++){
                        for(int idCol=0; idCol<modifiedMatColsNum; idCol++){
                            triplet_IEmat.push_back(Eigen::Triplet<COMPLEX128_t>(idRow, cellEdgePtr[idCol]->index, deltaSigma*IE_EsMatCell.coeff(idRow, idCol)));
                            triplet_IEmat_partical_x.push_back(Eigen::Triplet<COMPLEX128_t>(idRow*this->modelSize+modIndex, cellEdgePtr[idCol]->index, IE_EsMatCell.coeff(idRow, idCol)));
                        }//endfor idCol
                    }//endfor idRow
                } //end idz
            }//end idy
        }//end idx
        cellEdgePtr.clear();
    }//endfor auto
    //赋值两个矩阵
    sourceInfo.matIntgralEquationOfEs.resize(3, this->unZipSize);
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

void OctreeVFEMmpi::solveWithMUMPS(AEMSourceInfo &sourceInfo, MUMPSEigenSolver &solver, bool isEvalAdjoint)
{
    //slove linSystem in MUMPS START
    //############################################  method
    solver.solve(Eigen::Map<Eigen::VectorXcd> (sourceInfo.rhs.data(), this->zipSize));
    Eigen::Map<Eigen::MatrixXcd> EsDimensionReduction(sourceInfo.rhs.data(), this->zipSize, 1);
    Eigen::Map<Eigen::MatrixXcd> EsTotalEdge(sourceInfo.ElecFieldSecondary.data(), this->unZipSize, 1);
    EsTotalEdge = this->constrainMatrix*EsDimensionReduction;//把计算结果赋值到全部的棱边上
    //adjoint forward
    if(isEvalAdjoint){
        COMPLEX128_t* rhsAdjoint = new COMPLEX128_t[this->zipSize]();
        Eigen::Map<Eigen::MatrixXcd> matRhsAdjoint_solvedViT(rhsAdjoint, this->zipSize, 1);
        //this->receiverDir 指定到某一个具体的方向的接收装置
        matRhsAdjoint_solvedViT = this->constrainMatrix.transpose()*sourceInfo.matIntgralEquationOfEs.transpose()*sourceInfo.receiverDir;
        //求解结果 viT直接保存在rhsAdjoint
        solver.solve(Eigen::Map<Eigen::VectorXcd> (rhsAdjoint, this->zipSize));
        //plan B 直接计算 jacobi.row(i) = vi Gi
        sourceInfo.jacobi_E_vecT.resize(1, this->modelSize);
        this->evalAdjoint_Row(Eigen::Map<Eigen::MatrixXcd> (sourceInfo.jacobi_E_vecT.data(), 1, this->modelSize), EsDimensionReduction, matRhsAdjoint_solvedViT, sourceInfo.frequency);
        delete[] rhsAdjoint;
    }//end Adjoint
}

void OctreeVFEMmpi::eval_PPM_withIEmat(AEMSourceInfo &sourceInfo, bool &isEvalAdjoint)
{
    this->eval_Hp(sourceInfo);
    this->eval_Hs_withIEmat(sourceInfo, isEvalAdjoint);
    for (int i=0; i<3; i++){
        sourceInfo.obsPPM3d.coeffRef(i) = 1e6*sourceInfo.obsHs3d.coeffRef(i)/(sourceInfo.sourceDir.dot(sourceInfo.obsHp3d));
    }
}

void OctreeVFEMmpi::eval_Hs_withIEmat(AEMSourceInfo &sourceInfo, bool &isEvalAdjoint)
{
    Eigen::Map<Eigen::MatrixXcd> Hs(sourceInfo.obsHs3d.data(), 3, 1);
    Eigen::Map<Eigen::MatrixXcd> EsTotal(sourceInfo.ElecFieldSecondary.data(), this->unZipSize, 1);
    Eigen::Map<Eigen::MatrixXcd> EpTotal(sourceInfo.ElecFieldPrimary.data(), this->unZipSize, 1);
    //这里其实是算的不准的，因为这里把一次场也用积分插值了，其实一次场是可以直接计算的
    // Hs = this->matIntgralEquationOfEs*(EsTotal+EpTotal);
    // planB。
    // Hs = (matIE_partical_x*(ElecFieldSecondary+ElecFieldPrimary)).reshaped(3, modelSize).transpose()*delta_x
    Eigen::Map<Eigen::MatrixXcd> vecModSigma(this->materials[this->MODEL], this->modelSize, 1);
    Eigen::MatrixXcd vecDeltaSigma = vecModSigma - Eigen::MatrixXcd::Constant(this->modelSize, 1, this->backgroundEC);
    Eigen::SparseMatrix<COMPLEX128_t> spViewDeltaSigma = vecDeltaSigma.sparseView();
    uint64_t cellsNonZero = spViewDeltaSigma.nonZeros();
    if(isEvalAdjoint){
        int rank;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        Eigen::MatrixXcd matIE_jacobi = (sourceInfo.matIE_partical_x*(EsTotal+EpTotal)).reshaped(this->modelSize, 3).transpose();
#if false
        if (rank == 0){
            this->logger->trace("matIE_jacobi.shape(): {},{}",matIE_jacobi.rows(), matIE_jacobi.cols());
            this->logger->trace("sourceInfo.receiverDir.shape(): {},{}", sourceInfo.receiverDir.rows(), sourceInfo.receiverDir.cols());
            this->logger->trace("sourceInfo.receiverDir: {},{},{}", sourceInfo.receiverDir.coeff(0), sourceInfo.receiverDir.coeff(1), sourceInfo.receiverDir.coeff(2));
        }
#endif
        sourceInfo.jacobi_L_vecT.noalias() = sourceInfo.receiverDir.transpose()*matIE_jacobi;
        Hs.noalias() = matIE_jacobi*vecDeltaSigma;
    }else{
        Hs.noalias() = (sourceInfo.matIE_partical_x*(EsTotal+EpTotal)).reshaped(this->modelSize, 3).transpose()*vecDeltaSigma;
//记得删掉这部分 start
#if false
        Eigen::MatrixXcd Hs_Ep(3,1);
        Hs_Ep.noalias() = (sourceInfo.matIE_partical_x*EpTotal).reshaped(this->modelSize, 3).transpose()*vecDeltaSigma;
        COMPLEX128_t obsHp = sourceInfo.sourceDir.dot(sourceInfo.obsHp3d);
        Eigen::Vector3cd obsHs3d_ep = 1e6*Hs_Ep/obsHp;
        Eigen::Vector3cd obsHs3d = 1e6*Hs/obsHp;
        COMPLEX128_t obsHsEpPPM = sourceInfo.receiverDir[0]*obsHs3d_ep[0] + sourceInfo.receiverDir[1]*obsHs3d_ep[1] + sourceInfo.receiverDir[2]*obsHs3d_ep[2];
        obsHsEpPPM *=0.66;
        COMPLEX128_t obsHsPPM = sourceInfo.receiverDir[0]*obsHs3d[0] + sourceInfo.receiverDir[1]*obsHs3d[1] + sourceInfo.receiverDir[2]*obsHs3d[2];
        double error = 100.0*std::abs(obsHsPPM.imag()-obsHsEpPPM.imag())/(std::abs(obsHsPPM.imag())+20);
        this->logger->trace("loc:{:.2f},{:.2f},{:.2f}, cells:{}, OP PPM: linear:{:.2f}, nonlinear:{:.2f}, err>5?:{}, error:{:.2f}",
        sourceInfo.receiverLoc.coeff(0), sourceInfo.receiverLoc.coeff(1),sourceInfo.receiverLoc.coeff(2),
        cellsNonZero, obsHsEpPPM.imag(), obsHsPPM.imag(), error>5.0, error);
#endif
//记得删掉这部分 end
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
        this->backgroundEC.real(), sourceInfo.frequency,
        sourceInfo.moments, evalMagneticField);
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

void OctreeVFEMmpi::createSharedMemory()
{
//==========================================
// 创建共享内存
        int rank,size;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &size);
        TCHAR octree[]=TEXT("MySharedMemoryOTREE");
        HANDLE hMapFile = CreateFileMapping(
                 INVALID_HANDLE_VALUE,    // use paging file
                 NULL,                    // default security
                 PAGE_READWRITE,          // read/write access
                 0,                       // maximum object size (high-order DWORD)
                 sizeof(OctreeVFEMmpi),   // maximum object size (low-order DWORD)
                 octree);     // 共享内存的名称
        if (hMapFile == NULL) {
            std::cerr << "CreateFileMapping failed (" << GetLastError() << ")\n";
        }
        // 将共享内存映射到进程的地址空间
        LPVOID lpBaseAddress = MapViewOfFile(
            hMapFile,               // 共享内存的句柄
            FILE_MAP_ALL_ACCESS,    // 访问权限
            0,                      // 高位偏移量
            0,                      // 低位偏移量
            sizeof(OctreeVFEMmpi));       // 映射的大小
        if (lpBaseAddress == NULL) {
            std::cerr << "MapViewOfFile failed (" << GetLastError() << ")\n";
            CloseHandle(hMapFile);
        }
        // 在共享内存中写入数据
        memcpy(lpBaseAddress, this, sizeof(OctreeVFEMmpi));
}

void OctreeVFEMmpi::computeSingleSource(AEMSourceInfo &sourceInfo, bool isEvalAdjoint)
{
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Barrier(MPI_COMM_WORLD);
    // if(rank==0)this->logger->trace("evalSystemPrimaryField_MagSource...");
    this->evalSystemPrimaryField_MagSource(sourceInfo, false);//第四耗时//优化空间少
    MPI_Barrier(MPI_COMM_WORLD);
    // if(rank==0)this->logger->trace("assembleSystemMatrx_twoPart_Brhs...");
    this->assembleSystemMatrx_twoPart_Brhs(sourceInfo);//rhs有一定的稀疏性但是不高50%左右
    MPI_Barrier(MPI_COMM_WORLD);
    // if(rank==0)this->logger->trace("eval_IntegralEquationMatrix...");
    this->eval_IntegralEquationMatrix(sourceInfo);
}

void OctreeVFEMmpi::solveWithMUMPS(AEMSourceInfo &sourceInfo, MUMPSEigenSolver &solver)
{
    //slove linSystem in MUMPS START
    //############################################  method
    solver.solve(Eigen::Map<Eigen::VectorXcd> (sourceInfo.rhs.data(), this->zipSize), true);
    Eigen::Map<Eigen::MatrixXcd> EsDimensionReduction(sourceInfo.rhs.data(), this->zipSize, 1);
    Eigen::Map<Eigen::MatrixXcd> EsTotalEdge(sourceInfo.ElecFieldSecondary.data(), this->unZipSize, 1);
    EsTotalEdge = this->constrainMatrix*EsDimensionReduction;//把计算结果赋值到全部的棱边上
}

void OctreeVFEMmpi::solveWithMUMPSAdjoint(AEMSourceInfo &sourceInfo, MUMPSEigenSolver &solver)
{
    
    // COMPLEX128_t* rhsAdjoint = new COMPLEX128_t[this->zipSize]();
    // Eigen::Map<Eigen::MatrixXcd> matRhsAdjoint_solvedViT(rhsAdjoint, this->zipSize, 1);
    Eigen::MatrixXcd matRhsAdjoint_solvedViT(this->zipSize, 1);
    //this->receiverDir 指定到某一个具体的方向的接收装置
    matRhsAdjoint_solvedViT.noalias() = this->constrainMatrix.transpose()*sourceInfo.matIntgralEquationOfEs.transpose()*sourceInfo.receiverDir;
    //求解结果 viT直接保存在rhsAdjoint
    solver.solve(Eigen::Map<Eigen::VectorXcd> (matRhsAdjoint_solvedViT.data(), this->zipSize), true);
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
    
    for(auto cellPtr: this->modCellsPtr){
        cellEC  = this->materials[this->MODEL][indexMod];//模型单元电导率被设置在了material中this->MODEL(or ->TOTAL)中
        cellEdgePtr.clear();
        cellPtr->getTransFromMat_new(cellMatFT, cellEdgePtr);
        matSize = cellMatFT.cols();
        // coeff_m = 1.0i*2.0*M_PI*Frequency*mu*cellEC;
        // coeff_rhs = -1.0i*2.0*M_PI*Frequency*mu*(cellEC - this->backgroundEC);//移动到右边后多了个负号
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
        //移动到右边后多了个负号，没加在这里，负号加在coeff_rhs里了
        sourceInfo.jacobi_E_vecT.coeffRef(0, indexMod) =(solvedvT.transpose()*(rhsBd_partical_x_col+matA_partical_xi_dotEs)).coeff(0, 0);
        indexMod++;//模型单元序号
    }//endfor cell
    
}


void OctreeVFEMmpi::runMultiPointParallel( bool IsSymmetric, bool isEvalAdjoint)
{
    int rank,size,task,MPIerr;
    if(MPI_Comm_size(MPI_COMM_WORLD, &size)) std::cout<<"MPI_Comm_size failed\n"<<std::endl;
    if(MPI_Comm_rank(MPI_COMM_WORLD, &rank)) std::cout<<"MPI_Comm_rank failed\n"<<std::endl;
    if(rank ==0){//root //请求同通信子的其它节点一起来这个函数 //初始化汇总信息
        task = 1+(int)isEvalAdjoint;
        int tagForThem =0;
        MPI_Bcast(&task, 1, MPI_INT, 0, MPI_COMM_WORLD);
        this->simulationPPM.resize(3, this->multiSourceNum*this->multiFreqNum);
        this->simulationHs.resize(3, this->multiSourceNum*this->multiFreqNum);
        this->simulationHp.resize(3, this->multiSourceNum*this->multiFreqNum);
        this->yPred.resize(this->multiSourceNum*this->multiFreqNum,1);
        if(isEvalAdjoint){
            this->matJacobi_E.resize(this->multiSourceNum*this->multiFreqNum, this->modelSize);
            this->matJacobi_L.resize(this->multiSourceNum*this->multiFreqNum, this->modelSize);
        }
    }
    evalTimeInfoChrono("runTotalSimulation");
    bool isEvalTwoPart = true;
    MPI_Datatype complex_type;
    MPI_Type_contiguous(2, MPI_DOUBLE_PRECISION, &complex_type);
    MPI_Type_commit(&complex_type);

    std::ofstream file("./outs/logs.txt", std::ios::app);
    if(rank==0) file<<"==================____NEW_SIMULATION____=================="<<std::endl;
    this->checkConstrain();
    this->assembleSystemMatrx_twoPart(IsSymmetric, isEvalTwoPart);
    for (uint64_t idFreq = 0; idFreq < this->multiFreqNum; idFreq++){        
        MUMPSEigenSolver mumpsSolver(MPI_COMM_WORLD, IsSymmetric);//创建求解器实例//全部的processor都需要创建
        if (rank==0) mumpsSolver.isProvideRhs.reserve(size);//host 增加参数来控制每个进程是否提供RHS
        this->assembleSystemMatrx_twoPart_Amat(mumpsSolver, this->multi_freqsForEachSource.coeff(idFreq));
//发送到每个进程，执行分解
        mumpsSolver.analysisAndFactorization();
//把多源任务动态发送到每个进程
//统计出多少次循环能计算完
        int LOOP = this->multiSourceNum/size + (this->multiSourceNum%size==0?0:1);
        for (int loop = 0; loop < LOOP; loop++){
            if (rank == 0) evalTimeInfoChrono("evalOneLoop");
            //计算本节点应该执行的任务
            int idPt = loop*size + rank;
            if (idPt >= this->multiSourceNum) idPt = 0;//本节点已经计算完，重复计算一个测点0占位吧
            if (rank == 0) {//统计一下哪些线程是有效的
                mumpsSolver.isProvideRhs[0] = true;//主线程提供数据，不提供的话不会进入本LOOP
                for (uint64_t dest = 1; dest < size; dest++){
                    int taskDest = dest+ idPt+idFreq*this->multiSourceNum;
                    if (taskDest < this->multiSourceNum*this->multiFreqNum){
                        mumpsSolver.isProvideRhs[dest] = true;//该线程提供数据
                    }else{
                        mumpsSolver.isProvideRhs[dest] = false;//该线程不提供数据
                    }
                }
            }//endRoot isProvideRhs
            AEMSourceInfo sourceInfo((bool) this->multiSource_IsMagDipole.coeff(idPt),
                                    this->multi_freqsForEachSource.coeff(idFreq),
                                    this->multi_momentForEachSource.coeff(idFreq),
                                    this->multiSource_Loc.col(idPt),this->multiSource_Dir.col(idPt),
                                    this->multiTarget_Loc.col(idPt),this->multiTarget_Dir.col(idPt),
                                    this->integralRangeForMultiPoint);
            this->computeSingleSource(sourceInfo, isEvalAdjoint);//基本全部的耗时都集中在积分方程矩阵的计算
            this->solveWithMUMPS(sourceInfo, mumpsSolver);//调用求解器求解
            this->eval_PPM_withIEmat(sourceInfo, isEvalAdjoint);//不耗时
            //汇总数据
            Eigen::VectorXcd gatherData(10);
            gatherData<<sourceInfo.obsPPM3d.coeff(0), sourceInfo.obsPPM3d.coeff(1), sourceInfo.obsPPM3d.coeff(2),
                                sourceInfo.obsHs3d.coeff(0), sourceInfo.obsHs3d.coeff(1), sourceInfo.obsHs3d.coeff(2),
                                sourceInfo.obsHp3d.coeff(0), sourceInfo.obsHp3d.coeff(1), sourceInfo.obsHp3d.coeff(2),
                                sourceInfo.receiverDir.dot(sourceInfo.obsHs3d);
            if (rank == 0) {//主线程汇总数据
                Eigen::MatrixXcd gatherDataALL(10, size);
                MPI_Gather(gatherData.data(), gatherData.size(), complex_type, gatherDataALL.data(), gatherData.size(), complex_type, 0, MPI_COMM_WORLD);
                //光标向上移动N行 https://tldp.org/HOWTO/Bash-Prompt-HOWTO/x361.html
                // \r光标回到行首
                // if (loop!=0) printf("\033[%dA\r NewLoop:\n", size+1);
                if (loop>=1) std::cout<<"\033[" + std::to_string(size+1) + "A\r"<<std::endl;
                for (uint64_t dest = 0; dest < size; dest++){
                    if(!mumpsSolver.isProvideRhs[dest]) break;//如果不提供数据，就不用循环了
                    int dataCol = idFreq*this->multiSourceNum+idPt+dest;
                    this->simulationPPM.col(dataCol) << gatherDataALL.coeff(0,dest), gatherDataALL.coeff(1,dest), gatherDataALL.coeff(2,dest);
                    this->simulationHs.col(dataCol) << gatherDataALL.coeff(3,dest), gatherDataALL.coeff(4,dest), gatherDataALL.coeff(5,dest);
                    this->simulationHp.col(dataCol) << gatherDataALL.coeff(6,dest), gatherDataALL.coeff(7,dest), gatherDataALL.coeff(8,dest);
                    this->yPred.coeffRef(dataCol) = gatherDataALL.coeff(9,dest);
                    (std::cout<<std::setw(6)<<idPt+dest<<","
                    <<std::fixed << std::setprecision(2) << std::setw(6)
                    <<gatherDataALL.coeff(2,dest).real()<<", "
                    <<gatherDataALL.coeff(2,dest).imag()<<", "
                    << std::scientific << std::setprecision(5) << std::setw(10)
                    <<gatherDataALL.coeff(5,dest).real()<<", "
                    <<gatherDataALL.coeff(5,dest).imag()<<", "
                    <<this->yPred.coeffRef(dataCol).real()<<", "
                    <<this->yPred.coeffRef(dataCol).imag()<<std::endl);
                    (file<<std::setw(6)<<idPt+dest<<","
                    <<std::fixed << std::setprecision(2) << std::setw(6)
                    <<gatherDataALL.coeff(2,dest).real()<<", "
                    <<gatherDataALL.coeff(2,dest).imag()<<", "
                    << std::scientific << std::setprecision(5) << std::setw(10)
                    <<gatherDataALL.coeff(5,dest).real()<<", "
                    <<gatherDataALL.coeff(5,dest).imag()<<", "
                    <<this->yPred.coeffRef(dataCol).real()<<", "
                    <<this->yPred.coeffRef(dataCol).imag()<<std::endl);
                }
            }else{//其他线程发送数据
                MPI_Gather(gatherData.data(), gatherData.size(), complex_type, NULL, gatherData.size(), complex_type, 0, MPI_COMM_WORLD);
            }
            if(isEvalAdjoint){
                this->solveWithMUMPSAdjoint(sourceInfo, mumpsSolver);//调用求解器求解
                // 接收数据
                Eigen::MatrixXcd gatherMatrix;
                gatherMatrix.resize(this->modelSize, 2);
                gatherMatrix.col(0) = sourceInfo.jacobi_E_vecT.row(0);
                gatherMatrix.col(1) = sourceInfo.jacobi_L_vecT.row(0);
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
            }//end if(isEvalAdjoint)
            if (rank == 0) printf("%40s time cost: %6.3f s\n", "runTotalSimulation", evalTimeInfoChrono("evalOneLoop")/1e6);
;
        }//end for (int loop = 0; loop < LOOP; loop++)
    }//end for (uint64_t idFreq = 0; idFreq < this->multiFreqNum; idFreq++)
    printf("%40s time cost: %6.3f s\n", "runTotalSimulation", evalTimeInfoChrono("runTotalSimulation")/1e6);
}

void OctreeVFEMmpi::runPredictionParallel(bool IsSymmetric, bool isEvalAdjoint)
{
    int rank,size,task,MPIerr;
    if(MPI_Comm_size(MPI_COMM_WORLD, &size)) std::cout<<"MPI_Comm_size failed\n"<<std::endl;
    if(MPI_Comm_rank(MPI_COMM_WORLD, &rank)) std::cout<<"MPI_Comm_rank failed\n"<<std::endl;
    if(rank==0) this->logger->trace("rank 0 runPredictionParallel...");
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
            #if false
                // 因为信息全部存在了this->sourceInfoPtr, sourceInfo中，所以不需要再保存
                this->ElecFieldSecondary = new COMPLEX128_t[sourceInfo.ElecFieldSecondary.size()];
                Eigen::Map<Eigen::VectorXcd> Es(this->ElecFieldSecondary, sourceInfo.ElecFieldSecondary.size());
                Es = sourceInfo.ElecFieldSecondary;
            #endif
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
#if false
                    auto xyzToAngle = [](Eigen::Vector3d &xyz)->void{
                        double theta = std::atan2(xyz(2), std::sqrt(xyz(0)*xyz(0)+xyz(1)*xyz(1)));
                        double phi = std::atan2(xyz(1), xyz(0));
                        xyz(0) = theta*180.0/M_PI;
                        xyz(1) = phi*180.0/M_PI;
                    };
                    tempDir_T=this->multiSource_Dir.col(sourceCol);//源数据只有multiSourceNum个，所以需要取模
                    xyzToAngle(tempDir_T);
                    tempDir_R=this->multiTarget_Dir.col(sourceCol);
                    xyzToAngle(tempDir_R);
                    this->logger->trace("{:6d}/{:6d} pt, {:6.2f} ppm(y.r), {:6.2f} ppm(y.i), {:8.3e} A/m(y.r), {:8.3e} A/m(y.i), {:8.3e} A/m(Hp.r), {:8.3e} A/m(Hp.i), ({:.1f},{:.1f},{:.1f}), ({:.1f},{:.1f},{:.1f})",
                        dataCol, this->yPred.size(),
                        this->multiTarget_Dir.col(sourceCol).dot(this->simulationPPM.col(dataCol)).real(),
                        this->multiTarget_Dir.col(sourceCol).dot(this->simulationPPM.col(dataCol)).imag(),
                        this->yPred.coeffRef(dataCol).real(), 
                        this->yPred.coeffRef(dataCol).imag(),
                        this->multiSource_Dir.col(sourceCol).dot(this->simulationHp.col(dataCol)).real(),
                        this->multiSource_Dir.col(sourceCol).dot(this->simulationHp.col(dataCol)).imag(),
                        tempDir_T(0),tempDir_T(1),tempDir_T(2),
                        tempDir_R(0),tempDir_R(1),tempDir_R(2)
                        );
#endif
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
                
            }//end if(isEvalAdjoint)
        }//end for (int loop = 0; loop < LOOP; loop++)
    }//end for (uint64_t idFreq = 0; idFreq < this->multiFreqNum; idFreq++)
    if (rank==0) this->logger->info("runTotalSimulation time cost: {:6.3f} s", evalTimeInfoChrono("runTotalSimulation")/1e6);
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
        assert(std::abs(this->backgroundEC)>1e-20);
    }
    //定义复数类型
    MPI_Datatype complex_type;
    MPI_Type_contiguous(2, MPI_DOUBLE_PRECISION, &complex_type);
    MPI_Type_commit(&complex_type);
    //将全部节点的信息同步为主节点的信息，7个参数
    MPI_Bcast(&this->multiSourceNum, 1, MPI_UNSIGNED_LONG_LONG, root, MPI_COMM_WORLD);
    MPI_Bcast(&this->multiFreqNum, 1, MPI_UNSIGNED_LONG_LONG, root, MPI_COMM_WORLD);
    MPI_Bcast(&this->backgroundEC, 1, complex_type, root, MPI_COMM_WORLD);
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
    this->updateMaterialsMatrix();//更新材料矩阵、模型编号
    if (this->logger!= nullptr && rank==0) this->logger->info("search and updateMaterialsMatrix done! modelsize:{}",this->modelSize);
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
    MPI_Bcast(&this->backgroundEC, 1, complex_type, root, MPI_COMM_WORLD);
}

void OctreeVFEMmpi::getyPred(Eigen::Map<Eigen::MatrixXcd> yPred)
{
    yPred = this->yPred;
}

void OctreeVFEMmpi::saveSteps(const std::vector<Eigen::VectorXcd> &xInvLogs, const int &invStps)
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
    this->saveObsData(obsThisStep);
    // 把网格的信息输出到.vtk文件里
    FILE *file = fopen(this->invVtkFile, "w");//打开文件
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

void OctreeVFEMmpi::saveInvModels(const std::vector<Eigen::VectorXcd> &xInvLogs, const int &invStps)
{
    Eigen::MatrixXcd xInvLogsReal(this->modelSize, invStps+1);
    assert(xInvLogs.size() == xInvLogsReal.cols());
    for (int idv=0; idv<xInvLogsReal.cols(); idv++) {
        xInvLogsReal.col(idv) = xInvLogs[idv];
    }
    std::string filename(this->invVtkFile);
    filename = filename.substr(0, filename.find_last_of('.')) + "_models.txt";
    std::ofstream file(filename);
    if (file.is_open()) {
        file << xInvLogsReal;
        file.close();
        this->logger->info("Saved inversion models to: {}", filename);
    } else {
        this->logger->error("Failed to save inversion models to: {}", filename);
    }
}   

int OctreeVFEMmpi::gaussNewtonInversion(bool &saveInvStep, const char *vtkFile)
{
    this->logger->trace("正在调试中，不要运行这个函数");
    this->logger->trace("DO not run OctreeVFEMmpi::gaussNewtonInversion!!!!!!");
#define NEW_GEO_INV_ false
#if NEW_GEO_INV_
    this->logger->trace("Start Gauss-Newton inversion...");
    strcpy(this->invVtkFile, vtkFile);
    this->logger->trace("   genDataConstraintWy...");
    this->genDataConstraintWy();
    this->logger->trace("   genConstraintWm...");
    this->genConstraintWm();
    std::vector<Eigen::SparseMatrix<double>> listMatWxTWx; 
    std::vector<Eigen::VectorXcd> listVec_xRef;
    std::vector<double> listLambda;
    listMatWxTWx.push_back(this->matWmTWm);
    listMatWxTWx.push_back(this->matWmTWm_diff1_x);
    listMatWxTWx.push_back(this->matWmTWm_diff1_y);
    listMatWxTWx.push_back(this->matWmTWm_diff1_z);
    listVec_xRef.push_back(this->xRef_ln);
    listVec_xRef.push_back(this->xRef_ln);
    listVec_xRef.push_back(this->xRef_ln);
    listVec_xRef.push_back(this->xRef_ln);
    listLambda.push_back(this->lambda_m);
    listLambda.push_back(this->lambda_diff1_x);
    listLambda.push_back(this->lambda_diff1_y);
    listLambda.push_back(this->lambda_diff1_z);
    double fmin;//最小化的目标函数值
    int k; //迭代次数
    std::vector<Eigen::VectorXcd> xInvLogs;
    this->logger->trace("   GaussNewtonInvInClass...");
    k = GaussNewtonInvInClass(this, fmin, this->xInv_ln, this->yObs, this->yPred, this->yRes, this->matWy, listMatWxTWx, listVec_xRef, listLambda, xInvLogs, saveInvStep);
    return k;
#endif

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
    double a = this->minSigma;
    double b = this->maxSigma;
    Eigen::ArrayXd xInArray = xIn.array().real();
    Eigen::ArrayXd out = (a + b*(xInArray.exp()))/(1 + xInArray.exp());
    int idx = 0;
    for(auto &val : out) {
        if(val < a) {
            val = a;
            this->logger->error("EC value is less than minSigma, set to minSigma.a={}, {:.6e}=>{:.6e}=>{:.6e}",a, xIn[idx].real(), xInArray[idx],val);
        } else if(val > b) {
            val = b;
            this->logger->error("EC value is larger than maxSigma, set to maxSigma.b={}, {:.6e}=>{:.6e}=>{:.6e}",a, xIn[idx].real(), xInArray[idx],val);
        }
        idx++;
    }
    return  out.cast<COMPLEX128_t>();
}
Eigen::VectorXcd OctreeVFEMmpi::EC_partial_lnEC(const Eigen::VectorXcd &lnEC_in)
{
    double a = this->minSigma;
    double b = this->maxSigma;
    Eigen::ArrayXd xInArray = lnEC_in.array().real();
    Eigen::ArrayXd out = (b - a)*(xInArray.exp())/(  (1+xInArray.exp())*(1+xInArray.exp())  );
    return out.cast<COMPLEX128_t>();
}