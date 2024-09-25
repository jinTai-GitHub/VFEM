#include "VFEM.h"
namespace vectorFEM{
        Node::Node(double x, double y, double z){
        this->x = x;
        this->y = y;
        this->z = z;
        this->id = 0;
    };
    Node::Node(){};
    bool Node::operator==(Node& other){
        if (abs(this->x -other.x)<1e-8 and \
            abs(this->y -other.y)<1e-8 and \
            abs(this->z -other.z)<1e-8){
                return true;
            }else{
                return false;
            }
    };

    /*===========================================
    class Edge===================================
    =============================================*/
    Edge::Edge(Node& nodeStart, Node& nodeEnd){
        this->nodeStart = &nodeStart;
        this->nodeEnd = &nodeEnd;
        this->id = 0;
    };
    Edge::Edge(){
    }
    Edge::~Edge(){};
    bool Edge::operator==(Edge& other){
        if ((*this->nodeStart == *other.nodeStart and \
            *this->nodeEnd == *other.nodeEnd) or \
            (*this->nodeStart == *other.nodeEnd and \
            *this->nodeEnd == *other.nodeStart)){
                return true;
            }
            else{
                return false;
            }
    }
    double Edge::len(){
        double del_x = (this->nodeEnd[0].x -this->nodeStart[0].x);
        double del_y = (this->nodeEnd[0].y -this->nodeStart[0].y);
        double del_z = (this->nodeEnd[0].z -this->nodeStart[0].z);
        return sqrt(del_x*del_x +del_y*del_y +del_z*del_z);
    }
    Node Edge::center(){
        return Node(0.5*(this->nodeStart[0].x +this->nodeEnd[0].x),
            0.5*(this->nodeStart[0].y +this->nodeEnd[0].y),
            0.5*(this->nodeStart[0].z +this->nodeEnd[0].z));
    }//返回中心点
    Node Edge::dirNorm(){
        double del_x = (this->nodeEnd[0].x -this->nodeStart[0].x);
        double del_y = (this->nodeEnd[0].y -this->nodeStart[0].y);
        double del_z = (this->nodeEnd[0].z -this->nodeStart[0].z);
        double r = this->len();
        return Node(del_x/r, del_y/r, del_z/r);
    }//返回棱边的方向向量

    
    hexEdgeElem::hexEdgeElem(){}
    hexEdgeElem::~hexEdgeElem(){}
    hexEdgeElem::hexEdgeElem(Edge& edges0, Edge& edges1, Edge& edges2, Edge& edges3,
                            Edge& edges4, Edge& edges5, Edge& edges6, Edge& edges7,
                            Edge& edges8, Edge& edges9, Edge& edges10, Edge& edges11){
        this->edgesPtr[0] = &edges0;
        this->edgesPtr[1] = &edges1;
        this->edgesPtr[2] = &edges2;
        this->edgesPtr[3] = &edges3;

        this->edgesPtr[4] = &edges4;
        this->edgesPtr[5] = &edges5;
        this->edgesPtr[6] = &edges6;
        this->edgesPtr[7] = &edges7;

        this->edgesPtr[8] = &edges8;
        this->edgesPtr[9] = &edges9;
        this->edgesPtr[10] = &edges10;
        this->edgesPtr[11] = &edges11;

        this->id = 0;
        this->mur = 1.0;
        this->sigma = 0.01;
        this->edgeLen = Node((*this->edgesPtr[0]).len(),
                            (*this->edgesPtr[4]).len(),
                            (*this->edgesPtr[8]).len() );
        this->center = Node(0., 0., 0.);
        this->center.x =0.5*((*edgesPtr[0]).center().x+(*edgesPtr[3]).center().x);
        this->center.y =0.5*((*edgesPtr[0]).center().y+(*edgesPtr[3]).center().y);
        this->center.z =0.5*((*edgesPtr[0]).center().z+(*edgesPtr[3]).center().z);
    }
        void hexEdgeElem::naturalCoordOf(double *inLocPtr, double *outLocNaturalPtr){
        outLocNaturalPtr[0] = (inLocPtr[0]-this->center.x)*2/this->edgeLen.x;
        outLocNaturalPtr[1] = (inLocPtr[1]-this->center.y)*2/this->edgeLen.y;
        outLocNaturalPtr[2] = (inLocPtr[2]-this->center.z)*2/this->edgeLen.z;
    }
    void hexEdgeElem::edgeNaturalCoord(size_t edgeID, double *outNaturalCoordPtr){
        int xi[] = {0,0,0,0, -1,-1,1,1, -1,1,-1,1};
        int eta[] ={-1,1,-1,1, 0,0,0,0, -1,-1,1,1};
        int zeta[] ={-1,-1,1,1, -1,1,-1,1, 0,0,0,0};
        outNaturalCoordPtr[0] = xi[edgeID];
        outNaturalCoordPtr[1] = eta[edgeID];
        outNaturalCoordPtr[2] = zeta[edgeID];
    }
    void hexEdgeElem::baseFun(double *location, double *outVecFunsPtr){
        /*location: natural Location range(-1,1)
        outVecFunsPtr: double arr[12*3] */
        double xi  = location[0];
        double eta = location[1];
        double zeta = location[2];
        
        //self.edges[edgeID].ptA.y,选取对应棱边某一点的对应坐标，整个棱边该坐标值相等
        double naturalCoord[3];
        for (int edgeID=0;edgeID<=4-1;edgeID++){
            this->edgeNaturalCoord(edgeID, naturalCoord);
            outVecFunsPtr[edgeID*3+0] = 1.0/4.0*(1+ naturalCoord[1]*eta)*(1+naturalCoord[2]*zeta);
            outVecFunsPtr[edgeID*3+1] = 0;
            outVecFunsPtr[edgeID*3+2] = 0;
        }
        for (int edgeID=4;edgeID<=8-1;edgeID++){
            this->edgeNaturalCoord(edgeID, naturalCoord);
            outVecFunsPtr[edgeID*3+0] = 0;
            outVecFunsPtr[edgeID*3+1] = 1.0/4.0*(1+naturalCoord[0]*xi)*(1+naturalCoord[2]*zeta);
            outVecFunsPtr[edgeID*3+2] = 0;
        }
        for (int edgeID=8;edgeID<=12-1;edgeID++){
            this->edgeNaturalCoord(edgeID, naturalCoord);
            outVecFunsPtr[edgeID*3+0] = 0;
            outVecFunsPtr[edgeID*3+1] = 0;
            outVecFunsPtr[edgeID*3+2] = 1.0/4.0*(1+naturalCoord[0]*xi)*(1+naturalCoord[1]*eta);
        }
    }
    void hexEdgeElem::baseFun_Curl(double *locationPtr, double *outVecFunsPtr){
        double xi  = locationPtr[0];
        double eta = locationPtr[1];
        double zeta = locationPtr[2];
        double lx = this->edgeLen.x;
        double ly = this->edgeLen.y;
        double lz = this->edgeLen.z;
        double naturalCoord[3];
        Node nodeTemp;
        for (int edgeID=0;edgeID<=4-1;edgeID++){
            this->edgeNaturalCoord(edgeID, naturalCoord);
            nodeTemp = Node(naturalCoord[0],naturalCoord[1],naturalCoord[2]);
            double vec0[] = {0.125*0.0,
                            0.125*2.0/ly*(nodeTemp.y+ nodeTemp.y*nodeTemp.z*zeta),    
                            0.125*2.0/lz*(nodeTemp.z+ nodeTemp.y*nodeTemp.z*eta)};
            double vec1[] = {2.0/lx, 0.0, 0.0};
            outVecFunsPtr[edgeID*3+0] = vec0[1]*vec1[2]-vec0[2]*vec1[1];
            outVecFunsPtr[edgeID*3+1] = vec0[2]*vec1[0]-vec0[0]*vec1[2];
            outVecFunsPtr[edgeID*3+2] = vec0[0]*vec1[1]-vec0[1]*vec1[0];
        }
        for (int edgeID=4;edgeID<=8-1;edgeID++){
            this->edgeNaturalCoord(edgeID, naturalCoord);
            nodeTemp = Node(naturalCoord[0],naturalCoord[1],naturalCoord[2]);
            double vec0[] = {0.125*2.0/lx*(nodeTemp.x+ nodeTemp.x*nodeTemp.z*zeta),
                            0.125*0.0,
                            0.125*2.0/lz*(nodeTemp.z+ nodeTemp.x*nodeTemp.z*xi)};
            double vec1[] = {0.0, 2.0/ly, 0.0};
            outVecFunsPtr[edgeID*3+0] = vec0[1]*vec1[2]-vec0[2]*vec1[1];
            outVecFunsPtr[edgeID*3+1] = vec0[2]*vec1[0]-vec0[0]*vec1[2];
            outVecFunsPtr[edgeID*3+2] = vec0[0]*vec1[1]-vec0[1]*vec1[0];
        }
        for (int edgeID=8;edgeID<=12-1;edgeID++){
            this->edgeNaturalCoord(edgeID, naturalCoord);
            nodeTemp = Node(naturalCoord[0],naturalCoord[1],naturalCoord[2]);
            double vec0[] = {0.125*2.0/lx*(nodeTemp.x+ nodeTemp.x*nodeTemp.y*eta),
                            0.125*2.0/ly*(nodeTemp.y+ nodeTemp.x*nodeTemp.y*xi),
                            0.125*0.0};
            double vec1[] = {0.0, 0.0, 2.0/lz};
            outVecFunsPtr[edgeID*3+0] = vec0[1]*vec1[2]-vec0[2]*vec1[1];
            outVecFunsPtr[edgeID*3+1] = vec0[2]*vec1[0]-vec0[0]*vec1[2];
            outVecFunsPtr[edgeID*3+2] = vec0[0]*vec1[1]-vec0[1]*vec1[0];
        }
    }
    double hexEdgeElem::detJ(){
        return 1.0/8.0*this->edgeLen.x*this->edgeLen.y*this->edgeLen.z;
    }
    void hexEdgeElem::Emat(double *outArray2d, size_t lengArr){
        if (lengArr!=12*12){
            throw "Emat:outArray2d size error!";
        }
        double lx = this->edgeLen.x;
        double ly = this->edgeLen.y;
        double lz = this->edgeLen.z;
        /*defination*/
        Eigen::Matrix4d K1;//静态 static ; Eigen::MatrixXd K1(4,4)
        Eigen::Matrix4d K2;//K1.dot(K2) 点乘； K1*K2 矩阵乘法
        Eigen::Matrix4d K3;//K1.transpose()转置
        /*__init__ */
        K1<< 2,-2,1,-1,
            -2,2,-1,1,
            1,-1,2,-2,
            -1, 1,-2,2;
        K2<< 2,1,-2,-1,
            1,2,-1,-2,
            -2,-1,2,1,
            -1,-2,1,2;
        K3<< 2,1,-2,-1,
            -2,-1,2,1,
            1,2,-1,-2,
            -1,-2,1,2;
        Eigen::Matrix4d Exx;
        Eigen::Matrix4d Eyy;
        Eigen::Matrix4d Ezz;
        Exx = lx*ly*lz/6.0*(K1/(ly*ly)+ K2/(lz*lz));
        Eyy = lx*ly*lz/6.0*(K1/(lz*lz)+ K2/(lx*lx));
        Ezz = lx*ly*lz/6.0*(K1/(lx*lx)+ K2/(ly*ly));

        Eigen::Matrix4d Exy;
        Eigen::Matrix4d Ezx;
        Eigen::Matrix4d Eyz;
        Exy  = -lz/6.0*K3;
        Ezx  = -ly/6.0*K3;
        Eyz  = -lx/6.0*K3;
        Eigen::Matrix<double,12,12> outArr;
        outArr <<Exx,Exy,Ezx.transpose(),
                Exy.transpose(),Eyy, Eyz,
                Ezx,Eyz.transpose(),Ezz;
        for (int cow =0; cow<=12-1; cow++){
            for (int col =0; col<=12-1; col++){
                outArray2d[cow*12+col] = outArr(cow,col);
            }
        }
    }
    void hexEdgeElem::Fmat(double *outArray2d, size_t lengArr){
        if (lengArr!=12*12){
            throw "Fmat:outArray2d size error!";
        }
        Eigen::Matrix<double,4,4> Fpp;
        Eigen::Matrix<double,4,4> Mat0 = Eigen::Matrix4d::Zero();
        Fpp<<4,2,2,1,
            2,4,1,2,
            2,1,4,2,
            1,2,2,4;
        Fpp =(8.0/36.0*this->detJ()*Fpp);
        Eigen::Matrix<double,12,12> outArr;
        outArr <<Fpp,Mat0,Mat0,
                Mat0,Fpp,Mat0,
                Mat0,Mat0,Fpp;
        for (int cow =0; cow<=12-1; cow++){
            for (int col =0; col<=12-1; col++){
                outArray2d[cow*12+col] = outArr(cow,col);
            }
        }
    }//end func

    /*===========================================
    class system===================================
    =============================================*/
    hexSystem::hexSystem(){        
        this->destory_flag[0]=false;
        this->destory_flag[1]=false;
        this->destory_flag[2]=false;
        };
    hexSystem::~hexSystem(){
        // std::cout<<"~hexSystem called "<< this->destory_flag[0]<<" address: "<<this->destory_flag<<std::endl;
        if (this->destory_flag[0]){
            delete[] this->nodesPtr;
            delete[] this->edgesPtr;
            delete[] this->elemsPtr;
            delete[] this->processedEdgeID;
            this->destory_flag[0] = false;
        }
        if (this->destory_flag[1]){
            delete[] this->triplet_rows;
            delete[] this->triplet_cols;
            delete[] this->triplet_elems;
            delete[] this->rhs_elems;
            delete[] this->Es_elems;
            delete this->sparseMatrixPtr;
            this->destory_flag[1] = false;
        }
        if (this->destory_flag[2]){
            this->callMPI_finalize();
            this->destory_flag[2] =false;
        }
    };
    hexSystem::hexSystem(double *xCoord, size_t xCoordLen,
            double *yCoord, size_t yCoordLen,
            double *zCoord, size_t zCoordLen,
            double *sourceLoc , size_t locLen,
            double sourceI =1.0,
            double sourceArea =1.0,
            double sourceFreq =1.0,
            double airSigma =1e-6,
            double groundSigma =1e-2){
        this->sourceLoc = Node(sourceLoc[0],sourceLoc[1], sourceLoc[2]);
        this->sourceI = sourceI;
        this->sourceArea = sourceArea;
        this->sourceFreq = sourceFreq;
        this->airSigma = airSigma;
        this->groundSigma = groundSigma;
        
        this->xCoord = xCoord;
        this->yCoord = yCoord;
        this->zCoord = zCoord;
        this->xCoordLen = xCoordLen;
        this->yCoordLen = yCoordLen;
        this->zCoordLen = zCoordLen;

        this->genElems();
        this->destory_flag[1]=false;
        this->destory_flag[2]=false;
        }
    void hexSystem::genElems(){
        this->destory_flag[0]=true;
        this->nodesNum = this->xCoordLen*this->yCoordLen*this->zCoordLen;
        this->elemsNum = (this->xCoordLen-1)*(this->yCoordLen-1)*(this->zCoordLen-1);
        this->edgesNum = (this->xCoordLen-1)*this->yCoordLen*this->zCoordLen \
                        +(this->yCoordLen-1)*this->xCoordLen*this->zCoordLen  \
                        +(this->zCoordLen-1)*this->xCoordLen*this->yCoordLen;
        this->nodesPtr = new Node[this->nodesNum];
        this->edgesPtr = new Edge[this->edgesNum];
        this->elemsPtr = new hexEdgeElem[this->elemsNum];
        
        /*生成节点=========================================
        ===================================================*/
        size_t nodeIdCount = 0;
        for(size_t idz =0; idz<=this->zCoordLen-1; idz++){
            for(size_t idy =0; idy<=this->yCoordLen-1; idy++){
                for(size_t idx =0; idx<=this->xCoordLen-1; idx++){
                    this->nodesPtr[nodeIdCount] = Node(this->xCoord[idx],
                                                    this->yCoord[idy],
                                                    this->zCoord[idz]);
                    this->nodesPtr[nodeIdCount].id = nodeIdCount;
                    nodeIdCount++;
                }
            }
        }//生成节点
        /*生成棱边=========================================
        ===================================================*/
        size_t edgeIdCount = 0;
        size_t idNodeStart = 0;
        size_t idNodeEnd = 0;
        size_t z_layerNodeNum = (this->xCoordLen*this->yCoordLen);
        size_t y_lineNodeNum = this->xCoordLen;
        /*判断棱边是否为边界, if true processedEdgeID = -1 */
        this->processedEdgeID = new int[this->edgesNum]{0}; //int engough,pow(2,32)-1 =2147483647
        this->reduced_EdgeIdcount = 0;//初始化

        //生成棱边x方向
        for(size_t idz =0; idz<=this->zCoordLen-1; idz++){
            for(size_t idy =0; idy<=this->yCoordLen-1; idy++){
                for(size_t idx =0; idx<=this->xCoordLen-1-1; idx++){//x方向棱边比节点少1
                    idNodeStart = idz*z_layerNodeNum +idy*y_lineNodeNum +idx;
                    idNodeEnd = idz*z_layerNodeNum +idy*y_lineNodeNum +(idx+1);
                    this->edgesPtr[edgeIdCount] = Edge(this->nodesPtr[idNodeStart],
                                                    this->nodesPtr[idNodeEnd]);//传入引用
                    this->edgesPtr[edgeIdCount].id = edgeIdCount;
                    
                    /*判断棱边是否为边界, if true processedEdgeID = -1 */
                    if(idy==0 or idy==this->yCoordLen-1 or idz ==0 or idz ==this->zCoordLen-1){
                        this->processedEdgeID[edgeIdCount] = -1;// isBoundary__Ep=0
                    }else{
                        this->processedEdgeID[edgeIdCount] = this->reduced_EdgeIdcount;//记录中有效的场
                        this->reduced_EdgeIdcount++;
                    }//endif_boundary
                    edgeIdCount++;
                }//endfor_idx
            }//endfor_idy
        }//endfor_idz //生成棱边x方向
        //生成棱边y方向
        size_t shiftYID = edgeIdCount;
        for(size_t idz =0; idz<=this->zCoordLen-1; idz++){
            for(size_t idy =0; idy<=this->yCoordLen-1-1; idy++){
                for(size_t idx =0; idx<=this->xCoordLen-1; idx++){//y方向棱边比节点少1
                    idNodeStart = idz*z_layerNodeNum +idy*y_lineNodeNum +idx;//每个单元的基准点
                    idNodeEnd = idz*z_layerNodeNum +(idy+1)*y_lineNodeNum +idx;
                    this->edgesPtr[edgeIdCount] = Edge(this->nodesPtr[idNodeStart],
                                                    this->nodesPtr[idNodeEnd]);//传入引用
                    this->edgesPtr[edgeIdCount].id = edgeIdCount;
                    
                    /*判断棱边是否为边界, if true processedEdgeID = -1 */
                    if(idx==0 or idx==this->xCoordLen-1 or idz ==0 or idz ==this->zCoordLen-1){
                        this->processedEdgeID[edgeIdCount] = -1;// isBoundary__Ep=0
                    }else{
                        this->processedEdgeID[edgeIdCount] = this->reduced_EdgeIdcount;//记录中有效的场
                        this->reduced_EdgeIdcount++;
                    }//endif_boundary
                    edgeIdCount++;
                }//endfor_idx
            }//endfor_idy
        }//endfor_idz //生成棱边x方向
        //生成棱边z方向
        size_t shiftZID = edgeIdCount;
        for(size_t idz =0; idz<=this->zCoordLen-1-1; idz++){
            for(size_t idy =0; idy<=this->yCoordLen-1; idy++){
                for(size_t idx =0; idx<=this->xCoordLen-1; idx++){//z方向棱边比节点少1
                    idNodeStart = idz*z_layerNodeNum +idy*y_lineNodeNum +idx;//每个单元的基准点
                    idNodeEnd = (idz+1)*z_layerNodeNum +idy*y_lineNodeNum +idx;
                    this->edgesPtr[edgeIdCount] = Edge(this->nodesPtr[idNodeStart],
                                                    this->nodesPtr[idNodeEnd]);//传入引用
                    this->edgesPtr[edgeIdCount].id = edgeIdCount;
                    
                    /*判断棱边是否为边界, if true processedEdgeID = -1 */
                    if(idx==0 or idx==this->xCoordLen-1 or idy ==0 or idy ==this->yCoordLen-1){
                        this->processedEdgeID[edgeIdCount] = -1;// isBoundary__Ep=0
                    }else{
                        this->processedEdgeID[edgeIdCount] = this->reduced_EdgeIdcount;//记录中有效的场
                        this->reduced_EdgeIdcount++;
                    }//endif_boundary
                    edgeIdCount++;
                }//endfor_idx
            }//endfor_idy
        }//endfor_idz //生成棱边z方向
        /*dimention reduce---the system*/
        this->rhs_size = this->reduced_EdgeIdcount;

        /*生成单元=========================================
        ===================================================*/
        size_t elemIdCount =0;
        size_t edgesID[12] ={0};
        size_t layerEdgeNum_X = (this->xCoordLen-1)*this->yCoordLen;
        size_t layerEdgeNum_Y = this->xCoordLen*(this->yCoordLen-1);
        size_t layerEdgeNum_Z = this->xCoordLen*this->yCoordLen;

        size_t lineEdgeNum_X = (this->xCoordLen-1);
        size_t lineEdgeNum_Y = this->xCoordLen;
        size_t lineEdgeNum_Z = this->xCoordLen;
        for(size_t idz =0; idz<=this->zCoordLen-1-1; idz++){
            for(size_t idy =0; idy<=this->yCoordLen-1-1; idy++){
                for(size_t idx =0; idx<=this->xCoordLen-1-1; idx++){//三方向单元比节点少1
                    /*计算出12个棱边的编号*//*x direction*/
                    edgesID[0] = idz*layerEdgeNum_X     +idy*lineEdgeNum_X      +idx;
                    edgesID[1] = idz*layerEdgeNum_X     +(idy+1)*lineEdgeNum_X  +idx;
                    edgesID[2] = (idz+1)*layerEdgeNum_X +idy*lineEdgeNum_X      +idx;
                    edgesID[3] = (idz+1)*layerEdgeNum_X +(idy+1)*lineEdgeNum_X  +idx;
                    /*y direction*/
                    edgesID[4] = shiftYID+ idz*layerEdgeNum_Y +idy*lineEdgeNum_Y +idx;
                    edgesID[5] = shiftYID+ (idz+1)*layerEdgeNum_Y +idy*lineEdgeNum_Y +idx;
                    edgesID[6] = shiftYID+ idz*layerEdgeNum_Y +idy*lineEdgeNum_Y +(idx+1);
                    edgesID[7] = shiftYID+ (idz+1)*layerEdgeNum_Y +idy*lineEdgeNum_Y +(idx+1);
                    /*z direction*/
                    edgesID[8]  = shiftZID+ idz*layerEdgeNum_Z +idy*lineEdgeNum_Z +idx;
                    edgesID[9]  = shiftZID+ idz*layerEdgeNum_Z +idy*lineEdgeNum_Z +(idx+1);
                    edgesID[10] = shiftZID+ idz*layerEdgeNum_Z +(idy+1)*lineEdgeNum_Z +idx;
                    edgesID[11] = shiftZID+ idz*layerEdgeNum_Z +(idy+1)*lineEdgeNum_Z +(idx+1);

                    this->elemsPtr[elemIdCount] = vectorFEM::hexEdgeElem(
                        this->edgesPtr[edgesID[0]],this->edgesPtr[edgesID[1]],
                        this->edgesPtr[edgesID[2]],this->edgesPtr[edgesID[3]],
                        this->edgesPtr[edgesID[4]],this->edgesPtr[edgesID[5]],
                        this->edgesPtr[edgesID[6]],this->edgesPtr[edgesID[7]],
                        this->edgesPtr[edgesID[8]],this->edgesPtr[edgesID[9]],
                        this->edgesPtr[edgesID[10]],this->edgesPtr[edgesID[11]]
                    );//input reference
                    this->elemsPtr[elemIdCount].id = elemIdCount;
                    //初始化电导率_空气地面分界面——z=0.
                    if (this->elemsPtr[elemIdCount].center.z <0.0){
                        this->elemsPtr[elemIdCount].sigma = this->airSigma;
                    }else{
                        this->elemsPtr[elemIdCount].sigma = this->groundSigma;
                    };
                    elemIdCount++;
                }//endfor
            }//endfor
        }//endfor
    }
    void hexSystem::assignSigma(double newSigma,
                     double xmin, double xmax,
                      double ymin, double ymax,
                      double zmin, double zmax){
        size_t id_range[3][2];
        id_range[0][0] = this->coord_in_id(xmin, this->xCoord, this->xCoordLen);
        id_range[0][1] = this->coord_in_id(xmax-(1e-9), this->xCoord, this->xCoordLen);
        //右边开区间减去一个小数
        id_range[1][0] = this->coord_in_id(ymin, this->yCoord, this->yCoordLen);
        id_range[1][1] = this->coord_in_id(ymax-(1e-9), this->yCoord, this->yCoordLen);

        id_range[2][0] = this->coord_in_id(zmin, this->zCoord, this->zCoordLen);
        id_range[2][1] = this->coord_in_id(zmax-(1e-9), this->zCoord, this->zCoordLen);
        size_t elemID;
        size_t elemCount=0;
        for(size_t idz = id_range[2][0]; idz<=id_range[2][1]; idz++){
            for(size_t idy = id_range[1][0]; idy<=id_range[1][1]; idy++){
                for(size_t idx = id_range[0][0]; idx<=id_range[0][1]; idx++){
                    elemID = idz*(this->xCoordLen-1)*(this->yCoordLen-1)    \
                                +idy*(this->xCoordLen-1)+idx;
                    this->elemsPtr[elemID].sigma = newSigma;
                    elemCount++;
                }//endfor
            }//endfor
        }//endfor
        std::cout<<"assigned sigma = "<<newSigma<<" for "<< elemCount<<" elements in:"<<std::endl;
        std::cout<<"    xZone: ["<<this->xCoord[id_range[0][0]]<<","<<this->xCoord[id_range[0][1]+1]<<"]"<<std::endl;
        std::cout<<"    yZone: ["<<this->yCoord[id_range[1][0]]<<","<<this->yCoord[id_range[1][1]+1]<<"]"<<std::endl;
        std::cout<<"    zZone: ["<<this->zCoord[id_range[2][0]]<<","<<this->zCoord[id_range[2][1]+1]<<"]"<<std::endl;   
        }
    void hexSystem::clac_system_matrix_VMD(){/*调用 essembleSysMat_and_Rhs_inElem()*/
        /*计算系统矩阵以及右端项，处理边界条件*/
        if (this->destory_flag[1]){//如果为true，第二次调用，重新来
            delete[] this->triplet_rows;
            delete[] this->triplet_cols;
            delete[] this->triplet_elems;
            delete[] this->rhs_elems;
            delete[] this->Es_elems;
            delete this->sparseMatrixPtr;
            this->destory_flag[1]=false;//可以不要这句
        }
        double sourceLoc[3] = {this->sourceLoc.x, this->sourceLoc.y, this->sourceLoc.z};
        size_t sourceLen = sizeof(sourceLoc)/sizeof(sourceLoc[0]);
        double targetLoc[3];
        COMPLEX128_t out_Ep[3];
        double edgeLen;     //计算棱边方向向量
        Edge* edgeTempPtr;
        /*evaluate the source term and___ deal with boundary condition*/
        for (size_t idEdge =0;idEdge<=this->edgesNum-1;idEdge++){
            /*if this edge is at boundary */
            if(this->processedEdgeID[idEdge]==-1){
                this->edgesPtr[idEdge].Ep = 0.0;
                continue;
            }//endif——boundary Condition
            edgeTempPtr = &(this->edgesPtr[idEdge]);
            edgeLen = this->edgesPtr[idEdge].len();
            targetLoc[0] = 0.5*(edgeTempPtr[0].nodeStart[0].x +edgeTempPtr[0].nodeEnd[0].x);
            targetLoc[1] = 0.5*(edgeTempPtr[0].nodeStart[0].y +edgeTempPtr[0].nodeEnd[0].y);
            targetLoc[2] = 0.5*(edgeTempPtr[0].nodeStart[0].z +edgeTempPtr[0].nodeEnd[0].z);
            elecField_VMD_dirZ(sourceLoc, sourceLen,
                        targetLoc, 3,
                        out_Ep, 3,
                        this->airSigma, this->sourceI,
                        this->sourceArea, this->sourceFreq);
            this->edgesPtr[idEdge].Ep = out_Ep[0]/edgeLen*(edgeTempPtr[0].nodeEnd[0].x      \
                                                            -edgeTempPtr[0].nodeStart[0].x) \
                                        +out_Ep[1]/edgeLen*(edgeTempPtr[0].nodeEnd[0].y     \
                                                            -edgeTempPtr[0].nodeStart[0].y) \
                                        +out_Ep[2]/edgeLen*(edgeTempPtr[0].nodeEnd[0].z     \
                                                            -edgeTempPtr[0].nodeStart[0].z);
        }//endfor /* value of Ep_Norm(法向_只有一个值) on each edge*/;
        /*generate .systemMat and .systemB*/
        //预先分配大小，同时矩阵分配内存，每行33个非0元素(加速方案)
        this->sparseMatrixPtr = new Eigen::SparseMatrix<COMPLEX128_t, Eigen::RowMajor>(this->rhs_size, this->rhs_size);
        this->sparseMatrixPtr->resize(this->rhs_size, this->rhs_size);
        this->sparseMatrixPtr->reserve(Eigen::VectorXi::Constant(this->rhs_size, 33));//预分配。
        this->rhs_elems = new COMPLEX128_t[this->rhs_size]{0.0};
        this->Es_elems  = new COMPLEX128_t[this->rhs_size]{0.0};
        /*组装稀疏矩阵*/

        for(size_t idElem =0; idElem<=this->elemsNum-1; idElem++){
            this->essembleSysMat_and_Rhs_inElem(idElem);
        }
        /*压缩，只保留上三角*/
        this->sparseMatrixPtr->makeCompressed();//压缩矩阵
        this->upperSparseMatrix = this->sparseMatrixPtr->triangularView<Eigen::Upper>();//取上半，带对角线
        /*上半边的矩阵赋值给3元组*/
        this->triplet_rows = new size_t[this->upperSparseMatrix.nonZeros()];
        this->triplet_cols = new size_t[this->upperSparseMatrix.nonZeros()];
        this->triplet_elems = new COMPLEX128_t[this->upperSparseMatrix.nonZeros()];
        this->destory_flag[1] = true;//destory triplet_rows,triplet_cols,triplet_elems,rhs_elems,Es_elems

        size_t idCount = 0;
        for (size_t k = 0; k < (size_t) this->upperSparseMatrix.outerSize(); ++k)
        {
            // lineCount =0;
            for (Eigen::SparseMatrix<COMPLEX128_t,Eigen::RowMajor>::InnerIterator it(this->upperSparseMatrix, k); it; ++it)
            {
                this->triplet_rows[idCount] = it.row();
                this->triplet_cols[idCount] = it.col();
                this->triplet_elems[idCount] = it.value();
                idCount++;
            }//endfor_it
        };//endfor_k
    }
    size_t hexSystem::return_NNZofMatrix(){
        return (size_t) this->sparseMatrixPtr->nonZeros();
    }
    size_t hexSystem::return_NNZofUpperMat(){
        return (size_t) this->upperSparseMatrix.nonZeros();
    }
    void hexSystem::essembleSysMat_and_Rhs_inElem(size_t elemID){
        /*组装的子矩阵和右端项*/
        //each cow 33 non-zero term
        double omega = 2*M_PI*this->sourceFreq;
        double mu0 = 4*M_PI*(1e-7);
        double mu = mu0*this->elemsPtr[elemID].mur;
        double elemKePtr[12][12];   //cpp 数组，行优先
        double elemMePtr[12][12];   //cpp 数组，行优先
        this->elemsPtr[elemID].Emat((double*)elemKePtr, 144); // 计算刚度矩阵,强制类型转化为一维
        this->elemsPtr[elemID].Fmat((double*)elemMePtr, 144); //  

        int edgesID_In_global[12];
        int edgesID_In_matrix[12];//不能是size_t 因为有-1
        COMPLEX128_t edge_normEp[12];
        /*extract the edgeID
        提取棱边信息*/
        for(int idEdge =0; idEdge<=12-1; idEdge++){
            //extract 棱边全局id
            edgesID_In_global[idEdge] = this->elemsPtr[elemID].edgesPtr[idEdge]->id;
            /*在矩阵和rhs中的id;____ maybe equal to -1: boundary edge*/
            edgesID_In_matrix[idEdge] = this->processedEdgeID[edgesID_In_global[idEdge]];
            edge_normEp[idEdge] = this->edgesPtr[edgesID_In_global[idEdge]].Ep;
        }//endfor

        /*fill the rhs term of the system
        填充右端项*/
        COMPLEX128_t matrixDot_value = 0.0;
        for(int idEdge =0; idEdge<=12-1; idEdge++){
            if (edgesID_In_matrix[idEdge]!=-1){//not boundary, this term will be in rhs
                matrixDot_value =0.0;
                for (int idx =0;idx<=11;idx++){
                    matrixDot_value+=(elemMePtr[idEdge][idx]*edge_normEp[idx]);
                }//endfor
                this->rhs_elems[edgesID_In_matrix[idEdge]]+=( \
                    -1.0i*omega*mu0*(this->elemsPtr[elemID].sigma-this->airSigma) \
                    *matrixDot_value);
            }//endif
        }//endfor

        /*fill the system matrix term of the system 填充矩阵项目*/
        COMPLEX128_t addTerm =0.0;
        for(int idEdge_m =0; idEdge_m<=11; idEdge_m++){
            for(int idEdge_v =idEdge_m; idEdge_v<=11; idEdge_v++){//这里变上三角可以减少一半的循环
                
                if (edgesID_In_matrix[idEdge_m]!=-1 and edgesID_In_matrix[idEdge_v]!=-1){
                    //not boundary, this term will be in rhs
                    addTerm = (elemKePtr[idEdge_m][idEdge_v]+1.0i*elemMePtr[idEdge_m][idEdge_v]*omega*mu*this->elemsPtr[elemID].sigma);

                    this->sparseMatrixPtr->coeffRef(edgesID_In_matrix[idEdge_m],
                                            edgesID_In_matrix[idEdge_v]) += addTerm;   
                    if(idEdge_v!=idEdge_m){//对称的另外一半, 增量相同
                        this->sparseMatrixPtr->coeffRef(edgesID_In_matrix[idEdge_v],
                                            edgesID_In_matrix[idEdge_m]) +=addTerm;
                    }//endif
                }//endif
            }//endfor_idEdge_v
        }//endfor_idEdge_m
    }
    void hexSystem::assignEs(COMPLEX128_t *inArray1d, size_t arrLength){
        for(size_t ide = 0; ide<=arrLength-1; ide++){
            this->Es_elems[ide] = inArray1d[ide];
        }//endfor_ide
    }//可能不需要，因为mumps直接保存在Rhs中;

    void hexSystem::solveEs_MUMPS(){
        this->destory_flag[2]=false;
    }
    void hexSystem::distributeEs(){
        for(size_t idEdge=0; idEdge<=this->edgesNum-1;idEdge++ ){
            if(this->processedEdgeID[idEdge]!=-1){
                this->edgesPtr[idEdge].Es_norm = this->Es_elems[this->processedEdgeID[idEdge]];
            }else{
                this->edgesPtr[idEdge].Es_norm = 0.0;
            }//endif
        }//endfor_idEdge
    }
    size_t hexSystem::returnElemID_Coordin(double *inLocPtr, size_t locLen){/*
        输入全局坐标, 二分法返回其所在单元id, return size_t elemID*/
        size_t xid, yid, zid;//二分法
        xid = this->coord_in_id(inLocPtr[0], this->xCoord, this->xCoordLen);
        yid = this->coord_in_id(inLocPtr[1], this->yCoord, this->xCoordLen);
        zid = this->coord_in_id(inLocPtr[2], this->zCoord, this->xCoordLen);
        /*算出elemID*/
        return (size_t)(zid*(this->xCoordLen-1)*(this->yCoordLen-1) \
                        +yid*(this->xCoordLen-1) +xid);
    }
    void hexSystem::getField_Ep(double *inLocPtr, size_t locLen,
                    COMPLEX128_t *outField,size_t outPtrLen){
        double sourceLoc[3] = {this->sourceLoc.x, this->sourceLoc.y, this->sourceLoc.z};
        elecField_VMD_dirZ(sourceLoc, 3,
                        inLocPtr, locLen,
                        outField, outPtrLen,
                        this->airSigma, this->sourceI,
                        this->sourceArea, this->sourceFreq);
    }
    void hexSystem::getField_Hp(double *inLocPtr, size_t locLen,
                    COMPLEX128_t *outField,size_t outPtrLen){
                                /*算出elemID*/
        double sourceLoc[3] = {this->sourceLoc.x, this->sourceLoc.y, this->sourceLoc.z};
        magField_VMD_dirZ(sourceLoc, 3,
                        inLocPtr, locLen,
                        outField, outPtrLen,
                        this->airSigma, this->sourceI,
                        this->sourceArea, this->sourceFreq);
    }
    void hexSystem::getField_Es(double *inLocPtr, size_t locLen,
                    COMPLEX128_t *outField,size_t outPtrLen){
        /*算出elemID*/
        size_t elemID = this->returnElemID_Coordin(inLocPtr,locLen);

        double naturalCoord[3];
        this->elemsPtr[elemID].naturalCoordOf(inLocPtr, naturalCoord);
        double Ni_value[12][3];
        this->elemsPtr[elemID].baseFun(naturalCoord, (double*)Ni_value);
        COMPLEX128_t E_orH_NormField_inEdge;
        for(size_t idx =0;idx<outPtrLen;idx++){
            outField[idx] =0.0;
        }//初始化
        for (int idEdge =0; idEdge<=11; idEdge++){
            E_orH_NormField_inEdge = this->elemsPtr[elemID].edgesPtr[idEdge]->Es_norm;//secdonary field
            outField[0]+=Ni_value[idEdge][0]*E_orH_NormField_inEdge;
            outField[1]+=Ni_value[idEdge][1]*E_orH_NormField_inEdge;
            outField[2]+=Ni_value[idEdge][2]*E_orH_NormField_inEdge;
        }//endfor
                    }
    void hexSystem::getField_Hs(double *inLocPtr, size_t locLen,
                    COMPLEX128_t *outField,size_t outPtrLen){
            /*算出elemID*/
        size_t elemID = this->returnElemID_Coordin(inLocPtr,locLen);
        
        double naturalCoord[3];
        this->elemsPtr[elemID].naturalCoordOf(inLocPtr, naturalCoord);
        double pi = 3.141592653589793;
        double omega = 2*pi*this->sourceFreq;
        double mu0 = 4*pi*1e-7;
        double mu = mu0*this->elemsPtr[elemID].mur;
        double Ni_value[12][3];
        this->elemsPtr[elemID].baseFun_Curl(naturalCoord, (double*)Ni_value);//curl for H_field
        COMPLEX128_t E_orH_NormField_inEdge; 
        for(size_t idx =0;idx<outPtrLen;idx++){
            outField[idx] =0.0;
        }//初始化
        for (int idEdge =0; idEdge<=11; idEdge++){
            E_orH_NormField_inEdge = this->elemsPtr[elemID].edgesPtr[idEdge]->Es_norm;
            outField[0]+=Ni_value[idEdge][0]*E_orH_NormField_inEdge;
            outField[1]+=Ni_value[idEdge][1]*E_orH_NormField_inEdge;
            outField[2]+=Ni_value[idEdge][2]*E_orH_NormField_inEdge;
        }//endfor
        outField[0]= outField[0]/(-1i*omega*mu);
        outField[1]=outField[1]/(-1i*omega*mu);
        outField[2]=outField[2]/(-1i*omega*mu);
        }
    
    void hexSystem::gaussGreenIntgral_Hs(size_t elemID, /*场值会加在outFieldPtr上，不是覆盖*/
                             double *targetLocPtr, size_t locLen,
                             COMPLEX128_t *outFieldPtr, size_t outLen){
        // size_t ptNum = 2;//最好是3点
        // double xpt[2] = {-1.0/sqrt(3.0), 1.0/sqrt(3.0)};
        // double wpt[2] = {1.0, 1.0};
        double xpt[3] = {-sqrt(3.0/5.0), 0.0, sqrt(3.0/5.0)};
        double wpt[3] = {5.0/9.0, 8.0/9.0, 5.0/9.0};        
        size_t len_int = sizeof(xpt)/sizeof(xpt[0]);

        hexEdgeElem *elemPtr = &(this->elemsPtr[elemID]);
        double deltaSigma = elemPtr[0].sigma-this->airSigma;
        double globalCoord[3];
        COMPLEX128_t Ep_intCoord[3];
        COMPLEX128_t Es_intCoord[3];
        COMPLEX128_t JpAndJs[3];
        COMPLEX128_t greenTensor[3][3];
        COMPLEX128_t addIntHs[3]={0.0,0.0,0.0};
        double detJ = elemPtr[0].detJ();// dx*dy*dz/8
        for (size_t idx =0; idx<len_int; idx++){
            for (size_t idy =0; idy<len_int; idy++){
                for (size_t idz =0; idz<len_int; idz++){
                    globalCoord[0] = elemPtr[0].center.x+0.5*xpt[idx]*elemPtr[0].edgeLen.x;
                    globalCoord[1] = elemPtr[0].center.y+0.5*xpt[idy]*elemPtr[0].edgeLen.y;
                    globalCoord[2] = elemPtr[0].center.z+0.5*xpt[idz]*elemPtr[0].edgeLen.z;
                    this->getField_Ep(globalCoord,3,Ep_intCoord,3);
                    this->getField_Es(globalCoord,3,Es_intCoord,3);
                    // 如果地下场是共轭的，那么算出来的就应该实部变号

                    JpAndJs[0] = deltaSigma*(Ep_intCoord[0]+Es_intCoord[0]);
                    JpAndJs[1] = deltaSigma*(Ep_intCoord[1]+Es_intCoord[1]);
                    JpAndJs[2] = deltaSigma*(Ep_intCoord[2]+Es_intCoord[2]);
                    
                    greenTensorH(globalCoord, 3,
                                targetLocPtr, locLen,
                                (COMPLEX128_t*)greenTensor, 9,
                                this->airSigma, this->sourceFreq);
                    addIntHs[0] += wpt[idx]*wpt[idy]*wpt[idz]*(greenTensor[0][0]*JpAndJs[0] \
                                                                +greenTensor[0][1]*JpAndJs[1] \
                                                                +greenTensor[0][2]*JpAndJs[2]);
                    addIntHs[1] += wpt[idx]*wpt[idy]*wpt[idz]*(greenTensor[1][0]*JpAndJs[0] \
                                                                +greenTensor[1][1]*JpAndJs[1] \
                                                                +greenTensor[1][2]*JpAndJs[2]);

                    addIntHs[2] += wpt[idx]*wpt[idy]*wpt[idz]*(greenTensor[2][0]*JpAndJs[0] \
                                                                +greenTensor[2][1]*JpAndJs[1] \
                                                                +greenTensor[2][2]*JpAndJs[2]);   
                }//endfor_
            }//endfor_
        }//endfor_
        
        outFieldPtr[0] += addIntHs[0]*detJ;
        outFieldPtr[1] += addIntHs[1]*detJ;
        outFieldPtr[2] += addIntHs[2]*detJ;
                             }//直接使用2点高斯积分算了，最好3点，计算量极大
    void hexSystem::getHsField_greenIntgral(double *inTargetLoc, size_t locLen,
                    COMPLEX128_t *outField, size_t outPtrLen,
                    double xIntRange_min, double xIntRange_max,
                    double yIntRange_min, double yIntRange_max,
                    double zIntRange_min, double zIntRange_max){
        size_t id_range[3][2];
        id_range[0][0] = this->coord_in_id(xIntRange_min, this->xCoord, this->xCoordLen);
        id_range[0][1] = this->coord_in_id(xIntRange_max-(1e-8), this->xCoord, this->xCoordLen);

        id_range[1][0] = this->coord_in_id(yIntRange_min, this->yCoord, this->yCoordLen);
        id_range[1][1] = this->coord_in_id(yIntRange_max-(1e-8), this->yCoord, this->yCoordLen);

        id_range[2][0] = this->coord_in_id(zIntRange_min, this->zCoord, this->zCoordLen);
        id_range[2][1] = this->coord_in_id(zIntRange_max-(1e-8), this->zCoord, this->zCoordLen);
        // std::cout<<"    integral xZone: ("<<this->xCoord[id_range[0][0]]<<","<<this->xCoord[id_range[0][1]+1]<<")"<<std::endl;
        // std::cout<<"    integral yZone: ("<<this->yCoord[id_range[1][0]]<<","<<this->yCoord[id_range[1][1]+1]<<")"<<std::endl;
        // std::cout<<"    integral zZone: ("<<this->zCoord[id_range[2][0]]<<","<<this->zCoord[id_range[2][1]+1]<<")"<<std::endl;
        size_t elemID;
        for(size_t idz = id_range[2][0]; idz<=id_range[2][1]; idz++){
            for(size_t idy = id_range[1][0]; idy<=id_range[1][1]; idy++){
                for(size_t idx = id_range[0][0]; idx<=id_range[0][1]; idx++){
                    elemID = idz*(this->xCoordLen-1)*(this->yCoordLen-1)    \
                                +idy*(this->xCoordLen-1)+idx;
                    this->gaussGreenIntgral_Hs(elemID,
                                inTargetLoc, locLen,
                                outField, outPtrLen); 
                }//endfor
            }//endfor
        }//endfor
    }
    size_t hexSystem::coord_in_id(double target_coord, double * coords, size_t coords_len){
        /*算出targetCoord 在 coordsLen 长度的数组中处于那一个区间的, 返回区间(size_t)id
        也就是返回输入节点左边第一个节点的位置
        x 属于 [id0, id0+1)
        例如坐标xCoord = {0,1,2,3,4}, 
        inLoc = 3.1, out=3;
        inLoc = 3.0, out=3;
        inLoc= inLoc=2.9 out =2*/
        size_t xid, tempID,startID,endID;//二分法
        startID = 0;
        endID = coords_len-1;
        while(endID-startID!=1){//false锁定区间了
            tempID = (startID+endID)>>1;//向右移位1,等价于 floor((startID-endID)/2)
            if (coords[tempID]>target_coord){//大于：在左边
                endID = tempID;
            }else{//小于等于，在右边
                startID = tempID;
            }//endif
        }//endwhile
        xid = startID;
        return xid;
    }
    void hexSystem::callMPI_finalize(){
        std::cout<<"finished! MPI has been finalized!"<<std::endl;
    }

}//end namespace

