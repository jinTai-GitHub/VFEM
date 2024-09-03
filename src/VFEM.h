#ifndef Edge_H
#define Edge_H
#include "base.h"
#include <stdio.h>
#include <iostream>
#include <cmath>
#include <complex.h>    // Standard Library of Complex Numbers 
#include <Eigen/Dense>  // 线性代数库，编译参数：   -I /usr/include/eigen3 
#include <Eigen/Sparse>
#include "ElecMagField.h"
#include "greenTensor.h"
typedef std::complex<double> COMPLEX128_t;

namespace vectorFEM
{

    class Node
    {
    public:
        size_t id;
        double x;
        double y;
        double z;
        bool operator==(Node &other); // 检测两个点是不是靠近
        Node(double x, double y, double z);
        Node();
    };//end class

    class Edge
    {
    public:
        size_t id;
        Node *nodeStart;
        Node *nodeEnd;
        COMPLEX128_t Ep;      // 对应方向的场，因此只有一个数值就行
        COMPLEX128_t Es_norm; // 对应方向的场，因此只有一个数值就行
        Edge(Node &nodeStart, Node &nodeEnd);
        Edge();
        ~Edge();
        bool operator==(Edge &other); // 与其他同类是否相等
        double len();
        Node center();  // 返回中心点
        Node dirNorm(); // 返回棱边的方向向量
    };//end class

    class hexEdgeElem
    {
    public:
        size_t id;
        Node center;
        Node edgeLen;
        Edge *edgesPtr[12]; // 指针数组
        double sigma;
        double mur;
        hexEdgeElem();
        ~hexEdgeElem();
        // hexEdgeElem(Edge* edges[12]);//要求输入为12个edge指针的数组
        hexEdgeElem(Edge &edges0, Edge &edges1, Edge &edges2, Edge &edges3,
                    Edge &edges4, Edge &edges5, Edge &edges6, Edge &edges7,
                    Edge &edges8, Edge &edges9, Edge &edges10, Edge &edges11);
        // 指针
        void naturalCoordOf(double *inLocPtr, double *outLocNaturalPtr);
        void edgeNaturalCoord(size_t edgeID, double *outNaturalCoordPtr);
        void baseFun(double *location, double *outVecFunsPtr);
        void baseFun_Curl(double *locationPtr, double *outVecFunsPtr);

        double detJ();
        void Emat(double *outArray2d, size_t lengArr); // 12*12
        void Fmat(double *outArray2d, size_t lengArr);
        // 刚度矩阵因为要涉及到矩阵计算，用cython转化吧
    };//end class


    class hexSystem{
        public:
        double *xCoord;
        double *yCoord;
        double *zCoord;
        size_t xCoordLen;
        size_t yCoordLen;
        size_t zCoordLen;
        Node sourceLoc;
        double sourceI;
        double sourceArea;
        double sourceFreq;
        double airSigma;
        double groundSigma;
        bool destory_flag[3];

        Node *nodesPtr;
        Edge *edgesPtr;
        hexEdgeElem *elemsPtr;
        int *processedEdgeID;//record the edgeID exinclude boundary edge, size edgesNum
        size_t reduced_EdgeIdcount;// finally equal to: this->systemRhs_size
        size_t nodesNum;
        size_t edgesNum;
        size_t elemsNum;

        //不能使用eigen变量，cython中还需要定义eigen
        //应该直接定义三元组，然后函数中调用eigen
        size_t *triplet_rows;
        size_t *triplet_cols;
        COMPLEX128_t *triplet_elems;
        COMPLEX128_t *rhs_elems;
        COMPLEX128_t *Es_elems;
        size_t rhs_size;
        //不在cython中使用，很麻烦
        Eigen::SparseMatrix<COMPLEX128_t, Eigen::RowMajor> *sparseMatrixPtr;
        Eigen::SparseMatrix<COMPLEX128_t, Eigen::RowMajor> upperSparseMatrix;
    
        hexSystem();
        ~hexSystem();
        hexSystem(double *xCoord, size_t xCoordLen,
                double *yCoord, size_t yCoordLen,
                double *zCoord, size_t zCoordLen,
                double *sourceLoc , size_t locLen,
                double sourceI ,
                double sourceArea ,
                double sourceFreq ,
                double airSigma ,
                double groundSigma );//genElems
        void genElems();
        void assignSigma(double newSigma,
                        double xmin, double xmax,
                        double ymin, double ymax,
                        double zmin, double zmax);
        void clac_system_matrix_VMD();
        void essembleSysMat_and_Rhs_inElem(size_t elemID);
        size_t return_NNZofMatrix();
        size_t return_NNZofUpperMat();
        void getMatrix(size_t *out_rows, size_t *out_cols,
                        COMPLEX128_t *out_values, size_t UpperNonZeroNum);//out to python to MUMPS solver;
        void assignEs(COMPLEX128_t *inArray1d, size_t arrLength);//可能不需要，因为mumps直接保存在Rhs中;
        void solveEs_MUMPS();
        void distributeEs();
        size_t returnElemID_Coordin(double *inLocPtr, size_t locLen);
        void getField_Ep(double *inLocPtr, size_t locLen,
                        COMPLEX128_t *outField,size_t outPtrLen);
        void getField_Hp(double *inLocPtr, size_t locLen,
                        COMPLEX128_t *outField,size_t outPtrLen);
        void getField_Es(double *inLocPtr, size_t locLen,
                        COMPLEX128_t *outField,size_t outPtrLen);
        void getField_Hs(double *inLocPtr, size_t locLen,
                        COMPLEX128_t *outField,size_t outPtrLen);
        void gaussGreenIntgral_Hs(size_t elemID, //场值会加在outFieldPtr上，不是覆盖
                                double *targetLocPtr, size_t locLen,
                                COMPLEX128_t *outFieldPtr, size_t outLen);//直接使用2点高斯积分算了，最好3点，计算量极大
        void getHsField_greenIntgral(double *inTargetLoc, size_t locLen,
                        COMPLEX128_t *outField, size_t outPtrLen,
                        double xIntRange_min, double xIntRange_max,
                        double yIntRange_min, double yIntRange_max,
                        double zIntRange_min, double zIntRange_max);
        size_t coord_in_id(double target_coord, double * coords, size_t coords_len);
        void callMPI_finalize();
    };

}

#endif