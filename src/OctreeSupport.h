#ifndef OctreeSupport_h
#define OctreeSupport_h
#include "base.h"
#include "spdlog/spdlog.h"//日志库
#include "spdlog/sinks/basic_file_sink.h"//文件日志
#include <stdlib.h>//库函数itoa
#include <stdio.h> //fopen函数
#include <cstdint>//use type uint32_t
#include <iomanip>
#include <iostream>
#include <complex>
#include <vector>
#include <cmath>
#include <math.h>
#include <chrono>//计时
#include <list>
#include <array>
#include <functional> // std::function
#include "include/eigen3/Eigen/Dense"//Eigen库
#include "include/eigen3/Eigen/Core"
#include "include/eigen3/Eigen/Geometry"
#include "include/eigen3/Eigen/Sparse"
#define EIGEN_USE_MKL_ALL //Eigen 使用intel mkl 计算
#define EIGEN_VECTORIZE_SSE4_2 //Eigen 矢量化
#include "include/libmorton/morton.h"
#include "greenFuncField.h"
#include "greenTensor.h"
#include "include/libSolverMUMPS/solverMUMPS.cpp"
#include "include/libSolverMUMPS/MUMPSEigen3.h"
#include "inversion.hpp"
typedef std::complex<double> COMPLEX128_t;
#define GLOBAL_LOGGER_JINTAI "global_logger"//定义全局日志的名字

#ifndef FaceIndex
#define FaceIndex
enum FaceIndex{LEFT=0, RIGHT, FRONT, BACK, BOTTOM, TOP}; // 0, 1, 2, 3, 4, 5
//neighBorFaceID 表示邻居面的编号
static const int neighBorFaceID[6] = {RIGHT, LEFT, BACK, FRONT, TOP, BOTTOM};
#endif FaceIndex

#define withOrder true
#define withoutOrder false
#define ISBOUND -1


//edgeStartIndex[i]表示第i条边的起点索引, 8个顶点按照zorder索引顺序，0代表000，7代表111
#define buildTest true
static const int edgeStartIndex[12] = {0,2,4,6, 0,4,1,5, 0,1,2,3}; 
static const int edgeEndIndex[12]   = {1,3,5,7, 2,6,3,7, 4,5,6,7};
//faceStartIndex[i]表示第i个面的起点索引, 索引的对象是12条OUTEREDGE,还需要找到其中点
static const int faceEdgeStartIndex[12] = {8,10,4,5, 0,2,8,9, 4,6,0,1};
static const int faceEdgeEndIndex[12] =   {9,11,6,7, 1,3,10,11, 5,7,2,3};
//faceEdgeIndex[i]表示第i个面上的的边索引, 索引的对象是12条faceEdge
static const int faceEdgeIndex[12] = {6,8, 7,9, 0,10, 1,11, 2,4, 3,5};
static const int faceEdgeNeighborIndex[12] = {7,9, 6,8, 1,11, 0,10, 3,5, 2,4};
//faceCenterIndex[i]表示第FaceIndex个面的中心点索引, 索引的对象是单元的八个顶点
static const int faceCenterIndex[12] = {0,6, 1,7, 0,5, 2,7, 0,3, 4,7};
//子节点在父节点棱边的索引, 索引的对象是12条棱边
static const int childEdgeIndex[8][12] = {
    { 0,28,24,48,  8,36,32,50, 16,44,40,52},
    { 1,29,25,49, 32,50,12,38, 44,18,52,42},
    {28, 2,48,26,  9,37,33,51, 40,52,20,46},
    {29, 3,49,27, 33,51,13,39, 52,42,46,22},
    {24,48, 4,30, 36,10,50,34, 17,45,41,53},
    {25,49, 5,31, 50,34,38,14, 45,19,53,43},
    {48,26,30, 6, 37,11,51,35, 41,53,21,47},
    {49,27,31, 7, 51,35,39,15, 53,43,47,23}};
static double matA_arr2d[16]= {
    2,1,-2,-1,
    1,2,-1,-2,
    -2,-1,2,1,
    -1,-2,1,2};
static double matB_arr2d[16]= {
    2,-2,1,-1,
    -2,2,-1,1,
    1,-1,2,-2,
    -1, 1,-2,2};
static double matC_arr2d[16]= {
    -2,2,-1,1,
    -1,1,-2,2,
    2,-2,1,-1,
    1,-1,2,-2
};//这个矩阵不是对称的！！！，存储顺序很重要
static double matM_arr2d[12*12]= {
    4,2,2,1, 0,0,0,0, 0,0,0,0,
    2,4,1,2, 0,0,0,0, 0,0,0,0,
    2,1,4,2, 0,0,0,0, 0,0,0,0,
    1,2,2,4, 0,0,0,0, 0,0,0,0,
    0,0,0,0, 4,2,2,1, 0,0,0,0,
    0,0,0,0, 2,4,1,2, 0,0,0,0,
    0,0,0,0, 2,1,4,2, 0,0,0,0,
    0,0,0,0, 1,2,2,4, 0,0,0,0,
    0,0,0,0, 0,0,0,0, 4,2,2,1,
    0,0,0,0, 0,0,0,0, 2,4,1,2,
    0,0,0,0, 0,0,0,0, 2,1,4,2,
    0,0,0,0, 0,0,0,0, 1,2,2,4,
    };//这个矩阵是对称的，无所谓存储顺序

static const int transFlag[12][2]={
    {BOTTOM,FRONT},{BOTTOM,BACK},{FRONT,TOP},{BACK,TOP},
    {LEFT, BOTTOM},{LEFT, TOP},{BOTTOM, RIGHT},{TOP, RIGHT},
    {FRONT, LEFT},{FRONT,RIGHT},{LEFT,BACK},{RIGHT,BACK}
};//记载了12条外棱边各自相关的面
static const int cellBorEdge[12][2]={
    {1,2},{0,3},{0,3},{1,2},
    {5,6},{4,7},{4,7},{5,6},
    {9,10},{8,11},{8,11},{9,10}
};//记载了12条外棱边各自相关的面具有棱边时，应该建立联系的另外的外棱边
static const int addEdgeOfEi[12][2]={
    {2,0},{2,1},{0,3},{1,3},
    {6,4},{6,5},{4,7},{5,7},
    {10,8},{10,9},{8,11},{9,11}
};//记载了12条外棱边各自相关的面具有棱边时，应该建立联系的另外的增加的棱边



void prinfMortonCode(const uint64_t xyzCode, const uint64_t &depth, bool isXYZ){
    //depth是当前单元深度,xyzCode是当前单元的morton编码
    printf("0b");
    if (isXYZ) {
        for (uint64_t i=depth; i>=1; i--){
            printf("%zd%zd%zd", (xyzCode>>(3*i-1))&0b1,(xyzCode>>(3*i-2))&0b1,(xyzCode>>(3*i-3))&0b1);
            if(i>1) printf(",");
        }
    }else{
        for (uint64_t i=depth; i>=1; i--){
            printf("%zd", (xyzCode>>(i-1))&0b1);
        }
    }//endIF
    printf("\n");
}
uint64_t neighborMortonCode(uint64_t xyzCode, const uint64_t &depth){
    //depth是当前单元深度,xyzCode是当前单元的morton编码
    //返回非同胞的邻居xcode
    if (depth<1) return xyzCode;//深度0没有同胞，直接返回原来的值
    uint64_t shift=1;//寻找非同胞;因此至少为1
    uint64_t xBit = xyzCode & 0b1; //xcode最低位
    uint64_t neighborCode = xyzCode^0b1; //xcode的邻居,最低位取反(这个就是同胞)
    for(uint64_t idx=depth-1; idx>0; idx--){//从最低位开始一直取反直到相异位取反后返回
        if (((xyzCode>>shift) & 0b01) ^ xBit) {
            neighborCode ^=(0b01<<shift);//相异位取反，然后返回
            return neighborCode;
        }else{//当前位不相异
            neighborCode ^=(0b01<<shift);//当前深度位取反，继续遍历下一位
            shift++;
        }//endIF
    }//endFor
    //遍历完全部深度(depth==1),还没找到相异位,返回原来的xscode,注意检测
    return xyzCode;
}
/// @brief 返回6个相邻单元的morton编码，前三个为同胞xyz，后三个为邻居xyz
/// @param currentCode 
/// @param depth 
/// @param assignedCodetrs 
/// @param inOrder 为true时，返回的6个相邻单元按顺序排列{LEFT=0, RIGHT, FRONT, BACK, BOTTOM, TOP}
void assignNeighborMortonCode(const uint64_t &currentCode, const uint64_t &depth, uint64_t* assignedCodetrs, bool inOrder){   //赋值相同深度的6个相邻单元assignedCodetrs（x同胞，y同胞，z同胞，x邻居，y邻居，z邻居）
//如果返回值等于输入值，说明没有邻居，在单元边缘
    uint64_t xCode, yCode, zCode;
    char string[64]={0};
    if (depth <1){
        assignedCodetrs[0] = 0b0; //x方向邻居的父节点编码(0-7)
        assignedCodetrs[1] = 0b0;
        assignedCodetrs[2] = 0b0;
    }else{
        assignedCodetrs[0] = currentCode ^ 0b1; //x方向邻居的父节点编码(0-7)
        assignedCodetrs[1] = currentCode ^ 0b10;
        assignedCodetrs[2] = currentCode ^ 0b100;
    }
    libmorton::m3D_d_magicbits(currentCode, xCode, yCode, zCode);
    assignedCodetrs[3] = libmorton::morton3D_64_encode(neighborMortonCode(xCode, depth), yCode, zCode); //x方向邻居的父节点编码(0-7)
    assignedCodetrs[4] = libmorton::morton3D_64_encode(xCode, neighborMortonCode(yCode, depth), zCode);
    assignedCodetrs[5] = libmorton::morton3D_64_encode(xCode, yCode, neighborMortonCode(zCode, depth));
    if (inOrder) {//如果需要排序, 就计算一下
        uint64_t temp;
        //把id0,id3 挪到id0,id1
        temp=assignedCodetrs[1];
        if (currentCode &0b1){//本单元在右边，同胞在左边，把邻居x移动到id1,id0不动
            assignedCodetrs[1]=assignedCodetrs[3];
            assignedCodetrs[3]=temp;
        }else{
            assignedCodetrs[1]=assignedCodetrs[0];
            assignedCodetrs[0]=assignedCodetrs[3];
            assignedCodetrs[3]=temp;
        }//endif x
        //id3,id4,挪到id2,id3
        temp=assignedCodetrs[2];
        if (currentCode &0b10){//本单元在右边，同胞在左边，把邻居y移动到id3,id2不动
            assignedCodetrs[2]=assignedCodetrs[3];
            assignedCodetrs[3]=assignedCodetrs[4];
        }else{
            assignedCodetrs[2]=assignedCodetrs[4];
        }//endif y
        //id4,id5,挪到id4,id5
        if(currentCode &0b100){//本单元在右边，同胞在左边，把邻居z移动到id5,id4不动
            assignedCodetrs[4]=temp;
        }else{
            assignedCodetrs[4]=assignedCodetrs[5];
            assignedCodetrs[5]=temp;
        }//endif z
    }//endIF
}



double evalTimeInfoChrono(std::string jobName="job001", bool isPrintf=true){
    static std::vector<std::chrono::high_resolution_clock::time_point> start;
    static std::vector<std::string> jobNames;
    std::chrono::high_resolution_clock::time_point nowTime = std::chrono::high_resolution_clock::now();
    //寻找jobName,是否存在于其中
    auto it = std::find(jobNames.begin(), jobNames.end(), jobName);
    if (it == jobNames.end()) {//没有这个名字的任务，就添加进去，开始计时
        jobNames.push_back(jobName);
        start.push_back(nowTime);
    }else{//找到了,从列表删除这个jobNames
        int index = std::distance(jobNames.begin(), it);
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(nowTime - start[index]);
        start.erase(start.begin() + index);
        jobNames.erase(jobNames.begin() + index);
        if (isPrintf) {
            printf("%40s time cost: %6.3f s\n", jobName.c_str(), duration.count()/1e6);
            return duration.count()/1e6;
        }else{
            return duration.count()/1e6;
        }
    }//endIF
}

#endif