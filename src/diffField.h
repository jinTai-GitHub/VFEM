#ifndef diffField_h
#define diffField_h
#include "Eigen/Dense"
#include "unsupported/Eigen/MatrixFunctions"
#include "Eigen/Core"
#include "Eigen/Sparse"
#include <vector>

/// @brief 生成一个差分矩阵D， 用于计算dataVec两两做差的结果：newData = D@dataVec
/// @param diffField 差分矩阵 
/// @param dataDim dataVec的维度,Nd
/// @param groupSize 每组数据的个数, Nd 中每组数据的个数，每组之间互相做差
void genDiffFieldMatrix(Eigen::SparseMatrix<double> &diffField, const int& dataDim, const int& groupSize){
    /*生成一个矩阵，将数据两两做差*/
    const int Ng = dataDim/groupSize;
    const int dimG = groupSize*(groupSize-1)/2;
    const int Ndiff = Ng*dimG;
    std::vector<Eigen::Triplet<double>> tripletList;
    diffField.resize(Ndiff, dataDim);
    tripletList.reserve(static_cast<size_t>(Ndiff) * 2);
    for(int i=0; i<Ng; i++){
        int bShift = i*dimG;/*每个组有多少行*/
        int dShift = i*groupSize;/*每个组数据起始行*/
        int b_curID = 0;
        for(int j=0; j<groupSize; j++){
            for(int k=j+1; k<groupSize; k++){
                tripletList.push_back(Eigen::Triplet<double>(bShift+b_curID, dShift+j, 1.0));
                tripletList.push_back(Eigen::Triplet<double>(bShift+b_curID, dShift+k, -1.0));
                b_curID++;
            }
        }
    }
    diffField.setFromTriplets(tripletList.begin(), tripletList.end());
    return;
}

inline Eigen::SparseMatrix<double> genDiffFieldMatrix(const int& dataDim, const int& groupSize){
    Eigen::SparseMatrix<double> diffField;
    genDiffFieldMatrix(diffField, dataDim, groupSize);
    return diffField;
}


#endif