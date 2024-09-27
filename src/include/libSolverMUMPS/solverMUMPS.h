#ifndef solverMUMPS_H
#define solverMUMPS_H
#include <stdio.h>
#include "D:/intel/oneAPI/mpi/latest/include/mpi.h"
#include "D:/Programs/buildLibs/mumps/5.7.3/include/zmumps_c.h"
#include "Eigen/Dense"//Eigen库,使用需要 -IE:\Documents\Auther_JintaiPhD\code\VFEM\src\include\eigen3
#include "unsupported/Eigen/MatrixFunctions"
#include "Eigen/Core"
#include "Eigen/Sparse"
#define JOB_INIT -1
#define JOB_END -2
#define USE_COMM_WORLD -987654//MPI自带的参数
#include <iostream>
#include <fstream> 
#include <sstream>
#include <string>
#include <complex>
#include <time.h>//引入头文件
#define EIGEN_USE_MKL_ALL //Eigen 使用intel mkl 计算
#define EIGEN_VECTORIZE_SSE4_2 //Eigen 矢量化

#ifndef COMPLEX128_t
typedef std::complex<double> COMPLEX128_t;
#endif
#define ICNTL(I) icntl[(I)-1] /* macro s.t. indices match documentation */

#ifndef MUMPSTempDataFile
#define MUMPSTempDataFile "F:/temp/mumps_data"
#endif

/// @brief 调用mumps求解复数稀疏矩阵与向量的解
/// @param irnDataPtr 矩阵三元组 i
/// @param jcnDataPtr 矩阵三元组 j
/// @param sysValuePtr 矩阵三元组 value
/// @param sysLen 矩阵大小
/// @param rhsValuePtr 右端项 rhsReal
/// @param rhsLen 右端项 rhs长度
/// @param outPtr 输出数组指针 
// / @param showInfoFlag =False(default) 是否cout计算信息
void MUMPS_slover(size_t* irnDataPtr, size_t* jcnDataPtr, COMPLEX128_t* sysValuePtr, size_t sysLen, COMPLEX128_t* rhsValuePtr,COMPLEX128_t* outPtr, size_t rhsLen,bool IsSymmetric, bool showInfoFlag=false);

/// @brief 求解 稀疏Amat*xdelta=ydelta, 使用map到原来的eigen3矩阵 实现超高速的赋值
/// @param Amat 稀疏矩阵 Eigen::Map< SparseMatrixType >::Map	(Index rows, Index cols, Index nnz,StorageIndex * 	outerIndexPtr,StorageIndex * 	innerIndexPtr,Scalar * 	valuePtr,StorageIndex * 	innerNonZerosPtr = 0 )	
/// @param xdelta Eigen::Map<VectorXcd> (&xdelta(0), size)
/// @param ydelta Eigen::Map<VectorXcd> (&xdelta(0), size)
/// @param showInfoFlag=false bool 输出信息
void MUMPSEigen3(Eigen::Map<Eigen::SparseMatrix<COMPLEX128_t>> Amat, Eigen::Map<Eigen::VectorXcd> xdelta, Eigen::Map<Eigen::VectorXcd> ydelta, bool showInfoFlag);

void getTriElemsInMUMPS(Eigen::Map<Eigen::SparseMatrix<COMPLEX128_t>> sparseMatrix,
                MUMPS_INT* triplet_rows, MUMPS_INT* triplet_cols, ZMUMPS_COMPLEX* triplet_elems,
                MUMPS_INT NonZerosLen);

int callMPI_Finalize();
#endif
/*生成.so文件 python 

mpiicc -lstdc++ -fPIC -shared -Wall -O3 $(python3 -m pybind11 --includes) -qopenmp -I/opt/MUMPS_5.4.1/examples -I/opt/MUMPS_5.4.1/include -I/opt/MUMPS_5.4.1/src  -I/opt/parmetis-4.0.3/include -c cSolve.cpp -o cSolve.o && mpiifort -lstdc++  cSolve.o -fPIC -shared -O3 -nofor-main -qopenmp -o cSolve.so -L/opt/MUMPS_5.4.1/lib  -lzmumps -lmumps_common -L/opt/parmetis-4.0.3/lib -lparmetis -lmetis -L/opt/MUMPS_5.4.1/PORD/lib/ -lpord  -L/opt/intel/oneapi/mkl/2022.0.2/lib/intel64 -lmkl_scalapack_lp64 -lmkl_blacs_intelmpi_lp64 -L/opt/intel/oneapi/mkl/2022.0.2/lib/intel64 -lmkl_intel_lp64 -lmkl_intel_thread -lmkl_core -L/opt/intel/oneapi/mkl/2022.0.2/lib/intel64 -lmkl_intel_lp64 -lmkl_intel_thread -lmkl_core -lpthread 

*/
/*生成.so文件 cpp 在linux终端中使用，vscode中没有激活source? 
一定要-c solverMUMPS.cpp
复制 sudo cp -r -i /home/jintai/proj/linearInv/module/solver/libSolverMUMPS/ /opt/Libs_jintai/



mpiicc -lstdc++ -fPIC -shared -Wall -O3 -qopenmp -I/usr/include/eigen3/ -I/opt/MUMPS_5.4.1/examples -I/opt/MUMPS_5.4.1/include -I/opt/MUMPS_5.4.1/src  -I/opt/parmetis-4.0.3/include -c solverMUMPS.cpp -o solverMUMPS.o && mpiifort -lstdc++  solverMUMPS.o -fPIC -shared -O3 -nofor-main -qopenmp -o libsolverMUMPS.so -L/opt/MUMPS_5.4.1/lib  -lzmumps -lmumps_common -L/opt/parmetis-4.0.3/lib -lparmetis -lmetis -L/opt/MUMPS_5.4.1/PORD/lib/ -lpord  -L/opt/intel/oneapi/mkl/2022.0.2/lib/intel64 -lmkl_scalapack_lp64 -lmkl_blacs_intelmpi_lp64 -L/opt/intel/oneapi/mkl/2022.0.2/lib/intel64 -lmkl_intel_lp64 -lmkl_intel_thread -lmkl_core -L/opt/intel/oneapi/mkl/2022.0.2/lib/intel64 -lmkl_intel_lp64 -lmkl_intel_thread -lmkl_core -lpthread 
*/
