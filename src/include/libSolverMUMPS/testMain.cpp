#include "MUMPSEigen3.h"
#include <iostream>
#include <cstdlib>// Header file needed to use rand && system("pause")

int main(){
// MUMPS_INT n = matSize;
// MUMPS_INT8 nnz = matSize*matSize;
// MUMPS_INT *irn = new MUMPS_INT[matSize*matSize];
// MUMPS_INT *jcn = new MUMPS_INT[matSize*matSize];
// ZMUMPS_COMPLEX *a =new ZMUMPS_COMPLEX[matSize*matSize];
// ZMUMPS_COMPLEX *rhs = new ZMUMPS_COMPLEX[matSize];
COMPLEX128_t* rhsData = new COMPLEX128_t[matSize]();
// for (int i=0; i<matSize; i++){
// for (int j=0; j<matSize; j++){
//     irn[i*matSize+j] = j+1;
//     jcn[i*matSize+j] = i+1;
//     a[i*matSize+j].r = (double)(rand()%100)/10.0;
//     a[i*matSize+j].i =(double)(rand()%100)/10.0;
// }
// rhs[i].r = (double)(rand()%100)/10.0;
// rhs[i].i = (double)(rand()%100)/10.0;
// rhsData[i] = {(double)(rand()%100)/10.0,(double)(rand()%100)/10.0};
// }



/* Call the MUMPS package (analyse, factorization and solve). */
Eigen::Matrix<COMPLEX128_t, Eigen::Dynamic, Eigen::Dynamic> denseMat = Eigen::MatrixXcd::Random(matSize,matSize);
Eigen::SparseMatrix<COMPLEX128_t> Amat;
Amat.resize(matSize,matSize);
Amat = denseMat.sparseView();
Eigen::Map<Eigen::SparseMatrix<COMPLEX128_t>>matMap(Amat.rows(),Amat.cols(), Amat.nonZeros(), Amat.outerIndexPtr(), Amat.innerIndexPtr(), Amat.valuePtr());
COMPLEX128_t* outData= new COMPLEX128_t[matSize]();
MUMPSEigen3(matMap,
        Eigen::Map<Eigen::VectorXcd>(outData,matSize),
        Eigen::Map<Eigen::VectorXcd>(rhsData,matSize),"F:/temp/mumps_data",true);
printf("Hello World!\n");
return 0;
}