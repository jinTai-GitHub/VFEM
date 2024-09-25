#ifndef MUMPSEIGEN3_H
#define MUMPSEIGEN3_H
#include <stdio.h>
#include <string.h>
#include "mpi.h"
#include "zmumps_c.h"
#include "Eigen/Dense"
#include "unsupported/Eigen/MatrixFunctions"
#include "Eigen/Core"
#include "Eigen/Sparse"
#include <complex>
#define matSize 1000
#define seed 1234
#define JOB_INIT -1
#define JOB_END -2
#define USE_COMM_WORLD -987654

#define EIGEN_USE_MKL_ALL //Eigen 使用intel mkl 计算
#define EIGEN_VECTORIZE_SSE4_2 //Eigen 矢量化

#ifndef COMPLEX128_t
typedef std::complex<double> COMPLEX128_t;
#endif
#define ICNTL(I) icntl[(I)-1] /* macro s.t. indices match documentation */

void getTriElemsInMUMPS(Eigen::Map<Eigen::SparseMatrix<COMPLEX128_t>> sparseMatrix,
                MUMPS_INT* triplet_rows, MUMPS_INT* triplet_cols, ZMUMPS_COMPLEX* triplet_elems,
                MUMPS_INT NonZerosLen){
    size_t idCount = 0;
    for (size_t k = 0; k < (size_t) sparseMatrix.outerSize(); ++k)
    {
        for (Eigen::Map<Eigen::SparseMatrix<COMPLEX128_t>>::InnerIterator it(sparseMatrix, k); it; ++it)
        {
            triplet_rows[idCount] = it.row()+1; //MUMPS 内核是fortran 下标plus1
            triplet_cols[idCount] = it.col()+1;
            triplet_elems[idCount].r = it.value().real();
            triplet_elems[idCount].i = it.value().imag();
            idCount++;
        }//endfor_it
    };//endfor_k
}/*endFunc*/

int callMPI_Finalize(){
    int ierr =MPI_Finalize();
    return ierr;
};

void MUMPSEigen3(Eigen::Map<Eigen::SparseMatrix<COMPLEX128_t>> Amat, Eigen::Map<Eigen::VectorXcd> xdelta,Eigen::Map<Eigen::VectorXcd> ydelta, const char* tempFilePath, bool showInfoFlag){
ZMUMPS_STRUC_C id;
int argc; char ** argv;
/* When compiling with -DINTSIZE64, MUMPS_INT is 64-bit but MPI
ilp64 versions normally still require standard int for C */
/* MUMPS_INT myid, ierr; */
int myid, ierr;

int error = 0;
#if defined(MAIN_COMP)
argv = &name;
#endif
int mpiInit_ed = false;
MPI_Initialized(&mpiInit_ed);//是否初始化//MPI不会随着c程序的终止而终止在MPI结束时调用finalized
if (!mpiInit_ed) {//没初始化就初始化
    ierr = MPI_Init(&argc, &argv);
}
ierr = MPI_Comm_rank(MPI_COMM_WORLD, &myid);
/* Define A and rhs */

MUMPS_INT n = ydelta.size();//方程组维度
MUMPS_INT8 nnz = Amat.nonZeros(); //number no zero (elements)
MUMPS_INT *irn = new MUMPS_INT[nnz]; //rols id
MUMPS_INT *jcn = new MUMPS_INT[nnz]; //rows id
ZMUMPS_COMPLEX *a = new ZMUMPS_COMPLEX[nnz]; //elemValues
ZMUMPS_COMPLEX *rhs = new ZMUMPS_COMPLEX[n];
// bool showInfoFlag=false;
getTriElemsInMUMPS(Eigen::Map<Eigen::SparseMatrix<COMPLEX128_t>>(Amat.rows(),Amat.cols(), Amat.nonZeros(), Amat.outerIndexPtr(), Amat.innerIndexPtr(), Amat.valuePtr()),    irn, jcn, a, nnz);
for (int i =0; i<n;i++){
    rhs[i].r = ydelta[i].real();
    rhs[i].i = ydelta[i].imag();
}

/* Initialize a MUMPS instance. Use MPI_COMM_WORLD */
id.comm_fortran=USE_COMM_WORLD;
id.par=1; id.sym=0;
id.job=JOB_INIT;
zmumps_c(&id);

/* Define the problem on the host */
if (myid == 0) {
id.n = n; id.nnz =nnz; id.irn=irn; id.jcn=jcn;
id.a = a; id.rhs = rhs;
}
#define ICNTL(I) icntl[(I)-1] /* macro s.t. indices match documentation */
/* No outputs */
id.ICNTL(1)=-1; id.ICNTL(2)=-1; id.ICNTL(3)=-1; id.ICNTL(4)=0;

id.ICNTL(28)= 0; //不知道为啥并行会导致崩溃 自动：0, 串行：1，并行：2
id.ICNTL(29)= 0; //并行时：0: automatic choice. 1: PT-SCOTCH is used to reorder the input matrix, if available. 2: ParMetis is used to reorder the input matrix, if available.
id.ICNTL(16)= 4; //多线程求解
// if (n >800000){
//     strcpy(id.ooc_tmpdir, tempFilePath);//字符串赋值，还挺麻烦233
//     strcpy(id.ooc_prefix,"job_pyCall_");
//     //rm -f /mnt/f/temp/mumps_data/job_pyCall_*
//     id.ICNTL(22) = 1;//Out-of-core factorization and solve phases.
//     id.ICNTL(32) = 1;//performs the forward elimination during the factorization (JOB=2).
//     if(showInfoFlag){
//         printf("    rhsSize>800,000, Out-of-core factorization and solve phases.");
//         printf("    files in %s/job_pyCall_*\n",tempFilePath);
//     }
// }
/* Call the MUMPS package (analyse, factorization and solve). */
id.job=6;
zmumps_c(&id);
if (id.infog[0]<0) {
printf(" (PROC %d) ERROR RETURN: \tINFOG(1)= %d\n\t\t\t\tINFOG(2)= %d\n",
    myid, id.infog[0], id.infog[1]);
error = 1;
}

/* Terminate instance. */
id.job=JOB_END;
zmumps_c(&id);
if (myid == 0) {
if (!error) {
    if (showInfoFlag){printf("    The system has been solved\n");}
} else {
    printf("An error has occured, please check error code returned by MUMPS.\n");
}
}
// ierr = MPI_Finalize();清楚MPI的所以状态并且之后任何MPI函数不可调用
//把值赋值给rhs(到python的内存)
for (int i =0; i<n;i++){
    xdelta[i] = COMPLEX128_t(rhs[i].r ,rhs[i].i);
}
delete[] irn;//不能用逗号delete[] a,b,c,d;!!!
delete[] jcn;
delete[] a;
delete[] rhs;
// ierr = MPI_Finalize();
}






#endif