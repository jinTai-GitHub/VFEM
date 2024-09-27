#include "solverMUMPS.h"
void MUMPS_slover(size_t* irnDataPtr, size_t* jcnDataPtr, COMPLEX128_t* sysValuePtr, size_t sysLen, COMPLEX128_t* rhsValuePtr,COMPLEX128_t* outPtr,size_t rhsLen, bool showInfoFlag){
/* When compiling with -DINTSIZE64, MUMPS_INT is 64-bit but MPI
   ilp64 versions may still require standard int for C interface. */
/* MUMPS_INT myid, ierr; */
    int myid, ierr;

    int error = 0;
    #if defined(MAIN_COMP)
    argv = &name;
    #endif
    int argc = NULL;
    char **argv = NULL;
    int mpiInit_ed = false;
    MPI_Initialized(&mpiInit_ed);//是否初始化//MPI不会随着c程序的终止而终止在MPI结束时调用finalized
    if (!mpiInit_ed) {//没初始化就初始化
        ierr = MPI_Init(&argc, &argv);
        if(showInfoFlag){std::cout<<"    initialize MPI"<<std::endl;}
    }
    ierr = MPI_Comm_rank(MPI_COMM_WORLD, &myid);
    MUMPS_INT n = rhsLen; 
    MUMPS_INT8 nnz = sysLen; //number no zero (elements)
    MUMPS_INT *irn = new MUMPS_INT[nnz];
    MUMPS_INT *jcn = new MUMPS_INT[nnz];
    ZMUMPS_COMPLEX *a = new ZMUMPS_COMPLEX[nnz];
    // bool showInfoFlag=false;
    if(showInfoFlag){
        std::cout<<"MUMPS solver_:"<<std::endl;
        std::cout<<"    Number no zero size:"<<nnz<<std::endl;
        std::cout<<"    rhs size:"<<n<<std::endl;
    }
    for (int i =0; i<nnz;i++){
        irn[i] = irnDataPtr[i]+1;
        jcn[i] = jcnDataPtr[i]+1;
        a[i].r = sysValuePtr[i].real();
        a[i].i = sysValuePtr[i].imag();
    }
    ZMUMPS_COMPLEX *rhs = new ZMUMPS_COMPLEX[n];
    for (int i =0; i<n;i++){
        rhs[i].r = rhsValuePtr[i].real();
        rhs[i].i = rhsValuePtr[i].imag();
    }

    clock_t start,end;//定义clock_t变量
    start = clock();
    /* Initialize a MUMPS instance. Use MPI_COMM_WORLD */
    ZMUMPS_STRUC_C id;
    id.comm_fortran=USE_COMM_WORLD;//5.1.4 Control of parallelism (COMM, PAR)
    id.par=1; id.sym=0; //sym=0 ,当作非对称矩阵算，暂时先这样 sym=2,对称的只输入一半
    id.job=JOB_INIT;
    zmumps_c(&id); //看起来这句话是执行，上面是输入参数，初始化实例，但是这时候只是初始化

    /* Define the problem on the host */
    if (myid == 0) {
        id.n = n; 
        id.nnz =nnz; 
        id.irn=irn; //指向同一块内存，不是值复制
        id.jcn=jcn;
        id.a = a;
        id.rhs = rhs;
    }

    /* No outputs */
    id.ICNTL(1)=-1; id.ICNTL(2)=-1; id.ICNTL(3)=-1; id.ICNTL(4)=0;
    // id.ICNTL(16) =1;
    /* Call the MUMPS package (analyse, factorization and solve). */

    id.ICNTL(28)=0; id.ICNTL(29) =2;
    id.ICNTL(16)=4;
    if (n >800000){
        strcpy(id.ooc_tmpdir, MUMPSTempDataFile);//字符串赋值，还挺麻烦233
        strcpy(id.ooc_prefix,"job_pyCall_");
        //rm -f /mnt/f/temp/mumps_data/job_pyCall_*
        id.ICNTL(22) = 1;//Out-of-core factorization and solve phases.
        id.ICNTL(32) = 1;//performs the forward elimination during the factorization (JOB=2).
        if(showInfoFlag){
            std::cout<<"    rhsSize>800,000, Out-of-core factorization and solve phases."<<std::endl;
            std::cout<<"    files in /mnt/f/temp/mumps_data/job_pyCall_*"<<std::endl;
        }
    }

    id.job=6;
    zmumps_c(&id);
    if (id.infog[0]<0) {
        printf(" (job 1, PROC %d) ERROR RETURN: \tINFOG(1)= %d\n\t\t\t\tINFOG(2)= %d\n",
            myid, id.infog[0], id.infog[1]);
        error = 1;
    }

    id.job=JOB_END;
    zmumps_c(&id);
    if (myid == 0) {
        if (!error) {
            if(showInfoFlag){printf("    The system has been solved\n");}
        } else {
        printf("    An error has occured, please check error code returned by MUMPS.\n");
        }
    }
    // ierr = MPI_Finalize();清楚MPI的所以状态并且之后任何MPI函数不可调用
    //把值赋值给rhs(到python的内存)
    for (int i =0; i<n;i++){
        outPtr[i] = COMPLEX128_t(rhs[i].r ,rhs[i].i);
    }
    end = clock();
    if(showInfoFlag){std::cout<<"    timeCost:"<<double(end-start)/CLOCKS_PER_SEC<<"s"<<std::endl;}
    delete[] irn;//不能用逗号delete[] a,b,c,d;!!!
    delete[] jcn;
    delete[] a;
    delete[] rhs;
    
}

int callMPI_Finalize(){
    int ierr =MPI_Finalize();
    return ierr;
}

void MUMPSEigen3(Eigen::Map<Eigen::SparseMatrix<COMPLEX128_t>> Amat, Eigen::Map<Eigen::VectorXcd> xdelta,Eigen::Map<Eigen::VectorXcd> ydelta,bool IsSymmetric, bool showInfoFlag){
    /* When compiling with -DINTSIZE64, MUMPS_INT is 64-bit but MPI
   ilp64 versions may still require standard int for C interface. */
    /* MUMPS_INT myid, ierr; */
    int myid, ierr;
    int error = 0;
    #if defined(MAIN_COMP)
    argv = &name;
    #endif
    int argc = NULL;
    char **argv = NULL;
    int mpiInit_ed = false;
    MPI_Initialized(&mpiInit_ed);//是否初始化//MPI不会随着c程序的终止而终止在MPI结束时调用finalized
    if (!mpiInit_ed) {//没初始化就初始化
        ierr = MPI_Init(&argc, &argv);
        if(showInfoFlag){std::cout<<"    initialize MPI"<<std::endl;}
    }
    ierr = MPI_Comm_rank(MPI_COMM_WORLD, &myid);
    MUMPS_INT n = ydelta.size();//方程组维度
    MUMPS_INT8 nnz = Amat.nonZeros(); //number no zero (elements)
    MUMPS_INT *irn = new MUMPS_INT[nnz]; //rols id
    MUMPS_INT *jcn = new MUMPS_INT[nnz]; //rows id
    ZMUMPS_COMPLEX *a = new ZMUMPS_COMPLEX[nnz]; //elemValues
    // bool showInfoFlag=false;
    if(showInfoFlag){
        std::cout<<"MUMPS solver_Eigen3:"<<std::endl;
        std::cout<<"    Number no zero size:"<<nnz<<std::endl;
        std::cout<<"    rhs size:"<<n<<std::endl;
    }
    std::cout << __FILE__ << ", Line: " << __LINE__ << std::endl;
    getTriElemsInMUMPS(Eigen::Map<Eigen::SparseMatrix<COMPLEX128_t>>(Amat.rows(),Amat.cols(), Amat.nonZeros(), Amat.outerIndexPtr(), Amat.innerIndexPtr(), Amat.valuePtr()),    irn, jcn, a, nnz);
    std::cout << __FILE__ << ", Line: " << __LINE__ << std::endl;
    ZMUMPS_COMPLEX *rhs = new ZMUMPS_COMPLEX[n];
    for (int i =0; i<n;i++){
        rhs[i].r = ydelta[i].real();
        rhs[i].i = ydelta[i].imag();
    }
    clock_t start,end;//定义clock_t变量
    start = clock();//开始时间
    /* Initialize a MUMPS instance. Use MPI_COMM_WORLD */
    ZMUMPS_STRUC_C id;
    id.comm_fortran=USE_COMM_WORLD;//5.1.4 Control of parallelism (COMM, PAR)
    id.par=1; 
    if(IsSymmetric){
        id.sym=2; //sym=0 ,当作非对称矩阵算，暂时先这样 sym=2,对称的只输入一半
    }else{
        id.sym=0; //sym=0 ,当作非对称矩阵算，暂时先这样 sym=2,对称的只输入一半
    }
    id.job=JOB_INIT;
    std::cout << __FILE__ << ", Line: " << __LINE__ << std::endl;
    zmumps_c(&id); //看起来这句话是执行，上面是输入参数，初始化实例，但是这时候只是初始化
    /* Define the problem on the host */
    if (myid == 0) {
        id.n = n; 
        id.nnz =nnz; 
        id.irn=irn; //指向同一块内存，不是值复制
        id.jcn=jcn;
        id.a = a;
        id.rhs = rhs;
    }
    std::cout << __FILE__ << ", Line: " << __LINE__ << std::endl;
    /* No outputs */
    id.ICNTL(1)=-1; id.ICNTL(2)=-1; id.ICNTL(3)=-1; id.ICNTL(4)=0;
    // id.ICNTL(16) =1;
    /* Call the MUMPS package (analyse, factorization and solve). */
    id.ICNTL(28)=0; id.ICNTL(29) =2;
    id.ICNTL(16)=4;
    // if (n >800000){
    //     strcpy(id.ooc_tmpdir, MUMPSTempDataFile);//字符串赋值，还挺麻烦233
    //     strcpy(id.ooc_prefix,"job_pyCall_");
    //     //rm -f /mnt/f/temp/mumps_data/job_pyCall_*
    //     id.ICNTL(22) = 1;//Out-of-core factorization and solve phases.
    //     id.ICNTL(32) = 1;//performs the forward elimination during the factorization (JOB=2).
    //     if(showInfoFlag){
    //         std::cout<<"    rhsSize>800,000, Out-of-core factorization and solve phases."<<std::endl;
    //         std::cout<<"    files in /mnt/f/temp/mumps_data/job_pyCall_*"<<std::endl;
    //     }
    // }
    std::cout << __FILE__ << ", Line: " << __LINE__ << std::endl;
    id.job=6;
    zmumps_c(&id);
    if (id.infog[0]<0) {
        printf(" (job 1, PROC %d) ERROR RETURN: \tINFOG(1)= %d\n\t\t\t\tINFOG(2)= %d\n",
            myid, id.infog[0], id.infog[1]);
        error = 1;
    }

    id.job=JOB_END;
    zmumps_c(&id);
    if (myid == 0) {
        if (!error) {
            if(showInfoFlag){printf("    The system has been solved\n");}
        } else {
        printf("    An error has occured, please check error code returned by MUMPS.\n");
        }
    }
    // ierr = MPI_Finalize();清楚MPI的所以状态并且之后任何MPI函数不可调用
    //把值赋值给rhs(到python的内存)
    for (int i =0; i<n;i++){
        xdelta[i] = COMPLEX128_t(rhs[i].r ,rhs[i].i);
    }
    end = clock();
    if(showInfoFlag){std::cout<<"    timeCost:"<<double(end-start)/CLOCKS_PER_SEC<<"s"<<std::endl;}
    delete[] irn;//不能用逗号delete[] a,b,c,d;!!!
    delete[] jcn;
    delete[] a;
    delete[] rhs;
};/*endFunc*/

void getTriElemsInMUMPS(Eigen::Map<Eigen::SparseMatrix<COMPLEX128_t>> sparseMatrix,
                MUMPS_INT* triplet_rows, MUMPS_INT* triplet_cols, ZMUMPS_COMPLEX* triplet_elems,
                MUMPS_INT NonZerosLen){
    
    // const Eigen::SparseMatrix<COMPLEX128_t>::StorageIndex* outerIndexPtr = sparseMatrix.outerIndexPtr();
    // const Eigen::SparseMatrix<COMPLEX128_t>::StorageIndex* innerIndexPtr = sparseMatrix.innerIndexPtr();
    // const COMPLEX128_t* valuePtr = sparseMatrix.valuePtr();
    // for (size_t i = 0; i < NonZerosLen; ++i) {
    //     triplet_rows[i] =  (MUMPS_INT) outerIndexPtr[i]+1;
    //     triplet_cols[i] = (MUMPS_INT) innerIndexPtr[i]+1;
    //     triplet_elems[i].r = valuePtr[i].real();
    //     triplet_elems[i].i = valuePtr[i].imag();
    //     printf("    rn[%lld]:%d, cn[%lld]:%d,em[%lld].r:%f,em[%lld].i:%f\n",i, triplet_rows[i], i, triplet_cols[i], i, triplet_elems[i].r,i,triplet_elems[i].i);
    // }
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
            // printf("    rn[%lld]:%lld,cn[%lld]:%lld,em[%lld].r:%f,em[%lld].i:%f\n",idCount,it.row()+1,idCount,it.col()+1,idCount,triplet_elems[idCount].r,idCount,triplet_elems[idCount].i);
        }//endfor_it
    };//endfor_k
}/*endFunc*/