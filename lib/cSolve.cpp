#include <stdio.h>
#include "D:/intel/oneAPI/mpi/latest/include/mpi.h"
#include "D:/Programs/buildLibs/mumps/5.7.3/include/zmumps_c.h"
#include <time.h> /*sys/time.h 是linux的， time.h 是c99的*/
#include <D:/programs/miniconda3/lib/site-packages/pybind11/include/pybind11/numpy.h>
#include <D:/programs/miniconda3/lib/site-packages/pybind11/include/pybind11/pybind11.h> /*基于pybind11实现的python接口 */
#define JOB_INIT -1
#define JOB_END -2
#define USE_COMM_WORLD -987654//MPI自带的参数
#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
namespace py = pybind11;
#define ICNTL(I) icntl[(I)-1] /* macro s.t. indices match documentation */

int cSolve(py::array_t<size_t> irnData,
                    py::array_t<size_t> jcnData,
                    py::array_t<double> sysReal,
                    py::array_t<double> sysImag,
                    py::array_t<double> rhsReal,
                    py::array_t<double> rhsImag)
{
    py::buffer_info buf_irn = irnData.request(),
                    buf_jcn = jcnData.request(),
                    buf_sysReal = sysReal.request(),
                    buf_sysImag = sysImag.request(),
                    buf_rhsReal = rhsReal.request(),
                    buf_rhsImag = rhsImag.request();//获取array内存
    size_t *ptr_irn = static_cast<size_t *>(buf_irn.ptr);//获取指针
    size_t *ptr_jcn = static_cast<size_t *>(buf_jcn.ptr);
    double *ptr_sysReal = static_cast<double *>(buf_sysReal.ptr);
    double *ptr_sysImag = static_cast<double *>(buf_sysImag.ptr);
    double *ptr_rhsReal = static_cast<double *>(buf_rhsReal.ptr);
    double *ptr_rhsImag = static_cast<double *>(buf_rhsImag.ptr);

    //测试索引正常不
    // std::cout<<"ptr_irn[-1]"<<ptr_irn[irnData.size()-1]<<std::endl;
    // std::cout<<"ptr_jcn[-2]"<<ptr_jcn[irnData.size()-2]<<std::endl;
    // std::cout<<"ptr_rhsReal[-1]"<<ptr_rhsReal[rhsReal.size()-1]<<std::endl;
    // std::cout<<"ptr_rhsImag[-1]"<<ptr_rhsImag[rhsReal.size()-1]<<std::endl;
    // size_t A;
    // double B;
    // std::cout<<"sizeof(size_t): "<<sizeof(A)<<" Byte"<<std::endl;
    // std::cout<<"sizeof(double): "<<sizeof(B)<<" Byte"<<std::endl;

    MUMPS_INT n = rhsReal.size(); //方程组维度
    MUMPS_INT8 nnz = irnData.size(); //number no zero (elements)
    MUMPS_INT *irn = new MUMPS_INT[nnz];
    MUMPS_INT *jcn = new MUMPS_INT[nnz];
    ZMUMPS_COMPLEX *a = new ZMUMPS_COMPLEX[nnz];
    std::cout<<"MUMPS solver:"<<std::endl;
    std::cout<<"    Number no zero size:"<<nnz<<std::endl;
    for (int i =0; i<nnz;i++){
        irn[i] =ptr_irn[i]+1;
        jcn[i] =ptr_jcn[i]+1;
        a[i].r = ptr_sysReal[i];
        a[i].i = ptr_sysImag[i];
    }
    
    std::cout<<"    rhs size:"<<n<<std::endl;
    ZMUMPS_COMPLEX *rhs = new ZMUMPS_COMPLEX[n];
    for (int i =0; i<n;i++){
        rhs[i].r = ptr_rhsReal[i];
        rhs[i].i = ptr_rhsImag[i];
    }
    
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
        std::cout<<"    initialize MPI"<<std::endl;
    }
    ierr = MPI_Comm_rank(MPI_COMM_WORLD, &myid);

    /* Initialize a MUMPS instance. Use MPI_COMM_WORLD */
    ZMUMPS_STRUC_C id;
    id.comm_fortran=USE_COMM_WORLD;//5.1.4 Control of parallelism (COMM, PAR)
    id.par=1; id.sym=2;//sym=0 ,当作非对称矩阵算的，暂时先这样 sym=2,对称的只输入一半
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
    id.ICNTL(28)=2; id.ICNTL(29) =2;
    /* 记录时间 */
    // struct timeval t1,t2; // linux
    time_t start_time, end_time; // 全平台
    double timeuse;
    // gettimeofday(&t1,NULL);
    time(&start_time);
    id.ICNTL(16)=4;//并行核数量
    if (n >800000){
        strcpy(id.ooc_tmpdir,"F:/temp/mumps_data");//字符串赋值，还挺麻烦233
        strcpy(id.ooc_prefix,"job_pyCall_");
        //rm -f /mnt/f/temp/mumps_data/job_pyCall_*
        id.ICNTL(22) = 1;//Out-of-core factorization and solve phases.
        id.ICNTL(32) = 1;//performs the forward elimination during the factorization (JOB=2).
        std::cout<<"    rhsSize>800,000, Out-of-core factorization and solve phases."<<std::endl;
        std::cout<<"    files in F:/temp/mumps_data/job_pyCall_*"<<std::endl;
    }
    std::cout<<"    solving..."<<std::endl;
    id.job=6;
    zmumps_c(&id);
    if (id.infog[0]<0) {
        printf(" (job 1, PROC %d) ERROR RETURN: \tINFOG(1)= %d\n\t\t\t\tINFOG(2)= %d\n",
            myid, id.infog[0], id.infog[1]);
        error = 1;
    }
    // gettimeofday(&t2,NULL);//结束时间
    time(&end_time);
    // timeuse = (t2.tv_sec - t1.tv_sec) + (double)(t2.tv_usec - t1.tv_usec)/1000000.0;
    timeuse= difftime(end_time, start_time);
    std::cout<<"    timeCost = "<<timeuse<<"s"<<std::endl;//单位,秒//cpu时间很高,多线程？
    // std::cout<<"    timeCost = "<<timeuse<<"s"<<std::endl;//单位,秒//cpu时间很高,多线程？

    id.job=JOB_END;
    zmumps_c(&id);
    if (myid == 0) {
        if (!error) {
        printf("    The system has been solved in %f s.\n",timeuse );
        } else {
        printf("    An error has occured, please check error code returned by MUMPS.\n");
        }
    }
    // ierr = MPI_Finalize();清楚MPI的所以状态并且之后任何MPI函数不可调用
    //把值赋值给rhs(到python的内存)
    for (int i =0; i<n;i++){
        ptr_rhsReal[i] = rhs[i].r;
        ptr_rhsImag[i] = rhs[i].i;
    }
    delete[] irn,jcn,a,rhs;
    return 0;
}

int callMPI_Finalize(){
    int ierr =MPI_Finalize();
    return ierr;
}

PYBIND11_MODULE(cSolve, m) {
    m.doc() = "pybind11 example plugin";  //可选，说明这个模块是做什么的
    PYBIND11_NUMPY_DTYPE(ZMUMPS_COMPLEX, r, i);
    m.def("cSolve", &cSolve, "A function which solve system Ax=b and save x in b");
    m.def("callMPI_finalize", &callMPI_Finalize, "clear all status of MPI");
    // m.def("vectorized_func", py::vectorize(my_func));
}

// """生成.pyd文件
//mpiicpx --stdlib=c++11 -fexceptions -w --shared -Wall -O3 /Qiopenmp $(python -m pybind11 --includes) -ID:/Programs/Miniconda3/include -ID:\Programs\buildLibs/mumps\5.7.3\include -ID:\Programs\buildLibs/mumps\5.7.3\src -c cSolve.cpp -o cSolve.obj && mpiifort -lstdc++ cSolve.obj /dll -O3 -link_mpi -ilp64 /Qiopenmp -o cSolve.pyd D:/Programs/buildLibs/mumps/5.7.3/lib/*.lib D:/Programs/buildLibs/ParMETIS/lib/parmetis.lib D:/Programs/buildLibs/METIS/lib/metis.lib D:/Programs/buildLibs/GKlib/lib/GKlib.lib D:/Programs/Miniconda3/libs/python39.lib D:/Intel/oneAPI/mkl/latest/lib/mkl_scalapack_lp64.lib D:/Intel/oneAPI/mkl/latest/lib/mkl_blacs_intelmpi_lp64.lib D:/Intel/oneAPI/mkl/latest/lib/mkl_intel_lp64.lib D:/Intel/oneAPI/mkl/latest/lib/mkl_intel_thread.lib D:/Intel/oneAPI/mkl/latest/lib/mkl_core.lib && rm -r cSolve.lib && rm -r cSolve.exp && rm -r cSolve.obj
// """