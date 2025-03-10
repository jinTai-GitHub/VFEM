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
#include "spdlog/spdlog.h"//日志库
#include "spdlog/sinks/basic_file_sink.h"//文件日志
#include "spdlog/sinks/stdout_color_sinks.h"//color need 应该是指多进程多线程之类的

#define JOB_INIT -1
#define JOB_END -2
#define USE_COMM_WORLD -987654

#define EIGEN_USE_MKL_ALL //Eigen 使用intel mkl 计算
#define EIGEN_VECTORIZE_SSE4_2 //Eigen 矢量化

#ifndef COMPLEX128_t
typedef std::complex<double> COMPLEX128_t;
#endif
#define ICNTL(I) icntl[(I)-1] /* macro s.t. indices match documentation */

#ifndef MUMPSTempDataFile
#define MUMPSTempDataFile "F:/temp/mumps_data"
#endif

#ifndef PRINT_LINE_NUMBER()
#define PRINT_LINE_NUMBER() std::cout<<"    "<< __FILE__ << ", Line: " << __LINE__ << std::endl
#endif


class MUMPSEigenSolver{
    public:
        std::shared_ptr<spdlog::logger> _logger=nullptr;
        bool isInstance =false; //是否已经初始化了MUMPS实例
        int mpiInit_state = false;
        int myid, ierr, nprocs; //MPI进程号和总进程数
        int argc= NULL;
        char **argv= NULL;
        ZMUMPS_STRUC_C id;//mumps 实例
        MUMPS_INT n;//方程组维度
        MUMPS_INT8 nnz; //number no zero (elements)
        MUMPS_INT *irn= nullptr; //rols id
        MUMPS_INT *jcn= nullptr; //rows id
        ZMUMPS_COMPLEX *a= nullptr; //elemValues
        int isAnalysised = 0;
        int isFactorised = 0;
        std::vector<bool> isProvideRhs; //是否提供右端向量_host使用
        Eigen::SparseMatrix<COMPLEX128_t> sparseMatrix; //矩阵A
        MUMPSEigenSolver(){};
        MUMPSEigenSolver(MPI_Comm mpiComm, const bool &isSymmetric);
        MUMPSEigenSolver(const bool &isSymmetric);
        ~MUMPSEigenSolver();
        void initMPI();
        void mumpsInit(MPI_Comm mpiComm, const bool &isSymmetric);
        void mumpsEnd();
        void setMatrixA(Eigen::Map<Eigen::SparseMatrix<COMPLEX128_t>> sparseMatrix);
        void solve(Eigen::Map<Eigen::VectorXcd> xdelta, Eigen::Map<Eigen::VectorXcd> ydelta);
        void solve(Eigen::Map<Eigen::VectorXcd> ydelta_xsloved, bool isMPI);
        void solve_host(Eigen::Map<Eigen::VectorXcd> ydelta_xsloved);
        bool solve_hostMatrix(Eigen::Map<Eigen::MatrixXcd> rhsMat);
        void solve(Eigen::Map<Eigen::VectorXcd> ydelta_xsloved);
        void solve_local(); //host端输入rhs求解
        void analysisAndFactorization();
    private:
        void getTriElemsInMUMPS(Eigen::Map<Eigen::SparseMatrix<COMPLEX128_t>> sparseMatrix, MUMPS_INT* triplet_rows, MUMPS_INT* triplet_cols, ZMUMPS_COMPLEX* triplet_elems, MUMPS_INT NonZerosLen);
};

MUMPSEigenSolver::MUMPSEigenSolver(const bool &isSymmetric){
    this->initMPI();
    this->id.comm_fortran=USE_COMM_WORLD;//5.1.4 Control of parallelism (COMM, PAR)
    this->id.par=1; //par==1, host参与求解； par==0, host不参与求解
    if(isSymmetric){this->id.sym=2; //sym=0 ,当作非对称矩阵算，暂时先这样 sym=2,对称的只输入一半
    }else{this->id.sym=0; //sym=0 ,当作非对称矩阵算，暂时先这样 sym=2,对称的只输入一半
    }
    this->id.job=JOB_INIT;
    this->isInstance = true;
    zmumps_c(&this->id); //初始化前必须设置前面的三个参数
};

MUMPSEigenSolver::MUMPSEigenSolver(MPI_Comm mpiComm, const bool &isSymmetric){
    this->mumpsInit(mpiComm, isSymmetric);
};

MUMPSEigenSolver::~MUMPSEigenSolver(){
    if (this->irn != nullptr) {
        delete[] this->irn;
        delete[] this->jcn;
        delete[] this->a;
        this->id.irn = nullptr;
        this->id.jcn = nullptr;
        this->id.a = nullptr;
    }
    this->id.job=JOB_END;//结束
    zmumps_c(&this->id);
};

void MUMPSEigenSolver::mumpsInit(MPI_Comm mpiComm, const bool &isSymmetric){
    MPI_Comm_rank(mpiComm, &this->myid);//获取进程号
    MPI_Comm_size(mpiComm, &this->nprocs);//获取进程数
    //5.1.4 Control of parallelism (COMM, PAR)
    //set 3 component
    if (this->isInstance){
        this->id.job=JOB_END;//结束
        zmumps_c(&this->id);
        this->isInstance = false;
    }
    this->id.comm_fortran=MPI_Comm_c2f(mpiComm);
    this->id.par=1; //par==1, host参与求解； par==0, host不参与求解(大规模推荐)
    if(isSymmetric){this->id.sym=2; //sym=0 ,当作非对称矩阵算，暂时先这样 sym=2,对称的只输入一半
    }else{this->id.sym=0; //sym=0 ,当作非对称矩阵算，暂时先这样 sym=2,对称的只输入一半
    }
    this->id.job=JOB_INIT;
    this->isInstance = true;
    zmumps_c(&this->id); //初始化前必须设置前面的三个参数
}

inline void MUMPSEigenSolver::mumpsEnd()
{
    if (this->irn != nullptr) {
        delete[] this->irn;
        delete[] this->jcn;
        delete[] this->a;
        this->id.irn = nullptr;
        this->id.jcn = nullptr;
        this->id.a = nullptr;
    }
    this->id.job=JOB_END;//结束
    zmumps_c(&this->id);
}

void MUMPSEigenSolver::initMPI(){
    //是否初始化//MPI不会随着c程序的终止而终止在MPI结束时调用finalized
    MPI_Initialized(&this->mpiInit_state);//检查MPI是否已经初始化
    if (!this->mpiInit_state) {//没初始化就初始化
        this->ierr = MPI_Init(&this->argc, &this->argv);
    }
    this->ierr = MPI_Comm_rank(MPI_COMM_WORLD, &this->myid);//获取进程号
    MPI_Comm_size(MPI_COMM_WORLD, &this->nprocs);//获取进程数
};

void MUMPSEigenSolver::setMatrixA(Eigen::Map<Eigen::SparseMatrix<COMPLEX128_t>> sparseMatrix){
    //设置矩阵A
    if (this->myid == 0){
        this->n = sparseMatrix.rows();
        this->nnz = sparseMatrix.nonZeros();
        
        if (this->irn != nullptr) {
            delete[] this->irn;
            delete[] this->jcn;
            delete[] this->a;
            this->id.irn = nullptr;
            this->id.jcn = nullptr;
            this->id.a = nullptr;
        }
        this->irn = new MUMPS_INT[this->nnz];
        this->jcn = new MUMPS_INT[this->nnz];
        this->a = new ZMUMPS_COMPLEX[this->nnz];
        
        this->getTriElemsInMUMPS(Eigen::Map<Eigen::SparseMatrix<COMPLEX128_t>>(sparseMatrix.rows(), sparseMatrix.cols(), sparseMatrix.nonZeros(), sparseMatrix.outerIndexPtr(), sparseMatrix.innerIndexPtr(), sparseMatrix.valuePtr()), irn, jcn, a, nnz);
    }
    //Define the problem on the host
    //主线程定义参数
    if (this->myid == 0) {
        this->id.n = this->n; 
        this->id.nnz = this->nnz; 
        this->id.irn = this->irn; //指向同一块内存，不是值复制
        this->id.jcn = this->jcn;
        this->id.a = this->a;
    }
    /* No outputs */
    this->id.ICNTL(1)=-1; this->id.ICNTL(2)=-1; this->id.ICNTL(3)=-1; this->id.ICNTL(4)=0;
    this->id.ICNTL(5)=0; //(default)assembled format. input Matrix is assembled
    this->id.ICNTL(18)=0; //the input matrix is centralized on the host
    this->id.ICNTL(28)=2;//0:auto; 1:sequential computation; 2:parallel computation
    this->id.ICNTL(29)=2;//0:auto; 1:PT-SCOTCH; 2:ParMetis
    this->id.ICNTL(16)=0;//设置线程数量，默认是1，设置为0是自动设置
    if (this->n >800000 && this->myid==0){
        strcpy(this->id.ooc_tmpdir, MUMPSTempDataFile);//字符串赋值，还挺麻烦233
        strcpy(this->id.ooc_prefix,"job_pyCall_");
        //rm -f /mnt/f/temp/mumps_data/job_pyCall_*
        this->id.ICNTL(22) = 1;//Out-of-core factorization and solve phases.
        this->id.ICNTL(32) = 1;//performs the forward elimination during the factorization (JOB=2).
        std::cout<<"    rhsSize>800,000, Out-of-core factorization and solve phases."<<std::endl;
        std::cout<<"    files in /mnt/f/temp/mumps_data/job_pyCall_*"<<std::endl;
    }
    //矩阵分析job==1和矩阵分解==2
    //job4 =job1+job2
    this->id.job = 4;
    zmumps_c(&this->id);
    this->isAnalysised = true;
    this->isFactorised = true;
}
void MUMPSEigenSolver::solve(Eigen::Map<Eigen::VectorXcd> xdelta, Eigen::Map<Eigen::VectorXcd> ydelta) {
    if (!this->isAnalysised || !this->isFactorised) {
        printf("    MUMPS solver not initialized, please call initMPI() and setMatrixA() first.\n");
        return;
    }
    ZMUMPS_COMPLEX* rhs =new ZMUMPS_COMPLEX[this->n];
    for (int i=0;i<this->n;i++){
        rhs[i].r=ydelta[i].real();
        rhs[i].i=ydelta[i].imag();
    }
    if (this->myid == 0) {
        this->id.rhs = rhs;
    }
    this->id.job = 3;//solve and save to rhs
    zmumps_c(&this->id);
    int error = 0;
    if (this->id.infog[0]<0) {
        printf(" (job 1, PROC %d) ERROR RETURN: \tINFOG(1)= %d\n\t\t\t\tINFOG(2)= %d\n",
            this->myid, this->id.infog[0], this->id.infog[1]);
        error = 1;
    }
    if (this->myid == 0 && error) {
        printf("    An error has occured, please check error code returned by MUMPS.\n");
    }
    //solve and save to xdelta
    //MUMPS auto save to rhs
    Eigen::Map<Eigen::VectorXcd> xSolved((COMPLEX128_t*)rhs, this->n);
    xdelta = xSolved;
    delete[] rhs;   //    this->id.job = 4;
};

void MUMPSEigenSolver::getTriElemsInMUMPS(Eigen::Map<Eigen::SparseMatrix<COMPLEX128_t>> sparseMatrix, MUMPS_INT* triplet_rows, MUMPS_INT* triplet_cols, ZMUMPS_COMPLEX* triplet_elems, MUMPS_INT NonZerosLen){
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

void MUMPSEigenSolver::solve_host(Eigen::Map<Eigen::VectorXcd> ydelta_xsloved) {
    this->id.ICNTL(20) = 0; 
    this->id.ICNTL(21) = 0;
    if (!this->isAnalysised || !this->isFactorised) {
        printf("    MUMPS solver not initialized, please call initMPI() and setMatrixA() first.\n");
        return;
    }
    if (this->myid == 0) {
        this->id.nrhs = 1; //set nrhs
        this->id.lrhs = ydelta_xsloved.size();
        this->id.rhs = (ZMUMPS_COMPLEX*)ydelta_xsloved.data();
    }
    this->id.job = 3;//solve and save to rhs
    zmumps_c(&this->id);
    int error = 0;
    if (this->id.infog[0]<0) {
        if(this->_logger!=nullptr) {
            this->_logger->error(" (job {}, PROC {}) ERROR RETURN: INFOG(1)= {}, INFOG(2)= {}", this->id.job, this->myid, this->id.infog[0], this->id.infog[1]);
        }else{
            printf(" (job 3, PROC %d) ERROR RETURN: \tINFOG(1)= %d\n\t\t\t\tINFOG(2)= %d\n",
            this->myid, this->id.infog[0], this->id.infog[1]);
        }
        error = 1;
    }
    if (this->myid == 0 && error) {
        if(this->_logger!=nullptr) {
            this->_logger->error("    An error has occured, please check error code returned by MUMPS.");
        }else{
            printf("    An error has occured, please check error code returned by MUMPS.\n");
        }
    }
    assert(error==0 && "An error has occured, please check error code returned by MUMPS.");
    //MUMPS auto save to ydelta_xsloved
}

bool MUMPSEigenSolver::solve_hostMatrix(Eigen::Map<Eigen::MatrixXcd> rhsMat){
    this->id.ICNTL(20) = 0; 
    this->id.ICNTL(21) = 0;
    bool ifMeetError = false;
    if (!this->isAnalysised || !this->isFactorised) {
        if(this->_logger!=nullptr) {
            this->_logger->error("MUMPS solver not initialized, please call initMPI() and setMatrixA() first.");
        }else{
            printf("MUMPS solver not initialized, please call initMPI() and setMatrixA() first.\n");
        }
        ifMeetError = true;
        return ifMeetError;
    }

    if (this->myid == 0) {
        this->id.nrhs = rhsMat.cols(); //set nrhs
        this->id.lrhs = rhsMat.rows();
        this->id.rhs = (ZMUMPS_COMPLEX*)rhsMat.data();//对的，列优先排序，内存上每列数据是连续的。
    }

    this->id.job = 3;//solve and save to rhs
    zmumps_c(&this->id);
    if (this->id.infog[0]<0) {
        if(this->_logger!=nullptr) {
            this->_logger->error(" (job {}, PROC {}) ERROR RETURN: INFOG(1)= {}, INFOG(2)= {}", this->id.job, this->myid, this->id.infog[0], this->id.infog[1]);
            this->_logger->error("    An error has occured, please check error code returned by MUMPS.");
        }else{
            printf(" (job 3, PROC %d) ERROR RETURN: \tINFOG(1)= %d\n\t\t\t\tINFOG(2)= %d\n",
            this->myid, this->id.infog[0], this->id.infog[1]);
            printf("    An error has occured, please check error code returned by MUMPS.\n");
        }
        ifMeetError = true;
    }
    assert(ifMeetError==false);
    return ifMeetError;
}

inline void MUMPSEigenSolver::solve(Eigen::Map<Eigen::VectorXcd> ydelta_xsloved)
{
    this->solve_host(ydelta_xsloved);
}

void MUMPSEigenSolver::solve_local()
{
    this->id.ICNTL(20) = 0; 
    this->id.ICNTL(21) = 0;
    if (!this->isAnalysised || !this->isFactorised) {
        printf("    MUMPS solver not initialized, please call initMPI() and setMatrixA() first.\n");
        return;
    }
    this->id.job = 3;//solve and save to rhs
    zmumps_c(&this->id);
}

inline void MUMPSEigenSolver::solve(Eigen::Map<Eigen::VectorXcd> ydelta_xsloved, bool isMPI)
{
    this->id.ICNTL(20) = 0; 
    this->id.ICNTL(21) = 0;  
    int rank,size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    Eigen::MatrixXcd ydelta_xsloved_all(ydelta_xsloved.size(), size);
    MPI_Datatype complex_type;
    MPI_Type_contiguous(2, MPI_DOUBLE, &complex_type);
    MPI_Type_commit(&complex_type);
    if (rank == 0) {
        //recive data
        MPI_Gather(ydelta_xsloved.data(), ydelta_xsloved.size(), complex_type, ydelta_xsloved_all.data(), ydelta_xsloved.size(), complex_type, 0, MPI_COMM_WORLD);
    }else{
        //send data to host
        MPI_Gather(ydelta_xsloved.data(), ydelta_xsloved.size(), complex_type, NULL, ydelta_xsloved.size(), complex_type, 0, MPI_COMM_WORLD);
    }
    if (rank == 0) {
        this->id.nrhs = size; //set nrhs
        this->id.lrhs = ydelta_xsloved.size();
        this->id.rhs = (ZMUMPS_COMPLEX*)ydelta_xsloved_all.data();
    }
    this->id.job = 3;//solve and save to rhs
    zmumps_c(&this->id);
//发送数据出去
    MPI_Scatter(ydelta_xsloved_all.data(), ydelta_xsloved.size(), complex_type, ydelta_xsloved.data(), ydelta_xsloved.size(), complex_type, 0, MPI_COMM_WORLD);
    if (this->myid == 0 && this->id.infog[0]<0) {
        if(this->_logger!=nullptr) {
            this->_logger->error(" (job {}, PROC {}) ERROR RETURN: INFOG(1)= {}, INFOG(2)= {}", this->id.job, this->myid, this->id.infog[0], this->id.infog[1]);
            this->_logger->error("    An error has occured, please check error code returned by MUMPS.");
        }else{
            printf(" (job 3, PROC %d) ERROR RETURN: \tINFOG(1)= %d\n\t\t\t\tINFOG(2)= %d\n",
            this->myid, this->id.infog[0], this->id.infog[1]);
            printf("    An error has occured, please check error code returned by MUMPS.\n");
        }
        assert(this->id.infog[0]>=0);//求解成功才继续运行
    }
}
void MUMPSEigenSolver::analysisAndFactorization(){
    //Define the problem on the host
    //主线程定义参数
    if (this->myid == 0) {
        assert(this->sparseMatrix.rows() == this->sparseMatrix.cols()); //矩阵必须是方阵
        this->n = this->sparseMatrix.rows();
        this->nnz = this->sparseMatrix.nonZeros();
        if (this->irn != nullptr) {
            delete[] this->irn;
            delete[] this->jcn;
            delete[] this->a;
            this->id.irn = nullptr;
            this->id.jcn = nullptr;
            this->id.a = nullptr;
        }
        if(this->_logger != nullptr) this->_logger->trace("MUMPS solver init, nnz = {}, n = {}", this->nnz, this->n);
        this->irn = new MUMPS_INT[this->nnz];
        this->jcn = new MUMPS_INT[this->nnz];
        this->a = new ZMUMPS_COMPLEX[this->nnz];
        this->getTriElemsInMUMPS(Eigen::Map<Eigen::SparseMatrix<COMPLEX128_t>>(this->sparseMatrix.rows(), this->sparseMatrix.cols(), this->sparseMatrix.nonZeros(), this->sparseMatrix.outerIndexPtr(), this->sparseMatrix.innerIndexPtr(), this->sparseMatrix.valuePtr()), this->irn, this->jcn, this->a, this->nnz);
        this->id.n = this->n; 
        this->id.nnz = this->nnz; 
        this->id.irn = this->irn; //指向同一块内存，不是值复制
        this->id.jcn = this->jcn;
        this->id.a = this->a;
        // if(this->_logger != nullptr) this->_logger->trace("set data second-times...");
        // for(int i = 0; i < this->nnz; i++) {
        //     this->id.a[i].r = this->a[i].r;
        //     this->id.a[i].i = this->a[i].i;
        //     this->id.irn[i] = this->irn[i];
        //     this->id.jcn[i] = this->jcn[i];
        //     assert(this->id.irn[i] <= this->id.n);
        //     assert(this->id.jcn[i] <= this->id.n);
        // }
        // if(this->_logger != nullptr) this->_logger->trace("set data second-times finished");

        if (this->n >800000 || this->nnz > 10000000){
            strcpy(this->id.ooc_tmpdir, MUMPSTempDataFile);//字符串赋值，还挺麻烦233
            strcpy(this->id.ooc_prefix,"job_pyCall_");
            //rm -f /mnt/f/temp/mumps_data/job_pyCall_*
            this->id.ICNTL(22) = 1;//Out-of-core factorization and solve phases.
            this->id.ICNTL(32) = 1;//performs the forward elimination during the factorization (JOB=2).
            if (this->_logger != nullptr && this->myid == 0) this->_logger->info("n >800000 || nnz > 10000000, Out-of-core factorization and solve phases.");
            if (this->_logger != nullptr && this->myid == 0) this->_logger->info("    files in {}/job_pyCall_", MUMPSTempDataFile);
        }
    }
    
    /* No outputs */
    this->id.ICNTL(1)=-1; 
    this->id.ICNTL(2)=-1; 
    this->id.ICNTL(3)=-1; 
    this->id.ICNTL(4)=4;//infomation output
    this->id.ICNTL(5)=0; //(default)assembled format. input Matrix is assembled
    this->id.ICNTL(18)=0; //the input matrix is centralized on the host
    /* Call the MUMPS package (analyse, factorization and solve). */
    this->id.ICNTL(28)=2;//0:auto; 1:sequential computation; 2:parallel computation
    this->id.ICNTL(29)=2;//0:auto; 1:PT-SCOTCH; 2:ParMetis
    this->id.ICNTL(16)=0;//设置线程数量，设置为0是自动设置
    //矩阵分析job==1和矩阵分解==2
    //job4 =job1+job2
    if (this->_logger != nullptr && this->myid == 0) this->_logger->info("zmumps_c job=1 analysising...");
    this->id.job = 1;
    zmumps_c(&this->id);

    if (this->id.infog[0]<0) {
        if(this->_logger!=nullptr&& this->myid == 0) {
            this->_logger->error(" (job {}, PROC {}) ERROR RETURN: INFOG(1)= {}, INFOG(2)= {}", this->id.job, this->myid, this->id.infog[0], this->id.infog[1]);
        }else if(this->myid == 0){
            printf(" (job %d, PROC %d) ERROR RETURN: \tINFOG(1)= %d\n\t\t\t\tINFOG(2)= %d\n",this->id.job, this->myid, this->id.infog[0], this->id.infog[1]);
        }
        this->isAnalysised = false;
    }else{
        this->isAnalysised = true;
    }
    assert(this->isAnalysised);//必须分析成功才继续运行
    if (this->_logger != nullptr && this->myid == 0) this->_logger->info("zmumps_c job=2 factorising...");
    MPI_Barrier(MPI_COMM_WORLD);
    this->id.job = 2;
    zmumps_c(&this->id);
    if (this->id.infog[0]<0 ) {
        if(this->_logger!=nullptr && this->myid == 0) {
            this->_logger->error(" (job {}, PROC {}) ERROR RETURN: INFOG(1)= {}, INFOG(2)= {}", this->id.job, this->myid, this->id.infog[0], this->id.infog[1]);
        }else if(this->myid == 0){
            printf(" (job %d, PROC %d) ERROR RETURN: \tINFOG(1)= %d\n\t\t\t\tINFOG(2)= %d\n",this->id.job, this->myid, this->id.infog[0], this->id.infog[1]);
        }
        this->isFactorised = false;
    }else{
        this->isFactorised = true;
    }
    assert(this->isAnalysised && this->isFactorised);//必须分析分解成功才继续运行
    // this->id.job = 4;
    // zmumps_c(&this->id);
    // this->isAnalysised = true;
    // this->isFactorised = true;
};

#endif