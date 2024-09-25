#include <iostream>
#include "solverMUMPS.cpp"
#include <cstdlib>// Header file needed to use rand && system("pause")
#include <time.h>//引入头文件
// #include <unistd.h>
#define matSize 2000
#define seed 1234
int testFunc(){
    // srand(seed);//set randomSeed
    MUMPS_INT* triplet_rows = new MUMPS_INT[matSize*matSize]();
    MUMPS_INT* triplet_cols = new MUMPS_INT[matSize*matSize]();
    ZMUMPS_COMPLEX* triplet_elems = new ZMUMPS_COMPLEX[matSize*matSize]();
    COMPLEX128_t* outData= new COMPLEX128_t[matSize]();
    COMPLEX128_t* rhsData = new COMPLEX128_t[matSize]();
    for(size_t idy=0; idy<matSize; ++idy){
        for(size_t idx; idx<matSize; ++idx){
            triplet_rows[idy*matSize+idx] = idy;
            triplet_cols[idy*matSize+idx] = idx;
            triplet_elems[idy*matSize+idx] = {(double)(rand()%100)/10.0,0.0};
            // triplet_elems[idy*matSize+idx] = {(double)(idy+idx),0.0};
        }
        rhsData[idy] = {(double)(rand()%100)/10.0,0.0};
        // rhsData[idy] =(double) idy;
    }
    clock_t start,end;//定义clock_t变量
    bool showInfoFlag =false;
    /*EEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEE*/
    Eigen::Matrix<COMPLEX128_t, Eigen::Dynamic, Eigen::Dynamic> denseMat = Eigen::MatrixXcd::Random(matSize,matSize);
    Eigen::SparseMatrix<COMPLEX128_t> Amat;
    Amat.resize(matSize,matSize);
    // Amat = denseMat.sparseView();
    for (size_t idx=0; idx<matSize; ++idx){
        Amat.coeffRef(idx,idx) = 1.0;
    }
    // std::cout<<" Amat"<<denseMat<<std::endl;
    Amat.makeCompressed();
    Eigen::Map<Eigen::SparseMatrix<COMPLEX128_t>>matMap(Amat.rows(),Amat.cols(), Amat.nonZeros(), Amat.outerIndexPtr(), Amat.innerIndexPtr(), Amat.valuePtr());
    start = clock();//开始时间
    // std::cout<<"matMap"<<matMap<<std::endl;
    // std::cout<<"rhsData"<<Eigen::Map<Eigen::VectorXcd>(rhsData,matSize).transpose()<<std::endl;
    MUMPSEigen3(matMap,
        Eigen::Map<Eigen::VectorXcd>(outData,matSize),
        Eigen::Map<Eigen::VectorXcd>(rhsData,matSize),
        true);
    end = clock();
    std::cout<<"MUMPSEigen3 solved: "<<", time = "<<double(end-start)/CLOCKS_PER_SEC<<"s"<<std::endl;
    getTriElemsInMUMPS(matMap,
                triplet_rows,  triplet_cols, triplet_elems,
                matSize*matSize);
    start = clock();//开始时间
    size_t* triplet_rows_ = new size_t[matSize*matSize]();
    size_t* triplet_cols_ = new size_t[matSize*matSize]();
    COMPLEX128_t* triplet_elems_ = new COMPLEX128_t[matSize*matSize]();
    for(size_t idx=0;idx<matSize*matSize;++idx){
        triplet_rows_[idx] = (size_t) triplet_rows[idx]-1;
        triplet_cols_[idx] = (size_t) triplet_cols[idx]-1;
        triplet_elems_[idx] = {triplet_elems[idx].r, triplet_elems[idx].i} ;
    }
    Eigen::Map<Eigen::MatrixXcd>matMap1(triplet_elems_, matSize, matSize);
    MUMPS_slover(triplet_rows_, triplet_cols_, triplet_elems_, matSize*matSize, rhsData, outData, matSize, true);
    end = clock();
    std::cout<<"MUMPS_slover solved: "<<", time = "<<double(end-start)/CLOCKS_PER_SEC<<"s"<<std::endl;
    /*EEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEE*/
    MUMPSEigen3(matMap,
        Eigen::Map<Eigen::VectorXcd>(outData,matSize),
        Eigen::Map<Eigen::VectorXcd>(rhsData,matSize),
        true);
    return 0;
}

int main(int argc, char** argv){
    // MPI_Init(&argc, &argv);
    return testFunc();
}