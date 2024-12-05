#include <iostream>
#include <fstream>
#include <cassert>
#include <cmath>
#include "../src/Octree.cpp"
#include "../src/OctreeVFEM.cpp"
#include "../src/OctreeVFEMmpi.cpp"
#include "test_inversion.hpp"

double groundRange(double x, double y, double z) {
    double R = std::sqrt(x*x+y*y);
    if (R<160 && z>0 && z<6){
        return -1;
    }else{
        return 1;
    }
}
double obj001(double x, double y, double z) {
    if(x>-10 && x<10 && y>-100 && y<100 && z>50 && z<125){
        return -1;
    }else{
        return 1;
    }
}

double sourceDiv_obj001(double x, double y, double z) {
    if (x>-160 &&x<160 && y>-20 &&y<20 && z>-25 && z<-15){
        return -1;
    }else{
        return 1;
    }
}

COMPLEX128_t cellEC_obj001(double x, double y, double z) {
    if(x>-10 && x<10 && y>-100 && y<100 && z>50 && z<125)
    {   
        return 1.0;
    }else if(z>0){
        return 0.01;
    }else{
        return 1e-6;
    }
}

void test_Obj001_multiPtMPI(bool isNewPlan, bool runLoop, bool isEvalAdjoint) {
    double halfXYZ = 1.25*std::pow(2,10);
    vec3 halfSize(halfXYZ, halfXYZ, halfXYZ);
    vec3 center(0., 0., 0.);
    int64_t maxDepth=20;//6
    int64_t minDepth=4;
    OctreeVFEMmpi octree(center, 1e-6, halfSize, maxDepth, minDepth);
    double rangeXYZ[6]={-160, 160, -20, 20, -5, 5};
    octree.subdivideWithMetralFunc((uint64_t)9,(uint64_t)9, 0.01, rangeXYZ, 6, groundRange);
    double rangeObj001[6]={-10, 10,-100,100, 50, 125};
    octree.subdivideWithMetralFunc((uint64_t)9,(uint64_t)9, 1.0, rangeObj001, 6, obj001);
    // double rangeSource[6]={-160, 160, -5, 5, -25,-15};
    // octree.subdivideWithMetralFunc((uint64_t)9,(uint64_t)9, 1e-6, rangeSource, 6, sourceDiv_obj001);
    octree.subdivideByECcheck(1e-2, maxDepth, 2);
    octree.subdivideBalanced();
    //==========================================
    //矢量有限元计算测试
    //==========================================
    octree.setMetrialWithFunc(cellEC_obj001); 
    if (isNewPlan){
        octree.updateIndex();
    }else{
        octree.updateTotalLeafEdgeIndex();
    }
    char *outGrid = "./outs/testOctree.vtk";
    octree.toVTKFile(outGrid);
    std::cout<<"outGrid is:"<<outGrid<<std::endl;

    uint64_t nPt = 1;
    uint64_t nFreqs = 1;
    if (runLoop){
        nPt=31;
    }
    double *multiSource_Loc = new double[3*nPt]{0.0};
    double *multiSource_Dir = new double[3*nPt]{0.0};
    double *multiTarget_Loc = new double[3*nPt]{0.0};
    double *multiTarget_Dir = new double[3*nPt]{0.0};
    int *multiSource_IsMagDipole = new int[nPt]{1};

    for(uint64_t i=0; i<nPt; i++){
        multiSource_Loc[3*i+0] = 0.0;//x
        if (runLoop) multiSource_Loc[3*i+0] = -150.0+10*i;//x
        multiSource_Loc[3*i+1] = 0.0;//y
        multiSource_Loc[3*i+2] = -20.0;//z

        multiSource_Dir[3*i+0] = 0.0;//x
        multiSource_Dir[3*i+1] = 0.0;//y
        multiSource_Dir[3*i+2] = 1.0;//z

        multiTarget_Loc[3*i+0] = 10.0;//x
        if (runLoop) multiTarget_Loc[3*i+0] = -150.0+10*i+10.0;//x
        multiTarget_Loc[3*i+1] = 0.0;//y
        multiTarget_Loc[3*i+2] = -20.0;//z

        multiTarget_Dir[3*i+0] = 0.0;//x
        multiTarget_Dir[3*i+1] = 0.0;//y
        multiTarget_Dir[3*i+2] = 1.0;//z

        multiSource_IsMagDipole[i] = (int)true;
    }
    //==========================================
    octree.setMultiPointInfo(Eigen::Map<Eigen::MatrixXd> (multiSource_Loc, 3, nPt),
                        Eigen::Map<Eigen::MatrixXd> (multiSource_Dir, 3, nPt),
                        Eigen::Map<Eigen::MatrixXd> (multiTarget_Loc, 3, nPt),
                        Eigen::Map<Eigen::MatrixXd> (multiTarget_Dir, 3, nPt),
                        Eigen::Map<Eigen::MatrixXi> (multiSource_IsMagDipole, 1, nPt));
    
    double *multi_momentForEachSource = new double[nFreqs]{1.0};
    double *multi_freqsForEachSource = new double[nFreqs]{900.0};
    octree.setInfoForEachSource(Eigen::Map<Eigen::MatrixXd> (multi_momentForEachSource, 1, nFreqs),
                            Eigen::Map<Eigen::MatrixXd> (multi_freqsForEachSource, 1, nFreqs));
    octree.setBackgroundEC(1e-6);
    octree.setIntegralRangeForMultiPoint(-600, 600, -600, 600, 0, 400);//x_min, x_max, y_min, y_max, z_min, z_max
    bool IsSymmetric=true;
    PRINT_LINE_NUMBER();
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    printf("MPI rank %d/%d\n", rank, size);
    octree.runMultiPointParallel(IsSymmetric, isEvalAdjoint);
    PRINT_LINE_NUMBER();
    COMPLEX128_t *outField = new COMPLEX128_t[3*nPt*nFreqs];
    octree.getSimulationRes(Eigen::Map<Eigen::MatrixXcd> (outField, 3, nPt*nFreqs));
    Eigen::Map<Eigen::MatrixXcd> outFieldMat(outField, 3, nPt*nFreqs);
    std::cout<<"outField is:\n"<<outFieldMat.transpose()<<std::endl;
    //savetoCSV
    if (runLoop){
        FILE* fp = fopen("./outs/obj001_multi.csv", "w");
        fprintf(fp, "x,real(Hx)(ppm),imag(Hx)(ppm),real(Hy)(ppm),imag(Hy)(ppm),real(Hz)(ppm),imag(Hz)(ppm)\n");
        for (uint64_t idPt = 0; idPt < nPt; idPt++){
            for (uint64_t idFreq = 0; idFreq < nFreqs; idFreq++){
                fprintf(fp, "%5.1f, %8.2f, %8.2f, %8.2f, %8.2f, %8.2f, %8.2f\n",
                -150+idPt*10.0+5.0, 
                outField[3*(idPt*nFreqs+idFreq)+ 0].real(), outField[3*(idPt*nFreqs+idFreq)+  0].imag(),
                outField[3*(idPt*nFreqs+idFreq)+  1].real(), outField[3*(idPt*nFreqs+idFreq)+  1].imag(),
                outField[3*(idPt*nFreqs+idFreq)+  2].real(), outField[3*(idPt*nFreqs+idFreq)+  2].imag());
            }
        }
        fclose(fp);
    }
    std::cout << "========================================" << std::endl;
    std::cout << "========!!!   Quest Clear   !!!=========" << std::endl;
    std::cout << "========================================" << std::endl;
    delete[] multiTarget_Dir;
    delete[] multiSource_IsMagDipole;
    delete[] multiSource_Dir;
    delete[] multiSource_Loc;
    delete[] multiTarget_Loc;
    delete[] multi_momentForEachSource;
    delete[] multi_freqsForEachSource;
    delete[] outField;
}

int main(int argc, char** argv) {
    bool isNewPlan=true;
    bool runLOOP = false;
    bool isEvalAdjoint=false;
    int rank, size;
    MPI_Init(NULL, NULL);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (rank == 0) {
        test_Obj001_multiPtMPI(isNewPlan, true, false);
    }else{
        // 其他进程接收任务
        bool isSysmmetric=true;
        MUMPSEigenSolver MUMPSsolver;
        OctreeVFEMmpi* octreeHost;
        AEMSourceInfo* sourceInfo=nullptr;
        TCHAR octreeName[]=TEXT("MySharedMemoryOTREE");
        HANDLE octreeMapFile;
        LPVOID lpBaseAddress;
        while(1){
            int task;
            //等待任务
            MPI_Barrier(MPI_COMM_WORLD);
            MPI_Recv(&task, 1, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            if (task == -1) {//初始化mumps
                MUMPSsolver.mumpsInit(MPI_COMM_WORLD, isSysmmetric);
                MPI_Send(&task, 1, MPI_INT, 0, 1, MPI_COMM_WORLD);
                continue;
            }else if (task == -2) {//结束mumps求解器
                MUMPSsolver.mumpsEnd();
                MPI_Send(&task, 1, MPI_INT, 0, 1, MPI_COMM_WORLD);
                continue;
            }else if (task == -3) {//正演
                octreeHost->solveWithMUMPS(sourceInfo[0], MUMPSsolver);
                MPI_Send(&task, 1, MPI_INT, 0, 1, MPI_COMM_WORLD);
                continue;
            }else if (task == -4) {//执行分析分解
                MUMPSsolver.analysisAndFactorization();
                MPI_Send(&task, 1, MPI_INT, 0, 1, MPI_COMM_WORLD);
                continue;
            }else if (task == -6) {//伴随正演
                octreeHost->solveWithMUMPSAdjoint(sourceInfo[0], MUMPSsolver);
                MPI_Send(&task, 1, MPI_INT, 0, 1, MPI_COMM_WORLD);
                continue;
            }else if (task == -10) {//获取网格
                // 访问共享内存中的类实例
                octreeMapFile = OpenFileMappingA(FILE_MAP_ALL_ACCESS, FALSE, octreeName);
                if (octreeMapFile == NULL) {
                    std::cerr << "OpenFileMapping failed (" << GetLastError() << ")\n";
                }
                lpBaseAddress = MapViewOfFile(
                    octreeMapFile,               // 共享内存的句柄
                    FILE_MAP_ALL_ACCESS,    // 访问权限
                    0,                      // 高位偏移量
                    0,                      // 低位偏移量
                    sizeof(OctreeVFEMmpi));       // 映射的大小
                if (lpBaseAddress == NULL) {
                    std::cerr << "MapViewOfFile failed (" << GetLastError() << ")\n";
                    CloseHandle(octreeMapFile);
                }
                octreeHost = static_cast<OctreeVFEMmpi*>(lpBaseAddress);
                MPI_Send(&task, 1, MPI_INT, 0, 1, MPI_COMM_WORLD);
                continue;
            }else if(task >=0){//任务id
                if (sourceInfo != nullptr) {
                    delete sourceInfo;
                }
                PRINT_LINE_NUMBER();
                int idPt = octreeHost->idSourceLocal[rank];
                int idFreq = octreeHost->idFreqLocal[rank];
                PRINT_LINE_NUMBER();
                sourceInfo = new AEMSourceInfo((bool) octreeHost->multiSource_IsMagDipole.coeff(idPt),
                                    octreeHost->multi_freqsForEachSource.coeff(idFreq),
                                    octreeHost->multi_momentForEachSource.coeff(idFreq),
                                    octreeHost->multiSource_Loc.col(idPt),
                                    octreeHost->multiSource_Dir.col(idPt),
                                    octreeHost->multiTarget_Loc.col(idPt),
                                    octreeHost->multiTarget_Dir.col(idPt),
                                    octreeHost->integralRangeForMultiPoint);
                PRINT_LINE_NUMBER();
                octreeHost->computeSingleSource(sourceInfo[0], false);
                PRINT_LINE_NUMBER();
                MPI_Send(&task, 1, MPI_INT, 0, 1, MPI_COMM_WORLD);
                continue;
            }
        }
        UnmapViewOfFile(lpBaseAddress);
        CloseHandle(octreeMapFile);
        printf("Process %d finished.\n", rank);
    }
    return 0;
}

