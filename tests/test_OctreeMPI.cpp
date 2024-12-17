#include <iostream>
#include <fstream>
#include <cassert>
#include <cmath>
#include "../src/Octree.cpp"
#include "../src/OctreeVFEMmpi.cpp"
#include "test_inversion.hpp"

double groundRange(double x, double y, double z) {
    double R = std::sqrt(x*x+y*y);
    if (R<120 && z>0 && z<6){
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
void makeOctree_obj001_1W7(OctreeVFEMmpi &octree){
    double halfXYZ = 1.25*std::pow(2,10);
    vec3 halfSize(halfXYZ, halfXYZ, halfXYZ);
    vec3 center(0., 0., 0.);
    int64_t maxDepth=20;//6
    int64_t minDepth=4;
    double rangeXYZ[6]={-160, 160, -20, 20, -5, 5};
    auto funSource = [](double x,double y,double z)->double{
        if (std::sqrt(x*x+y*y)<120 && z>0 && z<6) return -1.0;
        return 1.0;};
    octree.subdivideWithMetralFunc((uint64_t)9,(uint64_t)9, 0.01, rangeXYZ, 6, funSource);
    double rangeObj001[6]={-10, 10,-100,100, 50, 125};
    octree.subdivideWithMetralFunc((uint64_t)9,(uint64_t)9, 1.0, rangeObj001, 6, obj001);

    octree.subdivideByECcheck(1e-2, maxDepth, 2);
    octree.subdivideBalanced();
    octree.setMetrialWithFunc(cellEC_obj001); 
    octree.updateIndex();
}

void makeOctree_obj001_2W6(OctreeVFEMmpi &octree){
    double halfXYZ = 1.25*std::pow(2,10);
    vec3 halfSize(halfXYZ, halfXYZ, halfXYZ);
    vec3 center(0., 0., 0.);
    int64_t maxDepth=20;//6
    int64_t minDepth=4;
    double rangeXYZ[6]={-120, 120, -120, 120, -5, 5};
    octree.subdivideWithMetralFunc((uint64_t)9,(uint64_t)9, 0.01, rangeXYZ, 6, groundRange);
    double rangeObj001[6]={-10, 10,-100,100, 50, 125};
    octree.subdivideWithMetralFunc((uint64_t)9,(uint64_t)9, 1.0, rangeObj001, 6, obj001);
    octree.subdivideByECcheck(1e-2, maxDepth, 2);
    octree.subdivideBalanced();
    octree.setMetrialWithFunc(cellEC_obj001); 
    octree.updateIndex();
}

void setTotalSource_obj001(OctreeVFEMmpi &octree){
    uint64_t nPt = 1;
    uint64_t nFreqs = 1;
    bool runLoop = true;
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
    delete[] multiTarget_Dir;
    delete[] multiSource_IsMagDipole;
    delete[] multiSource_Dir;
    delete[] multiSource_Loc;
    delete[] multiTarget_Loc;
    delete[] multi_momentForEachSource;
    delete[] multi_freqsForEachSource;
}

void setTotalSource_obj001_inversion(OctreeVFEMmpi &octree){
    uint64_t nPt = 1;
    uint64_t nFreqs = 1;
    bool runLoop = true;
    if (runLoop){
        nPt=21*21;
        nFreqs=2;
    }
    double *multiSource_Loc = new double[3*nPt]{0.0};
    double *multiSource_Dir = new double[3*nPt]{0.0};
    double *multiTarget_Loc = new double[3*nPt]{0.0};
    double *multiTarget_Dir = new double[3*nPt]{0.0};
    int *multiSource_IsMagDipole = new int[nPt]{1};

    double x,y;
    for(uint64_t i=0; i<nPt; i++){
        y = ((int)(i/21))*10-100;
        x = ((int)(i%21))*10-100;

        multiSource_Loc[3*i+0] = 0.0;//x
        multiSource_Loc[3*i+1] = 0.0;//y
        multiSource_Loc[3*i+2] = -20.0;//z
        if (runLoop) multiSource_Loc[3*i+0] = x;//x
        if (runLoop) multiSource_Loc[3*i+1] = y;//y


        multiSource_Dir[3*i+0] = 0.0;//x
        multiSource_Dir[3*i+1] = 0.0;//y
        multiSource_Dir[3*i+2] = 1.0;//z

        multiTarget_Loc[3*i+0] = 10.0;//x
        multiTarget_Loc[3*i+1] = 0.0;//y
        multiTarget_Loc[3*i+2] = -20.0;//z
        if (runLoop) multiTarget_Loc[3*i+0] = x+10;//x
        if (runLoop) multiTarget_Loc[3*i+1] = y;//y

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
    if (runLoop){
        multi_freqsForEachSource[0] = 900.0;
        multi_freqsForEachSource[1] = 10000.0;
        multi_momentForEachSource[0] = 1.0;
        multi_momentForEachSource[1] = 1.0;
    }
    octree.setInfoForEachSource(Eigen::Map<Eigen::MatrixXd> (multi_momentForEachSource, 1, nFreqs),
                            Eigen::Map<Eigen::MatrixXd> (multi_freqsForEachSource, 1, nFreqs));
    octree.setBackgroundEC(1e-6);
    octree.setIntegralRangeForMultiPoint(-600, 600, -600, 600, 0, 400);//x_min, x_max, y_min, y_max, z_min, z_max
    delete[] multiTarget_Dir;
    delete[] multiSource_IsMagDipole;
    delete[] multiSource_Dir;
    delete[] multiSource_Loc;
    delete[] multiTarget_Loc;
    delete[] multi_momentForEachSource;
    delete[] multi_freqsForEachSource;
}



void test_Obj001_multiPtMPI_hostProcess(bool isNewPlan, bool runLoop, bool isEvalAdjoint) {
    double halfXYZ = 1.25*std::pow(2,10);
    vec3 halfSize(halfXYZ, halfXYZ, halfXYZ);
    vec3 center(0., 0., 0.);
    int64_t maxDepth=20;//6
    int64_t minDepth=4;
    OctreeVFEMmpi octree(center, 1e-6, halfSize, maxDepth, minDepth);
    makeOctree_obj001_1W7(octree);
    char *outGrid = "./outs/testOctree.vtk";
    octree.toVTKFile(outGrid);
    std::cout<<"outGrid is:"<<outGrid<<std::endl;

/////////////////////////////////////////////////////
    uint64_t nPt = 1;
    uint64_t nFreqs = 1;
    if (runLoop){
        nPt=31;
    }
    setTotalSource_obj001(octree);
    bool IsSymmetric=true;
    PRINT_LINE_NUMBER();
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    octree.runMultiPointParallel(IsSymmetric, isEvalAdjoint);
    // octree.runMultiPointSimulation(IsSymmetric, isEvalAdjoint);
    PRINT_LINE_NUMBER();
    COMPLEX128_t *outField = new COMPLEX128_t[3*nPt*nFreqs];
    octree.getSimulationRes(Eigen::Map<Eigen::MatrixXcd> (outField, 3, nPt*nFreqs));
    Eigen::Map<Eigen::MatrixXcd> outFieldMat(outField, 3, nPt*nFreqs);
    std::cout << "========================================" << std::endl;
    std::cout << "========!!!   Quest Clear   !!!=========" << std::endl;
    std::cout << "========================================" << std::endl;
    delete[] outField;
}

void test_Obj001_multiPtMPI_hostProcess_inversion(bool isRUNinversion=true) {
    double halfXYZ = 1.25*std::pow(2,10);
    vec3 halfSize(halfXYZ, halfXYZ, halfXYZ);
    vec3 center(0., 0., 0.);
    int64_t maxDepth=20;//6
    int64_t minDepth=4;
    OctreeVFEMmpi octree(center, 1e-6, halfSize, maxDepth, minDepth);
    makeOctree_obj001_2W6(octree);
    char *outGrid = "./outs/testOctree.vtk";
    octree.toVTKFile(outGrid);
    std::cout<<"outGrid is:"<<outGrid<<std::endl;

/////////////////////////////////////////////////////
    setTotalSource_obj001_inversion(octree);
    bool IsSymmetric=true;
    PRINT_LINE_NUMBER();
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if(!isRUNinversion){//生成数据
        // octree.runMultiPointParallel(IsSymmetric, false);
        octree.runPredictionParallel(IsSymmetric, true);
        octree.saveObsData("./outs/obj001_multi_obsData.csv");
        // octree.readObsData("./outs/obj001_multi_obsData.csv");
    }else{
        std::cout << "========================================" << std::endl;
        std::cout << "========!!!   Inversion   !!!=========" << std::endl;
        std::cout << "========================================" << std::endl;
        //读取数据（包括源位置频率）
        octree.readObsData("./outs/obj001_multi_obsData.csv");
        octree.setIntegralRangeForMultiPoint(-300, 300, -300, 300, 0, 400);//设置积分区间
        //测点信息同步到全部节点
        octree.gatherSimulationInfo();
        Eigen::MatrixXcd XRef(octree.modelSize, 1);
        XRef.setOnes();
        XRef *= 1e-2;//背景电导率
        octree.setRefModel(XRef);//设置参考模型
        octree.setInvInitModel(XRef);//设置初始模型
        octree.setlambda(1.0, 1.0, 1.0, 1.0);
        Eigen::VectorXcd XReal(octree.modelSize, 1), XOut(octree.modelSize, 1);
        octree.getModel(XReal);
        bool saveInvStep = true;
        char *vtkFile = "./outs/obj001_multi_InvRes.vtk";
        octree.gaussNewtonInversion(saveInvStep, vtkFile);
            PRINT_LINE_NUMBER();
        octree.getModel(XOut);
            PRINT_LINE_NUMBER();
        std::ofstream file2("./outs/obj001_multi_InvRes.csv");
        Eigen::MatrixXcd modelComp;
        modelComp.resize(octree.modelSize, 2);
        modelComp.block(0, 0, octree.modelSize, 1) = XReal;
        modelComp.block(0, 1, octree.modelSize, 1) = XOut;
        file2 << modelComp << std::endl;
        file2.close();
    }
    std::cout << "========================================" << std::endl;
    std::cout << "========!!!   Quest Clear   !!!=========" << std::endl;
    std::cout << "========================================" << std::endl;
}


void test_Obj001_multiPtMPI_localProcess(int &rank, int &size){
    // 其他进程接收任务
    bool isSysmmetric=true;
    double halfXYZ = 1.25*std::pow(2,10);
    vec3 halfSize(halfXYZ, halfXYZ, halfXYZ);
    vec3 center(0., 0., 0.);
    int64_t maxDepth=20;//6
    int64_t minDepth=4;
    OctreeVFEMmpi octree(center, 1e-6, halfSize, maxDepth, minDepth);
    makeOctree_obj001_2W6(octree);//生成和主进程一致的octree
    setTotalSource_obj001_inversion(octree);
    while (1){
        int task;
        MPI_Status status;
        int root = 0;
        int tagIcan = 0;
        //等待任务
        MPI_Bcast(&task, 1, MPI_INT, root, MPI_COMM_WORLD);
        if (task == 1 || task==2) {//run 并行任务
            // octree.runMultiPointParallel(true, task==2);
            octree.runPredictionParallel(true, task==2);
        }else if (task == -1) {//初始化mumps
            break;
        }else if (task == 3) {//同步仿真源和位置参数
            octree.gatherSimulationInfo();
        }else if (task == 4) {//同步模型参数
            octree.gatherModelInfo();
        }else{
            continue;
        }
    }
    printf("Process %d finished.\n", rank);
}

void test_Obj001_multiPtMPI_localProcess_Inversion(int &rank, int &size){
//=====================================================================
//生成和主进程一致的octree
//=====================================================================
    bool isSysmmetric=true;
    double halfXYZ = 1.25*std::pow(2,10);
    vec3 halfSize(halfXYZ, halfXYZ, halfXYZ);
    vec3 center(0., 0., 0.);
    int64_t maxDepth=20;//6
    int64_t minDepth=4;
    OctreeVFEMmpi octree(center, 1e-6, halfSize, maxDepth, minDepth);
    makeOctree_obj001_2W6(octree);
//=====================================================================
// 其他进程接收任务
//=====================================================================
    while (1){
        int task;
        MPI_Status status;
        int root = 0;
        int tagIcan = 0;
        //等待任务
        MPI_Bcast(&task, 1, MPI_INT, root, MPI_COMM_WORLD);
        if (task == 1 || task==2) {//run 并行任务
            // octree.runMultiPointParallel(true, task==2);
            octree.runPredictionParallel(true, task==2);
        }else if (task == -1) {//初始化mumps
            break;
        }else if (task == 3) {//同步仿真源和位置参数
            octree.gatherSimulationInfo();
        }else if (task == 4) {//同步模型参数
            octree.gatherModelInfo();
        }else if (task == -11 || task == -10) {//反演协同//-10对称矩阵，-11非对称矩阵
            NewtonInvOnce_MPI_local(task==-10);
        }else{
            continue;
        }
    }
    printf("Process %d finished.\n", rank);
}


int main(int argc, char** argv) {
    bool mpiDebug=false;
    bool runINV =false;//是否进行反演
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--inv") {
            runINV = true;
        } else if (std::string(argv[i]) == "--debug") {
            mpiDebug = true;
        }
    }
    while(mpiDebug) {
        Sleep(1000);
    }
    bool isNewPlan=true;
    bool runLOOP = false;
    bool isEvalAdjoint=true;
    int rank, size;
    MPI_Init(NULL, NULL);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (rank == 0) {
        // test_Obj001_multiPtMPI_hostProcess(isNewPlan, true, isEvalAdjoint);
        std::cout<<"========================================"<<std::endl;
        std::cout<<"========!!!   Quest Start   !!!========="<<std::endl;
        std::cout<<"========================================"<<std::endl;
        std::cout<<"runINV: "<<runINV<<std::endl;
        test_Obj001_multiPtMPI_hostProcess_inversion(runINV);
    }else{
        test_Obj001_multiPtMPI_localProcess_Inversion(rank, size);
    }
    if (rank == 0) {//终止其他节点的循环
        int tagForThem =0;
        int task = -1;
        MPI_Bcast(&task, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }
    MPI_Finalize();
    return 0;
}

