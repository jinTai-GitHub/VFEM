#include <iostream>
#include <fstream>
#include <cassert>
#include <cmath>
#include "E:\\Documents\\Auther_JintaiPhD\\code\\VFEM\\src\\Octree.cpp"

void testMap(Eigen::Map<Eigen::Matrix2d> matA, int x) {
    matA(0,0)=x;
}
COMPLEX128_t cellEC(double x, double y, double z) {
    if (z<0)
    {   
        return 1e-9;
    }else{
        return 0.01;
    }
}
double groundRange(double x, double y, double z) {
    double R = std::sqrt(x*x+y*y+z*z);
    return R-300;
}

double depthOfLoc(double x, double y, double z) {
    double R = std::sqrt(x*x+y*y+z*z);
    if (R<10){
        return 12;
    }else if (R<30){
        return 11;
    }else if (R<200 && z>0){
        return -R/50.0+11;
    }else if (R<200 && z<0){
        return -R/50.0+11;
    }else if (z>-20 && z<20){
        return 10;
    }else{
        return 4;
    }
}

double embededLayerRange(double x, double y, double z) {
    if(z<45){
        return 40-z;
    }else{
        return z-50;
    }
}

double embededCircleRange(double x, double y, double z) {
    double R  = std::sqrt((x-0)*(x-0)+(y-0)*(y-0)+(z-0)*(z-0));
    return R-300;
}

void test_Octree() {
    // Test case 1: Create an Octree with a given center, halfSize, maxDepth, and minDepth
    vec3 scale(1, 1, 1);
    vec3 halfSize(1500*scale.x, 1500*scale.y, 1500*scale.z);
    vec3 center(0., 0., 0.);
    int64_t maxDepth=20;//6
    int64_t minDepth=3;
    std::cout << "test cases 0 pass" << std::endl;
    OctreeVFEM octree(center, 1e-9, halfSize, maxDepth, minDepth);
    assert(octree.maxDepth == maxDepth);
    assert(octree.minDepth == minDepth);
    std::cout << "test cases 1 pass" << std::endl;


    //Test 2 eigen3 test
    Eigen::Matrix2d matA;
    double arr[4]={11,12,13,14};
    matA = Eigen::Map<Eigen::Matrix2d> (arr, 2, 2);//copy
    Eigen::Map<Eigen::Matrix2d> matB(arr, 2, 2);//ptr
    arr[0]=1234;
    assert(matB(0,0) == 1234); assert(matA(0,0) == 11);//matB is same memory with arr, while matA is a copy of arr
    testMap(matB,12345);
    assert(matB(0,0) == 12345); assert(arr[0] == 12345);//函数可以更改map的值，也会影响arr
    testMap(Eigen::Map<Eigen::Matrix2d> (arr, 2, 2), 123456);//也可以直接建立一个map，也可以在函数中修改值
    assert(matB(0,0) == 123456); assert(arr[0] == 123456);

    // Test case 2: Add points to the Octree
    #if true
    //因为最小深度设置的1，所以只有8个点
    //保存的第一个文件，应该只有8个点
    Eigen::SparseMatrix<double> matFT;
    std::vector<BinEdge*> cellEdgesPtr;
    octree.saveToFile_csv("E:\\Documents\\Auther_JintaiPhD\\code\\VFEM\\tests\\outs\\test_Octree.csv");
    // octree.root->childrenPtr[3]->subdivide(maxDepth, minDepth);
    // octree.root->childrenPtr[3]->childrenPtr[0]->subdivide(maxDepth, minDepth);
    // octree.root->childrenPtr[1]->subdivide(3, 1);
    // octree.root->childrenPtr[4]->subdivide(3, 1);
    // octree.root->childrenPtr[5]->subdivide(3, 1);
    // octree.root->childrenPtr[5]->childrenPtr[0]->subdivide(3, 1);
    // octree.root->childrenPtr[0]->getTransFromMat(matFT,cellEdgesPtr);
    //因为最小深度设置的2，所以只有4**3个点
    printf("finished addEC3dToTree\n");
    printf("finished subdivide\n");
    octree.subdivideBalanced();
    octree.saveToFile_csv("E:/Documents/Auther_JintaiPhD/code/VFEM/tests/outs/test_Octree_div01.csv");
    #endif

    #if true
    // 增加一些电导率点，然后进行ECcheck
    // printf("containPt Num: %lld\n", octree.containPointsPtrSize());
    // octree.addExtraPoint(Point(1*scale.x, 1*scale.y, 1*scale.z, 1, NULL));
    // printf("containPt Num: %lld\n", octree.containPointsPtrSize());
    // octree.addExtraPoint(Point(2*scale.x, 2*scale.y, 2*scale.z, 5, NULL));
    // octree.addExtraPoint(Point(3*scale.x, 3*scale.y, 3*scale.z, 3, NULL));
    // octree.addExtraPoint(Point(64*scale.x, 64*scale.y, 64*scale.z, 3,NULL));
    // octree.addExtraPoint(Point(63*scale.x, 63*scale.y, 63*scale.z, 6,NULL));
    // octree.addExtraPoint(Point(127*scale.x, 127*scale.y, 127*scale.z, 3,NULL));
    // octree.addExtraPoint(Point(126*scale.x, 126*scale.y, 126*scale.z, 6,NULL));
    // octree.addExtraPoint(Point(125*scale.x, 125*scale.y, 125*scale.z, 4,NULL));
    // octree.addExtraPoint(Point(128*scale.x, 128*scale.y, 128*scale.z, 5,NULL));

    // octree.addExtraPoint(Point(1280*scale.x, 128*scale.y, 128*scale.z, 5,NULL));
    // octree.addExtraPoint(Point(128*scale.x, 1280*scale.y, 128*scale.z, 5,NULL));
    // octree.addExtraPoint(Point(128*scale.x, 128*scale.y, 1280*scale.z, 5,NULL));
    // printf("containPt Num: %lld\n", octree.containPointsPtrSize());
    #endif


    # if true
    // octree.subdivideWithMetralFunc((uint64_t)11, 0.01, groundRange);
    octree.subdivideWithDepthConstraint(depthOfLoc);
    octree.subdivideByECcheck(1e-2, maxDepth, 2);
    octree.subdivideBalanced();
    octree.setMetrialWithFunc(cellEC);// Test case 3: Evaluate the electric field at a point
    octree.saveToFile_csv("E:/Documents/Auther_JintaiPhD/code/VFEM/tests/outs/test_Octree_div03.csv");
    #endif

    //==========================================
    //矢量有限元计算测试==========================
    //==========================================
    octree.setMetrialWithFunc(cellEC);// Test case 3: Evaluate the electric field at a point
    // VFEM
    octree.updateTotalLeafEdgeIndex();
    std::vector<double> freqs;
    freqs.push_back(10000);
    bool isMagDipoleSource=true;
    bool evalMagField=false;
    double magMoment=1.0;
    PRINT_LINE_NUMBER();
    octree.setSource(
        Eigen::Vector3d(0, 0, -30),
        Eigen::Vector3d(0, 0, 1),
        magMoment, isMagDipoleSource, freqs);
    COMPLEX128_t backgroudEC=1e-9;
    octree.setBackgroundEC(backgroudEC);
    PRINT_LINE_NUMBER();
    octree.applyBoundaryCondition();
    PRINT_LINE_NUMBER();
    octree.evalSystemPrimaryField_MagSource(evalMagField);
    PRINT_LINE_NUMBER();
    bool IsSymmetric=true;
    octree.assembleSystemMatrx(IsSymmetric);
    PRINT_LINE_NUMBER();
    octree.solveWithMUMPS(IsSymmetric);
    PRINT_LINE_NUMBER();
    double underGroundTarget[3] = {7.5, 1.0, 30};
    double airTarget[3] = {10, 0, -30};
    COMPLEX128_t outField[3];
    octree.eval_Ep(underGroundTarget,3, outField,3);
    PRINT_LINE_NUMBER();
    std::cout << "========================================" << std::endl;
    std::cout << "==========!!  Source Info  !!===========" << std::endl;
    std::cout << "========================================" << std::endl;
    printf("sourceLoc: (%.1f, %.1f, %.1f)\n", octree.sourceDipoleLoc[0], octree.sourceDipoleLoc[1], octree.sourceDipoleLoc[2]);
    printf("sourceDir: (%.1f, %.1f, %.1f)\n", octree.sourceDipoleDir[0], octree.sourceDipoleDir[1], octree.sourceDipoleDir[2]);
    printf("sourceMag: %.1f, frequency:%.1f\n", octree.magMoment, octree.sourceFreqs.back());
    std::cout << "========================================" << std::endl;
    std::cout << "====!!  Underground Target Test  !!=====" << std::endl;
    std::cout << "========================================" << std::endl;
    printf("underGroundTarget: (%.1f, %.1f, %.1f)\n", underGroundTarget[0], underGroundTarget[1], underGroundTarget[2]);
    std::cout<<"outField Ep:"<<Eigen::Vector3cd(outField[0], outField[1], outField[2]).transpose()<<std::endl;
    octree.eval_Es(underGroundTarget,3, outField,3);
    std::cout<<"outField Es:"<<Eigen::Vector3cd(outField[0], outField[1], outField[2]).transpose()<<std::endl;

    std::cout << "========================================" << std::endl;
    std::cout << "=====!!!!   Air Target Test   !!!!======" << std::endl;
    std::cout << "========================================" << std::endl;
    double integralZone[6] = {-200, 200, -200, 200, 0, 200};

    octree.eval_Hs_integral(airTarget,3, outField,3,
                            integralZone[0],integralZone[1],integralZone[2],integralZone[3],integralZone[4],integralZone[5]);
    printf("airTarget: (%.1f, %.1f, %.1f)\n", airTarget[0], airTarget[1], airTarget[2]);
    printf("integral Zone: (%.1f~%.1f,%.1f~%.1f, %.1f~%.1f)\n",
    integralZone[0],integralZone[1],integralZone[2],integralZone[3],integralZone[4],integralZone[5]);
    std::cout<<"outField Hs:"<<Eigen::Vector3cd(outField[0], outField[1], outField[2]).transpose()<<std::endl;

    std::cout << "========================================" << std::endl;
    std::cout << "========!!!   Quest Clear   !!!=========" << std::endl;
    std::cout << "========================================" << std::endl;
}

void testEigen(){
    Eigen::Matrix<COMPLEX128_t,3,3> matA;
    uint64_t size = 3;
    matA<<1,2,3,
        2,1,3,
        3,3,1;
    std::cout<<matA<<std::endl;
    Eigen::SparseMatrix<COMPLEX128_t> sysMatTemp = matA.sparseView();
    Eigen::SparseMatrix<COMPLEX128_t> sysMat = sysMatTemp.triangularView<Eigen::Upper>();
    std::cout<<sysMat<<std::endl;
    COMPLEX128_t outField[3];
    COMPLEX128_t rhs[3]={14,13,12};
    MUMPSEigen3(Eigen::Map<Eigen::SparseMatrix<COMPLEX128_t>>(
            sysMat.rows(),sysMat.cols(), 
            sysMat.nonZeros(), sysMat.outerIndexPtr(), sysMat.innerIndexPtr(), sysMat.valuePtr()),
            Eigen::Map<Eigen::VectorXcd>(outField, size),
            Eigen::Map<Eigen::VectorXcd>(rhs, size),
            true,                                                                                
            true);
    //1,2,3 output
    std::cout<<"out"<<outField[0]<<", "<<outField[1]<<", "<<outField[2]<<std::endl;
}

void test_VFEM(){
    vec3 scale(1, 1, 1);
    vec3 halfSize(2*scale.x, 2*scale.y, 2*scale.z);
    vec3 center(0., 0., 0.);
    int64_t maxDepth=20;
    int64_t minDepth=1;
    OctreeVFEM octree(center, 1e-9, halfSize, maxDepth, minDepth);

    octree.root->childrenPtr[0]->subdivide(maxDepth,minDepth);
    Eigen::SparseMatrix<double> modifiedMat;
    std::vector<BinEdge*> totalEdgesPtr;
    std::vector<uint64_t> MortonCodeSet;
    std::vector<OcTreeCell*> leafNodes;
    char dir[3] = {'X', 'Y', 'Z'};
    // octree.root->childrenPtr[4]->childrenPtr[4]->subdivide(maxDepth,minDepth);
    octree.setMetrialWithFunc(cellEC);// Test case 3: Evaluate the electric field at a point
    // VFEM
    octree.updateTotalLeafEdgeIndex();
    #if false
    octree.root->childrenPtr[1]->getTransFromMat(modifiedMat, totalEdgesPtr);
    std::cout<<"4*modifiedMat:\n"<<4*modifiedMat<<std::endl;
    for(int i=0;i<totalEdgesPtr.size();i++){
        printf("    index: %4d, dir: %2c, dep: %2d, \t", totalEdgesPtr[i]->index, dir[totalEdgesPtr[i]->getDirection()], totalEdgesPtr[i]->depth);
        totalEdgesPtr[i]->print();
    }//endfor
    #endif
    #if true
    octree.root->getLeafNodes(MortonCodeSet, leafNodes);
    PRINT_LINE_NUMBER();
    for (auto cellptr : leafNodes){
        cellptr->getTransFromMat(modifiedMat, totalEdgesPtr);
        std::cout<<"4*modifiedMat:\n"<<4*modifiedMat<<std::endl;
        for(int i=0;i<totalEdgesPtr.size();i++){
            printf("    index: %4d, dir: %2c, dep: %2d, \t", totalEdgesPtr[i]->index, dir[totalEdgesPtr[i]->getDirection()], totalEdgesPtr[i]->depth);
            totalEdgesPtr[i]->print();
        }//endfor
        totalEdgesPtr.clear();
    }//endfor
    std::vector<double> freqs;
    freqs.push_back(10000);
    bool isMagDipoleSource=true;
    bool evalMagField=false;
    double magMoment=1.0;
    PRINT_LINE_NUMBER();
    octree.setSource(
        Eigen::Vector3d(0, 0, -30),
        Eigen::Vector3d(0, 0, 1),
        magMoment, isMagDipoleSource, freqs);
    COMPLEX128_t backgroudEC=1e-9;
    octree.setBackgroundEC(backgroudEC);
    PRINT_LINE_NUMBER();
    octree.applyBoundaryCondition();
    PRINT_LINE_NUMBER();
    octree.evalSystemPrimaryField_MagSource(evalMagField);
    PRINT_LINE_NUMBER();
    bool IsSymmetric=true;
    octree.assembleSystemMatrx(IsSymmetric);
    PRINT_LINE_NUMBER();
    octree.solveWithMUMPS(IsSymmetric);
    PRINT_LINE_NUMBER();
    // double underGroundTarget[3] = {7.5, 1.0, 30};
    double underGroundTarget[3] = {0.5, 0.5, 0.5};
    double airTarget[3] = {10, 0, -30};
    COMPLEX128_t outField[3];
    octree.eval_Ep(underGroundTarget,3, outField,3);
    PRINT_LINE_NUMBER();
    std::cout << "========================================" << std::endl;
    std::cout << "==========!!  Source Info  !!===========" << std::endl;
    std::cout << "========================================" << std::endl;
    printf("sourceLoc: (%.1f, %.1f, %.1f)\n", octree.sourceDipoleLoc[0], octree.sourceDipoleLoc[1], octree.sourceDipoleLoc[2]);
    printf("sourceDir: (%.1f, %.1f, %.1f)\n", octree.sourceDipoleDir[0], octree.sourceDipoleDir[1], octree.sourceDipoleDir[2]);
    printf("sourceMag: %.1f, frequency:%.1f\n", octree.magMoment, octree.sourceFreqs.back());
    std::cout << "========================================" << std::endl;
    std::cout << "====!!  Underground Target Test  !!=====" << std::endl;
    std::cout << "========================================" << std::endl;
    printf("underGroundTarget: (%.1f, %.1f, %.1f)\n", underGroundTarget[0], underGroundTarget[1], underGroundTarget[2]);
    std::cout<<"outField Ep:"<<Eigen::Vector3cd(outField[0], outField[1], outField[2]).transpose()<<std::endl;
    octree.eval_Es(underGroundTarget,3, outField,3);
    std::cout<<"outField Es:"<<Eigen::Vector3cd(outField[0], outField[1], outField[2]).transpose()<<std::endl;

    std::cout << "========================================" << std::endl;
    std::cout << "=====!!!!   Air Target Test   !!!!======" << std::endl;
    std::cout << "========================================" << std::endl;
    double integralZone[6] = {-200, 200, -200, 200, 0, 200};

    octree.eval_Hs_integral(airTarget,3, outField,3,
                            integralZone[0],integralZone[1],integralZone[2],integralZone[3],integralZone[4],integralZone[5]);
    printf("airTarget: (%.1f, %.1f, %.1f)\n", airTarget[0], airTarget[1], airTarget[2]);
    printf("integral Zone: (%.1f~%.1f,%.1f~%.1f, %.1f~%.1f)\n",
    integralZone[0],integralZone[1],integralZone[2],integralZone[3],integralZone[4],integralZone[5]);
    std::cout<<"outField Hs:"<<Eigen::Vector3cd(outField[0], outField[1], outField[2]).transpose()<<std::endl;
    #endif
    // std::cout<<"determinant():"<<octree.matSystem->toDense().determinant()<<std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "========!!!   Quest Clear   !!!=========" << std::endl;
    std::cout << "========================================" << std::endl;
}


int main() {
    // testEigen();
    test_Octree();
    // test_VFEM();
    return 0;
}
