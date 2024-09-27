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
    {   return 1e-9;
    }else if (z>40 && z<50)
    {
        return 0.1;
    }else{
        return 0.01;
    }
}
bool groundRange(double x, double y, double z) {
    return z>0;
}
bool embededLayerRange(double x, double y, double z) {
    return z>40 && z<50;
}

void test_Octree() {
    // Test case 1: Create an Octree with a given center, halfSize, maxDepth, and minDepth
    vec3 scale(1, 1, 1);
    vec3 halfSize(1564*scale.x, 1564*scale.y, 1564*scale.z);
    vec3 center(0, 0, 0);
    int64_t maxDepth=15;//6
    int64_t minDepth=5;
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
    octree.root->childrenPtr[3]->subdivide(maxDepth, minDepth);
    octree.root->childrenPtr[3]->childrenPtr[0]->subdivide(maxDepth, minDepth);
    octree.root->childrenPtr[1]->subdivide(3, 1);
    octree.root->childrenPtr[4]->subdivide(3, 1);
    octree.root->childrenPtr[5]->subdivide(3, 1);
    octree.root->childrenPtr[5]->childrenPtr[0]->subdivide(3, 1);
    octree.root->childrenPtr[0]->getTransFromMat(matFT,cellEdgesPtr);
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


    // octree.setMetrialWithFunc(cellEC);// Test case 3: Evaluate the electric field at a point
    octree.subdivideWithMetralFunc((uint64_t)10, 0.01, groundRange);
    octree.subdivideWithMetralFunc((uint64_t)10, 0.1, embededLayerRange);
    printf("start subDivideByECcheck\n");
    octree.subdivideByECcheck(1e-2, maxDepth, 2);
    printf("containPt Num: %lld\n", octree.containPointsPtrSize());
    printf("finished subDivideByECcheck\n");
    octree.saveToFile_csv("E:/Documents/Auther_JintaiPhD/code/VFEM/tests/outs/test_Octree_div02.csv");
    octree.subdivideBalanced();
    printf("finished subdivideBalanced\n");
    printf("containPt Num: %lld\n", octree.containPointsPtrSize());
    octree.saveToFile_csv("E:/Documents/Auther_JintaiPhD/code/VFEM/tests/outs/test_Octree_div03.csv");
    #endif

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
        Eigen::Vector3d(0, 0, 0),
        Eigen::Vector3d(0, 0, 1),
        magMoment, isMagDipoleSource, freqs);
    COMPLEX128_t backgroudEC=1e-9;
    octree.setBackgroundEC(backgroudEC);
    PRINT_LINE_NUMBER();
    octree.applyBoundaryCondition();
    PRINT_LINE_NUMBER();
    octree.evalPrimaryField_MagSource(evalMagField);
    PRINT_LINE_NUMBER();
    bool IsSymmetric=true;
    octree.assembleSystemMatrx(IsSymmetric);
    PRINT_LINE_NUMBER();
    octree.solveWithMUMPS(IsSymmetric);
    PRINT_LINE_NUMBER();
    std::cout << "All test cases pass" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "========!!!   Quest Clear   !!!=========" << std::endl;
    std::cout << "========================================" << std::endl;
}

int main() {
    test_Octree();
    return 0;
}
