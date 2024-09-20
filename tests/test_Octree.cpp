#include <iostream>
#include <fstream>
#include <cassert>
#include <cmath>
#include "E:\\Documents\\Auther_JintaiPhD\\code\\VFEM\\src\\Octree.cpp"

void testMap(Eigen::Map<Eigen::Matrix2d> matA, int x) {
    matA(0,0)=x;
}

void test_Octree() {
    // Test case 1: Create an Octree with a given center, halfSize, maxDepth, and minDepth
    double scale = 1.;
    double halfSize = 64*scale;
    int64_t maxDepth=6;//6
    int64_t minDepth=1;
    std::cout << "test cases 0 pass" << std::endl;
    Octree octree(vec3(halfSize, halfSize, halfSize), 1e-9, halfSize, maxDepth, minDepth);
    assert(octree.maxDepth == maxDepth);
    assert(octree.minDepth == minDepth);
    assert(octree.minElemSize == 2*halfSize/std::pow(2, maxDepth));
    assert(octree.maxElemSize == 2*halfSize/std::pow(2, minDepth));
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
    int64_t len1d = std::pow(2, maxDepth);
    COMPLEX128_t* EC3dInArray = new COMPLEX128_t[len1d*len1d*len1d]();
    for (int64_t i = 0; i < len1d*len1d*len1d; i++) {EC3dInArray[i] = 1.0;}
    octree.setEC3d(EC3dInArray, len1d*len1d*len1d);
    #if true
    octree.addEC3dToTree();
    //因为最小深度设置的1，所以只有8个点
    //保存的第一个文件，应该只有8个点
    octree.saveToFile_csv("E:\\Documents\\Auther_JintaiPhD\\code\\VFEM\\tests\\outs\\test_Octree.csv");
    //因为最小深度设置的2，所以只有4**3个点
    printf("finished addEC3dToTree\n");
    // octree.subdivide(maxDepth, 2);//剖分一次之后应该有4^3=64个点
    octree.root->childrenPtr[1]->subdivide(3, 1);
    octree.root->childrenPtr[4]->subdivide(3, 1);
    octree.root->childrenPtr[5]->subdivide(3, 1);
    octree.root->childrenPtr[5]->childrenPtr[0]->subdivide(3, 1);
    printf("finished subdivide\n");
    octree.subdivideBalanced();
    octree.saveToFile_csv("E:/Documents/Auther_JintaiPhD/code/VFEM/tests/outs/test_Octree_div01.csv");
    #endif

    #if true
    // 增加一些电导率点，然后进行ECcheck
    printf("containPt Num: %lld\n", octree.containPointsPtrSize());
    octree.addExtraPoint(Point(1*scale, 1*scale, 1*scale, 1, NULL));
    printf("containPt Num: %lld\n", octree.containPointsPtrSize());
    octree.addExtraPoint(Point(2*scale, 2*scale, 2*scale, 5, NULL));
    octree.addExtraPoint(Point(3*scale, 3*scale, 3*scale, 3, NULL));
    octree.addExtraPoint(Point(64*scale, 64*scale, 64*scale, 3,NULL));
    octree.addExtraPoint(Point(63*scale, 63*scale, 63*scale, 6,NULL));
    octree.addExtraPoint(Point(127*scale, 127*scale, 127*scale, 3,NULL));
    octree.addExtraPoint(Point(126*scale, 126*scale, 126*scale, 6,NULL));
    octree.addExtraPoint(Point(125*scale, 125*scale, 125*scale, 4,NULL));
    octree.addExtraPoint(Point(128*scale, 128*scale, 128*scale, 5,NULL));

    // octree.addExtraPoint(Point(100*scale, 25*scale, 100*scale, 6,NULL));

    octree.addExtraPoint(Point(1280*scale, 128*scale, 128*scale, 5,NULL));
    octree.addExtraPoint(Point(128*scale, 1280*scale, 128*scale, 5,NULL));
    octree.addExtraPoint(Point(128*scale, 128*scale, 1280*scale, 5,NULL));
    printf("containPt Num: %d\n", octree.containPointsPtrSize());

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

    std::cout << "All test cases pass" << std::endl;
    delete[] EC3dInArray;
}

int main() {
    test_Octree();
    return 0;
}
