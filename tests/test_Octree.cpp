#include <iostream>
#include <fstream>
#include <cassert>
#include <cmath>
#include "E:\\Documents\\Auther_JintaiPhD\\code\\VFEM\\src\\Octree.cpp"

void test_Octree() {
    // Test case 1: Create an Octree with a given center, halfSize, maxDepth, and minDepth
    double scale = 0.02;
    double halfSize = 64*scale;
    int64_t maxDepth=6;
    int64_t minDepth=1;
    Octree octree(vec3(halfSize, halfSize, halfSize), 1e-9, halfSize, maxDepth, minDepth);
    assert(octree.maxDepth == maxDepth);
    assert(octree.minDepth == minDepth);
    assert(octree.minElemSize == 2*halfSize/std::pow(2, maxDepth));
    assert(octree.maxElemSize == 2*halfSize/std::pow(2, minDepth));
    std::cout << "test cases 1 pass" << std::endl;


    uint64_t mortonCode = 0b110110;
    char string[64]={0};
    uint64_t neighborCode = neighborMortonCode(mortonCode, 2);
    prinfMortonCode(mortonCode, 2, true);
    prinfMortonCode(neighborCode, 2, true);
    mortonCode = 0b011111101110;
    uint64_t neighborCodeArr[6]; 
    assignNeighborMortonCode(mortonCode, 4, neighborCodeArr);
    prinfMortonCode(mortonCode, 4, true);
    for (int i = 0; i < 6; i++) {
        prinfMortonCode(neighborCodeArr[i], 4, true);
    }
    // // Test case 2: Add points to the Octree
    int64_t len1d = std::pow(2, maxDepth);
    COMPLEX128_t* EC3dInArray = new COMPLEX128_t[len1d*len1d*len1d]();
    for (int64_t i = 0; i < len1d*len1d*len1d; i++) {EC3dInArray[i] = 1.0;}
    EC3dInArray[2*len1d*len1d+2*len1d+2] = 2.0;
    EC3dInArray[3*len1d*len1d+3*len1d+3] = 2.0;
    EC3dInArray[5*len1d*len1d+5*len1d+5] = 2.0;
    octree.setEC3d(EC3dInArray, len1d*len1d*len1d);
    octree.addEC3dToTree();
    //因为最小深度设置的1，所以只有8个点
    octree.saveToFile_csv("E:\\Documents\\Auther_JintaiPhD\\code\\VFEM\\tests\\outs\\test_Octree.csv");
    //因为最小深度设置的2，所以只有4**3个点
    printf("finished addEC3dToTree\n");
    octree.subdivide(maxDepth, 2);
    printf("finished subdivide\n");
    octree.saveToFile_csv("E:/Documents/Auther_JintaiPhD/code/VFEM/tests/outs/test_Octree_div01.csv");
    //增加一些电导率点，然后进行ECcheck

    octree.addExtraPoint(Point(1*scale, 1*scale, 1*scale, 1, NULL));
    octree.addExtraPoint(Point(2*scale, 2*scale, 2*scale, 5, NULL));
    octree.addExtraPoint(Point(3*scale, 3*scale, 3*scale, 3, NULL));

    octree.addExtraPoint(Point(64*scale, 64*scale, 64*scale, 3,NULL));
    octree.addExtraPoint(Point(63*scale, 63*scale, 63*scale, 6,NULL));

    octree.addExtraPoint(Point(127*scale, 127*scale, 127*scale, 3,NULL));
    octree.addExtraPoint(Point(126*scale, 126*scale, 126*scale, 6,NULL));
    octree.addExtraPoint(Point(125*scale, 125*scale, 125*scale, 4,NULL));
    octree.addExtraPoint(Point(128*scale, 128*scale, 128*scale, 5,NULL));
    
    //遍历列表ECPointVec

    // for(uint64_t i=0; i<octree.ECPointVec.size(); i++){
    //     printf("ECPointVec[%lld] at Loc %lld: %.2f, %.2f, %.2f\n", i, (uint64_t)&(octree.ECPointVec[i]), octree.ECPointVec[i].x, octree.ECPointVec[i].y, octree.ECPointVec[i].z);
    // }

    printf("start subDivideByECcheck\n");
    octree.subdivideByECcheck(1e-2, maxDepth, 2);
    printf("finished subDivideByECcheck\n");
    octree.saveToFile_csv("E:/Documents/Auther_JintaiPhD/code/VFEM/tests/outs/test_Octree_div02.csv");

    // for(uint64_t i=0; i<octree.ECPointVec.size(); i++){
    //     printf("ECPointVec[%lld] at Loc %lld: %.2f, %.2f, %.2f\n", i, (uint64_t)&(octree.ECPointVec[i]), octree.ECPointVec[i].x, octree.ECPointVec[i].y, octree.ECPointVec[i].z);
    // }

    octree.subdivideBalanced();
    printf("finished subdivideBalanced\n");
    octree.saveToFile_csv("E:/Documents/Auther_JintaiPhD/code/VFEM/tests/outs/test_Octree_div03.csv");


    std::cout << "All test cases pass" << std::endl;
    delete[] EC3dInArray;
}

int main() {
    test_Octree();
    return 0;
}
