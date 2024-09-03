#ifndef OctreeSupport_h
#define OctreeSupport_h
#include <stdlib.h>//库函数itoa
#include <cstdint>//use type uint32_t
#include <complex>
#include <vector>
#include <cmath>
#include <E:/Documents/Auther_JintaiPhD/code/VFEM/include/libmorton/morton.h>
typedef std::complex<double> COMPLEX128_t;

static uint64_t magicbit3D_masks64_encode[6] = {
        0x1fffff,           //21位                                              111111111111111111111
        0x1f00000000ffff,   //57位   0000000000011111000000000000000000000000000000001111111111111111=>32个空位，可以>>4
        0x1f0000ff0000ff,   //57位   0000000000011111000000000000000011111111000000000000000011111111=>16个空位，可以>>4
        0x100f00f00f00f00f, //64位   XXX1000000001111000000001111000000001111000000001111000000001111=>8个空位，可以>>4
        0x10c30c30c30c30c3, //64位   XXX1000011000011000011000011000011000011000011000011000011000011=>4个空位，可以>>4
        0x1249249249249249//64位XXX1001001001001001001001001001001001001001001001001001001001001=>2个空位，可以>>2
        };

void prinfMortonCode(const uint64_t xyzCode, const uint64_t &depth, bool isXYZ){
    //depth是当前单元深度,xyzCode是当前单元的morton编码
    printf("0b");
    if (isXYZ) {
        for (uint64_t i=depth; i>=1; i--){
            printf("%d%d%d", (xyzCode>>(3*i-1))&0b1,(xyzCode>>(3*i-2))&0b1,(xyzCode>>(3*i-3))&0b1);
            if(i>1) printf(",");
        }
    }else{
        for (uint64_t i=depth; i>=1; i--){
            printf("%d", (xyzCode>>(i-1))&0b1);
        }
    }//endIF
    printf("\n");
}
uint64_t neighborMortonCode(uint64_t xyzCode, const uint64_t &depth){
    //depth是当前单元深度,xyzCode是当前单元的morton编码
    //返回非同胞的邻居xcode
    if (depth<1) return xyzCode;//深度0没有同胞，直接返回原来的值
    uint64_t shift=1;//寻找非同胞;因此至少为1
    uint64_t xBit = xyzCode & 0b1; //xcode最低位
    uint64_t neighborCode = xyzCode^0b1; //xcode的邻居,最低位取反(这个就是同胞)
    for(uint64_t idx=depth-1; idx>0; idx--){//从最低位开始一直取反直到相异位取反后返回
        if (((xyzCode>>shift) & 0b01) ^ xBit) {
            neighborCode ^=(0b01<<shift);//相异位取反，然后返回
            return neighborCode;
        }else{//当前位不相异
            neighborCode ^=(0b01<<shift);//当前深度位取反，继续遍历下一位
            shift++;
        }//endIF
    }//endFor
    //遍历完全部深度(depth==1),还没找到相异位,返回原来的xscode,注意检测
    return xyzCode;
}

void assignNeighborMortonCode(const uint64_t &currentCode, const uint64_t &depth, uint64_t* assignedCodetrs){   //赋值相同深度的6个相邻单元assignedCodetrs（x同胞，y同胞，z同胞，x邻居，y邻居，z邻居）
    uint64_t xCode, yCode, zCode;
    char string[64]={0};
    if (depth <1){
        assignedCodetrs[0] = 0b0; //x方向邻居的父节点编码(0-7)
        assignedCodetrs[1] = 0b0;
        assignedCodetrs[2] = 0b0;
    }else{
        assignedCodetrs[0] = currentCode ^ 0b1; //x方向邻居的父节点编码(0-7)
        assignedCodetrs[1] = currentCode ^ 0b10;
        assignedCodetrs[2] = currentCode ^ 0b100;
    }
    libmorton::m3D_d_magicbits(currentCode, xCode, yCode, zCode);
    assignedCodetrs[3] = libmorton::morton3D_64_encode(neighborMortonCode(xCode, depth), yCode, zCode); //x方向邻居的父节点编码(0-7)
    assignedCodetrs[4] = libmorton::morton3D_64_encode(xCode, neighborMortonCode(yCode, depth), zCode);
    assignedCodetrs[5] = libmorton::morton3D_64_encode(xCode, yCode, neighborMortonCode(zCode, depth));
}

struct vec3{
    double x, y, z;
    vec3(double x = 0, double y = 0, double z = 0) : x(x), y(y), z(z){}
};

struct edge{
    vec3* p1, p2;
    edge(vec3* p1, vec3* p2) : p1(p1), p2(p2){}
};

#endif