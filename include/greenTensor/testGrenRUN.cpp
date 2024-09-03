#include <iostream>
#include<complex> //std::complex --cpp
#include "greenTensor.h"
#define SIZE(arr) sizeof(arr) / sizeof(arr[0])
typedef std::complex<double> COMPLEX128_t;
using namespace std::complex_literals;
int main(){
    double p_source_1d3[3] = {0,0,-30};
    double p_target_1d3[3] = {5,5,30};
    COMPLEX128_t outTensor_2d33[3][3] = {10,10,10};
    greenTensorH(p_source_1d3, 3 ,
        p_target_1d3,  3,
        (COMPLEX128_t *)outTensor_2d33, 9 ,
        1e-6, 10000);
    for(int idx=0;idx<3;idx++){
        for(int idy = 0; idy<3;idy++){
            std::cout<<outTensor_2d33[idx][idy]<<" ";
        }
        std::cout<<std::endl;
    }
    return 0;
}