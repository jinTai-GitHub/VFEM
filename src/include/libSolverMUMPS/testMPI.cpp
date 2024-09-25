#include <iostream>
#include <cstdlib>// Header file needed to use rand && system("pause")
#include <time.h>//引入头文件
#include <stdio.h>
#include "D:/intel/oneAPI/mpi/latest/include/mpi.h"
#define USE_COMM_WORLD -987654//MPI自带的参数

int main(int argc, char **argv){
    int myid, ierr;
    int rank, size;
    ierr = MPI_Init(&argc, &argv);    // 初始化 MPI 环境
    // 获取当前进程的 rank 和进程总数
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    // 打印每个进程的信息
    std::cout << "Hello from process " << rank << " out of " << size << " processes" << std::endl;
    // 终止 MPI 环境
    MPI_Finalize();
    printf("End!\n");
    return 0;
}