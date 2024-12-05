#include <iostream>
#include <vector>
#include <mpi.h>
#include <windows.h>
// mpiicc test_MPI.cpp -o test_MPI -std=c++11 && mpirun -np 4 ./test_MPI
void parallelFunction(int rank) {
    printf("Hello from process %d\n", rank);
}

int main(int argc, char** argv) {
    
    std::cout<<"XXXXX---START---XXXXXXXXXX"<<std::endl;
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);


    if (rank == 0) {
        // 主进程启动其他进程
        std::cout<<"mainProcess___HELLOWORLD"<<std::endl;
        for (int i = 1; i < size; i++) {
            MPI_Send(NULL, 0, MPI_INT, i, 0, MPI_COMM_WORLD);
        }
    }else {
        // 其他进程接收任务
        MPI_Recv(NULL, 0, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        parallelFunction(rank);
    }
    MPI_Finalize();
    printf("END from process %d\n", rank);
    return 0;
}