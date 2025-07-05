#include <mpi.h>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // 每个进程的数据数量
    const int data_counts[] = {1, 2, 3, 4, 0};
    int local_data_count = data_counts[rank];

    // 创建发送缓冲区
    std::vector<int> send_data(local_data_count);
    for (int i = 0; i < local_data_count; ++i) {
        send_data[i] = rank * 10 + i; // 示例数据
    }

    // 在根进程中，准备接收缓冲区和相关数组
    std::vector<int> recv_data;
    std::vector<int> recv_counts;
    std::vector<int> displs;

    if (rank == 0) {
        // 根据每个进程的数据数量，分配接收缓冲区
        for (int i = 0; i < size; ++i) {
            recv_counts.push_back(data_counts[i]);
        }

        int total_data_count = 0;
        for (int i = 0; i < size; ++i) {
            displs.push_back(total_data_count);
            total_data_count += recv_counts[i];
        }

        recv_data.resize(total_data_count);
    }
    
    // 调用 MPI_Gatherv
    MPI_Gatherv(send_data.data(), local_data_count, MPI_INT,
                recv_data.data(), recv_counts.data(), displs.data(),
                MPI_INT, 0, MPI_COMM_WORLD);

    // 在根进程中打印结果
    if (rank == 0) {
        std::cout << "Received data at root process:" << std::endl;
        for (int i = 0; i < recv_data.size(); ++i) {
            std::cout << recv_data[i] << " ";
        }
        std::cout << std::endl;
    }

    MPI_Finalize();
    return 0;
}