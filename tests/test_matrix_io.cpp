#include "../src/matrix_io.hpp"
#include <iostream>
/*记录时间*/
#include <chrono>

int main() {
    Eigen::MatrixXcd crushed_matL;
    Eigen::MatrixXcd blockVts_AEM, blockVts_AEM1;
    std::string crushed_matL_file = "./tempData/freqIndice_0/mmap_files_matL.mtx";

    /*记录时间*/
    auto start = std::chrono::system_clock::now();
    if(!readMatrix(crushed_matL_file, crushed_matL, true)) std::cerr << "Read failed!" << std::endl;
    auto end = std::chrono::system_clock::now();
    std::chrono::duration<double> elapsed_seconds = end-start;
    std::cout << "readMatrix time: " << elapsed_seconds.count() << "s"<< std::endl;
    std::cout<<"crushed_matL.rows() = "<<crushed_matL.rows()<<std::endl;
    std::cout<<"crushed_matL.cols() = "<<crushed_matL.cols()<<std::endl;
    std::cout<<"crushed_matL.norm = "<<crushed_matL.norm()<<std::endl;
    std::cout << "finished" << std::endl;
    return 0;
}