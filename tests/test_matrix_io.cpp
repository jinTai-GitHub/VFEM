#include "../src/matrix_io.hpp"
#include <iostream>
/*记录时间*/
#include <chrono>
#include "spdlog/spdlog.h"//日志库

inline size_t getFileSize(const std::string& filename) {
    HANDLE hFile = CreateFileA(
        filename.c_str(),                  // 文件名
        GENERIC_READ, // 读写权限
        FILE_SHARE_READ,           // 共享模式
        NULL,                      // 安全属性
        OPEN_EXISTING,             // 打开现有文件
        FILE_ATTRIBUTE_NORMAL,     // 文件属性
        NULL                       // 模板文件句柄
    );
    if (hFile == INVALID_HANDLE_VALUE) 
        std::cerr << "CreateFileA: open file failed: " << GetLastError() << std::endl;
    /*获取文件大小*/
    LARGE_INTEGER fileSize;
    if (!GetFileSizeEx(hFile, &fileSize)) {
        std::cerr << "GetFileSizeEx failed: " << GetLastError() << std::endl;
        CloseHandle(hFile);
        return false;
    }
    size_t file_size = static_cast<size_t>(fileSize.QuadPart);
    return file_size;
}

template<class T>
struct type_print;   // 只有声明，无定义

int main() {
    Eigen::MatrixXcd crushed_matL;
    Eigen::MatrixXcd blockVts_AEM, blockVts_AEM1;
    std::string crushed_matL_file = "./tempData/freqIndice_0/mmap_files_matL.mtx";

    /*记录时间*/
    auto start = std::chrono::system_clock::now();
    if(!readMatrix(crushed_matL_file, crushed_matL, true)) std::cerr << "Read failed!" << std::endl;
    auto end = std::chrono::system_clock::now();
    std::chrono::duration<double> elapsed_seconds = end-start;
    size_t file_size = getFileSize(crushed_matL_file);
    spdlog::info("readMatrix time: {:.3f} s, speed: {:.3f} MB/s", elapsed_seconds.count(), file_size / elapsed_seconds.count() / 1024 / 1024);

    /*生成一个5*6随机的稀疏矩阵*/
    Eigen::SparseMatrix<double> spmat(5, 6);
    spmat.reserve(10);
    spmat.insert(0, 1) = 1;
    spmat.insert(1, 2) = 2;
    spmat.insert(2, 1) = 3;
    spmat.insert(3, 0) = 6;
    spmat.insert(3, 3) = 4;
    spmat.insert(4, 5) = 5;
    spmat.makeCompressed();
    std::cout<<"spmat:\n"<<spmat<<std::endl;

    Eigen::Map<Eigen::SparseMatrix<double>> spmat_map(spmat.rows(), spmat.cols(), spmat.nonZeros(), spmat.outerIndexPtr(), spmat.innerIndexPtr(), spmat.valuePtr());

    spdlog::info("spMat.valuePtr() = {}", spmat.valuePtr()[0]);
    spdlog::info("spmat_map.valuePtr() = {}", spmat_map.valuePtr()[0]);
    spmat.valuePtr()[0] = 10;
    spdlog::info("spMat.valuePtr() = {}", spmat.valuePtr()[0]);
    spdlog::info("spmat_map.valuePtr() = {}", spmat_map.valuePtr()[0]);
    spmat_map.valuePtr()[0] = 20;
    spdlog::info("spMat.valuePtr() = {}", spmat.valuePtr()[0]);
    spdlog::info("spmat_map.valuePtr() = {}", spmat_map.valuePtr()[0]);

    mmapSparseMatrix<double> mmapSpMat;
    mmapSpMat.write(spmat_map, "./tempData/freqIndice_0/mmap_files_spMat_example.mtx");
    spdlog::info("finished runing program!!!");
    return 0;
}