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
    if (hFile == INVALID_HANDLE_VALUE){
        std::cerr << "getFileSize CreateFileA: open file failed: " << GetLastError() << std::endl;
        return 0;
    }
       
    /*获取文件大小*/
    LARGE_INTEGER fileSize;
    if (!GetFileSizeEx(hFile, &fileSize)) {
        std::cerr << "getFileSize GetFileSizeEx failed: " << GetLastError() << std::endl;
        CloseHandle(hFile);
        return 0;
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
    spdlog::info("spMat_write.Norm = {}", spmat.norm());

    mmapSparseMatrix<double> mmapSpMat;
    std::string spmat_map_file = "./tempData/freqIndice_0/mmap_files_spMat_example.mtx";

    // /*写matrix*/
    start = std::chrono::system_clock::now();
        mmapSpMat.write(Eigen::Map<Eigen::SparseMatrix<double>>(spmat.rows(), spmat.cols(),spmat.nonZeros(), spmat.outerIndexPtr(), spmat.innerIndexPtr(), spmat.valuePtr()), spmat_map_file);
    end = std::chrono::system_clock::now();
    elapsed_seconds = end-start;
    file_size = getFileSize(spmat_map_file);
    spdlog::info("finished write matrix!!!,nnz:{}, fileSize:{}, timeCost: {:.3f} s, speed:{:.3f} MB/s", spmat.nonZeros(), file_size, elapsed_seconds.count(), file_size / elapsed_seconds.count() / 1024 / 1024);

    
    // start = std::chrono::system_clock::now();
    //     /*创建 MMap 对象*/
    //     auto mmapSPmatrix = std::make_shared<mmapSparseMatrix<double>>(spmat_map_file);
    //     /*获取安全映射*/
    //     auto [spMatrix, spMatrix_isValid] = mmapSPmatrix->mmapMatrix();
    // end = std::chrono::system_clock::now();
    // elapsed_seconds = end-start;
    // spdlog::info("finished read  spmatrix!!!, nnz:{}, fileSize:{}, timeCost: {:.3f} s, speed:{:.3f} MB/s", spMatrix.nonZeros(), file_size, elapsed_seconds.count(), file_size / elapsed_seconds.count() / 1024 / 1024);

    // /*调用*/
    // if (spMatrix_isValid()) {
    //     double spMatNorm = spMatrix.norm();
    //     spdlog::info("spMat_read.Norm = {}", spMatNorm);
    // }else{
    //     spdlog::error("spMatrix_isValid() = false");
    // }

    spdlog::info("finished runing program!!!");
    return 0;
}