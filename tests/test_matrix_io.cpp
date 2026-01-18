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
    CloseHandle(hFile);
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
    spdlog::info("outerSize:{}, innerSize:{}, nonZeros:{}",  spmat.outerSize(), spmat.innerSize(),spmat.nonZeros());

    Eigen::Map<Eigen::SparseMatrix<double>> spmat_map(spmat.rows(), spmat.cols(),spmat.nonZeros(), spmat.outerIndexPtr(), spmat.innerIndexPtr(), spmat.valuePtr());
    std::cout<<"spmat:\n"<<spmat<<std::endl;
    std::cout<<"spmat_map:\n"<<spmat_map<<std::endl;

    Eigen::Map<Eigen::VectorXi> outerIndex(spmat.outerIndexPtr(), spmat.outerSize()+1);
    Eigen::Map<Eigen::VectorXi> innerIndex(spmat.innerIndexPtr(), spmat.innerSize()+1);
    Eigen::Map<Eigen::VectorXd> value(spmat.valuePtr(), spmat.nonZeros());
    std::cout <<"spmat outerIndex:"<< outerIndex.transpose() << std::endl;
    std::cout <<"spmat innerIndex:"<< innerIndex.transpose() << std::endl;
    std::cout <<"spmat value     :"<< value.transpose() << std::endl;

    Eigen::VectorXi outerIndex_ram(7);
    Eigen::VectorXi innerIndex_ram(6);
    Eigen::VectorXd values_ram(6);
    outerIndex_ram << 0, 1, 3, 4, 5, 5, 6;
    innerIndex_ram << 3, 0, 2, 1, 3,4;
    values_ram << 6, 1, 3, 2, 4, 5;
    Eigen::Map<Eigen::SparseMatrix<double>> spmat_map_ram(spmat.rows(), spmat.cols(), 6, outerIndex_ram.data(), innerIndex_ram.data(), values_ram.data());
    Eigen::SparseMatrix<double> copy_spmat_ram = spmat_map_ram;
    std::cout<<"spmat_map_ram:\n"<<copy_spmat_ram<<std::endl;



    mmapSparseMatrix<double> mmapSpMat;
    std::string spmat_map_file = "./tempData/freqIndice_0/mmap_files_spMat_example.mtx";
/*
[2026-01-17 21:29:38.098] [ info] [11160]  ================================================================
[2026-01-17 21:29:38.099] [ info] [11160]  写稀疏矩阵
[2026-01-17 21:29:38.099] [ info] [11160]  ================================================================
*/
    start = std::chrono::system_clock::now();
        mmapSpMat.write(Eigen::Map<Eigen::SparseMatrix<double>>(spmat.rows(), spmat.cols(),spmat.nonZeros(), spmat.outerIndexPtr(), spmat.innerIndexPtr(), spmat.valuePtr()), spmat_map_file);
    end = std::chrono::system_clock::now();
    elapsed_seconds = end-start;
    mmapSpMat.~mmapSparseMatrix();
    file_size = getFileSize(spmat_map_file);
    spdlog::info("finished write spmatrix!!!,nnz:{}, fileSize:{}, timeCost: {:.3f} s, speed:{:.3f} MB/s", spmat.nonZeros(), file_size, elapsed_seconds.count(), file_size / elapsed_seconds.count() / 1024 / 1024);
/*
[2026-01-17 21:29:38.098] [ info] [11160]  ================================================================
[2026-01-17 21:29:38.099] [ info] [11160]  读取稀疏矩阵
[2026-01-17 21:29:38.099] [ info] [11160]  ================================================================
*/
    start = std::chrono::system_clock::now();
        /*创建 MMap 对象*/
        auto mmapSPmatrix = std::make_shared<mmapSparseMatrix<double>>(spmat_map_file);
        /*获取安全映射*/
        auto [spMatrix, spMatrix_isValid] = mmapSPmatrix->mmapMatrix();
    end = std::chrono::system_clock::now();
    elapsed_seconds = end-start;
    spdlog::info("finished read  spmatrix!!!, nnz:{}, fileSize:{}, timeCost: {:.3f} s, speed:{:.3f} MB/s", spMatrix.nonZeros(), file_size, elapsed_seconds.count(), file_size / elapsed_seconds.count() / 1024 / 1024);
/*
[2026-01-17 21:29:38.098] [ info] [11160]  ================================================================
[2026-01-17 21:29:38.099] [ info] [11160]  调用
[2026-01-17 21:29:38.099] [ info] [11160]  ================================================================
*/
    if (spMatrix_isValid()) {
        double spMatNorm = spMatrix.norm();
        Eigen::MatrixXd denseSpMat = spMatrix*1.0;
        spdlog::info("spMat_read.Norm = {}", spMatNorm);
        std::cout <<spmat.toDense() << '\n'<<  std::endl;
        std::cout <<denseSpMat << std::endl;

        Eigen::Map<Eigen::VectorXi> outerIndex_mmap(spMatrix.outerIndexPtr(), spMatrix.outerSize()+1);
        Eigen::Map<Eigen::VectorXi> innerIndex_mmap(spMatrix.innerIndexPtr(), spMatrix.innerSize()+1);
        Eigen::Map<Eigen::VectorXd> value_mmap(spMatrix.valuePtr(), spMatrix.nonZeros());
        std::cout <<"outerIndex:"<< outerIndex_mmap.transpose() << std::endl;
        std::cout <<"innerIndex:"<< innerIndex_mmap.transpose() << std::endl;
        std::cout <<"value     :"<< value_mmap.transpose() << std::endl;

    }else{
        spdlog::error("spMatrix_isValid() = false");
    }
    spdlog::info("finished runing program!!!");
    return 0;
}