#ifndef matrix_io_hpp
#define matrix_io_hpp

#include <iostream>
#include <complex>
#include <cstddef>
#include <concepts>
#include <type_traits>
#include <vector>
#include <filesystem>
#include <fstream>
#include <memory>
#include <bit> /*std::endian*/
#include <windows.h>
#include <fileapi.h>//CreateFileA
#include <Eigen/Dense>
#include <Eigen/Core>
#include <string.h>//strcmp

namespace fs = std::filesystem;

/*设置支持的数据类型*/
template <typename Scaler>
concept supportScalar = requires {
    requires std::is_same_v<Scaler, bool> ||
    std::is_same_v<Scaler, int> ||
    std::is_same_v<Scaler, float> ||
    std::is_same_v<Scaler, double> ||
    std::is_same_v<Scaler, std::complex<float>> ||
    std::is_same_v<Scaler, std::complex<double>>;
};

/*模板特化*/
template <typename Scalar> struct data_type_mapper;
template <> struct data_type_mapper<bool> { static constexpr uint8_t value = 0; using data_type = bool; };
template <> struct data_type_mapper<int> { static constexpr uint8_t value = 1; using data_type = int; };
template <> struct data_type_mapper<float> { static constexpr uint8_t value = 2; using data_type = float; };
template <> struct data_type_mapper<double> { static constexpr uint8_t value = 3; using data_type = double; };
template <> struct data_type_mapper<std::complex<float>> { static constexpr uint8_t value = 4; using data_type = std::complex<float>; };
template <> struct data_type_mapper<std::complex<double>> { static constexpr uint8_t value = 5; using data_type = std::complex<double>; };

// 字节序检测与转换，利用std::endian
inline bool bit_is_little() noexcept {
    return std::endian::native == std::endian::little;
}

template<typename T>
void swap_bytes(T& value) noexcept {
    uint8_t* bytes = reinterpret_cast<uint8_t*>(&value);
    std::reverse(bytes, bytes + sizeof(T));
}

template<typename T>
void convert_if_needed(T* data, size_t count, bool source_is_different) {
    if (!source_is_different) return;
    for (size_t i = 0; i < count; ++i) {
        swap_bytes(data[i]);
    }
}

#pragma pack(push, 1)
struct MatrixHeader {
    char magic[7] = {'M','A','T','R','I','X', '\0'}; // 文件标识
    uint8_t version = 2;                        // 格式版本
    uint8_t data_type;                          // 0=bool, 1=int, 2=float, 3=double, 4=complex<float>, 5=complex<double>
    uint8_t endian_flag;                        // 0=小端, 1=大端
    uint64_t rows;                              // 矩阵行数
    uint64_t cols;                              // 矩阵列数
    char reserved[102] = {};                    // 预留空间  
};
#pragma pack(pop)
static_assert(sizeof(MatrixHeader) == 128, "MatrixHeader size must be 128 bytes");


template <supportScalar Scalar>
bool writeMatrix(const std::string& filename, const Scalar* data, size_t rows, size_t cols, bool use_mmap = true) {
    const size_t total_elements = rows * cols;
    const size_t data_size = total_elements * sizeof(Scalar);
    const size_t file_size = sizeof(MatrixHeader) + data_size;

    MatrixHeader header;
    header.data_type = data_type_mapper<Scalar>::value;
    header.endian_flag = bit_is_little() ? 0 : 1;
    header.rows = rows;
    header.cols = cols;

    try {
        if (use_mmap) {
            // 1. 创建文件
            HANDLE hFile = CreateFileA(
                filename.c_str(),                  // 文件名
                GENERIC_READ | GENERIC_WRITE, // 读写权限
                FILE_SHARE_READ,           // 共享模式
                NULL,                      // 安全属性
                CREATE_ALWAYS,             // 总是创建新文件
                FILE_ATTRIBUTE_NORMAL,     // 文件属性
                NULL                       // 模板文件句柄
            );

            if (hFile == INVALID_HANDLE_VALUE) {
                std::cerr << "CreateFile failed: " << GetLastError() << std::endl;
                return false;
            }

            /*设置文件大小*/
            LARGE_INTEGER file_size_li;
            file_size_li.QuadPart = file_size;  // 设置文件大小
            SetFilePointerEx(hFile, file_size_li, NULL, FILE_BEGIN);
            SetEndOfFile(hFile);

            /*创建文件映射*/
            HANDLE hMapping = CreateFileMappingA(
                hFile,           // 文件句柄
                NULL,            // 安全属性
                PAGE_READWRITE,  // 内存保护
                0, 0,            // 文件大小 (0 表示使用文件实际大小)
                NULL             // 映射对象名称
            );
            // 映射文件视图 (MapViewOfFile)
            void* pData = MapViewOfFile(
                hMapping,            // 映射对象句柄
                FILE_MAP_READ | FILE_MAP_WRITE, // 访问权限
                0, 0,                // 文件偏移 (高32位和低32位)
                file_size            // 映射大小
            );
            std::memcpy(pData, &header, sizeof(header));
            std::memcpy(static_cast<char*>(pData)+ sizeof(header), data, data_size);
            UnmapViewOfFile(pData);
            CloseHandle(hMapping);
            CloseHandle(hFile);
        }else {
            std::ofstream file(filename, std::ios::binary | std::ios::trunc);
            if (!file) {
                std::cerr << "CreateFile failed..."<< std::endl;
                return false;
            }
            file.write(reinterpret_cast<const char*>(&header), sizeof(header));
            // 分块写入 (每块1GB)
            const size_t block_size = 1ULL << 30; // 1GB
            const size_t elements_per_block = block_size / sizeof(Scalar);
            const char* src = reinterpret_cast<const char*>(data);
            
            for (size_t offset = 0; offset < total_elements; offset += elements_per_block) {
                size_t remaining = total_elements - offset;
                size_t to_write = remaining < elements_per_block ? remaining : elements_per_block;
                file.write(src + offset * sizeof(Scalar), to_write * sizeof(Scalar));
                if (!file) return false;
            }
            file.close();
        }
    } catch (...) {
        std::cout << "write_matrix failed!" << std::endl;
        return false;
    }
    return true;
}

template <supportScalar Scalar>
bool readMatrix(const std::string& filename, Eigen::MatrixX<Scalar>& data, bool use_mmap = true) {

    if (use_mmap) {
        /*打开文件*/
        HANDLE hFile = CreateFileA(
            filename.c_str(),                  // 文件名
            GENERIC_READ, // 读写权限
            FILE_SHARE_READ,           // 共享模式
            NULL,                      // 安全属性
            OPEN_EXISTING,             // 打开现有文件
            FILE_ATTRIBUTE_NORMAL,     // 文件属性
            NULL                       // 模板文件句柄
        );

        if (hFile == INVALID_HANDLE_VALUE) {
            std::cerr << "CreateFileA: open file failed: " << GetLastError() << std::endl;
        }
        std::cout<<"CreateFileA: open file success"<<std::endl;
        /*创建文件映射*/
        HANDLE hMapping = CreateFileMappingA(
            hFile,           // 文件句柄
            NULL,            // 安全属性
            PAGE_READWRITE,  // 内存保护
            0, 0,            // 文件大小 (0 表示使用文件实际大小)
            NULL             // 映射对象名称
        );
        std::cout<<"hMapping success"<<std::endl;
        /*映射文件视图 (MapViewOfFile)*/
        const size_t file_size = GetFileSize(hFile, NULL);
        void* pData = MapViewOfFile(
            hMapping,            // 映射对象句柄
            FILE_MAP_READ | FILE_MAP_WRITE, // 访问权限
            0, 0,                // 文件偏移 (高32位和低32位)
            file_size            // 映射大小
        );
        std::cout<<"MapViewOfFile success"<<std::endl;
        MatrixHeader header;
        std::cout<<"memcpy header..."<<std::endl;
        MatrixHeader* headerPtr = static_cast<MatrixHeader*>(pData);
        std::memcpy(&header, pData, sizeof(header));
        /*可以检查一下*/
        std::cout<<"check file ..."<<std::endl;
        if(strcmp(header.magic, "MATRIX") != 0) {
            std::cerr << "Invalid matrix file format" << std::endl;
            return false;}
        std::cout<<"check file datatype..."<<std::endl;
        if (header.data_type != data_type_mapper<Scalar>::value) {
            std::cerr << "Invalid data type!!" << std::endl;
            return false;}
        std::cout<<"check file success"<<std::endl;
        data.resize(header.rows, header.cols);
        size_t total_elements = header.rows * header.cols;
        size_t data_size = total_elements * sizeof(Scalar);
        std::memcpy(data.data(), static_cast<Scalar*>(pData)+ sizeof(header), data_size);
        UnmapViewOfFile(pData);
        CloseHandle(hMapping);
        CloseHandle(hFile);
    }else{
        std::ifstream file(filename, std::ios::binary);
        if (!file) {
            std::cerr << "open file failed" << std::endl;
            return false;
        }
        MatrixHeader header;
        file.read(reinterpret_cast<char*>(&header), sizeof(header));
        if(strcmp(header.magic, "MATRIX\n") != 0) {
            std::cerr << "Invalid matrix file format" << std::endl;
            return false;}
        if (header.data_type != data_type_mapper<Scalar>::value) {
            std::cerr << "Invalid data type!!" << std::endl;
            return false;}
        data.resize(header.rows, header.cols);
        // 分块读取 (每块1GB)
        const size_t block_size = 1ULL << 30; // 1GB
        const size_t total_elements = header.rows * header.cols;
        const size_t elements_per_block = block_size / sizeof(Scalar);

        for (size_t offset = 0; offset < total_elements; offset += elements_per_block) {
            size_t remaining = total_elements - offset;
            size_t to_read = remaining<elements_per_block ? remaining : elements_per_block;
            file.read(reinterpret_cast<char*>(data.data()) + offset * sizeof(Scalar), to_read * sizeof(Scalar));
            if (!file) return false;
        }
        file.close();
    }
    return true;
}


#endif