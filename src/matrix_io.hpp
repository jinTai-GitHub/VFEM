#ifndef matrix_io_hpp
#define matrix_io_hpp

#include <iostream>
#include <complex>
#include <cstddef>
#include <concepts>
#include <type_traits>
#include <vector>
#include <fstream>
#include <memory>
#include <bit> /*std::endian*/
#define NOMINMAX  // 禁用 Windows min/max 宏,不然 std::min/max 会被编译器展开
#include <windows.h>
#include <fileapi.h>//CreateFileA
#include <Eigen/Dense>
#include <Eigen/Core>
#include <Eigen/SparseCore>
#include <string.h>//strcmp
#include <filesystem> /*文件库*/
#include <mutex> /*互斥锁*/
#include <variant>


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

/*模板特化*/
template <typename Scalar> struct index_type_mapper;
template <> struct index_type_mapper<int32_t&> { static constexpr uint8_t value = 0; using data_type = int32_t; };
template <> struct index_type_mapper<uint32_t&> { static constexpr uint8_t value = 1; using data_type = uint32_t; };
template <> struct index_type_mapper<int64_t&> { static constexpr uint8_t value = 2; using data_type = int64_t; };
template <> struct index_type_mapper<uint64_t&> { static constexpr uint8_t value = 3; using data_type = uint64_t; };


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
    for (size_t i = 0; i < count; ++i) {/*将数组中每个数组做大小端转换*/
        swap_bytes(data[i]);
    }
}

#pragma pack(push, 1)
struct MatrixHeader {
    char magic[7] = {'M','A','T','R','I','X', '\0'}; // 文件标识
    uint8_t version = 2;                        // 格式版本
    uint8_t data_type;                          // 0=bool, 1=int, 2=float, 3=double, 4=complex<float>, 5=complex<double>
    uint8_t endian_flag;                        // 0=小端, 1=大端
    uint64_t rows;                              // 矩阵行数,大于1字节，如果endian不一致需要转换
    uint64_t cols;                              // 矩阵列数,大于1字节，如果endian不一致需要转换
    char reserved[102] = {};                    // 预留空间  
};
#pragma pack(pop)
static_assert(sizeof(MatrixHeader) == 128, "MatrixHeader size must be 128 bytes");

#pragma pack(push, 1)
struct SPMatrixHeader {
    char magic[9] = "SPMATRIX";    // 文件标识 自动包含空终止符，大小为9
    uint8_t version = 2;           // 格式版本
    uint8_t data_type;             // 标量数据类型0=bool, 1=int, 2=float, 3=double, 4=complex<float>, 5=complex<double>
    uint8_t index_type;            // 标量数据类型0=int32_t, 1=uint32_t, 2=int64_t, 3=uint64_t
    uint8_t index_type_size;      // 索引数据类型大小, 
    uint8_t endian_flag;           // 字节序标志 0=小端, 1=大端
    uint64_t rows;                 // 矩阵行数, 8字节，如果endian不一致需要转换
    uint64_t cols;                 // 矩阵列数, 8字节，如果endian不一致需要转换
    uint64_t nnz;                  // 非零元素数量, 8字节，如果endian不一致需要转换
    uint64_t outerIndex_size;           // 外层索引数组大小, 8字节，如果endian不一致需要转换
    uint64_t innerIndex_size;           // 内层索引数组大小, 8字节，如果endian不一致需要转换
    uint64_t value_size;           // 值数组大小, 8字节，如果endian不一致需要转换
    char reserved[66] = {};        // 预留空间
};
#pragma pack(pop)
static_assert(sizeof(MatrixHeader) == 128, "SPMatrixHeader size must be 128 bytes");


template <supportScalar Scalar>
bool writeMatrix(const std::string& filename, const Scalar* data, size_t rows, size_t cols, bool use_mmap = true) {
    const size_t total_elements = rows * cols;
    const size_t data_size = total_elements * sizeof(Scalar);
    const size_t file_size = sizeof(MatrixHeader) + data_size;

    MatrixHeader header;
    header.data_type = data_type_mapper<Scalar>::value;
    header.endian_flag = bit_is_little() ? 0 : 1;/*字节序是否是小端还是大端*/
    header.rows = rows;
    header.cols = cols;
    /*检查文件路径文件夹是否存在*/
    std::filesystem::path file_path(filename);
    std::filesystem::path save_dir_path = file_path.parent_path();
    if (!std::filesystem::exists(save_dir_path)) std::filesystem::create_directories(save_dir_path);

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
            if (hMapping == NULL) {
                std::cerr << "CreateFileMapping failed: " << GetLastError() << std::endl;
                CloseHandle(hFile);
                return false;
            }
            // 映射文件视图 (MapViewOfFile)
            void* pData = MapViewOfFile(
                hMapping,            // 映射对象句柄
                FILE_MAP_READ | FILE_MAP_WRITE, // 访问权限
                0, 0,                // 文件偏移 (高32位和低32位)
                file_size            // 映射大小
            );

            if (pData == NULL) {
                std::cerr << "MapViewOfFile failed: " << GetLastError() << std::endl;
                CloseHandle(hMapping);
                CloseHandle(hFile);
                return false;
            }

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
                if (!file) {/*检查文件是否打开失败*/
                    std::cerr << "Write failed: !file e.q. TRUE"<< std::endl;
                    return false;
                }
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
        if (hFile == INVALID_HANDLE_VALUE) std::cerr << "CreateFileA: open file failed: " << GetLastError() << std::endl;
        
        /*获取文件大小*/
        LARGE_INTEGER fileSize;
        if (!GetFileSizeEx(hFile, &fileSize)) {
            std::cerr << "GetFileSizeEx failed: " << GetLastError() << std::endl;
            CloseHandle(hFile);
            return false;
        }
        const size_t file_size = static_cast<size_t>(fileSize.QuadPart);
        
        /*创建文件映射*/
        HANDLE hMapping = CreateFileMappingA(
            hFile,           // 文件句柄
            NULL,            // 安全属性
            PAGE_READONLY,  // 内存保护, 只读,需要和hFile权限一致
            0, 0,            // 文件大小 (0 表示使用文件实际大小)
            NULL             // 映射对象名称
        );
        if (hMapping == NULL) {
            std::cerr << "CreateFileMappingA: mapping file failed: " << GetLastError() << std::endl;
            CloseHandle(hFile);
            return false;
        }

        /*映射文件视图 (MapViewOfFile)*/
        // const size_t file_size = GetFileSize(hFile, NULL);/* 这个获取不准，是因为文件太大了吧?*/
        void* pData = MapViewOfFile(
            hMapping,            // 映射对象句柄
            FILE_MAP_READ,      // 访问权限
            0, 0,                // 文件偏移 (高32位和低32位)
            file_size            // 映射大小
        );

        if (pData == NULL) {
            std::cerr << "MapViewOfFile failed: " << GetLastError() << std::endl;
            CloseHandle(hMapping);
            CloseHandle(hFile);
            return false;
        }

        MatrixHeader header;
        MatrixHeader* headerPtr = reinterpret_cast<MatrixHeader*>(pData);
        std::memcpy(&header, pData, sizeof(header));
        /*可以检查一下*/
        if(strcmp(header.magic, "MATRIX") != 0) {
            std::cerr << "Invalid matrix file format" << std::endl;
            UnmapViewOfFile(pData);
            CloseHandle(hMapping);
            CloseHandle(hFile);
            return false;}
        if (header.data_type != data_type_mapper<Scalar>::value) {
            std::cerr << "Invalid data type!!" << std::endl;
            UnmapViewOfFile(pData);
            CloseHandle(hMapping);
            CloseHandle(hFile);
            return false;}
        /*是否需要转换字节序*/
        const bool need_swap = (header.endian_flag != (bit_is_little() ? 0 : 1));
        if (need_swap) {
            swap_bytes(header.rows);
            swap_bytes(header.cols);
        }
        /*检查文件大小是否足够*/
        size_t total_elements = header.rows * header.cols;
        size_t data_size = total_elements * sizeof(Scalar);
        size_t required_size = sizeof(header) + data_size;

        if (file_size < required_size) {
            std::cerr << "File size is too small. Expected: " << required_size << " bytes, got: " << file_size << " bytes." << std::endl;
            UnmapViewOfFile(pData);
            CloseHandle(hMapping);
            CloseHandle(hFile);
            return false;
        }

        data.resize(header.rows, header.cols);
        std::memcpy(data.data(), static_cast<char*>(pData)+ sizeof(header), data_size);
        if (need_swap) convert_if_needed(data.data(), total_elements, true);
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
        if(strcmp(header.magic, "MATRIX"/*这里要去掉\n做对比*/) != 0) {
            std::cerr << "Invalid matrix file format, not e.q. to MATRIX" << std::endl;
            file.close();
            return false;}
        if (header.data_type != data_type_mapper<Scalar>::value) {
            std::cerr << "Invalid data type!!" << std::endl;
            file.close();
            return false;}
        /*是否需要转换字节序*/
        const bool need_swap = (header.endian_flag != (bit_is_little() ? 0 : 1));
        if (need_swap) {/*只需要转换大于1字节的数据*/
            swap_bytes(header.rows);
            swap_bytes(header.cols);
        }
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
        if (need_swap) convert_if_needed(data.data(), total_elements, true);
        file.close();
    }
    return true;
}

template <supportScalar Scalar>
bool readMatrix(const std::string& filename, Eigen::VectorX<Scalar>& data, bool use_mmap = true){
    Eigen::MatrixX<Scalar> mat;
    if (!readMatrix(filename, mat, use_mmap)) return false;
    data = Eigen::Map<Eigen::VectorX<Scalar>>(mat.data(), mat.rows()*mat.cols());
    return true;
}

class MMapRAII {
private:
    // 存储所有活动的映射和它们的无效化回调
    std::vector<std::function<void()>> invalidation_callbacks_;
    mutable std::mutex mutex_;
public:
    // 创建映射并注册无效化回调
    template<typename MatrixFunc>
    auto createMapping(MatrixFunc matrix_creator) {
        // 创建矩阵
        auto matrix = matrix_creator();
        // 创建无效化标志的共享指针
        auto valid_flag = std::make_shared<bool>(true);
        {/*注册无效化回调*/
            std::lock_guard<std::mutex> lock(mutex_);
            invalidation_callbacks_.push_back([valid_flag]() {*valid_flag = false;});
        }
        // 返回包装的矩阵和有效性检查
        return std::make_pair(matrix, [valid_flag]() { return *valid_flag; });
    };
    
    MMapRAII() = default;
    // 销毁时调用所有无效化回调
    ~MMapRAII() {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto& callback : invalidation_callbacks_) {
            callback();
        }
    };
    
    // 禁止复制
    MMapRAII(const MMapRAII&) = delete;
    MMapRAII& operator=(const MMapRAII&) = delete;
};

template<typename Scalar>
class mmapSparseMatrix{
    private:
        MMapRAII raii_manager_;/*RAII管理器*/
        HANDLE hFile=NULL, hMapping=NULL;/*文件句柄, 文件映射句柄*/
        void* pData=NULL;/*映射文件视图 (MapViewOfFile)*/
        uint64_t file_size; /*文件大小*/

        inline bool openFile_write(const std::string& filename, HANDLE& hFile, DWORD dwDesiredAccess = GENERIC_READ | GENERIC_WRITE, DWORD dwShareMode = FILE_SHARE_READ, DWORD dwCreationDisposition = CREATE_ALWAYS) {
            hFile = CreateFileA(filename.c_str(),
                GENERIC_READ | GENERIC_WRITE, // 读写权限
                FILE_SHARE_READ,           // 共享模式
                NULL,                      // 安全属性
                CREATE_ALWAYS,             // 总是创建新文件
                FILE_ATTRIBUTE_NORMAL,     // 文件属性
                NULL                       // 模板文件句柄
            );
            if (hFile == INVALID_HANDLE_VALUE) {
                std::cerr << "openFile_write: CreateFile failed: " << GetLastError() << std::endl;
                return false;
            }
            return true;
        };

        inline bool openFile_read(const std::string& filename, HANDLE& hFile, DWORD dwDesiredAccess = GENERIC_READ | GENERIC_WRITE, DWORD dwShareMode = FILE_SHARE_READ, DWORD dwCreationDisposition = OPEN_EXISTING) {
            //只读权限 PAGE_READONLY
            hFile = CreateFileA(filename.c_str(),
                    dwDesiredAccess,            // 读写权限,
                    dwShareMode,                // 共享模式
                    NULL,                      // 安全属性
                    dwCreationDisposition,     // 打开现有文件
                    FILE_ATTRIBUTE_NORMAL,     // 文件属性
                    NULL                       // 模板文件句柄
                    );
            if (hFile == INVALID_HANDLE_VALUE) {
                std::cerr << "openFile_read: CreateFile failed: " << GetLastError() << std::endl;
                return false;
            }
            return true;
        };

        inline bool createFileMapping_RW(HANDLE& hFile_in, HANDLE& hMapping, const uint64_t& file_size, DWORD flProtect = PAGE_READWRITE) {
            DWORD high = (DWORD)(file_size >> 32);
            DWORD low = (DWORD)(file_size & 0xFFFFFFFF);
            hMapping = CreateFileMappingA(
                        hFile_in,                   // 使用系统分页文件
                        NULL,                       // 安全属性
                        flProtect,                  // 可读可写
                        high,                       // 高32位大小
                        low,                        // 低32位大小
                        NULL);  // 映射对象名称
            if (hMapping == NULL) {
                std::cerr << "createFileMapping_RW failed: " << GetLastError() << std::endl;
                return false;
            }
            return true;
        };

        inline bool mapFileView_RW(HANDLE& hMapping, void*& pData, const uint64_t& file_size, DWORD dwDesiredAccess= FILE_MAP_READ | FILE_MAP_WRITE, uint64_t file_offset = 0) {
            DWORD high = static_cast<DWORD>(file_offset >> 32);
            DWORD low = static_cast<DWORD>(file_offset & 0xFFFFFFFF);
            pData = MapViewOfFile(hMapping,                     // 映射对象句柄
                                dwDesiredAccess,                // 访问权限
                                high, low,                      // 文件偏移 (高32位和低32位)
                                file_size);                     // 映射大小
            if (pData== NULL) {
                std::cerr << "mapFileView_RW failed: " << GetLastError() << std::endl;
                return false;}
            return true;
        };

    public:
        SPMatrixHeader spHeader;
        std::string filename;
        Eigen::Index rows, cols, nnz;

        mmapSparseMatrix() {};
        ~mmapSparseMatrix() {/*关掉句柄，如果还有的话*/
            if (pData != NULL) UnmapViewOfFile(pData);/*解除文件映射*/
            if (hMapping != NULL) CloseHandle(hMapping);/*关闭文件映射*/
            if (hFile != NULL) CloseHandle(hFile);/*关闭文件*/
        };
        /// @brief 将稀疏矩阵写入指定的文件，如果文件不存在则创建新文件，存在则覆盖
        /// @param sparse_mtx Eigen::Map<Eigen::SparseMatrix<Scalar>>类型的稀疏矩阵Eigen::Map<Eigen::SparseMatrix<Scalar>> spmat_map(spmat.rows(), spmat.cols(), spmat.nonZeros(), spmat.outerIndexPtr(), spmat.innerIndexPtr(), spmat.valuePtr());
        /// @param filename std::string类型的文件名
        /// @return bool类型，表示是否成功写入文件
        inline bool write(Eigen::Map<Eigen::SparseMatrix<Scalar>> sparse_mtx, const std::string& filename) {
            /*如果本对象已经映射了一个矩阵了，释放重新处理*/
            this->~mmapSparseMatrix();
            /*生成 SPMatrixHeader */
            using eigen_index_type = decltype(sparse_mtx.outerIndexPtr()[0]);/*获取索引的数据类型*/
            this->spHeader.data_type = data_type_mapper<Scalar>::value;
            this->spHeader.index_type = index_type_mapper<eigen_index_type>::value;
            this->spHeader.index_type_size = sizeof(eigen_index_type);
            this->spHeader.endian_flag = bit_is_little() ? 0 : 1;/*字节序是否是小端还是大端*/
            this->spHeader.rows = sparse_mtx.rows();
            this->spHeader.cols = sparse_mtx.cols();
            this->spHeader.nnz  = sparse_mtx.nonZeros();
            this->spHeader.outerIndex_size = sparse_mtx.outerSize()+1; /* outerIndex 数组的大小,是矩阵总列数+1, 应该是 outerSize+1 */
            this->spHeader.innerIndex_size = sparse_mtx.nonZeros(); /* innerIndex 数组的大小,是矩阵非零元素个数 */
            this->spHeader.value_size = sparse_mtx.nonZeros();

            /*检查文件路径文件夹是否存在, 路径不存在则创建*/
            std::filesystem::path file_path(filename);
            std::filesystem::path save_dir_path = file_path.parent_path();
            if (!std::filesystem::exists(save_dir_path)) std::filesystem::create_directories(save_dir_path);

            /*打开文件*/
            if (!openFile_write(filename, this->hFile)) return false;
            
            /*计算文件大小*/
            file_size = sizeof(SPMatrixHeader) + this->spHeader.outerIndex_size*sizeof(eigen_index_type) + this->spHeader.innerIndex_size*sizeof(eigen_index_type) + this->spHeader.nnz*sizeof(Scalar);
            
            /*设置文件大小*/
            LARGE_INTEGER file_size_li;
            file_size_li.QuadPart = file_size;  // 设置文件大小
            if (!SetFilePointerEx(this->hFile, file_size_li, NULL, FILE_BEGIN)) {
            std::cerr << "SetFilePointerEx failed: " << GetLastError() << std::endl;
            return false;}
            SetEndOfFile(this->hFile);
            
            /*创建文件映射, default 读写模式*/
            if (!createFileMapping_RW(this->hFile, this->hMapping, file_size)) return false;

            /*将文件映射到内存, default 读写模式*/
            if (!mapFileView_RW(this->hMapping, this->pData, file_size)) return false;

            /*将稀疏矩阵写入文件*/
            memcpy(this->pData, &this->spHeader, sizeof(SPMatrixHeader));
            
            /*分块存储*/
            memcpy((char*)this->pData + sizeof(SPMatrixHeader), sparse_mtx.outerIndexPtr(), this->spHeader.outerIndex_size*sizeof(eigen_index_type));
            memcpy((char*)this->pData + sizeof(SPMatrixHeader)+ this->spHeader.outerIndex_size*sizeof(eigen_index_type), sparse_mtx.innerIndexPtr(), this->spHeader.innerIndex_size*sizeof(eigen_index_type));
            memcpy((char*)this->pData + sizeof(SPMatrixHeader)+ this->spHeader.outerIndex_size*sizeof(eigen_index_type) + this->spHeader.innerIndex_size*sizeof(eigen_index_type), sparse_mtx.valuePtr(), this->spHeader.nnz*sizeof(Scalar));

            return true;
        };

        /// @brief 从指定的文件中读取稀疏矩阵
        /// @param filename std::string类型的文件名
        inline bool read(const std::string& filename) {
            /*打开文件*/
            if (!openFile_read(filename, this->hFile)) return false; /*默认是读写*/

            /*获取文件大小*/
            LARGE_INTEGER fileSize_li;
            if (!GetFileSizeEx(hFile, &fileSize_li)) {
                std::cerr << "read: GetFileSizeEx failed: " << GetLastError() << std::endl;
                CloseHandle(hFile);
                return false;
            }
            this->file_size = static_cast<uint64_t>(fileSize_li.QuadPart);
        
            /*创建文件映射*/
            if (!createFileMapping_RW(this->hFile, this->hMapping, this->file_size)) return false;

            /*将文件映射到内存*/
            if (!mapFileView_RW(this->hMapping, this->pData, this->file_size)) return false;

            /*读取稀疏矩阵*/
            memcpy(&this->spHeader, this->pData, sizeof(SPMatrixHeader));

            /*可以检查一下*/
            if(strcmp(this->spHeader.magic, "SPMATRIX") != 0) {
                std::cerr << "Invalid matrix file format: not SPMATRIX!" << std::endl;
                return false;}
            if (this->spHeader.data_type != data_type_mapper<Scalar>::value) {
                std::cerr << "Invalid SPMATRIX data type!!" << std::endl;
                return false;}
            /*index_type 需要自己推算数据类型*/
            /*是否需要转换字节序*/
            const bool need_swap = (this->spHeader.endian_flag != (bit_is_little() ? 0 : 1));
            if (need_swap) {/*需要文件权限*/
                /*把文件改写了*/
                SPMatrixHeader* spHeader_ptr = reinterpret_cast<SPMatrixHeader*>(this->pData);
                /*header 中有6个大于一字节的数据，需要修改*/
                spHeader_ptr->endian_flag = bit_is_little() ? 0 : 1;
                swap_bytes(spHeader_ptr->rows);
                swap_bytes(spHeader_ptr->cols);
                swap_bytes(spHeader_ptr->nnz);
                swap_bytes(spHeader_ptr->outerIndex_size);
                swap_bytes(spHeader_ptr->innerIndex_size);
                swap_bytes(spHeader_ptr->value_size);
                memcpy(&this->spHeader, this->pData, sizeof(SPMatrixHeader));/*更新一下读取到的文件头*/
                /*数据中都是需要修改的*/
                char* outerIndexPtr_char = (char*)this->pData + sizeof(SPMatrixHeader);
                char* innerIndexPtr_char = outerIndexPtr_char + this->spHeader.outerIndex_size * sizeof(int32_t);
                char* valuePtr_char = innerIndexPtr_char + this->spHeader.innerIndex_size * sizeof(int32_t);
                convert_if_needed<int32_t>(reinterpret_cast<int32_t*>(outerIndexPtr_char), this->spHeader.outerIndex_size, true);
                convert_if_needed<int32_t>(reinterpret_cast<int32_t*>(innerIndexPtr_char), this->spHeader.innerIndex_size, true);
                convert_if_needed<Scalar>(reinterpret_cast<Scalar*>(valuePtr_char), this->spHeader.nnz, true);
            }            
            return true;
        };

        template<typename index_type>
        inline auto _create_mapping(){
            char* outerIndexPtr_char = (char*)this->pData + sizeof(SPMatrixHeader);
            char* innerIndexPtr_char = outerIndexPtr_char + this->spHeader.outerIndex_size * sizeof(index_type);
            char* valuePtr_char = innerIndexPtr_char + this->spHeader.innerIndex_size * sizeof(index_type);
            return Eigen::Map<Eigen::SparseMatrix<Scalar, Eigen::ColMajor, index_type>>(
                this->spHeader.rows, this->spHeader.cols, this->spHeader.nnz,
                reinterpret_cast<index_type*>(outerIndexPtr_char),
                reinterpret_cast<index_type*>(innerIndexPtr_char),
                reinterpret_cast<Scalar*>(valuePtr_char));
        };

        // 返回安全映射的函数
        inline auto getSafeMatrixMapping() {
            return raii_manager_.createMapping([this]() {return _create_mapping<int32_t>();});
        };

        /// @brief         /*创建 MMap 对象*/
        /// @brief auto mmapSPmatrix = std::make_shared<mmapSparseMatrix<double>>(stdString_filename); /*创建 MMap 对象*/
        /// @brief auto [spMatrix, spMatrix_isValid] = mmapSPmatrix->mmapMatrix(); /*获取安全引用*/
        /// @brief if (spMatrix_isValid) do something with spMatrix; /*使用安全引用*/
        /// @return std::tuple<Eigen::SparseMatrix<Scalar, Eigen::ColMajor, int32_t>, bool> 返回一个 tuple，第一个元素是稀疏矩阵，第二个元素是是否成功创建映射
        inline auto mmapMatrix() {
            return this->getSafeMatrixMapping();
        };

        inline mmapSparseMatrix(std::string filename) {this->read(filename);};

        /// @brief 释放资源
        inline void reset() {
            if (this->pData) UnmapViewOfFile(this->pData);
            if (this->hMapping) CloseHandle(this->hMapping);
            if (this->hFile) CloseHandle(this->hFile);
            this->pData = NULL;
            this->hMapping = NULL;
            this->hFile = NULL;
            /*raii的资源释放*/
            raii_manager_.~MMapRAII();
        };
};


template<typename Scalar>
inline bool simpleWriteSparseMatrix(const std::string& filename, Eigen::SparseMatrix<Scalar>& spMatrix) {
    mmapSparseMatrix<Scalar> mmapSpMat;
    std::string stdString_filename = filename+".tmp";
    Eigen::Map<Eigen::SparseMatrix<Scalar>> spMatMap(spMatrix.rows(), spMatrix.cols(), spMatrix.nonZeros(), spMatrix.outerIndexPtr(), spMatrix.innerIndexPtr(), spMatrix.valuePtr());
    if(mmapSpMat.write(spMatMap,filename)){
        std::rename(stdString_filename.c_str(), filename.c_str());
        mmapSpMat.~mmapSparseMatrix();
        return true;
    }else{
        mmapSpMat.~mmapSparseMatrix();
        return false;
    }
}

template<typename Scalar>
inline bool simpleReadSparseMatrix(const std::string& filename, Eigen::SparseMatrix<Scalar>& spMatrix) {
    auto mmapSPmatrix = std::make_shared<mmapSparseMatrix<Scalar>>(filename);
    auto [spMatrixLoad, spMatrix_isValid] = mmapSPmatrix->mmapMatrix();
    if (spMatrix_isValid()) {
        spMatrix = spMatrixLoad;/*这一步是很耗时的*/
        return true;
    }else {
        return false;
    }
}

#endif