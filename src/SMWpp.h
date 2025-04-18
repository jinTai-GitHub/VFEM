#ifndef SMWPP_H
#define SMWPP_H
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <mpi.h>
#include "spdlog/spdlog.h"//日志库
#include "spdlog/sinks/basic_file_sink.h"//文件日志
#include "spdlog/sinks/stdout_color_sinks.h"//color need 应该是指多进程多线程之类的
#include <vector>
#include <complex>

namespace SMWpp {
    template<typename Scalar>
    class ShermanMorrisonWoodburySolver {
    public:
        using MatrixType = Eigen::SparseMatrix<Scalar>;
        using VectorType = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;
        using ComplexType = std::complex<typename std::conditional<std::is_same<Scalar, double>::value, double, float>::type>;
    
        ShermanMorrisonWoodburySolver(MPI_Comm comm);
        ~ShermanMorrisonWoodburySolver();
        
        void set_logger(std::shared_ptr<spdlog::logger> logger) noexcept; // 设置日志器

        bool initialize(const MatrixType& matJacobi, const VectorType& vecR, const VectorType& vecUpdateDx, const MatrixType& matWy, const std::vector<MatrixType>& listMatWxTWx);
    
        bool solve(const VectorType& vecXref, const VectorType& lambdas, VectorType& vecX, VectorType& vecDx);
    
    private:
        MPI_Comm comm_;
        int rank_;
        int size_;
        std::shared_ptr<spdlog::logger> logger_;
        MatrixType matJacobi_;
        VectorType vecR_;
        VectorType vecUpdateDx_;
        MatrixType matWy_;
        std::vector<MatrixType> listMatWxTWx_;
        MatrixType matInv_;
        bool isInitialized_{false};
        void log(spdlog::level::level_enum lvl, const char* fmt, Args&&... args); // 日志记录函数
    };

}

#endif SMWPP_H