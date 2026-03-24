#ifndef base_h
#define base_h
#pragma warning (disable:4819) //忽视因为字符编码带来的warning
#if defined(_MSVC_LANG)// 特定于 MSVC 的代码
#define and &&
#define or ||
#define not !
#endif

#if defined(_MSVC_LANG)// 特定于 MSVC 的代码
    #define _USE_MATH_DEFINES
    #include <math.h>
#elif defined(__INTEL_COMPILER)// 特定于 Intel 编译器的代码
    #define _USE_MATH_DEFINES
    #include <math.h>
#elif defined(__GNUC__)// 特定于 g++ 编译器的代码
    #define _USE_MATH_DEFINES
    #include <math.h>
#else
    #define _USE_MATH_DEFINES
    #include <math.h>
#endif

#ifndef PRINT_LINE_NUMBER()
#define PRINT_LINE_NUMBER() std::cout<<"    "<< __FILE__ << ", Line: " << __LINE__ << std::endl
#endif

//spdlogs
#include "spdlog/spdlog.h"//日志库
#include "spdlog/sinks/basic_file_sink.h"//文件日志
#include "spdlog/sinks/stdout_color_sinks.h"//color need 应该是指多进程多线程之类的
#define GLOBAL_LOGGER_JINTAI "baseLog"//定义全局日志的名字
#define SPDLOG_ACTIVE_LEVEL SPDLOG_LOGGER_TRACE //打印文件名、函数名和行号
// #define SPDLOG_ACTIVE_LEVEL SPDLOG_LEVEL_INFO  // All DEBUG/TRACE statements will be removed by the pre-processor

//eigen3
#include "include/eigen3/Eigen/Dense"//Eigen库
#include "include/eigen3/Eigen/Core"
#include "include/eigen3/Eigen/Geometry"
#include "include/eigen3/Eigen/Sparse"
#define EIGEN_USE_MKL_ALL //Eigen 使用intel mkl 计算
#define EIGEN_VECTORIZE_SSE4_2 //Eigen 矢量化

typedef std::complex<double> COMPLEX128_t;

#define MANUAL_GAUSS_INTEGRAL_PTNUM false
#define MODEL_IS_ONLY_NOT_AIR false

#define ALWAYSE_USE_HPZ_TO_NOMALIZE  false

#define LOCK_GROUND_METERIAL false //是否锁定地面材质
#define DropFunction ture
#endif // base_h
