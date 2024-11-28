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

#endif // base_h
