cmake_minimum_required(VERSION 3.20...4.0)

project(VFEM_Project LANGUAGES C CXX Fortran)

set(CMAKE_BUILD_TYPE Release)  # Release / Debug # Release版本中不会启用assert

# 在release 中启用assert，不推荐
# set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -UNDEBUG")
# set(CMAKE_C_FLAGS_RELEASE "${CMAKE_C_FLAGS_RELEASE} -UNDEBUG")


if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
  message(FATAL_ERROR "Please use out of source build:
  cmake -B build")
endif()

# 1) 要求 C++20 以上，强制 Native 优化 -----------------------------
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# 关键：-O3 -march=native -DNDEBUG 对 Release 模式自动追加
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -DNDEBUG")
elseif(CMAKE_CXX_COMPILER_ID MATCHES "MSVC")
    set(CMAKE_CXX_FLAGS_RELEASE "/O2 /DNDEBUG")  # MSVC 无 march=native
elseif(CMAKE_CXX_COMPILER_ID MATCHES "IntelLLVM|Intel")
    # 用 /Q 开头或 -clang: 前缀，别再用 -fp-model 等 Linux-only 选项
    set(CMAKE_CXX_FLAGS_RELEASE
        "/O3 /Qstd=c++20 /DNDEBUG /Qopt-report:3 /Qopt-report-phase:vec")
endif()
# 1. 编译器优化选项
# ================================
# 调试模式
set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -O0 -g -DDEBUG")
# 发布模式（启用最大优化）
set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3 -DNDEBUG")
# 所有模式都添加的选项
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -march=native -ffast-math")


# + ----------------------- +
# | FIND EXTERNAL LIBRARIES |
# + ----------------------- +
find_package(Eigen3 3.0 REQUIRED)
message("-- Eigen3 version: " ${EIGEN3_VERSION_STRING})
message(STATUS "Found Eigen3: ${Eigen3_DIR}")

find_package(spdlog CONFIG REQUIRED )
message(STATUS "Found spdlog: ${spdlog_DIR}")

find_package(lbfgspp CONFIG REQUIRED)
message(STATUS "Found lbfgspp: ${lbfgspp_DIR}")

find_package(MUMPS CONFIG REQUIRED)
# find_package(SCOTCH CONFIG REQUIRED)
# find_package(METIS REQUIRED COMPONENTS ParMETIS)
find_package(SCOTCH CONFIG REQUIRED)
find_package(METIS REQUIRED COMPONENTS ParMETIS)

# 设置编译选项（对应原批处理中的编译参数）
set(COMMON_FLAGS "/Zi /O2 /EHsc -w -DAdd_ /DWIN32 /D_WINDOWS -inline-forceinline -MD")
set(CMAKE_CXX_FLAGS "${COMMON_FLAGS} -Qstd=c++20 ")
set(CMAKE_Fortran_FLAGS "/Zi")
# 设置Eigen3 加速
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -DEIGEN_USE_MKL_ALL -DEIGEN_USE_THREADS -DEIGEN_USE_OPENMP -march=native -fopenmp")
set(CMAKE_Fortran_FLAGS "${CMAKE_Fortran_FLAGS} -DEIGEN_USE_MKL_ALL -DEIGEN_USE_THREADS -DEIGEN_USE_OPENMP -march=native -fopenmp")


# 定义要编译的源文件列表（添加您的实际源文件）
set(SOURCE_FILES
    # "./modern_WFEM_inversion01.cpp"     # 替换为实际源文件名
    # "./modern_WFEM_inversion2026.cpp"     # 替换为实际源文件名
    # "./modern_WFEM_inversion2026_LBFGS.cpp"
    # "modern_WFEM_inversion2026_GN.cpp"
    # "modern_WFEM_inversion2026_GN_bigArea.cpp"
    # "FEM_json.cpp"
    # "FEM_joint.cpp"
    # "FEM_jointTwoMethod.cpp"
    "phdThesis_ch4_01.cpp"
    # "FEM_jointTwoMethod_genGrid_for_LiuRong.cpp"
    # "modern_WFEM_inversion2026_GN_underground.cpp"
    # "./modern_WFEM_validity.cpp"     # 替换为实际源文件名
    # "./modern_AEM_validity.cpp"     # 替换为实际源文件名
    # "./modern_AEM_inversion01.cpp"     # 替换为实际源文件名
    # "./modern_AEM_inversion_biggerArea.cpp"     # 替换为实际源文件名
    # "./test_KrylovSolver.cpp" # 测试Krylov求解器
    # "./modern_AEM_oocTest.cpp"    # 检查ooc模式下是否正常运行
    # "./test_matrix_io.cpp"     # 替换为实际源文件名
    #  "./testMPI.cpp" 
    # "./testSolver.cpp"
    # 添加更多源文件...
)

# # 为每个源文件创建可执行目标
foreach(source ${SOURCE_FILES})
    get_filename_component(TARGET_NAME ${source} NAME_WE)
    set(EXE_NAME ${TARGET_NAME})

    # 创建可执行文件
    add_executable(${EXE_NAME} ${source})
    message(STATUS "Adding executable: ${EXE_NAME}")
    message(STATUS "CMakeFiles: ${CMakeFiles}")
    target_link_libraries(${EXE_NAME} PRIVATE MUMPS::MUMPS Eigen3::Eigen spdlog::spdlog lbfgspp)
    # 输出成功信息
    add_custom_command(TARGET ${EXE_NAME} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E echo "Compilation and linking completed successfully.")
    
endforeach()

# # 设置默认 MPI 进程数（原脚本默认值为63）
# if(NOT DEFINED MPI_NODES)
#     set(MPI_NODES 63)
# endif()
# message(STATUS "MPI_NODES=${MPI_NODES}")