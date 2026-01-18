#ifndef MUMPSPP_H
#define MUMPSPP_H


#include "Eigen/Dense"
#include "unsupported/Eigen/MatrixFunctions"
#include "Eigen/Core"
#include "Eigen/Sparse"
#include "LoggerSpdlog.h"// 日志记录器

#include <stdexcept>
#include <string>
#include <stdio.h>
#include <complex>
#include <filesystem> /*核外模式*/


#include "../src/MUMPSpp.h" /*用来求解 （K+iwM)的逆*/


namespace bLanczopp {
//--------------------------
// 类型别名（核心模板元编程）
// --------------------------
template <typename Scalar> struct MumpsTypes; // 主模板声明（不可用，强制显式特化）
template <> struct MumpsTypes<double> {
    using MUMPS_STRUC = DMUMPS_STRUC_C;
    using mumps_data_type = double;
    static constexpr auto& mumps_exec = dmumps_c; 
    static constexpr MPI_Datatype mpi_type = MPI_DOUBLE;};
template <>struct MumpsTypes<float> {
    using MUMPS_STRUC = SMUMPS_STRUC_C;
    using mumps_data_type = float;
    static constexpr auto& mumps_exec = smumps_c; 
    static constexpr MPI_Datatype mpi_type = MPI_FLOAT;};
template <> struct MumpsTypes<std::complex<double>> {
    using MUMPS_STRUC = ZMUMPS_STRUC_C;
    using mumps_data_type = ZMUMPS_COMPLEX;
    static constexpr auto& mumps_exec = zmumps_c; 
    static constexpr MPI_Datatype mpi_type = MPI_DOUBLE_COMPLEX;};
template <> struct MumpsTypes<std::complex<float>> {
    using MUMPS_STRUC = CMUMPS_STRUC_C;
    using mumps_data_type = CMUMPS_COMPLEX;
    static constexpr auto& mumps_exec = cmumps_c; 
    static constexpr MPI_Datatype mpi_type = MPI_COMPLEX;};



template <typename Scalar>
class BlockLanczos :public logsNS::Logger {
public:
    // --------------------------
    // 类型别名（核心模板元编程）
    // --------------------------
    using MUMPS_STRUC = typename MumpsTypes<Scalar>::MUMPS_STRUC;
    using mumps_data_type = typename MumpsTypes<Scalar>::mumps_data_type;
    static constexpr auto& mumps_exec = MumpsTypes<Scalar>::mumps_exec;
    static constexpr MPI_Datatype mpi_type = MumpsTypes<Scalar>::mpi_type;




}


}



#endif