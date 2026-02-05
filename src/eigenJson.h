#ifndef eiegnJson_H
#define eiegnJson_H

#include "include/nlohmann/json.hpp" /* single include file*/
#include  <iostream>
#include  <fstream>
#include  <Eigen/Dense>
#include  <Eigen/Sparse>


// ============================================
// 为 std::complex 添加 JSON 支持
// ============================================
namespace nlohmann {
    template<typename T>
    struct adl_serializer<std::complex<T>> {
        static void to_json(json& j, const std::complex<T>& c) {
            j = {c.real(), c.imag()};
            // 或者简化为数组: j = {c.real(), c.imag()};
        }
        static void from_json(const json& j, std::complex<T>& c) {
            if (j.is_array()) {
                c = std::complex<T>(j.at(0), j.at(1));
            }else{
                c = std::complex<T>(j.at("real"), j.at("imag"));
            }
        }
    };
}


// ============================================
// 1. Eigen 基础类型序列化
// ============================================
namespace Eigen {
    static std::vector<std::string>
    splitData__( std::string const& original, char separator ){
        std::vector<std::string> results;
        std::string::const_iterator start = original.begin();
        std::string::const_iterator end = original.end();
        std::string::const_iterator next = std::find( start, end, separator );
        while ( next != end ) {
            results.push_back( std::string( start, next ) );
            start = next + 1;
            next = std::find( start, end, separator );
        }
        results.push_back( std::string( start, next ) );
        return results;
    }

    template <typename Derived>
    static void eigen_to_json_impl(nlohmann::json& j, const Eigen::MatrixBase<Derived>& a)
    {
        j["cols"] = a.cols(); 
        j["rows"] = a.rows();
        using Scalar = typename Derived::Scalar;
        std::vector<Scalar> data;
        data.reserve(a.size());
        for (int i = 0; i < a.size(); ++i)
            data.push_back(a(i));
        j["data"] = data;
    }



    template <typename Derived>
    inline void to_json(nlohmann::json& j, const Eigen::MatrixBase<Derived>& a) {eigen_to_json_impl(j, a);}
    /*为常用的类型特化*/
    inline void to_json(nlohmann::json& j, const Eigen::MatrixXcd& a) {eigen_to_json_impl(j, a);}
    inline void to_json(nlohmann::json& j, const Eigen::MatrixXcf& a) {eigen_to_json_impl(j, a);}
    inline void to_json(nlohmann::json& j, const Eigen::MatrixXd& a) {eigen_to_json_impl(j, a);}
    inline void to_json(nlohmann::json& j, const Eigen::MatrixXf& a) {eigen_to_json_impl(j, a);}
    inline void to_json(nlohmann::json& j, const Eigen::MatrixXi& a) {eigen_to_json_impl(j, a);}
    inline void to_json(nlohmann::json& j, const Eigen::VectorXcd& a) {eigen_to_json_impl(j, a);}
    inline void to_json(nlohmann::json& j, const Eigen::VectorXcf& a) {eigen_to_json_impl(j, a);}
    inline void to_json(nlohmann::json& j, const Eigen::VectorXd& a) {eigen_to_json_impl(j, a);}
    inline void to_json(nlohmann::json& j, const Eigen::VectorXf& a) {eigen_to_json_impl(j, a);}
    inline void to_json(nlohmann::json& j, const Eigen::VectorXi& a) {eigen_to_json_impl(j, a);}

    inline void to_json(nlohmann::json& j, const Eigen::Matrix3cd& a) {eigen_to_json_impl(j, a);}
    inline void to_json(nlohmann::json& j, const Eigen::Matrix3cf& a) {eigen_to_json_impl(j, a);}
    inline void to_json(nlohmann::json& j, const Eigen::Matrix3d& a) {eigen_to_json_impl(j, a);}
    inline void to_json(nlohmann::json& j, const Eigen::Matrix3f& a) {eigen_to_json_impl(j, a);}
    inline void to_json(nlohmann::json& j, const Eigen::Matrix3i& a) {eigen_to_json_impl(j, a);}
    inline void to_json(nlohmann::json& j, const Eigen::Vector3cd& a) {eigen_to_json_impl(j, a);}
    inline void to_json(nlohmann::json& j, const Eigen::Vector3cf& a) {eigen_to_json_impl(j, a);}
    inline void to_json(nlohmann::json& j, const Eigen::Vector3d& a) {eigen_to_json_impl(j, a);}
    inline void to_json(nlohmann::json& j, const Eigen::Vector3f& a) {eigen_to_json_impl(j, a);}
    inline void to_json(nlohmann::json& j, const Eigen::Vector3i& a) {eigen_to_json_impl(j, a);}




    // 官方技巧：接受 const 引用，内部去 const，用 .derived().resize()
    // ============ 反序列化辅助模板 ============
    template <typename Derived>
    void eigen_from_json_impl(const nlohmann::json& j, const Eigen::MatrixBase<Derived>& mat_const)  // ① 收 const 引用
    {
        using Scalar = typename Derived::Scalar;
        
        // ② 去 const（因为要写入数据）
        Eigen::MatrixBase<Derived>& mat = const_cast<Eigen::MatrixBase<Derived>&>(mat_const);
        constexpr int R = Derived::RowsAtCompileTime;
        constexpr int C = Derived::ColsAtCompileTime;

        // 读取 JSON
        const int nrows = j.at("rows");
        const int ncols = j.at("cols");
        const std::vector<Scalar> data = j.at("data");
        
        // ③ 对派生类调用 resize（关键技巧！）
        //    - 如果是 MatrixXd/VectorXd：真正改变大小
        //    - 如果是 Matrix3d/Vector3d：无操作（大小固定）
        //    - 如果是 Block 表达式：报错（保护机制）

        if (R == Eigen::Dynamic && C == Eigen::Dynamic) {
            mat.derived().resize(nrows, ncols);
        }else if (R == Eigen::Dynamic) {
            mat.derived().resize(nrows*ncols/C, C);
        }else if (C == Eigen::Dynamic) {
            mat.derived().resize(R, nrows*ncols/R);
        }

        for (int i = 0; i < mat.size(); ++i) {
            mat(i) = static_cast<Scalar>(data[i]);
        }
    }
    
    template <typename Derived>
    inline void from_json(const nlohmann::json& j, const Eigen::MatrixBase<Derived>& mat_const) {eigen_from_json_impl(j, mat_const);}
    /*为常用的类型特化*/
    inline void from_json(const nlohmann::json& j, Eigen::MatrixXcd& mat) {eigen_from_json_impl(j, mat);}
    inline void from_json(const nlohmann::json& j, Eigen::MatrixXcf& mat) {eigen_from_json_impl(j, mat);}
    inline void from_json(const nlohmann::json& j, Eigen::MatrixXd& mat)  {eigen_from_json_impl(j, mat);}
    inline void from_json(const nlohmann::json& j, Eigen::MatrixXf& mat)  {eigen_from_json_impl(j, mat);}
    inline void from_json(const nlohmann::json& j, Eigen::MatrixXi& mat)  {eigen_from_json_impl(j, mat);}

    inline void from_json(const nlohmann::json& j, Eigen::VectorXcd& mat) {eigen_from_json_impl(j, mat);}
    inline void from_json(const nlohmann::json& j, Eigen::VectorXcf& mat) {eigen_from_json_impl(j, mat);}
    inline void from_json(const nlohmann::json& j, Eigen::VectorXd& mat)  {eigen_from_json_impl(j, mat);}
    inline void from_json(const nlohmann::json& j, Eigen::VectorXf& mat)  {eigen_from_json_impl(j, mat);}
    inline void from_json(const nlohmann::json& j, Eigen::VectorXi& mat)  {eigen_from_json_impl(j, mat);}

    inline void from_json(const nlohmann::json& j,  Eigen::Matrix3cd& a) {eigen_from_json_impl(j, a);}
    inline void from_json(const nlohmann::json& j,  Eigen::Matrix3cf& a) {eigen_from_json_impl(j, a);}
    inline void from_json(const nlohmann::json& j,  Eigen::Matrix3d& a) {eigen_from_json_impl(j, a);}
    inline void from_json(const nlohmann::json& j,  Eigen::Matrix3f& a) {eigen_from_json_impl(j, a);}
    inline void from_json(const nlohmann::json& j,  Eigen::Matrix3i& a) {eigen_from_json_impl(j, a);}
    inline void from_json(const nlohmann::json& j,  Eigen::Vector3cd& a) {eigen_from_json_impl(j, a);}
    inline void from_json(const nlohmann::json& j,  Eigen::Vector3cf& a) {eigen_from_json_impl(j, a);}
    inline void from_json(const nlohmann::json& j,  Eigen::Vector3d& a) {eigen_from_json_impl(j, a);}
    inline void from_json(const nlohmann::json& j,  Eigen::Vector3f& a) {eigen_from_json_impl(j, a);}
    inline void from_json(const nlohmann::json& j,  Eigen::Vector3i& a) {eigen_from_json_impl(j, a);}
}
#endif