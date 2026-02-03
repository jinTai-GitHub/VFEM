#ifndef jsonVFEM_H
#define jsonVFEM_H

#include "include/nlohmann/json.hpp" /* single include file*/
#include  <iostream>
#include  <fstream>
#include  <Eigen/Dense>
#include  <Eigen/Sparse>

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
    static void to_json(nlohmann::json& j, const Eigen::MatrixBase<Derived>& a)
    {
        j["cols"] = a.cols(); 
        j["rows"] = a.rows();
        j["type"] = "Eigen"; 
        
        Eigen::IOFormat CleanFmt( Eigen::FullPrecision, Eigen::DontAlign, ",", ";", "", "");
        std::stringstream ss; 
        ss << a.format(CleanFmt) ;
        j["data"] = ss.str(); 
    }
    template <typename Derived>
    static void from_json(const nlohmann::json& j, Eigen::MatrixBase<Derived>& output)
    {
        const int nrows = j.at("rows");
        const int ncols = j.at("cols");
        const std::string data = j.at("data");
        if( nrows ==0 || ncols ==0  ){
            output.resize( 0, 0 );
            return;
        }
        output.resize( nrows, ncols );
        std::cout<<"nrows = "<< output.rows() << " ncols = " << output.cols() << std::endl;
        std::cout<<"data = "<< data << std::endl;
        std::vector<std::string> all_rows = splitData__( data, ';' );
        std::cout<<"all_rows.size() = "<< all_rows.size() << std::endl;
        for( int r=0 ; r<all_rows.size() ; r++ ){
            std::vector<std::string> all_cols_for_this_row = splitData__( all_rows[r], ',' );
            std::cout<<"all_cols_for_this_row.size() = "<< all_cols_for_this_row.size() << std::endl;
            std::cout<<"element(0)_s = "<< all_cols_for_this_row[0] << std::endl;
            std::cout<<"element(0)_d= "<< std::stod( all_cols_for_this_row[0] ) << std::endl;
            for( int c=0 ; c<all_cols_for_this_row.size() ; c++ ){
                double val = std::stod( all_cols_for_this_row[c] );
                std::cout<<"output("<<r<<","<<c<<")_s = "<< output(r, c) << std::endl;
                output.coeffRef(r, c) = val;
                std::cout<<"output("<<r<<","<<c<<")_d = "<< output(r, c) << std::endl;
            }
        }
    }
}
#endif