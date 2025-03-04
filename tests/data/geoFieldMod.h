#ifndef geoFieldMod_h
#define geoFieldMod_h
#include <iostream>
#include <vector>

// 定义一个函数，用于计算多项式的值
double poly1d(std::vector<double> &coeffs, double x){
    // 初始化输出值为多项式的第一个系数
    double out = coeffs[0];
    // 遍历多项式的系数
    for (int i = 1; i < coeffs.size(); i++){
        // 计算多项式的值
        out += out*x + coeffs[i];
    }
    // 返回多项式的值
    return out;
}

// 读取多项式系数文件
void readCoeffs(std::vector<double> &coeffs,const std::string &filename, std::vector<std::string> &names){
    std::ifstream file(filename);
    assert(file.is_open());
    std::string lineName, lineCoeffs;
    std::vector<std::string> items;
    while (std::getline(file, lineName)){ //读取系数命名
        std::string name = lineName.substr(0, lineName.find_first_of(' '));
        names.push_back(lineName);
    }
}








#endif