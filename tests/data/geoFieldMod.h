#ifndef geoFieldMod_h
#define geoFieldMod_h
#include <iostream>
#include <vector>

// 定义一个函数，用于计算多项式的值
double poly1d(const std::vector<double> &coeffs, double &x){
    // 初始化输出值为多项式的第一个系数
    double out = coeffs[0];
    // 遍历多项式的系数
    for (int i = 1; i < coeffs.size(); i++){
        // 计算多项式的值
        out = out*x + coeffs[i];
    }
    // 返回多项式的值
    return out;
};

// 读取多项式系数文件
void readCoeffsOfMod(std::vector<std::vector<double>> &vecOfCoeffs,const std::string &filename, std::vector<std::string> &names){
    std::ifstream file(filename);
    assert(file.is_open());
    vecOfCoeffs.clear();
    names.clear();
    std::string lineName, lineCoeffs;
    std::vector<std::string> items;
    char delimiterOfCoeffs = ',';
    while (std::getline(file, lineName)){ //读取系数命名
        names.push_back(lineName.erase(0, 2)); //去掉行首的"# ",两个字符
        std::getline(file, lineCoeffs);
        std::vector<double> coeffsOfthisLine;
        std::istringstream sstream(lineCoeffs);
        std::string word;
        while (std::getline(sstream, word, delimiterOfCoeffs)) {
            coeffsOfthisLine.push_back(std::stod(word));//转化为double
        }
        vecOfCoeffs.push_back(coeffsOfthisLine);//一定要最后push整个系数，不能一开始放进去一部分然后填充。因为vector会改变内存位置的（没试验过）
    }
};
#endif