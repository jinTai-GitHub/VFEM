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
void readCoeffsOfMod(std::vector<std::vector<double>> &vecOfCoeffs, std::vector<std::vector<double>> &vecOfCoeffsRange, const std::string &filename, std::vector<std::string> &names){
    std::ifstream file(filename);
    assert(file.is_open());
    vecOfCoeffs.clear();
    names.clear();
    std::string lineName, lineCoeffs;
    std::vector<std::string> items;
    char delimiterOfCoeffs = ',';
    while (std::getline(file, lineName)){ //读取系数命名
        std::string word;
        std::istringstream headStream(lineName);
        std::getline(headStream, word, delimiterOfCoeffs);//读取名称
        names.push_back(word);
        std::vector<double> coeffsRangeOfthisLine;
        std::getline(headStream, word, delimiterOfCoeffs);//读取范围xmin
        coeffsRangeOfthisLine.push_back(std::stod(word));
        std::getline(headStream, word, delimiterOfCoeffs);//读取范围xmax
        coeffsRangeOfthisLine.push_back(std::stod(word));
        coeffsRangeOfthisLine.shrink_to_fit();
        vecOfCoeffsRange.push_back(coeffsRangeOfthisLine);//一定要最后push整个系数

        std::getline(file, lineCoeffs);
        std::vector<double> coeffsOfthisLine;
        std::istringstream sstream(lineCoeffs);
        while (std::getline(sstream, word, delimiterOfCoeffs)) {
            coeffsOfthisLine.push_back(std::stod(word));//转化为double
        }
        vecOfCoeffs.shrink_to_fit();
        vecOfCoeffs.push_back(coeffsOfthisLine);//一定要最后push整个系数，不能一开始放进去一部分然后填充。因为vector会改变内存位置的（没试验过）
    }
};


struct Pointp2d {
    double x;
    double y;
};
void readPolyons(const std::string &filename, std::vector<std::vector<Pointp2d>> &polygons){
    std::ifstream file(filename);
    assert(file.is_open());
    polygons.clear();
    std::string line;
    std::vector<Pointp2d> polygon;
    // int count=0;
    std::shared_ptr<spdlog::logger> logger=spdlog::get(GLOBAL_LOGGER_JINTAI);
    while (std::getline(file, line)){
        std::string word;
        std::istringstream sstream(line);
        Pointp2d point;
        polygon.clear();
        while (std::getline(sstream, word, ',')) {
            point.x = std::stod(word);
            std::getline(sstream, word, ',');
            point.y = std::stod(word);
            polygon.push_back(point);
        }
        polygon.shrink_to_fit();
        polygons.push_back(polygon);
        // if(count==1 || count==2){
        //     logger->info("polygon {}:", count);
        //     for (int i=0; i<polygon.size(); i++){
        //         logger->info("polygon {}, x:{:.6f}, y:{:.6f}", i, polygon[i].x, polygon[i].y);
        //     }
        // }
        // count++;
    }
}
bool pointInPolygon(const Pointp2d& testPoint, const std::vector<Pointp2d>& polygon) {
    int numVertices = polygon.size();
    if (numVertices < 3) return false; // 非多边形

    bool inside = false;
    double epsilon = 1e-6; // 浮点精度容差

    // 遍历多边形的每条边
    for (int i = 0; i < numVertices; ++i) {
        const Pointp2d& p1 = polygon[i];
        const Pointp2d& p2 = polygon[(i+1)%numVertices];

        // 检查测试点是否在顶点上
        if (std::abs(testPoint.x - p1.x) < epsilon && 
            std::abs(testPoint.y - p1.y) < epsilon) {
            return true; // 或根据需求返回false
        }

        //1)首先判断Q是否在直线P1P2上。
        //判断方法：用叉乘，QP1 × P1P2 = 0，即（Q - P1) *(P1 - P2) = 0;
        //2)考虑Q是否在P1P2的反向延迟线上，即Q在以P1、P2为对角顶点的矩形内。
        //判断方法：设Q(a, b)，P1(x1, y1)，P2（x2,y2)且x1<x2，y1<y2，则要求 x1 ≤ a ≤ x2，y1 ≤ b ≤ y2.
        if ( (std::abs((testPoint.x - p1.x)*(testPoint.y - p2.y)
                    -(testPoint.x - p2.x)*(testPoint.y - p1.y))< epsilon)
            && (testPoint.x - p1.x)*(testPoint.x  - p2.x) < 0
            && (testPoint.y - p1.y)*(testPoint.x - p2.y) < 0){
            return true; // 或根据需求返回false
        }

        // 射线相交判断（射线向右水平发射）
        if ((p1.y > testPoint.y) != (p2.y > testPoint.y)) { // Y范围跨越
            // 计算交点X坐标（避免除以零）
            double xIntersect;
            if (std::abs(p2.y - p1.y) < epsilon) { //边是水平线
                xIntersect = std::max(p1.x, p2.x);
                continue;
            }else{
                xIntersect = (p2.x - p1.x) * (testPoint.y - p1.y) / (p2.y - p1.y) + p1.x;
            }
            // // 精确处理顶点在射线上的情况
            // if (std::abs(p1.y - testPoint.y) < epsilon && p2.y > testPoint.y) {
            //     xIntersect = p1.x;
            // }
            // if (std::abs(p2.y - testPoint.y) < epsilon && p1.y > testPoint.y) {
            //     xIntersect = p2.x;
            // }
            if (testPoint.x < xIntersect) {//右端的射线
                inside = !inside; // 切换状态
            }
        }
    }
    return inside;
}

#endif