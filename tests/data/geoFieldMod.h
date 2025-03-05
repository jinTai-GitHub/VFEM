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
    while (std::getline(file, line)){
        std::string word;
        std::istringstream sstream(line);
        Pointp2d point;
        while (std::getline(sstream, word, ',')) {
            point.x = std::stod(word);
            std::getline(sstream, word, ',');
            point.y = std::stod(word);
            polygon.push_back(point);
        }
        polygon.shrink_to_fit();
        polygons.push_back(polygon);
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

        // 检查测试点是否在边线上（线段方程参数检验）
        double edgeLength = std::hypot(p2.x - p1.x, p2.y - p1.y);
        if (edgeLength < epsilon) continue; // 忽略零长度边

        double t = ((testPoint.x - p1.x)*(p2.x - p1.x) + 
                   (testPoint.y - p1.y)*(p2.y - p1.y)) / (edgeLength * edgeLength);

        if (t >= -epsilon && t <= 1.0 + epsilon) {
            Pointp2d projection = {
                p1.x + t*(p2.x - p1.x),
                p1.y + t*(p2.y - p1.y)
            };
            if (std::hypot(testPoint.x - projection.x, 
                          testPoint.y - projection.y) < epsilon) {
                return true; // 点在边线上
            }
        }

        // 射线相交判断（射线向右水平发射）
        if ((p1.y > testPoint.y) != (p2.y > testPoint.y)) { // Y范围跨越
            // 计算交点X坐标（避免除以零）
            double xIntersect = (p2.x - p1.x) * (testPoint.y - p1.y) / (p2.y - p1.y) + p1.x;

            // 处理垂直边的情况
            if (std::abs(p2.y - p1.y) < epsilon) {
                xIntersect = std::max(p1.x, p2.x);
            }

            // 精确处理顶点在射线上的情况
            if (std::abs(p1.y - testPoint.y) < epsilon && p2.y > testPoint.y) {
                xIntersect = p1.x;
            }
            if (std::abs(p2.y - testPoint.y) < epsilon && p1.y > testPoint.y) {
                xIntersect = p2.x;
            }

            if (testPoint.x < xIntersect) {
                inside = !inside; // 切换状态
            }
        }
    }
    return inside;
}

#endif