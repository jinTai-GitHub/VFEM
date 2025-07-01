#include "../src/matrix_io.hpp"
#include <iostream>

int main() {
    constexpr size_t ROWS = 5;
    constexpr size_t COLS = 5;
    const size_t TOTAL = ROWS * COLS;
    
    // 创建测试矩阵 (双精度)
    auto matrix = std::make_unique<double[]>(TOTAL);
    for (size_t i = 0; i < TOTAL; ++i) {
        matrix[i] = static_cast<double>(i);
    }
    Eigen::Map<Eigen::MatrixX<double>> matrix_map(matrix.get(), ROWS, COLS);

    std::cout << "Matrix:\n"<<matrix_map << std::endl;

    if(!writeMatrix<double>("./test_matrix.bin", matrix.get(), ROWS, COLS, false)) {
        std::cerr << "Write failed!" << std::endl;
        return 1;
    }else{
        std::cout << "Write success!" << std::endl;
    }

    Eigen::MatrixX<double> read_matrix;
    if(!readMatrix("./test_matrix.bin", read_matrix, false)) {
        std::cerr << "Read failed!" << std::endl;
    }else{
        std::cout << "Read success!" << std::endl;
    }
    std::cout << "Matrix:\n"<<read_matrix << std::endl;
    std::cout << "finished" << std::endl;
    return 0;
}