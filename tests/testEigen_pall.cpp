#define EIGEN_USE_MKL_ALL
#define EIGEN_VECTORIZE_AVX2

#include <Eigen/Dense>
#include <chrono>//计时
#include <iostream>
int main() {

    // 设置启用运行时动态调度线程
    // omp_set_dynamic(1);

    // omp_set_num_threads(std::thread::hardware_concurrency());

    Eigen::MatrixXd A = Eigen::MatrixXd::Random(300, 300);

    Eigen::MatrixXd B = Eigen::MatrixXd::Random(300, 300);

    auto start = std::chrono::high_resolution_clock::now();

    for (int i = 0; i < 5000; i++) {
        Eigen::MatrixXd C = A * B;          // 矩阵相乘
        C = A.inverse();                    // 求逆矩阵
        C = A + B;                          // 矩阵相加
        C = A.cwiseProduct(B);              // 矩阵a和b按元素相乘（对应于Matlab的 .* ）    
    }

    auto end = std::chrono::high_resolution_clock::now();

    std::chrono::duration<double> elapsed = end - start;

    std::cout << "Elapsed time: " << elapsed.count() << " s" << std::endl;
    system("pause");
}