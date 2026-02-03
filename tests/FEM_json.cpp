#include  "../src/jsonVFEM.h"
enum class DipoleType {
    Electric,   // 电偶极子 (电导率异常激励)
    Magnetic    // 磁偶极子 (感应磁场)
};

struct Dipole {
    DipoleType type = DipoleType::Electric;
    // 位置 (x, y, z) 单位：米
    Eigen::Vector3d position = Eigen::Vector3d::Zero();
    // 方向向量 (会自动归一化)
    Eigen::Vector3d direction = Eigen::Vector3d::UnitZ();
    // 电流矩 (I·L for electric, I·A·n for magnetic)
    // 频域：复数包含相位信息
    // 时域：幅值，相位通过time_delay实现
    std::complex<double> moment = std::complex<double>(1.0, 0.0);
    // 频率 (Hz)
    std::vector<double> frequencies = {0.0};
    // 时域延迟 (秒)，用于多源同步控制
    double time_delay = 0.0;
    // 便捷方法：归一化方向
    void normalizeDirection() {
        if (direction.norm() > 0) direction.normalize();
    }
};



int main(int argc, char *argv[]) {
    Eigen::MatrixXd A(2, 2);
    A << 1, 2,
         3, 4;
    nlohmann::json j;
    j["A"] = A;
    std::ofstream o("test.json");
    o << j.dump(4);
    o.close();

    std::ifstream i("test.json");
    i >> j;
    std::cout <<"     A = \n"<< A << std::endl;
    Eigen::MatrixXd B = j["A"];
    std::cout <<"load A= \n"<< B << std::endl;
    return 0;
}