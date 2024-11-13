#include <iostream>
#include <cmath>
#include "dcsrch.h" // 包含 dcsrch 函数的头文件
// 定义目标函数
double objective_function(double x) {
    return x * x - 2 * x + 1; // 这是一个简单的二次函数
}

// 定义目标函数的导数
double objective_derivative(double x) {
    return 2 * x - 2; // 二次函数的导数
}

int main() {
    double stp = 1.0; // 初始步长
    double x = -10.0; // 初始点
    double f = objective_function(x); // 初始点的函数值
    // 初始点的导数值, 注意每一步必须为负的，正常情况下g^T * p < 0是必定满足的，这里需要注意是因为用解析表达式计算了
    double g = objective_derivative(x); 
    double ftol = 1e-10; // 函数值收敛容差
    double gtol = 1e-10; // 导数值收敛容差
    double xtol = 1e-10; // 自变量收敛容差
    char task[60] = "START"; // 任务标志
    double stpmin = 1e-6; //最小非负步长
    double stpmax = 1e20; //最大非负步长
    int isave[2]= {0, 0}; // 保存中间变量的数组
    double dsave[13] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};// 保存中间变量的数组
    // 调用 dcsrch
    int maxLoop =10;
    char loopFG[3];  // 注意：这里多一个字符来存储终止符 '\0'
    for (int idx=0; idx<maxLoop;idx++){
        DCSRCH(&stp, &f, &g, &ftol, &gtol, &xtol, task, &stpmin, &stpmax, isave, dsave);
        strncpy_s(loopFG, sizeof(loopFG), task, _TRUNCATE);//_TRUNCATE用来截断
        if(strcmp(loopFG, "FG")==0){
            f= objective_function(x+stp); // 更新点的函数值
            g = objective_derivative(x+stp); // 更新点的导数值
            // printf("loop: %d, stp:%f, x:%f, f:%f, g:%f\n", idx, stp, x+stp, f,g);
        }else{
            // printf("task: %s, cmp: %d\n", task,strcmp(loopFG, "FG"));
            // printf("END, stp:%f, x:%f, f:%f, g:%f\n", stp, x+stp, f,g);
            break;
        }
    }
    std::cout << "Minimum found at x = " << x + stp << std::endl;
    std::cout << "Minimum value = " << f << std::endl;
    return 0;
}