#ifndef TIMECOUNT_HPP
#define TIMECOUNT_HPP
#include <vector>
#include <chrono>//计时

/// @brief 用来记录时间，计算时间差
/// @param jobName std::string 记录的handle,记录任务名
/// @return 第一次调用时，会记录时间返回0.0，第二次调用时，会计算并返回时间差t 以微秒 us 记录， 1 s = 1e6 us
double evalTimeInfoChrono(std::string jobName="job001"){
    static std::vector<std::chrono::high_resolution_clock::time_point> start;
    static std::vector<std::string> jobNames;
    std::chrono::high_resolution_clock::time_point nowTime = std::chrono::high_resolution_clock::now();
    //寻找jobName,是否存在于其中
    auto it = std::find(jobNames.begin(), jobNames.end(), jobName);
    if (it == jobNames.end()) {//没有这个名字的任务，就添加进去，开始计时
        jobNames.push_back(jobName);
        start.push_back(nowTime);
        return 0.0;
    }else{//找到了,从列表删除这个jobNames
        int index = std::distance(jobNames.begin(), it);
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(nowTime - start[index]);
        start.erase(start.begin() + index);
        jobNames.erase(jobNames.begin() + index);
        return duration.count();
    }//endIF
}
#endif 