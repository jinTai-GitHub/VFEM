#ifndef LoggerSpdlog_h
#define LoggerSpdlog_h


#include <spdlog/fmt/ostr.h> // Required for Eigen support
#include  <Eigen/Dense>
#include  <Eigen/Sparse>
/*通用vector的formatter  让 fmt 能用 range 格式打印 vector, 可以调用 log(spdlog::level::level_enum lvl, const char* fmt, std::vector<T> vector);*/
//为 Eigen 特化 formatter（必须在 spdlog 之前！）
template <typename T>
struct fmt::formatter<T, std::enable_if_t<std::is_base_of_v<Eigen::DenseBase<T>, T>>>: fmt::ostream_formatter {};
// 为具体类型显式特化，而非 SFINAE
template <>
struct fmt::formatter<Eigen::MatrixXd> : fmt::ostream_formatter {};
template <>
struct fmt::formatter<Eigen::VectorXd> : fmt::ostream_formatter {};
template <>
struct fmt::formatter<Eigen::Matrix3d> : fmt::ostream_formatter {};
template <>
struct fmt::formatter<Eigen::Vector3d> : fmt::ostream_formatter {};
#include "spdlog/spdlog.h"//日志库
#include "spdlog/sinks/basic_file_sink.h"//文件日志
#include "spdlog/sinks/stdout_color_sinks.h"//color need 应该是指多进程多线程之类的
#include "spdlog/fmt/bundled/ranges.h" // 支持容器格式化

namespace spdlog {
namespace level {
    inline void to_json(nlohmann::json& j, const level_enum& l) {
        switch (l) {
            case trace:    j = "trace"; break;
            case debug:    j = "debug"; break;
            case info:     j = "info"; break;
            case warn:     j = "warn"; break;
            case err:      j = "err"; break;
            case critical: j = "critical"; break;
            case off:      j = "off"; break;
            case n_levels: j = nullptr; break;
        }
    }

    inline void from_json(const nlohmann::json& j, level_enum& l) {
        auto s = j.get<std::string>();
        if (s == "trace") l = trace;
        else if (s == "debug") l = debug;
        else if (s == "info") l = info;
        else if (s == "warn") l = warn;
        else if (s == "err") l = err;
        else if (s == "critical") l = critical;
        else if (s == "off") l = off;
        else l = n_levels;  // 或抛出异常
    }
} // namespace level
} // namespace spdlog

namespace logsNS{
    class Logger{
    public:
        Logger() = default;
        ~Logger() = default;
        void set_logger(std::shared_ptr<spdlog::logger> logger) noexcept; // 设置日志器
        void setLogger(std::shared_ptr<spdlog::logger> logger) noexcept; // 设置日志器
        std::shared_ptr<spdlog::logger> get_logger() noexcept; // 获取日志器
        std::shared_ptr<spdlog::logger> getLogger() noexcept; // 获取日志器
        template <typename... Args>
        void log(spdlog::level::level_enum lvl, const char* fmt, Args&&... args); // 日志记录函数
        // --------------------------
        // 日志基础设施
        // --------------------------
        std::shared_ptr<spdlog::logger> logger_= nullptr;
        // std::shared_ptr<spdlog::sinks::stdout_color_sink_mt> console_sink_= nullptr;
    };


inline void Logger::set_logger(std::shared_ptr<spdlog::logger> logger) noexcept{
    logger_ = std::move(logger);
}

inline void Logger::setLogger(std::shared_ptr<spdlog::logger> logger) noexcept{
    logger_ = std::move(logger);
}

inline std::shared_ptr<spdlog::logger> Logger::get_logger() noexcept{
    return logger_;
}

inline std::shared_ptr<spdlog::logger> Logger::getLogger() noexcept
{
    return logger_;
}

template <typename... Args>
inline void Logger::log(spdlog::level::level_enum lvl, const char* fmt, Args&&... args){
    if (logger_) {
        //这个用来构造更复杂的fmtt字符串，比如可以插入变量
        // logger_->log(spdlog::source_loc{__FILE__, __LINE__, SPDLOG_FUNCTION}, lvl, std::string(fmt).c_str(), std::forward<Args>(args)...);
        // logger_->log(spdlog::source_loc{__FILE__, __LINE__, SPDLOG_FUNCTION}, lvl, "[{}]"+std::string(fmt), 0, std::forward<Args>(args)...);
        // 不使用 fmt::runtime 会报错说输入不是常量输入。 fmt::runtime 使他不做编译时检查
        logger_->log(spdlog::source_loc{__FILE__, __LINE__, SPDLOG_FUNCTION}, lvl, fmt::runtime(fmt), std::forward<Args>(args)...);
    }else{//留这个函数是为了在没有logger_的时候，可以调用这个函数，去做一些别的事情。例如 std::cout?
        spdlog::info(fmt::runtime(fmt), std::forward<Args>(args)...);
        return;
    }
}

}//namespace logsNS



#endif