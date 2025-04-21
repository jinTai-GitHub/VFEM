#ifndef LoggerSpdlog_h
#define LoggerSpdlog_h

#include "spdlog/spdlog.h"//日志库
#include "spdlog/sinks/basic_file_sink.h"//文件日志
#include "spdlog/sinks/stdout_color_sinks.h"//color need 应该是指多进程多线程之类的


namespace LOGSPD{
    class Logger{
    public:
        Logger() = default;
        ~Logger() = default;
        void set_logger(std::shared_ptr<spdlog::logger> logger) noexcept; // 设置日志器
        std::shared_ptr<spdlog::logger> get_logger() noexcept; // 获取日志器
    private:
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

inline std::shared_ptr<spdlog::logger> Logger::get_logger() noexcept{
    return logger_;
}

template <typename... Args>
inline void Logger::log(spdlog::level::level_enum lvl, const char* fmt, Args&&... args){
    if (logger_) {
        logger_->log(spdlog::source_loc{__FILE__, __LINE__, SPDLOG_FUNCTION}, lvl, std::string(fmt), my_rank_, std::forward<Args>(args)...);
    }
}

}



#endif