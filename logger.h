#pragma once
#include <string>
#include <fstream>

enum class LogLevel { DEBUG=0, INFO, WARN, ERROR_ };

class Logger {
public:
    void init(const std::string &log_file, const std::string &level_str, size_t maxB, int backupCount);
    void d(const std::string &m);
    void i(const std::string &m);
    void w(const std::string &m);
    void e(const std::string &m);

private:
    std::ofstream file_;
    std::string   path_;
    LogLevel      level_ = LogLevel::INFO;
    size_t        max_bytes_ = 5*1024*1024;
    int           backups_   = 2;

    void rotateIfNeeded();
    void write(LogLevel L, const std::string &msg);
};
