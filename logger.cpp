#include "logger.h"
#include <filesystem>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <system_error>

namespace fs = std::filesystem;

static std::string nowStr() {
    using clock=std::chrono::system_clock;
    auto t=clock::to_time_t(clock::now());
    std::tm tm{};
    #ifdef _WIN32
    localtime_s(&tm,&t);
    #else
    localtime_r(&t,&tm);
    #endif
    char buf[32];
    std::strftime(buf,sizeof(buf),"%Y-%m-%d %H:%M:%S",&tm);
    return buf;
}
static const char* Lstr(LogLevel L){
    switch(L){ case LogLevel::DEBUG:return "DEBUG";
               case LogLevel::INFO: return "INFO";
               case LogLevel::WARN: return "WARN";
               default:             return "ERROR"; }
}

void Logger::init(const std::string &log_file, const std::string &level_str, size_t maxB, int backupCount){
    path_ = log_file;
    std::string L=level_str; for (auto &c: L) c=std::toupper(c);
    if (L=="DEBUG") level_=LogLevel::DEBUG;
    else if (L=="WARN") level_=LogLevel::WARN;
    else if (L=="ERROR") level_=LogLevel::ERROR_;
    else level_=LogLevel::INFO;
    max_bytes_ = maxB; backups_ = backupCount;

    if (path_.empty()) return; // solo consola

    fs::path p(path_);
    fs::path parent = p.parent_path();
    if (!parent.empty()) {
        std::error_code ec;
        fs::create_directories(parent, ec); // best-effort
    }
    file_.open(path_, std::ios::out | std::ios::app); // si falla: consola
}

void Logger::rotateIfNeeded(){
    if (path_.empty()) return;
    std::error_code ec;
    if (!std::filesystem::exists(path_, ec)) return;
    auto sz = std::filesystem::file_size(path_, ec);
    if (ec || sz < max_bytes_) return;

    if (file_.is_open()) file_.close();
    if (backups_>0) {
        std::filesystem::remove(path_+"."+std::to_string(backups_), ec);
        for (int i=backups_-1;i>=1;--i){
            std::filesystem::rename(path_+"."+std::to_string(i), path_+"."+std::to_string(i+1), ec);
            ec.clear();
        }
        std::filesystem::rename(path_, path_+".1", ec);
    }
    file_.open(path_, std::ios::out | std::ios::trunc);
}

void Logger::write(LogLevel L, const std::string &msg){
    if ((int)L < (int)level_) return;
    std::string line = nowStr() + std::string(" | ") + Lstr(L) + " | " + msg + "\n";
    if (L==LogLevel::ERROR_) std::cerr<< line; else std::cout<< line;
    if (file_.is_open()) { file_<< line; file_.flush(); rotateIfNeeded(); }
}

void Logger::d(const std::string &m){ write(LogLevel::DEBUG,m); }
void Logger::i(const std::string &m){ write(LogLevel::INFO ,m); }
void Logger::w(const std::string &m){ write(LogLevel::WARN ,m); }
void Logger::e(const std::string &m){ write(LogLevel::ERROR_,m); }
