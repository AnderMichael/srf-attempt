#include "video_source.h"
#include "logger.h"
#include <algorithm>

static bool isDigits(const std::string &s){
    if (s.empty()) return false;
    return std::all_of(s.begin(), s.end(), [](unsigned char c){ return std::isdigit(c); });
}

bool openVideo(cv::VideoCapture &cap, const std::string &src, Logger *logger) {
    auto I=[&](const std::string&s){ if(logger) logger->i(s); };
    auto W=[&](const std::string&s){ if(logger) logger->w(s); };

    // Webcam por índice
    if (isDigits(src)) {
        int cam = std::stoi(src);
        I("[Open] camera index " + std::to_string(cam) + " via CAP_ANY");
        if (cap.open(cam, cv::CAP_ANY)) return true;
        W("[Open] camera CAP_ANY failed");
        return false;
    }
    // GStreamer pipeline
    if (src.find('!') != std::string::npos) {
        I("[Open] GStreamer pipeline");
        if (cap.open(src, cv::CAP_GSTREAMER)) return true;
        W("[Open] CAP_GSTREAMER failed");
        return false;
    }
    // Archivo/RTSP (FFmpeg → ANY)
    I("[Open] file/rtsp via CAP_FFMPEG (fallback CAP_ANY) -> " + src);
    if (cap.open(src, cv::CAP_FFMPEG)) return true;
    W("[Open] CAP_FFMPEG failed, try CAP_ANY");
    if (cap.open(src, cv::CAP_ANY))    return true;
    return false;
}

std::string buildRtspUrl(const std::unordered_map<std::string,std::string> &kv) {
    auto get=[&](const char* k, const char* d)->std::string{
        auto it=kv.find(k); return (it!=kv.end()? it->second : d);
    };
    const std::string ip   = get("ip","192.168.1.64");
    const std::string usr  = get("username","admin");
    const std::string pwd  = get("password","12345");
    const int port         = std::stoi(get("rtsp_port","554"));
    const int channel      = std::stoi(get("channel","1"));
    const int subtype      = std::stoi(get("subtype","0"));
    return "rtsp://" + usr + ":" + pwd + "@" + ip + ":" + std::to_string(port)
         + "/cam/realmonitor?channel=" + std::to_string(channel)
         + "&subtype=" + std::to_string(subtype);
}
