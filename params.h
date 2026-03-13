#pragma once
#include <string>
#include <unordered_map>

struct Args {
    std::string video_source; // puede ser vacío → se construye RTSP
    std::string model;
    float confidence;
    float overlap;
    std::string device;
};

Args loadParams(const std::string &path="params.txt");
std::unordered_map<std::string,std::string> loadKv(const std::string &path="params.txt");

// helpers
std::string getOr(const std::unordered_map<std::string,std::string>& kv,
                  const std::string& key,
                  const std::string& def);
bool  toBool(const std::string& s, bool def=false);
int   stoiSafe(const std::string& s, int def=0);
double stodSafe(const std::string& s, double def=0.0);
std::string toFixed(double v, int digits);
