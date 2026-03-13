#include "params.h"
#include <fstream>
#include <algorithm>
#include <sstream>
#include <iomanip>

static inline void trim(std::string &s){
    auto ns=[](unsigned char c){return !std::isspace(c);};
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), ns));
    s.erase(std::find_if(s.rbegin(), s.rend(), ns).base(), s.end());
}
static inline void unq(std::string &s){
    if (s.size()>=2){
        char a=s.front(), b=s.back();
        if ((a=='"'&&b=='"')||(a=='\''&&b=='\'')) s=s.substr(1,s.size()-2);
    }
}

std::unordered_map<std::string,std::string> loadKv(const std::string &path){
    std::unordered_map<std::string,std::string> kv;
    std::ifstream f(path);
    if (!f.is_open()) return kv;
    std::string line;
    while (std::getline(f,line)){
        trim(line);
        if (line.empty() || line[0]=='#') continue;
        auto pos=line.find('=');
        if (pos==std::string::npos) continue;
        std::string k=line.substr(0,pos), v=line.substr(pos+1);
        trim(k); trim(v); unq(v);
        kv[k]=v;
    }
    return kv;
}

Args loadParams(const std::string &path){
    Args a;
    auto kv = loadKv(path);
    a.video_source = kv.count("video_source") ? kv["video_source"] : "./V2.mp4";
    a.model        = kv.count("model")        ? kv["model"]        : "model/public/ultra-lightweight-face-detection-rfb-320/FP16/ultra-lightweight-face-detection-rfb-320.xml";
    a.confidence   = kv.count("confidence")   ? std::stof(kv["confidence"]) : 0.88f;
    a.overlap      = kv.count("overlap")      ? std::stof(kv["overlap"])    : 0.7f;
    a.device       = kv.count("device")       ? kv["device"] : "CPU";
    return a;
}

std::string getOr(const std::unordered_map<std::string,std::string>& kv, const std::string& key, const std::string& def){
    auto it=kv.find(key); return (it!=kv.end()? it->second : def);
}
bool toBool(const std::string& s, bool def){
    std::string x=s; for(auto &c:x) c=std::tolower(c);
    if (x=="true"||x=="1"||x=="yes"||x=="y") return true;
    if (x=="false"||x=="0"||x=="no" ||x=="n") return false;
    return def;
}
int stoiSafe(const std::string& s, int def){
    try { return std::stoi(s); } catch(...) { return def; }
}
double stodSafe(const std::string& s, double def){
    try { return std::stod(s); } catch(...) { return def; }
}
std::string toFixed(double v, int digits){
    std::ostringstream oss; oss<<std::fixed<<std::setprecision(digits)<<v; return oss.str();
}
