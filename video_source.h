#pragma once
#include <opencv2/opencv.hpp>
#include <string>
#include <unordered_map>

class Logger; // forward

bool openVideo(cv::VideoCapture &cap, const std::string &src, Logger *logger=nullptr);
std::string buildRtspUrl(const std::unordered_map<std::string,std::string> &kv);
