#pragma once
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

struct Box { int x1, y1, x2, y2; };

void putTextOnImage(cv::Mat &img, const std::string &text, cv::Point pos = {10, 40}, int thickness = 2);
void drawBoxesWithScores(cv::Mat &img, const std::vector<Box> &boxes, const std::vector<float> &scores);
std::pair<std::vector<Box>, std::vector<int>> nms(const std::vector<Box> &boxes,
                                                  const std::vector<float> &scores,
                                                  float overlap_thresh);
