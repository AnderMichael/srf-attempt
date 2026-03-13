#include "utils.h"
#include <algorithm>
#include <numeric>
#include <cstdio>

void putTextOnImage(cv::Mat &img, const std::string &text, cv::Point pos, int thickness) {
    int font = cv::FONT_HERSHEY_SIMPLEX;
    double font_scale = 1.0;
    cv::putText(img, text, pos, font, font_scale, cv::Scalar(255, 255, 255), thickness, cv::LINE_AA);
}
void drawBoxesWithScores(cv::Mat &img, const std::vector<Box> &boxes, const std::vector<float> &scores) {
    for (size_t i = 0; i < boxes.size(); ++i) {
        const auto &b = boxes[i];
        cv::rectangle(img, cv::Rect(cv::Point(b.x1, b.y1), cv::Point(b.x2, b.y2)), cv::Scalar(0, 255, 0), 2);
        char buf[32]; std::snprintf(buf, sizeof(buf), "%.2f", scores[i]);
        int font=cv::FONT_HERSHEY_SIMPLEX; double fs=0.6; int th=2; int base=0;
        auto sz = cv::getTextSize(buf, font, fs, th, &base);
        int tx = std::max(0, b.x1), ty = std::max(0, b.y1 - sz.height - 4);
        cv::rectangle(img, cv::Rect(tx, ty, sz.width + 6, sz.height + 6), cv::Scalar(0, 170, 0), cv::FILLED);
        cv::putText(img, buf, {tx + 3, ty + sz.height + 2}, font, fs, cv::Scalar(255, 255, 255), th, cv::LINE_AA);
    }
}
std::pair<std::vector<Box>, std::vector<int>> nms(const std::vector<Box> &boxes,
                                                  const std::vector<float> &/*scores*/,
                                                  float overlap_thresh) {
    std::vector<int> idx(boxes.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int a, int b){ return boxes[a].y2 < boxes[b].y2; });

    std::vector<int> pick;
    std::vector<float> area(boxes.size());
    for (size_t i = 0; i < boxes.size(); ++i) {
        float w = static_cast<float>(boxes[i].x2 - boxes[i].x1 + 1);
        float h = static_cast<float>(boxes[i].y2 - boxes[i].y1 + 1);
        area[i] = std::max(0.f, w) * std::max(0.f, h);
    }
    while (!idx.empty()) {
        int last = (int)idx.size()-1;
        int i = idx[last];
        pick.push_back(i);
        std::vector<int> rm = {last};
        for (int p=0; p<last; ++p) {
            int j = idx[p];
            int xx1=std::max(boxes[i].x1, boxes[j].x1);
            int yy1=std::max(boxes[i].y1, boxes[j].y1);
            int xx2=std::min(boxes[i].x2, boxes[j].x2);
            int yy2=std::min(boxes[i].y2, boxes[j].y2);
            int w=std::max(0, xx2-xx1+1), h=std::max(0, yy2-yy1+1);
            float overlap = (w*h) / area[j];
            if (overlap > overlap_thresh) rm.push_back(p);
        }
        std::sort(rm.begin(), rm.end());
        for (int k=(int)rm.size()-1; k>=0; --k) idx.erase(idx.begin()+rm[k]);
    }
    std::vector<Box> out_boxes; out_boxes.reserve(pick.size());
    for (int id: pick) out_boxes.push_back(boxes[id]);
    return {out_boxes, pick};
}
