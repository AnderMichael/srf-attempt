#pragma once
#include <openvino/openvino.hpp>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>
#include "utils.h"

class FaceDetector {
public:
    FaceDetector(const std::string &model_path, float confidence_thr = 0.5f,
                 float overlap_thr = 0.7f, const std::string &device = "CPU");
    std::pair<std::vector<Box>, std::vector<float>> infer(const cv::Mat &bgr);

private:
    float conf_thr_;
    float overlap_thr_;
    ov::CompiledModel compiled_;
    ov::InferRequest infer_request_;
    ov::Output<const ov::Node> out_scores_;
    ov::Output<const ov::Node> out_boxes_;
};
