#include "FaceDetector.h"
#include <optional>

FaceDetector::FaceDetector(const std::string &model_path, float confidence_thr,
                           float overlap_thr, const std::string &device)
    : conf_thr_(confidence_thr), overlap_thr_(overlap_thr) {
    static std::optional<ov::CompiledModel> compiled_global;
    if (!compiled_global.has_value()) {
        ov::Core core;
        try { 
            core.set_property(ov::cache_dir("./openvino_cache"));
            core.set_property("CPU", ov::streams::num(1));
            core.set_property("CPU", ov::inference_num_threads(1)); // prueba 2~3
            core.set_property("CPU", ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));
            // core.set_property("CPU", ov::hint::enable_cpu_pinning(false));
        } catch (...) {}
        auto model = core.read_model(model_path);
        compiled_global = core.compile_model(model, device);
    }
    compiled_ = *compiled_global;
    infer_request_ = compiled_.create_infer_request();
    out_scores_ = compiled_.output(0);
    out_boxes_  = compiled_.output(1);
}

std::pair<std::vector<Box>, std::vector<float>> FaceDetector::infer(const cv::Mat &bgr) {
    const int W=320,H=240;
    cv::Mat resized; cv::resize(bgr, resized, {W,H}, 0,0, cv::INTER_LINEAR);
    ov::Tensor input(ov::element::f32, {1,3,(size_t)H,(size_t)W});
    float *dst = input.data<float>();
    for (int c=0;c<3;++c)
        for (int y=0;y<H;++y){
            const uint8_t* row = resized.ptr<uint8_t>(y)+c; // BGR to CHW
            for (int x=0;x<W;++x) *dst++ = static_cast<float>(row[x*3]);
        }

    infer_request_.set_input_tensor(input);
    infer_request_.infer();

    const ov::Tensor &ts = infer_request_.get_tensor(out_scores_);
    const ov::Tensor &tb = infer_request_.get_tensor(out_boxes_);
    const float *sp = ts.data<const float>();    // [1,N,2]
    const float *bp = tb.data<const float>();    // [1,N,4]
    size_t N = ts.get_shape()[1];

    std::vector<Box> boxes; boxes.reserve(N);
    std::vector<float> scores; scores.reserve(N);
    const int Himg=bgr.rows, Wimg=bgr.cols;

    for (size_t i=0;i<N;++i){
        float p = sp[i*2+1];
        if (p <= conf_thr_) continue;
        float x1=bp[i*4+0], y1=bp[i*4+1], x2=bp[i*4+2], y2=bp[i*4+3];
        int ix1=(int)std::round(std::min(x1,x2)*Wimg);
        int iy1=(int)std::round(std::min(y1,y2)*Himg);
        int ix2=(int)std::round(std::max(x1,x2)*Wimg);
        int iy2=(int)std::round(std::max(y1,y2)*Himg);
        boxes.push_back({ix1,iy1,ix2,iy2});
        scores.push_back(p);
    }
    if (boxes.empty()) return {boxes, scores};

    auto [nms_boxes, keep] = nms(boxes, scores, overlap_thr_);
    std::vector<float> nms_scores; nms_scores.reserve(keep.size());
    for (int id: keep) nms_scores.push_back(scores[id]);
    return {nms_boxes, nms_scores};
}
