#pragma once
#include <openvino/openvino.hpp>
#include <opencv2/opencv.hpp>
#include <vector>
#include <string>
#include <stdexcept>
#include <algorithm>
#include <cmath>

enum class EmbedPreset {
    FaceNet160,   // 160x160, RGB, prewhiten, D = auto (típico 512)
    ArcFace112,   // 112x112, RGB, (x-127.5)/128.0, D = auto (típico 512)
    Custom
};

enum class NormKind {
    ZeroOne,
    MinusOneToOne,
    Standardize,         // por canal
    ArcFace127_128,      // (x - 127.5) / 128.0
    FaceNetPrewhiten     // mean/std global sobre la imagen (clásico FaceNet)
};

struct EmbedConfig {
    int width  = 160;
    int height = 160;
    bool use_rgb = true;        // BGR->RGB
    NormKind norm = NormKind::FaceNetPrewhiten;
    bool l2_normalize = true;
};

class FaceEmbedder {
public:
    // Preset
    FaceEmbedder(const std::string& model_path,
                 EmbedPreset preset = EmbedPreset::FaceNet160,
                 const std::string& device = "CPU")
    {
        if (preset == EmbedPreset::FaceNet160) {
            // FaceNet (Inception-ResNet v1): 160x160 + prewhiten
            cfg_ = {160,160,true,NormKind::FaceNetPrewhiten,true};
        } else if (preset == EmbedPreset::ArcFace112) {
            // ArcFace típico: 112x112 + (x-127.5)/128.0
            cfg_ = {112,112,true,NormKind::ArcFace127_128,true};
        } else {
            throw std::runtime_error("EmbedPreset::Custom requiere el ctor con EmbedConfig.");
        }
        init(model_path, device);
    }

    // Custom
    FaceEmbedder(const std::string& model_path,
                 const EmbedConfig& cfg,
                 const std::string& device = "CPU")
        : cfg_(cfg)
    {
        init(model_path, device);
    }

    int embedding_dim() const { return D_; }

    // Devuelve embedding (L2 si cfg_.l2_normalize)
    std::vector<float> embed(const cv::Mat& face_bgr) {
        if (face_bgr.empty()) throw std::runtime_error("FaceEmbedder::embed: imagen vacía");

        // 1) BGR->RGB si corresponde
        cv::Mat img = face_bgr;
        if (cfg_.use_rgb) cv::cvtColor(face_bgr, img, cv::COLOR_BGR2RGB);

        // 2) Resize al tamaño esperado
        cv::Mat resized;
        cv::resize(img, resized, {cfg_.width, cfg_.height}, 0, 0, cv::INTER_AREA);

        // 3) Preparar tensor de entrada (NCHW o NHWC)
        ov::Tensor input;
        float* dst = nullptr;

        if (is_nchw_) {
            input = ov::Tensor(ov::element::f32, {1, (size_t)C_, (size_t)H_, (size_t)W_});
            dst = input.data<float>();

            if (cfg_.norm == NormKind::FaceNetPrewhiten) {
                // Prewhiten global (sobre toda la imagen): (x - mean) / max(std, 1/sqrt(N))
                cv::Mat f32;
                resized.convertTo(f32, CV_32F);               // [0..255] float
                const int N = f32.total() * f32.channels();   // H*W*3
                cv::Scalar mean = cv::mean(f32);
                // std global (no por canal): calculemos vía var global
                double sum = 0.0, sumsq = 0.0;
                for (int y = 0; y < f32.rows; ++y) {
                    const cv::Vec3f* row = f32.ptr<cv::Vec3f>(y);
                    for (int x = 0; x < f32.cols; ++x) {
                        for (int c = 0; c < 3; ++c) {
                            float v = row[x][c];
                            sum   += v;
                            sumsq += double(v)*double(v);
                        }
                    }
                }
                const double mu  = sum / N;
                const double var = std::max(0.0, (sumsq / N) - mu*mu);
                double stddev    = std::sqrt(var);
                const double std_adj = std::max(stddev, 1.0 / std::sqrt((double)N));

                // Rellenar en NCHW
                for (int c = 0; c < 3; ++c) {
                    for (int y = 0; y < H_; ++y) {
                        const cv::Vec3f* row = f32.ptr<cv::Vec3f>(y);
                        for (int x = 0; x < W_; ++x) {
                            *dst++ = float((row[x][c] - mu) / std_adj);
                        }
                    }
                }
            } else if (cfg_.norm == NormKind::ArcFace127_128) {
                for (int c = 0; c < 3; ++c)
                    for (int y = 0; y < H_; ++y) {
                        const uint8_t* row = resized.ptr<uint8_t>(y) + c;
                        for (int x = 0; x < W_; ++x) {
                            float v = static_cast<float>(row[x*3]);
                            *dst++ = (v - 127.5f) / 128.0f;
                        }
                    }
            } else if (cfg_.norm == NormKind::MinusOneToOne) {
                for (int c = 0; c < 3; ++c)
                    for (int y = 0; y < H_; ++y) {
                        const uint8_t* row = resized.ptr<uint8_t>(y) + c;
                        for (int x = 0; x < W_; ++x) {
                            float v = static_cast<float>(row[x*3]);
                            *dst++ = v / 127.5f - 1.0f;
                        }
                    }
            } else if (cfg_.norm == NormKind::ZeroOne) {
                for (int c = 0; c < 3; ++c)
                    for (int y = 0; y < H_; ++y) {
                        const uint8_t* row = resized.ptr<uint8_t>(y) + c;
                        for (int x = 0; x < W_; ++x) {
                            float v = static_cast<float>(row[x*3]);
                            *dst++ = v / 255.0f;
                        }
                    }
            } else { // Standardize por canal en [0..1]
                cv::Mat f32;
                resized.convertTo(f32, CV_32F, 1.0/255.0);
                cv::Scalar mean, stddev;
                cv::meanStdDev(f32, mean, stddev);
                for (int c = 0; c < 3; ++c) {
                    float mu = (float)mean[c];
                    float sd = (float)stddev[c];
                    if (sd < 1e-6f) sd = 1.0f;
                    for (int y = 0; y < H_; ++y) {
                        const cv::Vec3f* row = f32.ptr<cv::Vec3f>(y);
                        for (int x = 0; x < W_; ++x) {
                            *dst++ = (row[x][c] - mu) / sd;
                        }
                    }
                }
            }
        } else {
            // NHWC
            input = ov::Tensor(ov::element::f32, {1, (size_t)H_, (size_t)W_, (size_t)C_});
            dst = input.data<float>();

            if (cfg_.norm == NormKind::FaceNetPrewhiten) {
                cv::Mat f32;
                resized.convertTo(f32, CV_32F);               // [0..255]
                const int N = f32.total() * f32.channels();
                double sum = 0.0, sumsq = 0.0;
                for (int y = 0; y < f32.rows; ++y) {
                    const cv::Vec3f* row = f32.ptr<cv::Vec3f>(y);
                    for (int x = 0; x < f32.cols; ++x) {
                        for (int c = 0; c < 3; ++c) {
                            float v = row[x][c];
                            sum   += v;
                            sumsq += double(v)*double(v);
                        }
                    }
                }
                const double mu  = sum / N;
                const double var = std::max(0.0, (sumsq / N) - mu*mu);
                double stddev    = std::sqrt(var);
                const double std_adj = std::max(stddev, 1.0 / std::sqrt((double)N));

                for (int y = 0; y < H_; ++y) {
                    const cv::Vec3f* row = f32.ptr<cv::Vec3f>(y);
                    for (int x = 0; x < W_; ++x) {
                        *dst++ = float((row[x][0] - mu) / std_adj);
                        *dst++ = float((row[x][1] - mu) / std_adj);
                        *dst++ = float((row[x][2] - mu) / std_adj);
                    }
                }
            } else if (cfg_.norm == NormKind::ArcFace127_128) {
                for (int y = 0; y < H_; ++y) {
                    const uint8_t* row = resized.ptr<uint8_t>(y);
                    for (int x = 0; x < W_; ++x) {
                        const uint8_t* px = &row[x*3]; // R,G,B
                        *dst++ = (px[0] - 127.5f) / 128.0f;
                        *dst++ = (px[1] - 127.5f) / 128.0f;
                        *dst++ = (px[2] - 127.5f) / 128.0f;
                    }
                }
            } else if (cfg_.norm == NormKind::MinusOneToOne) {
                for (int y = 0; y < H_; ++y) {
                    const uint8_t* row = resized.ptr<uint8_t>(y);
                    for (int x = 0; x < W_; ++x) {
                        const uint8_t* px = &row[x*3];
                        *dst++ = px[0] / 127.5f - 1.0f;
                        *dst++ = px[1] / 127.5f - 1.0f;
                        *dst++ = px[2] / 127.5f - 1.0f;
                    }
                }
            } else if (cfg_.norm == NormKind::ZeroOne) {
                for (int y = 0; y < H_; ++y) {
                    const uint8_t* row = resized.ptr<uint8_t>(y);
                    for (int x = 0; x < W_; ++x) {
                        const uint8_t* px = &row[x*3];
                        *dst++ = px[0] / 255.0f;
                        *dst++ = px[1] / 255.0f;
                        *dst++ = px[2] / 255.0f;
                    }
                }
            } else { // Standardize por canal
                cv::Mat f32;
                resized.convertTo(f32, CV_32F, 1.0/255.0);
                cv::Scalar mean, stddev;
                cv::meanStdDev(f32, mean, stddev);
                float mu[3] = {(float)mean[0], (float)mean[1], (float)mean[2]};
                float sd[3] = {(float)stddev[0], (float)stddev[1], (float)stddev[2]};
                for (int c=0;c<3;++c) if (sd[c] < 1e-6f) sd[c] = 1.0f;

                for (int y = 0; y < H_; ++y) {
                    const cv::Vec3f* row = f32.ptr<cv::Vec3f>(y);
                    for (int x = 0; x < W_; ++x) {
                        *dst++ = (row[x][0] - mu[0]) / sd[0];
                        *dst++ = (row[x][1] - mu[1]) / sd[1];
                        *dst++ = (row[x][2] - mu[2]) / sd[2];
                    }
                }
            }
        }

        // 4) Inferencia
        infer_.set_input_tensor(input);
        infer_.infer();

        // 5) Salida
        const ov::Tensor& out = infer_.get_output_tensor(0);
        const float* p = out.data<const float>();

        std::vector<float> emb(D_);
        for (int i = 0; i < D_; ++i) emb[i] = p[i];

        if (cfg_.l2_normalize) l2_normalize(emb.data(), D_);
        return emb;
    }

private:
    void init(const std::string& model_path, const std::string& device) {
        ov::Core core;
        try {
            core.set_property(ov::cache_dir("./openvino_cache"));
            core.set_property("CPU", ov::streams::num(1));
            core.set_property("CPU", ov::inference_num_threads(1));
            core.set_property("CPU", ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));
        } catch (...) {}

        // Cargar modelo (IR .xml o ONNX)
        std::shared_ptr<ov::Model> model = core.read_model(model_path);

        // Validar rank 4
        const auto& input = model->input();
        auto pshape = input.get_partial_shape();
        if (pshape.rank().is_dynamic() || pshape.rank().get_length() != 4) {
            throw std::runtime_error("Se espera entrada rank=4 (NCHW o NHWC).");
        }

        // Detectar canal=3 si es posible
        bool can_guess_layout = pshape[1].is_static() || pshape[3].is_static();
        int ch_pos = -1; // 1 -> NCHW, 3 -> NHWC
        if (can_guess_layout) {
            if (pshape[1].is_static() && pshape[1].get_length() == 3) ch_pos = 1;
            if (pshape[3].is_static() && pshape[3].get_length() == 3) ch_pos = 3;
        }

        // Fijar tamaño según preset/config
        const int wantH = cfg_.height;
        const int wantW = cfg_.width;
        if (ch_pos == 3) {
            model->reshape(ov::PartialShape{1, wantH, wantW, 3}); // NHWC
        } else {
            model->reshape(ov::PartialShape{1, 3, wantH, wantW}); // NCHW por defecto
        }

        // Compilar e infer request
        compiled_ = core.compile_model(model, device);
        infer_ = compiled_.create_infer_request();

        // Dimensiones de entrada finales
        auto inp = compiled_.input();
        auto in_shape = inp.get_shape(); // [N,C,H,W] o [N,H,W,C]
        if (in_shape.size() != 4) throw std::runtime_error("Entrada no tiene 4 dims tras reshape.");

        if (in_shape[1] == 3) {
            is_nchw_ = true;  C_ = 3; H_ = (int)in_shape[2]; W_ = (int)in_shape[3];
        } else if (in_shape[3] == 3) {
            is_nchw_ = false; C_ = 3; H_ = (int)in_shape[1]; W_ = (int)in_shape[2];
        } else {
            throw std::runtime_error("No se encontró canal=3 en la entrada.");
        }

        // Detectar D (embedding dim)
        auto out = compiled_.output();
        auto out_shape = out.get_shape();  // [1,D] o [1,D,1,1]
        if (out_shape.size() == 2) {
            D_ = (int)out_shape[1];
        } else if (out_shape.size() == 4) {
            D_ = (int)(out_shape[1]*out_shape[2]*out_shape[3]);
        } else {
            throw std::runtime_error("Salida no soportada (esperado [1,D] o [1,D,1,1]).");
        }
    }

    static inline void l2_normalize(float* v, int dim) {
        float s = 0.f;
        for (int i = 0; i < dim; ++i) s += v[i]*v[i];
        s = std::sqrt(std::max(s, 1e-12f));
        for (int i = 0; i < dim; ++i) v[i] /= s;
    }

    EmbedConfig       cfg_;
    ov::CompiledModel compiled_;
    ov::InferRequest  infer_;
    int C_{}, H_{}, W_{}, D_{};
    bool is_nchw_{true}; // true=NCHW, false=NHWC
};
