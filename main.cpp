#include "FaceDetector.h"
#include "utils.h"
#include "params.h"
#include "logger.h"
#include "video_source.h"
#include "SORT.h"              // tracker
#include "FaceEmbedder.hpp"    // embedder (FaceNet160/ArcFace112)

#include <opencv2/opencv.hpp>
#include <chrono>
#include <iomanip>
#include <string>
#include <vector>
#include <algorithm>
#include <unordered_map>
#include <fstream>
#include <sstream>
#include <limits>
#include <cmath>

// === HNSW ====================================================================
// ajusta la ruta si tu hnswlib está en otra carpeta
#include "hnswlib/hnswlib/hnswlib.h"
// ============================================================================
#include <filesystem>

using std::string;
namespace fs = std::filesystem;

//------------------------------------------------------------------------------
// Helpers de dibujo / geom
//------------------------------------------------------------------------------
struct TrackName {
    std::string name;    // nombre actual mostrado
    int  last_frame{0};  // último frame en el que se consultó
    int  stable_hits{0}; // conteo de hits consecutivos para estabilizar

    // inspección de distancias/scores
    float last_best_sim{-1.f};
    hnswlib::labeltype last_best_lbl{0};
    std::vector<std::pair<std::string,float>> last_top; // (nombre/label, cos)
};

static inline cv::Rect_<float> boxToRect(const Box& b) {
    float x = static_cast<float>(b.x1);
    float y = static_cast<float>(b.y1);
    float w = static_cast<float>(b.x2 - b.x1);
    float h = static_cast<float>(b.y2 - b.y1);
    return cv::Rect_<float>(x, y, w, h);
}

// recorte con margen (clamp a frame)
static inline cv::Mat crop_with_margin(const cv::Mat& img, const cv::Rect_<float>& r, int margin_px) {
    int x1 = std::max(0, (int)std::floor(r.x) - margin_px);
    int y1 = std::max(0, (int)std::floor(r.y) - margin_px);
    int x2 = std::min(img.cols, (int)std::ceil(r.x + r.width) + margin_px);
    int y2 = std::min(img.rows, (int)std::ceil(r.y + r.height) + margin_px);
    int w = std::max(0, x2 - x1);
    int h = std::max(0, y2 - y1);
    if (w == 0 || h == 0) return cv::Mat();
    return img(cv::Rect(x1, y1, w, h)).clone();
}

// color reproducible por id
static inline cv::Scalar colorFromId(int id) {
    unsigned int seed = static_cast<unsigned int>(id * 123457);
    cv::RNG rng(seed);
    int r = rng.uniform(50, 255);
    int g = rng.uniform(50, 255);
    int b = rng.uniform(50, 255);
    return cv::Scalar(b, g, r); // BGR
}

static inline void drawLabeledTrack(cv::Mat& frame, const cv::Rect_<float>& r, int id, const std::string& name) {
    cv::Scalar color = colorFromId(id);
    cv::rectangle(frame, r, color, 2);
    std::string lbl = name.empty() ? ("ID: " + std::to_string(id))
                                   : (name + " (" + std::to_string(id) + ")");
    int bx = std::max(0, (int)r.x);
    int by = std::max(15, (int)r.y - 5);
    cv::putText(frame, lbl, cv::Point(bx, by), cv::FONT_HERSHEY_SIMPLEX, 0.55, color, 2);
}

static inline void drawDetectionsNoScore(cv::Mat& frame, const std::vector<Box>& boxes) {
    for (const auto& b : boxes) {
        cv::Rect_<float> r = boxToRect(b);
        cv::rectangle(frame, r, cv::Scalar(0, 255, 0), 2);
    }
}

static bool has_image_ext(const fs::path& p) {
    auto ext = p.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    return (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp");
}

// Overlay para mostrar Top-K cosenos junto a la caja
static void drawTopkScores(cv::Mat& frame, const cv::Rect_<float>& r,
                           const std::vector<std::pair<std::string,float>>& top,
                           int max_lines = 3)
{
    const int lines = std::min<int>(max_lines, (int)top.size());
    if (lines <= 0) return;

    const int pad = 4;
    const double scale = 0.45;
    const int thickness = 1;
    int w_max = 0, h_sum = 0;

    std::vector<cv::Size> sizes;
    sizes.reserve(lines);
    for (int i = 0; i < lines; ++i) {
        char buf[256];
        snprintf(buf, sizeof(buf), "%.3f  %s", top[i].second, top[i].first.c_str()); // cos, nombre
        auto sz = cv::getTextSize(buf, cv::FONT_HERSHEY_SIMPLEX, scale, thickness, nullptr);
        sizes.push_back(sz);
        w_max = std::max(w_max, sz.width);
        h_sum += (sz.height + 2);
    }

    int box_w = w_max + pad*2;
    int box_h = h_sum + pad*2;
    int x = std::max(0, (int)r.x);
    int y = std::max(0, (int)r.y - box_h - 2);

    // fondo opaco
    cv::rectangle(frame, cv::Rect(x, y, box_w, box_h), cv::Scalar(0,0,0), cv::FILLED);

    // texto
    int ytext = y + pad + sizes[0].height;
    for (int i = 0; i < lines; ++i) {
        char buf[256];
        snprintf(buf, sizeof(buf), "%.3f  %s", top[i].second, top[i].first.c_str());
        cv::putText(frame, buf, cv::Point(x+pad, ytext), cv::FONT_HERSHEY_SIMPLEX, scale,
                    cv::Scalar(255,255,255), thickness, cv::LINE_AA);
        ytext += sizes[i].height + 2;
    }
}

//------------------------------------------------------------------------------
// Parse de items.csv -> label -> person_name
//------------------------------------------------------------------------------
static std::unordered_map<hnswlib::labeltype, std::string>
load_items_csv(const std::string& path, Logger* log) {
    std::unordered_map<hnswlib::labeltype, std::string> map;
    std::ifstream f(path);
    if (!f.is_open()) {
        if (log) log->w("No se pudo abrir items CSV: " + path);
        return map;
    }
    std::string line;
    // header
    if (!std::getline(f, line)) return map;

    while (std::getline(f, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string col0, col1, col2;
        if (!std::getline(ss, col0, ';')) continue; // label
        if (!std::getline(ss, col1, ';')) continue; // person_id (unused)
        if (!std::getline(ss, col2, ';')) col2 = ""; // person_name

        unsigned long long lbl_ull = 0ULL;
        try { lbl_ull = std::stoull(col0); } catch(...) { continue; }
        hnswlib::labeltype lbl = (hnswlib::labeltype)lbl_ull;

        std::string name = col2;
        if (name == "synthetic") name.clear();

        map.emplace(lbl, name);
    }
    if (log) log->i("Cargados " + std::to_string(map.size()) + " labels desde " + path);
    return map;
}

//------------------------------------------------------------------------------
// Mapeo de preset string
//------------------------------------------------------------------------------
static EmbedPreset preset_from_str(const std::string& s) {
    std::string t = s;
    std::transform(t.begin(), t.end(), t.begin(), ::tolower);
    if (t == "facenet" || t == "facenet160") return EmbedPreset::FaceNet160;
    if (t == "arcface"  || t == "arcface112") return EmbedPreset::ArcFace112;
    throw std::runtime_error("Preset desconocido. Use 'facenet'(160) o 'arcface'(112).");
}

//------------------------------------------------------------------------------
// MAIN
//------------------------------------------------------------------------------
int main() {
    // 1) Params y logger
    Args args = loadParams("params.txt");
    auto kv   = loadKv("params.txt");
    Logger log; {
        const std::string log_file  = getOr(kv,"log_file","stream.log");
        const std::string log_level = getOr(kv,"log_level","INFO");
        const size_t      maxB      = std::stoul(getOr(kv,"log_max_mb","5"))*1024*1024ull;
        const int         backups   = std::stoi(getOr(kv,"log_backups","2"));
        log.init(log_file, log_level, maxB, backups);
    }

    cv::setUseOptimized(true);
    cv::setNumThreads(1); // RPi 2GB: evita sobre-subscription

    // 2) Fuente de video
    std::string src = args.video_source;
    if (src.empty()) src = buildRtspUrl(kv);
    cv::VideoCapture cap;
    if (!openVideo(cap, src, &log)) {
        log.e("No se pudo abrir la fuente: " + src);
        return 1;
    }
    try { cap.set(cv::CAP_PROP_BUFFERSIZE, 1); } catch(...) {}

    // 3) Detector
    FaceDetector detector(args.model, args.confidence, args.overlap, args.device);

    // 4) Otros parámetros de stream
    const int   width          = stoiSafe(getOr(kv,"width","960"));
    const bool  flip           = toBool(getOr(kv,"flip","false"));
    const double readWarnMs    = stodSafe(getOr(kv,"read_warn_ms","150"));
    const double inferWarnMs   = stodSafe(getOr(kv,"infer_warn_ms","120"));
    const int   logEveryN      = stoiSafe(getOr(kv,"log_every_n","60"));
    const std::string winTitle = getOr(kv,"window_title","Stream (q to quit)");
    const int   waitkey_ms     = stoiSafe(getOr(kv,"waitkey_ms","23"));
    const int   min_face_px    = stoiSafe(getOr(kv,"min_face_size_px","0"));

    // 5) Tracking (SORT)
    const bool  use_sort           = toBool(getOr(kv,"use_sort","true"));
    const double sort_iou_thresh   = stodSafe(getOr(kv,"sort_iou_threshold","0.3"));
    const int   sort_max_age       = stoiSafe(getOr(kv,"sort_max_age","30"));
    const int   sort_min_hits      = stoiSafe(getOr(kv,"sort_min_hits","3"));

    SORT tracker(sort_max_age, sort_min_hits, sort_iou_thresh);
    int frame_idx = 0;

    log.i(std::string("Tracking: ") + (use_sort ? "SORT ON" : "OFF")
        + " | iou=" + toFixed(sort_iou_thresh,2)
        + " | max_age=" + std::to_string(sort_max_age)
        + " | min_hits=" + std::to_string(sort_min_hits));

    // 6) RECONOCIMIENTO (Embedder + HNSW LOAD)
    const bool   recog_enable      = toBool(getOr(kv,"recog_enable","true"));
    const string recog_index_path  = getOr(kv,"recog_index_path","db_faces.hnsw");
    const string recog_items_csv   = getOr(kv,"recog_items_csv","items.csv");
    const string recog_preset_str  = getOr(kv,"recog_preset","facenet"); // "facenet" o "arcface"
    const string recog_device      = getOr(kv,"recog_device",args.device); // por defecto mismo device del detector
    const int    recog_every_n     = stoiSafe(getOr(kv,"recog_every_n","3")); // cada N frames por track
    const int    recog_topk        = stoiSafe(getOr(kv,"recog_topk","3"));
    const float  recog_cos_thr     = static_cast<float>(stodSafe(getOr(kv,"recog_cos_thr","0.50"))); // umbral en cos real
    const int    recog_margin_px   = stoiSafe(getOr(kv,"recog_margin_px","8"));
    const bool   recog_show_scores = toBool(getOr(kv,"recog_show_scores","true"));
    const bool   recog_log_scores  = toBool(getOr(kv,"recog_log_scores","false"));
    const int    recog_show_topk   = stoiSafe(getOr(kv,"recog_show_topk","3"));
    const float  recog_gap_min     = static_cast<float>(stodSafe(getOr(kv,"recog_gap_min","0.00"))); // p.ej. 0.05 para exigir separación

    // Embedder
    EmbedPreset recog_preset = preset_from_str(recog_preset_str);
    FaceEmbedder embedder(getOr(kv,"recog_model_path","model/facenet_ir/20180408-102900.xml"),
                          recog_preset, recog_device);
    const int D = embedder.embedding_dim();
    log.i("Embedder listo: D=" + std::to_string(D) + " | preset=" + recog_preset_str);

    // HNSW space + loadIndex (InnerProduct = 1 - cos si L2 norm)
    hnswlib::InnerProductSpace space(D);
    std::unique_ptr<hnswlib::HierarchicalNSW<float>> hnsw;
    if (recog_enable) {
        try {
            hnsw.reset(new hnswlib::HierarchicalNSW<float>(&space, recog_index_path));
            log.i("Índice HNSW cargado: " + recog_index_path + " | ef_search=" + std::to_string(hnsw->ef_));
        } catch (const std::exception& e) {
            log.e(std::string("No se pudo cargar HNSW: ") + e.what());
            return 2;
        }
    }

    // label -> person_name
    auto label_to_name = load_items_csv(recog_items_csv, &log);

    // cache por track id
    std::unordered_map<int, TrackName> track_cache;

    // 7) Métricas generales
    using clock_t = std::chrono::steady_clock;
    const auto t_start = clock_t::now();
    size_t n_frames = 0;
    double read_ms_cum=0.0, infer_ms_cum=0.0;
    int read_warns=0, infer_warns=0, consecutive_fail=0;

    // === LOOP PRINCIPAL ======================================================
    for (;;) {
        ++frame_idx;

        // Leer frame
        auto t_r0 = clock_t::now();
        cv::Mat frame;
        bool ok = cap.read(frame);
        auto t_r1 = clock_t::now();

        if (!ok || frame.empty()) {
            ++consecutive_fail;
            log.w("Frame no disponible (consecutivos=" + std::to_string(consecutive_fail) + ")");
            if (consecutive_fail>=10) log.e("Múltiples fallos de lectura (red/RTSP/credenciales/bitrate).");
            continue;
        }
        consecutive_fail = 0;

        double read_ms = std::chrono::duration<double,std::milli>(t_r1 - t_r0).count();
        if (read_ms > readWarnMs) { ++read_warns; log.w("Retardo stream: " + toFixed(read_ms,1) + " ms"); }

        // Resize/flip
        if (width>0 && frame.cols!=width) {
            int h = (int)(frame.rows * (width / (double)frame.cols));
            cv::resize(frame, frame, cv::Size(width,h));
        }
        if (flip) cv::flip(frame, frame, 1);

        // Detección
        auto t_i0 = clock_t::now();
        auto [boxes, scores] = detector.infer(frame);
        auto t_i1 = clock_t::now();
        double infer_ms = std::chrono::duration<double,std::milli>(t_i1 - t_i0).count();
        if (infer_ms > inferWarnMs) { ++infer_warns; log.w("Retardo modelo: " + toFixed(infer_ms,1) + " ms"); }

        // Filtro por tamaño mínimo
        if (min_face_px > 0 && !boxes.empty() && !scores.empty()) {
            std::vector<Box>   fboxes;  fboxes.reserve(boxes.size());
            std::vector<float> fscores; fscores.reserve(scores.size());
            const size_t M = std::min(boxes.size(), scores.size());
            for (size_t i = 0; i < M; ++i) {
                int w = boxes[i].x2 - boxes[i].x1;
                int h = boxes[i].y2 - boxes[i].y1;
                if (w >= min_face_px && h >= min_face_px) {
                    fboxes.push_back(boxes[i]);
                    fscores.push_back(scores[i]);
                }
            }
            boxes.swap(fboxes);
            scores.swap(fscores);
        }

        // ===== TRACKING + RECON =====
        if (use_sort) {
            // 1) preparar detecciones para SORT
            std::vector<cv::Rect_<float>> det_rects;
            det_rects.reserve(boxes.size());
            for (const auto& b : boxes) det_rects.emplace_back(boxToRect(b));

            // 2) actualizar tracker
            std::vector<TrackingBox> tracks = tracker.update(det_rects, frame_idx);

            // 3) por cada track: reconocimiento (cada N frames)
            for (const auto& t : tracks) {
                std::string shown_name; // lo que dibujaremos

                if (recog_enable && hnsw) {
                    auto& cache = track_cache[t.id];
                    bool should_query = (cache.last_frame == 0) ||
                                        ((frame_idx - cache.last_frame) >= std::max(1, recog_every_n));

                    if (should_query) {
                        cache.last_frame = frame_idx;

                        // ROI con margen (pequeño para estabilidad)
                        cv::Rect_<float> r = t.box;
                        cv::Mat face = crop_with_margin(frame, r, recog_margin_px);

                        if (!face.empty()) {
                            try {
                                // 3.1 embedding (L2 ya aplicado por FaceEmbedder)
                                std::vector<float> emb = embedder.embed(face);

                                // 3.2 búsqueda topK
                                auto pq = hnsw->searchKnn(emb.data(), (size_t)std::max(1, recog_topk));
                                std::vector<std::pair<float,hnswlib::labeltype>> raw; // (dist, label)
                                raw.reserve(pq.size());
                                while (!pq.empty()) { raw.push_back(pq.top()); pq.pop(); }
                                // ordenar por distancia ASC (mejor primero)
                                std::sort(raw.begin(), raw.end(),
                                          [](auto& a, auto& b){ return a.first < b.first; });

                                cache.last_top.clear();

                                // Top-1 siempre existe si raw no está vacío
                                float dist1 = raw.empty() ? 1.f : raw[0].first;   // HNSW IP: dist ≈ 1 - cos
                                float cos1  = 1.f - dist1;                        // cos en [−1,1]
                                hnswlib::labeltype best_lbl = raw.empty() ? 0 : raw[0].second;

                                // Top-2 (para gap opcional)
                                float dist2 = (raw.size() > 1 ? raw[1].first : 1e9f);
                                float cos2  = 1.f - dist2;

                                // Guardar Top-K para overlay/log
                                for (size_t i = 0; i < raw.size(); ++i) {
                                    float cosv = 1.f - raw[i].first;
                                    auto  lbl  = raw[i].second;

                                    std::string nm;
                                    auto itn = label_to_name.find(lbl);
                                    if (itn != label_to_name.end() && !itn->second.empty()) nm = itn->second;
                                    else nm = std::string("#") + std::to_string((unsigned long long)lbl);

                                    cache.last_top.emplace_back(nm, cosv);
                                }

                                cache.last_best_sim = cos1;
                                cache.last_best_lbl = best_lbl;

                                // 3.3 umbral (y gap opcional)
                                bool gap_ok = (recog_gap_min <= 0.f) || ((cos1 - cos2) >= recog_gap_min);
                                if (!raw.empty() && cos1 >= recog_cos_thr && gap_ok) {
                                    auto itn = label_to_name.find(best_lbl);
                                    std::string nm = (itn != label_to_name.end()) ? itn->second : std::string();
                                    if (!nm.empty()) {
                                        if (cache.name == nm) cache.stable_hits++;
                                        else { cache.name = nm; cache.stable_hits = 1; }
                                    } else {
                                        cache.name.clear();
                                        cache.stable_hits = 0;
                                    }
                                } else {
                                    cache.name.clear();
                                    cache.stable_hits = 0;
                                }

                                // logging opcional con cos reales (positivos)
                                if (recog_log_scores) {
                                    std::ostringstream oss;
                                    oss << "[RECOG] track=" << t.id << " best=";
                                    if (!cache.last_top.empty()) {
                                        oss << cache.last_top[0].first << " cos=" << std::fixed << std::setprecision(3)
                                            << cache.last_top[0].second;
                                        if (cache.last_top.size() > 1) {
                                            oss << " | others: ";
                                            for (size_t i=1;i<cache.last_top.size();++i) {
                                                if (i>1) oss << ", ";
                                                oss << cache.last_top[i].first << "("
                                                    << std::fixed << std::setprecision(3)
                                                    << cache.last_top[i].second << ")";
                                            }
                                        }
                                    } else {
                                        oss << "none";
                                    }
                                    log.i(oss.str());
                                }

                            } catch (const std::exception& ex) {
                                // fallo de embed o búsqueda
                                // mantenemos cache.name previo
                                log.w(std::string("[RECOG] ") + ex.what());
                            }
                        }
                    }

                    // Mostrar nombre solo si se estabilizó (p.ej. 2 hits consecutivos)
                    if (cache.stable_hits >= 2) shown_name = cache.name;

                    // Overlay de Top-K (cos) si está habilitado
                    if (recog_show_scores && !track_cache[t.id].last_top.empty()) {
                        drawTopkScores(frame, t.box, track_cache[t.id].last_top, recog_show_topk);
                    }
                }

                // 4) dibujar caja + etiqueta
                drawLabeledTrack(frame, t.box, t.id, shown_name);
            }

            // En arranque sin tracks, opcional: mostrar detecciones sueltas
            if (tracks.empty()) drawDetectionsNoScore(frame, boxes);

        } else {
            // sin tracking: solo cajas
            drawDetectionsNoScore(frame, boxes);
        }

        // ===== FPS y UI =====
        ++n_frames;
        const double elapsed_s = std::chrono::duration<double>(clock_t::now() - t_start).count();
        const double fps_real = (elapsed_s>0.0) ? (double(n_frames)/elapsed_s) : 0.0;

        read_ms_cum  += read_ms;
        infer_ms_cum += infer_ms;

        putTextOnImage(frame, "FPS: " + toFixed(fps_real,2));
        cv::imshow(winTitle, frame);
        if ((cv::waitKey(waitkey_ms) & 0xFF) == 'q') { log.i("Salida por tecla 'q'"); break; }

        // Log periódico
        const int logEveryN_now = stoiSafe(getOr(kv,"log_every_n","60"));
        if (logEveryN_now>0 && (n_frames % logEveryN_now == 0)) {
            const double avg_read  = read_ms_cum  / logEveryN_now;
            const double avg_infer = infer_ms_cum / logEveryN_now;
            log.i("[Stats " + std::to_string(n_frames) + "f] avg_read=" + toFixed(avg_read,1) +
                  " ms | avg_infer=" + toFixed(avg_infer,1) +
                  " ms | fps=" + toFixed(fps_real,2) +
                  " | warns(read=" + std::to_string(read_warns) +
                  ", infer=" + std::to_string(infer_warns) + ")");
            read_ms_cum=infer_ms_cum=0.0; read_warns=infer_warns=0;
        }
    }

    // FIN
    cap.release();
    cv::destroyAllWindows();
    return 0;
}
