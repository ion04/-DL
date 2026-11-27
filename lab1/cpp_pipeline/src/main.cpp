#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>
#include <vector>
#include <string>
#include <chrono>
#include <iostream>
#include <memory>
#include <algorithm>
#include <numeric>

struct Detection {
    cv::Rect box;
    float confidence;
    int class_id;
};

struct PipelineConfig {
    std::string model_path;
    int imgsz = 640;
    int batch_size = 4;
    bool use_cuda = true;
    float conf_threshold = 0.25f;
    float iou_threshold = 0.45f;
};

class OptimizedVideoPipeline {
public:
    explicit OptimizedVideoPipeline(const PipelineConfig& config) : config_(config) {
        Ort::SessionOptions session_options;
        session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        
        if (config.use_cuda) {
            OrtCUDAProviderOptions cuda_options;
            cuda_options.device_id = 0;
            session_options.AppendExecutionProvider_CUDA(cuda_options);
        }
        
        session_ = std::make_unique<Ort::Session>(env_, config.model_path.c_str(), session_options);
        
        Ort::AllocatorWithDefaultOptions allocator;
        input_name_ = session_->GetInputNameAllocated(0, allocator).get();
        output_name_ = session_->GetOutputNameAllocated(0, allocator).get();
        
        auto input_shape = session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        if (input_shape.size() >= 4) {
            // NCHW format
        }
        
        std::cout << "[OK] ONNX model loaded: " << config.model_path << std::endl;
        std::cout << "  Input: " << input_name_ << std::endl;
        std::cout << "  Output: " << output_name_ << std::endl;
    }

    void run_video(const std::string& video_path, const std::string& output_path = "") {
        cv::VideoCapture cap(video_path);
        if (!cap.isOpened()) {
            throw std::runtime_error("Cannot open video: " + video_path);
        }

        int width = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
        int height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
        double fps = cap.get(cv::CAP_PROP_FPS);
        int total_frames = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_COUNT));

        cv::VideoWriter writer;
        if (!output_path.empty()) {
            cv::VideoWriter::fourcc('m', 'p', '4', 'v');
            writer.open(output_path, cv::VideoWriter::fourcc('m','p','4','v'), fps, cv::Size(width, height));
        }

        std::cout << "\n[VIDEO] Processing: " << video_path << std::endl;
        std::cout << "  " << total_frames << " frames @ " << fps << " FPS, " << width << "x" << height << std::endl;
        std::cout << "  Batch size: " << config_.batch_size << ", imgsz: " << config_.imgsz << std::endl;

        std::vector<cv::Mat> frame_buffer;
        frame_buffer.reserve(config_.batch_size);
        std::vector<double> process_times;
        int frame_idx = 0;

        cv::Mat frame;
        while (true) {
            cv::Mat frame;
            bool ret = cap.read(frame);
            if (!ret) {
                if (!frame_buffer.empty()) {
                    process_batch(frame_buffer, writer);
                }
                break;
            }

            frame_buffer.push_back(frame.clone());

            if (frame_buffer.size() >= config_.batch_size) {
                auto t0 = std::chrono::high_resolution_clock::now();
                process_batch(frame_buffer, writer);
                auto t1 = std::chrono::high_resolution_clock::now();
                process_times.push_back(std::chrono::duration<double>(t1 - t0).count());
                frame_buffer.clear();

                if (++frame_idx % 50 == 0 && !process_times.empty()) {
                    double avg_fps = process_times.size() * config_.batch_size / std::accumulate(process_times.begin(), process_times.end(), 0.0);
                    std::cout << "  Frame " << frame_idx * config_.batch_size << ": " << avg_fps << " FPS" << std::endl;
                }
            }
        }

        if (!frame_buffer.empty()) {
            process_batch(frame_buffer, writer);
        }

        cap.release();
        if (writer.isOpened()) writer.release();

        if (!process_times.empty()) {
            double total_processed = process_times.size() * config_.batch_size;
            double avg_fps = total_processed / std::accumulate(process_times.begin(), process_times.end(), 0.0);
            double avg_latency = std::accumulate(process_times.begin(), process_times.end(), 0.0) / process_times.size() * 1000;
            std::cout << "\n[OK] Done: " << total_processed << " frames @ " << avg_fps << " FPS avg" << std::endl;
            std::cout << "  Latency per batch: " << avg_latency << " ms" << std::endl;
        }
    }

private:
    PipelineConfig config_;
    Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "VideoPipeline"};
    std::unique_ptr<Ort::Session> session_;
    std::string input_name_;
    std::string output_name_;

    struct LetterboxParams {
        int top, left;
        float scale;
        int new_w, new_h;
    };

    LetterboxParams letterbox_resize(const cv::Mat& frame, cv::Mat& out_canvas) {
        int h = frame.rows, w = frame.cols;
        float scale = std::min(static_cast<float>(config_.imgsz) / h, static_cast<float>(config_.imgsz) / w);
        int new_w = static_cast<int>(w * scale);
        int new_h = static_cast<int>(h * scale);
        
        cv::Mat resized;
        cv::resize(frame, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);
        
        cv::Mat canvas = cv::Mat::zeros(config_.imgsz, config_.imgsz, CV_8UC3);
        canvas.setTo(cv::Scalar(114, 114, 114));
        
        int top = (config_.imgsz - new_h) / 2;
        int left = (config_.imgsz - new_w) / 2;
        cv::Mat roi = out_canvas(cv::Rect(left, top, new_w, new_h));
        cv::resize(frame, roi, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);
        
        return {top, left, scale, new_w, new_h};
    }

    void preprocess_batch(const std::vector<cv::Mat>& frames, std::vector<Ort::Value>& input_tensors) {
        input_tensors.clear();
        input_tensors.reserve(frames.size());
        
        for (const auto& frame : frames) {
            cv::Mat canvas(config_.imgsz, config_.imgsz, CV_8UC3);
            letterbox_resize(frame, canvas);
            
            // BGR to RGB
            cv::Mat rgb;
            cv::cvtColor(canvas, canvas, cv::COLOR_BGR2RGB);
            
            // Normalize to [0,1] and convert to CHW
            cv::Mat float_img;
            canvas.convertTo(canvas, CV_32F, 1.0 / 255.0);
            cv::Mat chw;
            cv::dnn::blobFromImage(canvas, canvas, 1.0, cv::Size(), cv::Scalar(), false, false, CV_32F);
            
            // Create Ort::Value
            std::vector<int64_t> input_shape = {1, 3, config_.imgsz, config_.imgsz};
            Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            input_tensors.push_back(Ort::Value::CreateTensor<float>(
                mem_info,
                reinterpret_cast<float*>(canvas.data),
                3 * config_.imgsz * config_.imgsz,
                input_shape.data(),
                input_shape.size()
            ));
        }
    }

    void process_batch(std::vector<cv::Mat>& frames, cv::VideoWriter* writer) {
        if (frames.empty()) return;
        
        std::vector<Ort::Value> input_tensors;
        preprocess_batch(frames, input_tensors);
        
        // Run inference
        const char* input_names[] = {input_name_.c_str()};
        const char* output_names[] = {output_name_.c_str()};
        
        auto output_tensors = session_->Run(
            Ort::RunOptions{nullptr},
            input_names,
            input_tensors.data(),
            input_tensors.size(),
            output_names,
            1
        );
        
        // Process each frame's output
        float* output_data = output_tensors.front().GetTensorMutableData<float>();
        std::vector<int64_t> output_shape = output_tensors.front().GetTensorTypeAndShapeInfo().GetShape();
        
        for (size_t i = 0; i < frames.size(); ++i) {
            // Decode detections
            auto detections = decode_output(output_data + i * 8400 * 85, config_.conf_threshold, config_.iou_threshold);
            
            // Draw detections
            cv::Mat annotated = frames[i].clone();
            for (const auto& det : detections) {
                cv::rectangle(frames[i], det.box, cv::Scalar(0, 255, 0), 2);
                std::string label = std::to_string(det.class_id) + ": " + std::to_string(det.confidence);
                cv::putText(frames[i], label, cv::Point(det.box.x, det.box.y - 5),
                           cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 1);
            }
            
            if (writer && writer->isOpened()) {
                writer->write(frames[i]);
            }
        }
    }

    std::vector<Detection> decode_output(const float* output, float conf_thresh, float iou_thresh) {
        // YOLOv8 output: [1, 84, 8400] -> [84, 8400] (xc, yc, w, h, obj_conf + 80 classes)
        std::vector<cv::Rect> boxes;
        std::vector<float> scores;
        std::vector<int> class_ids;
        
        // Output shape: [1, 84, 8400] -> [84, 8400]
        const int num_classes = 80;
        const int num_boxes = 8400;
        const int stride = num_classes + 5; // 85
        
        for (int i = 0; i < 8400; ++i) {
            float obj_conf = output[4 * 8400 + i];
            if (output[4 * 8400 + i] < 0.25f) continue;
            
            // Find max class score
            float max_score = 0;
            int max_class = 0;
            for (int c = 0; c < 80; ++c) {
                float score = output[(5 + c) * 8400 + i];
                if (score > max_score) {
                    max_score = score;
                    max_class = c;
                }
            }
            
            float conf = max_score * output[4 * 8400 + i];
            if (conf < 0.25f) continue;
            
            // Box coordinates (center_x, center_y, width, height) normalized to [0,1] * 640
            float cx = output[0 * 8400 + i] * 640;
            float cy = output[1 * 8400 + i] * 640;
            float w = output[2 * 8400 + i] * 640;
            float h = output[3 * 8400 + i] * 640;
            
            int x1 = static_cast<int>(cx - w / 2);
            int y1 = static_cast<int>(cy - h / 2);
            int x2 = static_cast<int>(cx + w / 2);
            int y2 = static_cast<int>(cy + h / 2);
            
            boxes.emplace_back(x1, y1, x2 - x1, y2 - y1);
            scores.push_back(conf);
        }
        
        // NMS
        std::vector<int> indices;
        cv::dnn::NMSBoxes(boxes, scores, 0.25f, 0.45f, indices);
        
        std::vector<Detection> detections;
        for (int idx : indices) {
            Detection det;
            det.box = boxes[idx];
            det.confidence = scores[idx];
            det.class_id = 0; // placeholder
            detections.push_back(det);
        }
        
        return detections;
    }
};

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <model.onnx> [video.mp4] [output.mp4]\n";
        return 1;
    }
    
    std::string model_path = argv[1];
    std::string video_path = argc > 2 ? argv[2] : "../../assets/sample.mp4";
    std::string output_path = argc > 3 ? argv[3] : "output.mp4";
    
    PipelineConfig config;
    config.model_path = model_path;
    config.imgsz = 640;
    config.batch_size = 1;  // ONNX INT8 exported with batch=1
    
    try {
        OptimizedVideoPipeline pipeline(config);
        pipeline.run_video(video_path, output_path);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}