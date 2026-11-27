#pragma once

#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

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
    explicit OptimizedVideoPipeline(const PipelineConfig& config);
    ~OptimizedVideoPipeline();
    
    void run_video(const std::string& video_path, const std::string& output_path = "");

private:
    PipelineConfig config_;
    Ort::Env env_;
    std::unique_ptr<Ort::Session> session_;
    std::string input_name_;
    std::string output_name_;

    void preprocess_batch(const std::vector<cv::Mat>& frames, std::vector<Ort::Value>& input_tensors);
    void process_batch(std::vector<cv::Mat>& frames, cv::VideoWriter* writer);
    std::vector<Detection> decode_output(const float* output, float conf_thresh, float iou_thresh);
};