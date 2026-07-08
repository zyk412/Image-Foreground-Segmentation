#pragma once
#include <string>
#include <vector>
#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>

class U2NetExtractor {
public:
    U2NetExtractor(const std::wstring& model_path);
    ~U2NetExtractor() = default;

    // 预留给后续调用推理的接口
    cv::Mat extract(const cv::Mat& input_mat);

private:
    void InitializeModelNodes();

    Ort::Env env{ nullptr };
    Ort::Session session{ nullptr };
    std::string input_node_name;
    std::string output_node_name;
}; 
