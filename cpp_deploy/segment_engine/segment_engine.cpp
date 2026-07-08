#include "pch.h" 
#include "segment_engine.h"
#include "U2NetExtractor.h"
#include <opencv2/opencv.hpp>
#include <string>

// 使用全局指针管理引擎实例
static U2NetExtractor* g_extractor = nullptr;

// 1. 初始化引擎
extern "C" __declspec(dllexport) int InitializeEngine(const char* model_path) {
    if (g_extractor != nullptr) return 1;

    try {
        // 将 char* 转为 wstring，因为 U2NetExtractor 构造函数接受 wstring
        std::string path_str(model_path);
        std::wstring w_model_path(path_str.begin(), path_str.end());

        // 正确做法：创建类的实例，模型加载逻辑在构造函数里处理
        g_extractor = new U2NetExtractor(w_model_path);

        std::cout << "[INFO] U2Net 模型成功加载完成！" << std::endl;
        return 0; // 成功返回 0
    }
    catch (const std::exception& e) {
        std::cerr << "[ERROR] 模型加载失败，原因: " << e.what() << std::endl;
        return -1;
    }
}

// 2. 执行推理
extern "C" __declspec(dllexport) int SegmentImage(const unsigned char* bgr_data, int width, int height, unsigned char* out_gray_mask) {
    if (!g_extractor) return -1;

    cv::Mat input_mat(height, width, CV_8UC3, (void*)bgr_data);
    cv::Mat mask = g_extractor->extract(input_mat);

    if (mask.empty()) return -2; // 如果推理失败

    memcpy(out_gray_mask, mask.data, width * height);
    return 0;
}

// 3. 释放引擎资源
extern "C" __declspec(dllexport) void ReleaseEngine() {
    if (g_extractor != nullptr) {
        delete g_extractor;
        g_extractor = nullptr;
    }
}