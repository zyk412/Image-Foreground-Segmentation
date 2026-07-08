#include "pch.h" 
#include "segment_engine.h"
#include "U2NetExtractor.h"
#include <opencv2/opencv.hpp>
#include <string>

// 使用全局指针管理引擎实例
static U2NetExtractor* g_extractor = nullptr;

// 1. 初始化引擎（由人员 C 调用，传入模型路径）
int InitializeEngine(const char* model_path) {
    if (g_extractor != nullptr) return 1;

    try {
        // 1. 将 char* 转换为 std::string
        std::string path_str(model_path);

        // 2. 将 std::string 转换为 std::wstring
        // 使用 assign 构造 wstring
        std::wstring wpath(path_str.begin(), path_str.end());

        // 3. 现在传入 wpath，类型就完全匹配了！
        g_extractor = new U2NetExtractor(wpath);

        return 0; // 初始化成功
    }
    catch (...) {
        return -1; // 初始化失败
    }
}

// 2. 执行推理
int SegmentImage(const unsigned char* bgr_data, int width, int height, unsigned char* out_gray_mask) {
    if (!g_extractor) return -1; // 未初始化不能调用

    // 构造 OpenCV Mat
    cv::Mat input_mat(height, width, CV_8UC3, (void*)bgr_data);

    // 调用推理逻辑
    cv::Mat mask = g_extractor->extract(input_mat);

    // 将结果拷贝到 C 预分配的内存中
    memcpy(out_gray_mask, mask.data, width * height);

    return 0; // 返回成功
}

// 3. 释放引擎资源（非常重要，人员 C 程序退出时必须调用）
void ReleaseEngine() {
    if (g_extractor != nullptr) {
        delete g_extractor;
        g_extractor = nullptr;
    }
}