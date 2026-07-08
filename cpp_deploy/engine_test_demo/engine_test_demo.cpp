#include <iostream>
#include <opencv2/opencv.hpp>
#include "segment_engine.h"

int main() {
    // 1. 加载图像
    cv::Mat img = cv::imread("test.jpg");
    if (img.empty()) {
        std::cout << "图片读取失败！" << std::endl;
        return -1;
    }

    // --- 预处理：等比例缩放并 Padding，避免图像变形 ---
    int target_size = 512;
    float scale = std::min((float)target_size / img.cols, (float)target_size / img.rows);
    cv::Mat resized_img;
    cv::resize(img, resized_img, cv::Size(), scale, scale);

    cv::Mat input_tensor = cv::Mat::zeros(target_size, target_size, CV_8UC3);
    resized_img.copyTo(input_tensor(cv::Rect(0, 0, resized_img.cols, resized_img.rows)));
    // ------------------------------------------------

    // 2. 初始化引擎
    if (InitializeEngine("u2netp_final.onnx") != 0) {
        std::cout << "引擎初始化失败！" << std::endl;
        return -1;
    }

    // 3. 准备输出内存
    cv::Mat raw_mask = cv::Mat::zeros(target_size, target_size, CV_8UC1);

    // 4. 执行推理
    if (SegmentImage(input_tensor.data, target_size, target_size, raw_mask.data) == 0) {
        std::cout << "推理成功！正在优化结果..." << std::endl;

        // --- 后处理：精细化掩膜 ---

        // 1. 裁剪回原图尺寸
        cv::Mat mask;
        raw_mask(cv::Rect(0, 0, resized_img.cols, resized_img.rows)).copyTo(mask);
        cv::resize(mask, mask, img.size());

        // 2. 优化：形态学闭运算，修复内部小空洞
        cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
        cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kernel);

        // 3. 二值化：过滤杂讯
        cv::threshold(mask, mask, 80, 255, cv::THRESH_BINARY);

        // 4. 边缘平滑
        cv::GaussianBlur(mask, mask, cv::Size(5, 5), 0);
        // -----------------------

        cv::imwrite("result_mask.png", mask);
        std::cout << "结果已保存。" << std::endl;
    }
    else {
        std::cout << "推理失败！" << std::endl;
    }

    ReleaseEngine();
    return 0;
}