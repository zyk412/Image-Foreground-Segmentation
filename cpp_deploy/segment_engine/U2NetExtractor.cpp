#include "U2NetExtractor.h"
#include <iostream>

U2NetExtractor::U2NetExtractor(const std::wstring& model_path) {
    env = Ort::Env(ORT_LOGGING_LEVEL_WARNING, "U2NetDeploy");

    Ort::SessionOptions session_options;
    session_options.SetIntraOpNumThreads(2);
    session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    try {
        OrtSessionOptionsAppendExecutionProvider_CUDA(session_options, 0);
        std::cout << "[INFO] 成功启用 CUDA 硬件加速推理！" << std::endl;
    }
    catch (const std::exception& e) {
        std::cout << "[WARN] CUDA 加速启用失败: " << e.what() << std::endl;
    }

    session = Ort::Session(env, model_path.c_str(), session_options);
    std::cout << "[INFO] U2Net 模型成功加载完成！" << std::endl;

    InitializeModelNodes();
}

void U2NetExtractor::InitializeModelNodes() {
    Ort::AllocatorWithDefaultOptions allocator;
    auto input_name_ptr = session.GetInputNameAllocated(0, allocator);
    input_node_name = input_name_ptr.get();

    auto output_name_ptr = session.GetOutputNameAllocated(0, allocator);
    output_node_name = output_name_ptr.get();

    std::cout << "[INFO] 输入节点名称: " << input_node_name << std::endl;
    std::cout << "[INFO] 输出节点名称: " << output_node_name << std::endl;
}

cv::Mat U2NetExtractor::extract(const cv::Mat& input_mat) {
    // 这里是你未来要填写的具体推理代码 (比如图片Resize, 归一化, 转Tensor等)
    return cv::Mat();
}