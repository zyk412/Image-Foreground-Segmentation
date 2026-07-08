#include "pch.h"
#include "U2NetExtractor.h"
#include <iostream>

U2NetExtractor::U2NetExtractor(const std::wstring& model_path) {
    env = Ort::Env(ORT_LOGGING_LEVEL_WARNING, "U2NetDeploy");

    Ort::SessionOptions session_options;
    session_options.SetIntraOpNumThreads(2);
    session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    try {
        OrtCUDAProviderOptions cuda_options;
        cuda_options.device_id = 0;
        session_options.AppendExecutionProvider_CUDA(cuda_options);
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
    const int input_w = 512;
    const int input_h = 512;

    // 1. 预处理
    cv::Mat blob = cv::dnn::blobFromImage(
        input_mat,
        1.0 / 255.0,
        cv::Size(input_w, input_h),
        cv::Scalar(0.485, 0.456, 0.406),
        true,  // swapRB=true，自动处理 RGB 转换
        false
    );

    cv::divide(blob, cv::Scalar(0.229, 0.224, 0.225), blob);

    // 2. 创建 Tensor
    auto memory_info = Ort::MemoryInfo::CreateCpu(OrtAllocatorType::OrtArenaAllocator, OrtMemType::OrtMemTypeDefault);
    std::vector<int64_t> input_shape = { 1, 3, input_h, input_w };
    auto input_tensor = Ort::Value::CreateTensor<float>(memory_info, (float*)blob.data, blob.total(), input_shape.data(), input_shape.size());

    const char* input_names[] = { input_node_name.c_str() };
    const char* output_names[] = { output_node_name.c_str() };

    // 3. 推理
    auto output_tensors = session.Run(Ort::RunOptions{ nullptr }, input_names, &input_tensor, 1, output_names, 1);

    // 4. 获取形状与定义变量 (此处定义了 out_h, out_w)
    float* float_ptr = output_tensors[0].GetTensorMutableData<float>();
    auto output_shape = output_tensors[0].GetTensorTypeAndShapeInfo().GetShape();
    int out_h = (int)output_shape[2];
    int out_w = (int)output_shape[3];

    // 5. 后处理 (此处定义了 final_mask)
    cv::Mat mask(out_h, out_w, CV_32FC1, float_ptr);
    cv::Mat final_mask; // 【已定义】
    mask.convertTo(final_mask, CV_8UC1, 255.0);

    // Resize 回原图
    cv::resize(final_mask, final_mask, cv::Size(input_mat.cols, input_mat.rows));

    return final_mask;
}