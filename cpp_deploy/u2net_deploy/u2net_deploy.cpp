#include <windows.h>
#include <iostream>
#include <string>
#include <vector>
#include <chrono>

// OpenCV 核心头文件
#include <opencv2/opencv.hpp>

// ONNX Runtime 核心头文件
#include <onnxruntime_cxx_api.h>

class U2NetExtractor {
public:
    U2NetExtractor(const std::wstring& model_path) {
         // 1. 初始化 ORT 环境 (变通写法：避开默认构造，强制指定 17 号 API 版本)
        env = Ort::Env(ORT_LOGGING_LEVEL_WARNING, "U2NetDeploy");

        // 2. 配置 Session 选项
        Ort::SessionOptions session_options;
        session_options.SetIntraOpNumThreads(2);
        session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

        // 3. 开启 CUDA 硬件加速
        try {
            // 替换成这一行直接注入，新版 ORT 会自动用默认的显卡 0 设备初始化
            OrtSessionOptionsAppendExecutionProvider_CUDA(session_options, 0);
            std::cout << "[INFO] 成功启用 CUDA 硬件加速推理！" << std::endl;
        }
        catch (const std::exception& e) {
            std::cout << "[WARN] CUDA 加速启用失败，降级为 CPU 推理。原因: " << e.what() << std::endl;
        }

        // 4. 创建推理会话
        session = Ort::Session(env, model_path.c_str(), session_options);
        std::cout << "[INFO] U2Net 模型成功加载完成！" << std::endl;

        // 5. 动态提取输入输出节点信息
        InitializeModelNodes();
    }

    ~U2NetExtractor() = default;

private:
    void InitializeModelNodes() {
        Ort::AllocatorWithDefaultOptions allocator;

        auto input_name_ptr = session.GetInputNameAllocated(0, allocator);
        input_node_name = input_name_ptr.get();

        auto output_name_ptr = session.GetOutputNameAllocated(0, allocator);
        output_node_name = output_name_ptr.get();

        std::cout << "[INFO] 输入节点名称: " << input_node_name << std::endl;
        std::cout << "[INFO] 输出节点名称: " << output_node_name << std::endl;
    }

private:
    Ort::Env env{ nullptr };
    Ort::Session session{ nullptr };

    std::string input_node_name;
    std::string output_node_name;
};

int main(int argc, char* argv[]) {
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "U2NetDeploy");

    // 相对路径指向你在 models 文件夹下的模型
    // 把原来的相对路径改写成你硬盘上模型的真实绝对路径，比如：
    std::wstring model_path = L"E:\\Image-Foreground-Segmentation_2\\models\\u2netp_final.onnx";

    std::cout << "========= 图像前景主体分割系统初始化 =========" << std::endl;
    try {
        U2NetExtractor extractor(model_path);
    }
    catch (const std::exception& e) {
        std::cerr << "[ERROR] 发生致命错误: " << e.what() << std::endl;
        return -1;
    }

    return 0;
}