#pragma once

#ifdef __cplusplus
extern "C" {
#endif

    // 1. 初始化接口：在使用 SegmentImage 前调用
    // model_path: 模型文件的绝对路径
    // 返回值: 0 表示成功，非 0 表示失败
    __declspec(dllexport) int InitializeEngine(const char* model_path);

    // 2. 核心推理接口：处理图片数据
    // bgr_data: 输入图像的 BGR 数据指针
    // width/height: 图像的宽高
    // out_gray_mask: 输出 mask 的缓冲区（需预先分配好空间）
    __declspec(dllexport) int SegmentImage(const unsigned char* bgr_data, int width, int height, unsigned char* out_gray_mask);

    // 3. 销毁接口：程序退出前调用，释放模型资源和内存
    __declspec(dllexport) void ReleaseEngine();

#ifdef __cplusplus
}
#endif