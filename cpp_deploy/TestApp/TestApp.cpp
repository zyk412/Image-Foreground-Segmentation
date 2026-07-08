#include <iostream>
#include <windows.h>

typedef int (*InitFunc)(const char*);
typedef void (*ReleaseFunc)();

int main() {
    // 1. 加载你的 DLL
    HMODULE hDll = LoadLibrary(L"segment_engine.dll");
    if (!hDll) {
        std::cerr << "DLL 加载失败！" << std::endl;
        return -1;
    }

    // 2. 获取函数地址
    auto init = (InitFunc)GetProcAddress(hDll, "InitializeEngine");
    auto release = (ReleaseFunc)GetProcAddress(hDll, "ReleaseEngine");

    // 3. 执行测试
    if (init) {
        int ret = init("u2netp_final.onnx"); // 替换为你的模型真实路径
        if (ret == 0) {
            std::cout << "初始化成功！DLL 逻辑无误。" << std::endl;
        }
        else {
            std::cout << "初始化失败，返回码: " << ret << std::endl;
        }
    }

    // 4. 清理
    if (release) release();
    FreeLibrary(hDll);
    return 0;
}