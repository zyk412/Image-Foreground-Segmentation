#pragma once

#ifdef __cplusplus
extern "C" {
#endif

	// 导出接口
	__declspec(dllexport) int SegmentImage(const unsigned char* bgr_data, int width, int height, unsigned char* out_gray_mask);

#ifdef __cplusplus
}
#endif