import numpy as np
from PIL import Image
import os

def verify_cpp_output(cpp_mask_dir, golden_mask_dir, threshold=1e-5):
    errors = []
    files = [f for f in os.listdir(golden_mask_dir) if f.endswith(".png")]
    
    for f in files:
        golden = np.array(Image.open(os.path.join(golden_mask_dir, f)))
        cpp_out = np.array(Image.open(os.path.join(cpp_mask_dir, f)))
        
        diff = np.mean(np.abs(golden.astype(float) - cpp_out.astype(float)))
        errors.append(diff)
        
        if diff > threshold:
            print(f"[FAIL] {f} | Error: {diff:.8f} (Threshold: {threshold})")
        else:
            print(f"[PASS] {f} | Error: {diff:.8f}")
            
    avg_error = np.mean(errors)
    print(f"\n[Summary] Average Error: {avg_error:.8f}")
    return avg_error < threshold

if __name__ == "__main__":
    # 使用示例 (注意路径已更新)
    # verify_cpp_output("./cpp_output_masks", "Golden_Standard/golden_masks")
    pass