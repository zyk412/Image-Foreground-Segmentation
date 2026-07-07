import torch
import numpy as np
from PIL import Image
import onnxruntime as ort
import json
import os
import time
import hashlib

class SegmenterRoleA:
    def __init__(self, onnx_path, config_path):
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        
        self.session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        
        from torchvision import transforms
        self.transform = transforms.Compose([
            transforms.Resize((320, 320)),
            transforms.ToTensor(),
            transforms.Normalize(self.config['preprocessing']['mean'], self.config['preprocessing']['std'])
        ])

    def predict(self, image_path):
        img = Image.open(image_path).convert('RGB')
        img_tensor = self.transform(img).unsqueeze(0).numpy()
        
        start_time = time.time()
        outputs = self.session.run(None, {self.input_name: img_tensor})
        elapsed = time.time() - start_time
        
        # 正确提取 mask
        mask = outputs[0]       # (1, 1, 320, 320)
        mask = mask[0, 0]       # (320, 320)
        mask = (mask * 255).astype(np.uint8)
        return mask, elapsed

    def generate_golden_standard(self, input_dir, output_dir):
        os.makedirs(output_dir, exist_ok=True)
        manifest_lines = ["filename,md5_hash,width,height,description"]
        total_time = 0
        count = 0
        
        # 日志路径
        log_file = "Logs_and_Docs/inference_log.txt"
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        
        with open(log_file, "w") as lf:
            lf.write(f"{'Image':<20} {'Time(s)':<10} {'Status'}\n")
            
            for fname in sorted(os.listdir(input_dir)):
                if not fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                    continue
                
                path = os.path.join(input_dir, fname)
                mask, t = self.predict(path)
                
                save_name = fname.rsplit('.', 1)[0] + "_mask.png"
                save_path = os.path.join(output_dir, save_name)
                
                # 保存mask
                Image.fromarray(mask).save(save_path)
                
                md5 = hashlib.md5(open(save_path, 'rb').read()).hexdigest()
                manifest_lines.append(f"{save_name},{md5},{320},{320},Golden Mask")
                
                status = "OK" if t < 5.0 else "SLOW"
                lf.write(f"{fname:<20} {t:<10.4f} {status}\n")
                print(f"[Role A] Processed: {fname} | Time: {t:.4f}s")
                
                total_time += t 
                count += 1

        # 清单路径
        manifest_path = "Golden_Standard/golden_manifest.csv"
        os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
        with open(manifest_path, "w") as mf:
            mf.write("\n".join(manifest_lines))
            
        avg_time = total_time / count if count > 0 else 0
        print(f"\n[Role A] Average Inference Time: {avg_time:.4f}s")
        print(f"[Role A] Golden Masks saved to: {output_dir}")

if __name__ == "__main__":
    seg = SegmenterRoleA("Model_Artifacts/u2netp_final.onnx", "Model_Artifacts/model_config.json")
    seg.generate_golden_standard("test_images", "Golden_Standard/golden_masks")