# NR_IQA/calibrate_residuals.py
import os
import torch
import torch.nn.functional as F
import numpy as np
from option_iqa import IQAOptions
from model_factory import ModelFactory
from data_factory import DataPreprocessorFactory

def main():
    opt = IQAOptions().parse()
    
    print("\n>> [探针模式] 正在初始化数据管线、G_B 和 D_A (用于获取特征偏移量 F_restore)...")
    preprocessor = DataPreprocessorFactory.get_preprocessor(opt.input_nc)
    
    device = torch.device(opt.device if torch.cuda.is_available() else 'cpu')
    model_GB_path = os.path.join(opt.checkpoints_dir, 'latest_net_G_B.pth')
    model_DA_path = os.path.join(opt.checkpoints_dir, 'latest_net_D_A.pth')

    netG_B = ModelFactory.create_G_model(opt.model_type, model_GB_path, opt.device, opt.input_nc)
    netG_B.eval()
    
    # 获取特征判别器
    netD_A = ModelFactory.create_D_model(opt.netD, model_DA_path, opt.device, opt.input_nc, opt.ndf, opt.n_layers_D)
    netD_A.eval()

    all_residuals = []
    valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tif')
    epsilon = opt.epsilon
    
    print("\n>> 正在扫描测试集，计算原始对数质量指数 (Raw Q-Index)...")
    for img_name in os.listdir(opt.test_dir):
        if not img_name.lower().endswith(valid_extensions):
            continue
            
        img_path = os.path.join(opt.test_dir, img_name)
        img_tensor = DataPreprocessorFactory.load_and_process(img_path, preprocessor).to(device)
        
        with torch.no_grad():
            fake_A_tensor = netG_B(img_tensor)
            loss_restore = F.l1_loss(img_tensor, fake_A_tensor).item()
            
            d_out = netD_A(img_tensor)
            d_val = sum([torch.mean(out).item() for out in d_out]) / len(d_out) if isinstance(d_out, list) else torch.mean(d_out).item()
            d_val = max(0.0, min(1.0, d_val))
            
            # === 💡 改为对数比计算 ===
            import math
            epsilon = 1e-4
            log_D = math.log(d_val + epsilon)
            log_L = math.log(loss_restore + epsilon)
            raw_index = log_D - log_L  # 我们的最终原始核心数值
            
        all_residuals.append(raw_index)
        print(f"[{img_name}] L_R: {loss_restore:.4f} | D_A: {d_val:.2f} -> Raw Index: {raw_index:.4f}")

    if not all_residuals:
        print("⚠️ 未找到任何图像！")
        return

    res_array = np.array(all_residuals)
    
    p05 = np.percentile(res_array, 5)   
    p50 = np.percentile(res_array, 50)  
    p95 = np.percentile(res_array, 95)  

    print("\n" + "="*50)
    print(f"📊 复合特征偏移量 (F_restore, epsilon={epsilon}) 标定报告")
    print("="*50)
    print(f"绝对最小值 : {np.min(res_array):.6f}")
    print(f"绝对最大值 : {np.max(res_array):.6f}")
    print("-" * 50)
    print("💡 【物理单向模式阈值推荐】(请将此值填入 core_evaluator.py 中)：")
    print(f"推荐 d_min_effective = {p05:.6f}")
    print(f"推荐 d_max_effective = {p95:.6f}")
    print("="*50)

if __name__ == '__main__':
    main()