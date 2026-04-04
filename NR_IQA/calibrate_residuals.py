# NR_IQA/calibrate_residuals.py
import os
import torch
import torch.nn.functional as F
import numpy as np
from option_iqa import IQAOptions
from model_factory import ModelFactory
from data_factory import DataPreprocessorFactory

def main():
    # 1. 解析参数
    opt = IQAOptions().parse()
    
    # 2. 仅初始化数据预处理和 G_B (因为我们只看修复残差)
    print("\n>> [探针模式] 正在初始化数据管线和修复网络 G_B...")
    preprocessor = DataPreprocessorFactory.get_preprocessor(opt.input_nc)
    model_B_path = os.path.join(opt.checkpoints_dir, 'latest_net_G_B.pth')
    
    device = torch.device(opt.device if torch.cuda.is_available() else 'cpu')
    netG_B = ModelFactory.create_model(opt.model_type, model_B_path, opt.device, opt.input_nc)
    netG_B.to(device)
    netG_B.eval()

    # 3. 收集所有残差
    all_residuals = []
    valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tif')
    
    print("\n>> 正在扫描测试集，计算真实残差 (L1 Loss)...")
    for img_name in os.listdir(opt.test_dir):
        if not img_name.lower().endswith(valid_extensions):
            continue
            
        img_path = os.path.join(opt.test_dir, img_name)
        img_tensor = DataPreprocessorFactory.load_and_process(img_path, preprocessor).to(device)
        
        with torch.no_grad():
            fake_A_tensor = netG_B(img_tensor)
            # 计算真实的绝对残差
            loss_restore = F.l1_loss(img_tensor, fake_A_tensor).item()
            
        all_residuals.append(loss_restore)
        print(f"[{img_name}] -> 残差 Δ: {loss_restore:.6f}")

    # ==========================================
    # === 4. 生成数据大盘与推荐阈值报告 ===
    # ==========================================
    if not all_residuals:
        print("⚠️ 未找到任何图像！")
        return

    res_array = np.array(all_residuals)
    
    # 计算统计学指标
    min_val = np.min(res_array)
    max_val = np.max(res_array)
    mean_val = np.mean(res_array)
    p05 = np.percentile(res_array, 5)   # 5% 分位数 (极低残差)
    p50 = np.percentile(res_array, 50)  # 中位数
    p95 = np.percentile(res_array, 95)  # 95% 分位数 (极高残差)

    print("\n" + "="*50)
    print("📊 G_B 修复残差 (Δ) 数据分布标定报告")
    print("="*50)
    print(f"图像总数   : {len(res_array)} 张")
    print(f"绝对最小值 : {min_val:.6f} (改动极小，可能是最清晰的图)")
    print(f"绝对最大值 : {max_val:.6f} (改动极大，可能是伪影最重的图)")
    print(f"平均残差   : {mean_val:.6f}")
    print(f"中位数     : {p50:.6f}")
    print("-" * 50)
    print("💡 【阈值设定推荐】(基于 5% 和 95% 分位数截断，防极值)：")
    print(f"推荐 d_min = {p05:.6f}")
    print(f"推荐 d_max = {p95:.6f}")
    print("="*50)

    # 5. 在终端打印一个粗略的 ASCII 直方图，直观感受分布
    print("\n📈 残差区间直方图分布:")
    hist, bin_edges = np.histogram(res_array, bins=10)
    max_count = np.max(hist)
    
    for i in range(len(hist)):
        range_str = f"[{bin_edges[i]:.4f}, {bin_edges[i+1]:.4f})"
        count = hist[i]
        # 根据最大数量按比例打印方块 "█"
        bar_length = int(50 * count / max_count) if max_count > 0 else 0
        bar = "█" * bar_length
        print(f"{range_str:>20} | {count:<4} | {bar}")
    print("="*50 + "\n")

if __name__ == '__main__':
    main()