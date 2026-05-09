# NR_IQA/scan_db_stats.py
import os
import torch
import numpy as np
import argparse
from model_factory import ModelFactory
from data_factory import DataPreprocessorFactory

# 直接从你的核心评估器中导入引擎
from core_evaluator import DualGeneratorIQAEngine

def main():
    parser = argparse.ArgumentParser(description="扫描文件夹计算 D_B 的 Bottom-K 最小值与整体均值，并寻找特定边缘图像")
    parser.add_argument('--checkpoints_dir', type=str, required=True, help='模型权重文件夹路径')
    parser.add_argument('--test_dir', type=str, required=True, help='待扫描的图片文件夹路径')
    
    # 💡 【新增】自定义目标分数阈值
    parser.add_argument('--target_score', type=float, default=-0.35, 
                        help='目标分数阈值：系统将自动寻找低于此分数的【最高分图】并返回绝对路径')
    
    # 网络参数
    parser.add_argument('--input_nc', type=int, default=1, help='输入图像通道数')
    parser.add_argument('--model_type', type=str, default='resnet_9blocks', help='生成器架构类型')
    parser.add_argument('--netD', type=str, default='basic', help='判别器架构类型')
    parser.add_argument('--ndf', type=int, default=64, help='判别器基础通道数')
    parser.add_argument('--n_layers_D', type=int, default=3, help='判别器层数')
    parser.add_argument('--device', type=str, default='cuda:0', help='运行设备: cuda:0 或 cpu')
    
    opt = parser.parse_args()
    
    # 路径拼接
    model_GA_path = os.path.join(opt.checkpoints_dir, 'latest_net_G_A.pth')
    model_GB_path = os.path.join(opt.checkpoints_dir, 'latest_net_G_B.pth')
    model_DB_path = os.path.join(opt.checkpoints_dir, 'latest_net_D_B.pth')
    
    print(f"\n>> 正在初始化预处理器和模型引擎 (复用 core_evaluator)...")
    preprocessor = DataPreprocessorFactory.get_preprocessor(opt.input_nc)
    
    # 实例化网络
    netG_A = ModelFactory.create_G_model(opt.model_type, model_GA_path, opt.device, opt.input_nc)
    netG_B = ModelFactory.create_G_model(opt.model_type, model_GB_path, opt.device, opt.input_nc)
    netD_B = ModelFactory.create_D_model(opt.netD, model_DB_path, opt.device, opt.input_nc, opt.ndf, opt.n_layers_D)
    
    # 实例化双引擎评估器 (内部自动管理 .to(device))
    engine = DualGeneratorIQAEngine(netG_A, netG_B, netD_B=netD_B, device=opt.device)

    valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tif')
    
    # 💡 改为列表存储字典，记录所有图像的完整信息
    image_records = []

    print(f"\n>> 开始扫描文件夹 (使用 Bottom-K 局部极值逻辑): {opt.test_dir}")
    for img_name in os.listdir(opt.test_dir):
        if not img_name.lower().endswith(valid_extensions):
            continue
            
        img_path = os.path.join(opt.test_dir, img_name)
        img_tensor = DataPreprocessorFactory.load_and_process(img_path, preprocessor)
        
        with torch.no_grad():
            d_val = engine.set_reference_score(img_tensor)
                
        image_records.append({'name': img_name, 'path': img_path, 'score': d_val})
        print(f"[{img_name}] D_B Bottom-K 得分: {d_val:.6f}")

    if not image_records:
        print("⚠️ 未在文件夹中找到任何有效的图片！")
        return

    # ================== 统计与输出 ==================
    scores = [record['score'] for record in image_records]
    mean_score = np.mean(scores)
    
    # 寻找全局绝对最小值
    min_record = min(image_records, key=lambda x: x['score'])
    
    print("\n" + "="*50)
    print("📊 D_B 扫描统计报告 (基于 Bottom-K)")
    print("="*50)
    print(f"扫描图片总数 : {len(scores)} 张")
    print(f"整体均值 (Mean) : {mean_score:.6f}")
    print(f"绝对最小值 (Min): {min_record['score']:.6f}  <--- (完美极端废片: {min_record['name']})")
    print(f"   [全局下限路径]: {min_record['path']}")
    
    # ================== 💡 寻找特定分数边缘图 ==================
    if opt.target_score is not None:
        print("-" * 50)
        print(f"🔍 正在寻找得分低于 {opt.target_score} 的【最高分】边缘图像...")
        
        # 1. 过滤出所有低于目标分数的图片
        filtered_records = [r for r in image_records if r['score'] < opt.target_score]
        
        if filtered_records:
            # 2. 在这些过滤出的图片中，寻找得分最高的（即最接近阈值的）
            target_record = max(filtered_records, key=lambda x: x['score'])
            print(f"✅ 成功找到目标图像！")
            print(f"   [匹配图像]: {target_record['name']}")
            print(f"   [实际得分]: {target_record['score']:.6f}")
            print(f"   [目标路径]: {target_record['path']}")
        else:
            print(f"⚠️ [警告] 扫描的图片中，没有找到任何低于 {opt.target_score} 分的图像！")

    print("="*50)

if __name__ == '__main__':
    main()