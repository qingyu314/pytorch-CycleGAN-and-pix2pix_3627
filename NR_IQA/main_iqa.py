# NR_IQA/main_iqa.py
import os
import numpy as np
import wandb
from option_iqa import IQAOptions
from core_evaluator import DualGeneratorIQAEngine
from model_factory import ModelFactory
from data_factory import DataPreprocessorFactory

def main():
    # 1. 解析命令行参数
    opt = IQAOptions().parse()

    is_physical = opt.physical.lower() == 'y'

    # 自动拼接出 A 和 B 的完整权重路径
    model_A_path = os.path.join(opt.checkpoints_dir, 'latest_net_G_A.pth')
    model_B_path = os.path.join(opt.checkpoints_dir, 'latest_net_G_B.pth')

    # 2. 初始化预处理和模型工厂
    print("\n>> 初始化数据管线和自定义网络...")
    preprocessor = DataPreprocessorFactory.get_preprocessor(opt.input_nc)
    
    netG_A = ModelFactory.create_model(opt.model_type, model_A_path, opt.device, opt.input_nc)
    netG_B = ModelFactory.create_model(opt.model_type, model_B_path, opt.device, opt.input_nc)

    if is_physical:
        print(">> [物理退化模式] 已开启：将忽略 G_A，使用 G_B 单臂残差评估算法...")
    else:
        print(">> [普通双向模式] 已开启：使用 G_A 和 G_B 双臂比例评估算法...")

    # 3. 依赖注入：构建核心评估器
    evaluator = DualGeneratorIQAEngine(netG_A, netG_B, is_physical=is_physical, device=opt.device)

    # 4. 初始化 WandB
    wandb.init(project=opt.project_name, name=f"eval_nc{opt.input_nc}_{os.path.basename(opt.checkpoints_dir.strip('/'))}")
    eval_table = wandb.Table(columns=[
        "File Name", "Original", "Degraded (G_A)", "Restored (G_B)", 
        "Quality Score", "Defect Score"
    ])
    
    # === 收集所有的质量分数 ===
    all_quality_scores = []

    # 5. 执行批量评估
    print("\n>> 开始执行批量打分任务...")
    valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tif')
    
    for img_name in os.listdir(opt.test_dir):
        if not img_name.lower().endswith(valid_extensions):
            continue
            
        img_path = os.path.join(opt.test_dir, img_name)
        
        # 预处理 -> 引擎打分 -> 转换可视化
        img_tensor = DataPreprocessorFactory.load_and_process(img_path, preprocessor)
        q_score, d_score, fake_B_tensor, fake_A_tensor = evaluator.evaluate_tensor(img_tensor)
        
        # 记录分数
        all_quality_scores.append(q_score)

        real_img_np = evaluator.tensor2im(img_tensor)
        degraded_img_np = evaluator.tensor2im(fake_B_tensor)
        restored_img_np = evaluator.tensor2im(fake_A_tensor)
        
        print(f"[{img_name}] -> 质量分: {q_score:.2f} | 缺陷分: {d_score:.2f}")
        
        eval_table.add_data(
            img_name,
            wandb.Image(real_img_np), wandb.Image(degraded_img_np), wandb.Image(restored_img_np),
            q_score, d_score
        )

    # ==========================================
    # === 6. 统计大盘分布与去极值均值计算 ===
    # ==========================================
    print("\n" + "="*45)
    print("📊 数据集质量分数大盘统计")
    print("="*45)
    
    total_imgs = len(all_quality_scores)
    if total_imgs > 0:
        scores_array = np.array(all_quality_scores)
        
        # --- A. 计算区间分布 ---
        bins = list(range(0, 101, 10)) 
        hist, bin_edges = np.histogram(scores_array, bins=bins)
        
        dist_table = wandb.Table(columns=["Score Range", "Count", "Percentage (%)"])
        print(f"{'分数区间':<12} | {'数量':<8} | {'占比':<8}")
        print("-" * 45)
        for i in range(len(hist)):
            range_str = f"{bin_edges[i]}-{bin_edges[i+1]}"
            count = hist[i]
            percentage = (count / total_imgs) * 100
            print(f"{range_str:<14} | {count:<10} | {percentage:.2f}%")
            dist_table.add_data(range_str, count, round(percentage, 2))
            
        print("-" * 45)
        
        # --- B. 去除离群点并计算稳健均值 (IQR 方法) ---
        q1 = np.percentile(scores_array, 25)
        q3 = np.percentile(scores_array, 75)
        iqr = q3 - q1
        
        # 定义正常值范围边界
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        
        # 筛选出健康数据和离群数据
        valid_scores = scores_array[(scores_array >= lower_bound) & (scores_array <= upper_bound)]
        outliers_count = total_imgs - len(valid_scores)
        
        # 计算各种均值
        raw_mean = np.mean(scores_array)
        robust_mean = np.mean(valid_scores) if len(valid_scores) > 0 else raw_mean

        print(f"📈 原始平均分 (包含极值)  : {raw_mean:.2f}")
        print(f"🔍 剔除离群点数量        : {outliers_count} 张 (正常范围: {max(0, lower_bound):.2f} ~ {min(100, upper_bound):.2f})")
        print(f"⭐ 稳健平均分 (去极值后)  : {robust_mean:.2f}")
        print("="*45)
        
        # 将图表和稳健均值一并记录到 WandB
        wandb.log({
            "Quality Evaluation Results": eval_table,
            "Score Distribution Chart": wandb.plot.bar(dist_table, "Score Range", "Count", title="Quality Score Distribution")
        })
        
        # 将最终的核心指标记录到 WandB Summary 中，方便在控制台对比不同模型的性能
        wandb.run.summary["raw_mean_score"] = round(raw_mean, 2)
        wandb.run.summary["robust_mean_score"] = round(robust_mean, 2)
        wandb.run.summary["outliers_removed"] = outliers_count

    else:
        print("⚠️ 未找到任何有效图像，无法统计！")

    wandb.finish()
    print(">> 评估任务完美收官！统计分布与稳健均值已同步至 WandB。")

if __name__ == '__main__':
    main()