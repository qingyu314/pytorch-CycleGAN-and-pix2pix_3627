# NR_IQA/main_iqa.py
import os
import numpy as np
import wandb
from option_iqa import IQAOptions
from core_evaluator import DualGeneratorIQAEngine
from model_factory import ModelFactory
from data_factory import DataPreprocessorFactory

def main():
    opt = IQAOptions().parse()
    is_physical = opt.physical.lower() == 'y'

    # 路径拼接
    model_GA_path = os.path.join(opt.checkpoints_dir, 'latest_net_G_A.pth')
    model_GB_path = os.path.join(opt.checkpoints_dir, 'latest_net_G_B.pth')
    model_DA_path = os.path.join(opt.checkpoints_dir, 'latest_net_D_A.pth')
    model_DB_path = os.path.join(opt.checkpoints_dir, 'latest_net_D_B.pth')

    print("\n>> 初始化数据管线和评估网络...")
    preprocessor = DataPreprocessorFactory.get_preprocessor(opt.input_nc)
    
    netG_A = ModelFactory.create_G_model(opt.model_type, model_GA_path, opt.device, opt.input_nc) if not is_physical else None
    netG_B = ModelFactory.create_G_model(opt.model_type, model_GB_path, opt.device, opt.input_nc)
    
    netD_A = ModelFactory.create_D_model(opt.netD, model_DA_path, opt.device, opt.input_nc, opt.ndf, opt.n_layers_D)
    netD_B = ModelFactory.create_D_model(opt.netD, model_DB_path, opt.device, opt.input_nc, opt.ndf, opt.n_layers_D) if not is_physical else None

    evaluator = DualGeneratorIQAEngine(netG_A, netG_B, netD_A, netD_B, is_physical=is_physical, epsilon=opt.epsilon, device=opt.device)

    wandb.init(project=opt.project_name, name=f"eval_nc{opt.input_nc}_{os.path.basename(opt.checkpoints_dir.strip('/'))}")
    
    # 💡 扩展 WandB 表格的列名，加入原始变量
    eval_table = wandb.Table(columns=[
        "File Name", "Original", "Degraded (G_A)", "Restored (G_B)", 
        "Quality Score", "Raw Index", "L_restore (GB)", "L_degrade (GA)", "D_A (High-Q)", "D_B (Low-Q)"
    ])
    
    # 初始化统计列表
    all_quality_scores = []
    all_raw_metrics = {
        'L_restore': [], 'L_degrade': [], 'D_A': [], 'D_B': [], 'Raw_Index': []
    }

    print("\n>> 开始执行对偶特征加权评估任务 (含指标直方图采集)...")
    valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tif')
    
    for img_name in os.listdir(opt.test_dir):
        if not img_name.lower().endswith(valid_extensions):
            continue
            
        img_path = os.path.join(opt.test_dir, img_name)
        img_tensor = DataPreprocessorFactory.load_and_process(img_path, preprocessor)
        
        # 💡 解包获取 raw_metrics 字典
        q_score, d_score, fake_B_tensor, fake_A_tensor, raw_metrics = evaluator.evaluate_tensor(img_tensor)
        
        # 记录分数与指标
        all_quality_scores.append(q_score)
        all_raw_metrics['L_restore'].append(raw_metrics['L_restore'])
        all_raw_metrics['D_A'].append(raw_metrics['D_A'])
        all_raw_metrics['Raw_Index'].append(raw_metrics['Raw_Index'])
        if not is_physical:
            all_raw_metrics['L_degrade'].append(raw_metrics['L_degrade'])
            all_raw_metrics['D_B'].append(raw_metrics['D_B'])

        # 图像转换
        real_img_np = evaluator.tensor2im(img_tensor)
        degraded_img_np = evaluator.tensor2im(fake_B_tensor)
        restored_img_np = evaluator.tensor2im(fake_A_tensor)
        
        print(f"[{img_name}] -> 质量分: {q_score:.2f} | D_A: {raw_metrics['D_A']:.4f} | L_restore: {raw_metrics['L_restore']:.4f}")
        
        # 填入大表
        eval_table.add_data(
            img_name,
            wandb.Image(real_img_np), wandb.Image(degraded_img_np), wandb.Image(restored_img_np),
            q_score,
            round(raw_metrics['Raw_Index'], 4),
            round(raw_metrics['L_restore'], 4),
            round(raw_metrics['L_degrade'], 4) if raw_metrics['L_degrade'] is not None else "N/A",
            round(raw_metrics['D_A'], 4),
            round(raw_metrics['D_B'], 4) if raw_metrics['D_B'] is not None else "N/A"
        )

    print("\n" + "="*45)
    print("📊 数据集大盘统计与直方图上传")
    print("="*45)
    
    total_imgs = len(all_quality_scores)
    if total_imgs > 0:
        scores_array = np.array(all_quality_scores)
        bins = list(range(0, 101, 10)) 
        hist, bin_edges = np.histogram(scores_array, bins=bins)
        
        dist_table = wandb.Table(columns=["Score Range", "Count", "Percentage (%)"])
        for i in range(len(hist)):
            dist_table.add_data(f"{bin_edges[i]}-{bin_edges[i+1]}", hist[i], round((hist[i] / total_imgs) * 100, 2))

        # 💡 创建最终的 WandB 记录包
        log_dict = {
            "Quality Evaluation Results": eval_table,
            "Score Distribution Chart": wandb.plot.bar(dist_table, "Score Range", "Count", title="Quality Score Distribution"),
            
            # 使用 WandB 原生的 Histogram 功能自动绘制原始变量分布
            "1. Raw Metrics / D_A (High-Q Confidence)": wandb.Histogram(all_raw_metrics['D_A']),
            "1. Raw Metrics / L_restore (G_B L1 Loss)": wandb.Histogram(all_raw_metrics['L_restore']),
            "2. Merged Feature / Raw_Index (Before Mapping)": wandb.Histogram(all_raw_metrics['Raw_Index'])
        }
        
        # 双向模式增加记录
        if not is_physical and len(all_raw_metrics['L_degrade']) > 0:
            log_dict["1. Raw Metrics / D_B (Low-Q Confidence)"] = wandb.Histogram(all_raw_metrics['D_B'])
            log_dict["1. Raw Metrics / L_degrade (G_A L1 Loss)"] = wandb.Histogram(all_raw_metrics['L_degrade'])
            
        wandb.log(log_dict)
        
        wandb.run.summary["mean_score"] = round(np.mean(scores_array), 2)
        print(">> 日志和直方图已全部上传完毕，请在 WandB 控制台查看 '1. Raw Metrics' 等面板！")
    else:
        print("⚠️ 未找到任何有效图像！")

    wandb.finish()

if __name__ == '__main__':
    main()