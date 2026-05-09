# NR_IQA/main_iqa.py
import os
import csv 
import numpy as np
import wandb
from option_iqa import IQAOptions
from core_evaluator import DualGeneratorIQAEngine
from model_factory import ModelFactory
from data_factory import DataPreprocessorFactory

def main():
    opt = IQAOptions().parse()

    model_GA_path = os.path.join(opt.checkpoints_dir, 'latest_net_G_A.pth')
    model_GB_path = os.path.join(opt.checkpoints_dir, 'latest_net_G_B.pth')
    model_DB_path = os.path.join(opt.checkpoints_dir, 'latest_net_D_B.pth')

    print(f"\n>> 初始化数据管线 (模式: {opt.eval_mode})...")
    preprocessor = DataPreprocessorFactory.get_preprocessor(opt.input_nc)
    
    # 💡 实例化非对称生成器
    netG_A = ModelFactory.create_G_model(opt.model_type_A, model_GA_path, opt.device, opt.input_nc)
    netG_B = ModelFactory.create_G_model(opt.model_type_B, model_GB_path, opt.device, opt.input_nc)
    netD_B = ModelFactory.create_D_model(opt.netD, model_DB_path, opt.device, opt.input_nc, opt.ndf, opt.n_layers_D)

    # 💡 传入 eval_mode
    evaluator = DualGeneratorIQAEngine(netG_A, netG_B, netD_B=netD_B, eval_mode=opt.eval_mode, device=opt.device)

    # 载入极端伪影参考图
    global_S_ref = 0.0
    if opt.ref_img_path and os.path.exists(opt.ref_img_path):
        print("\n>> 正在计算极端参考图的绝对底线 (S_ref)...")
        ref_tensor = DataPreprocessorFactory.load_and_process(opt.ref_img_path, preprocessor)
        global_S_ref = evaluator.set_reference_score(ref_tensor)
        print(f"🎯 [系统底线已锁定] S_ref = {global_S_ref:.6f}")
    else:
        print("\n⚠️ [提示] 未提供有效的 ref_img_path，将跳过 S_ref 兜底机制初始化。")

    wandb.init(project=opt.project_name, name=f"Eval_{opt.eval_mode}_{os.path.basename(opt.checkpoints_dir.strip('/'))}")
    wandb.config.update({"Global_S_ref": global_S_ref, "Threshold": 35.0, "Eval_Mode": opt.eval_mode}) 
    
    eval_table = wandb.Table(columns=[
        "File Name", "Original", "Degraded (G_A)", "Restored (G_B)", 
        "Final Score", "Dynamic Score (Stage 1)", "Used Ref (Stage 2)", "S_min", "S_res"
    ])
    
    all_quality_scores = []
    trigger_count = 0 
    csv_records = []

    print(f"\n>> 开始执行级联插值评估 (G_A: {opt.model_type_A}, G_B: {opt.model_type_B})...")
    valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tif')
    
    for img_name in os.listdir(opt.test_dir):
        if not img_name.lower().endswith(valid_extensions):
            continue
            
        img_path = os.path.join(opt.test_dir, img_name)
        img_tensor = DataPreprocessorFactory.load_and_process(img_path, preprocessor)
        
        q_score, d_score, fake_B_tensor, fake_A_tensor, raw_metrics = evaluator.evaluate_tensor(img_tensor)
        
        all_quality_scores.append(q_score)
        if raw_metrics['Used_Ref']:
            trigger_count += 1

        csv_records.append({
            'File Name': img_name,
            'Final Score': round(q_score, 4),
            'Dynamic Score (Stage 1)': round(raw_metrics['Dynamic_Score'], 4),
            'Used Ref (Triggered)': raw_metrics['Used_Ref'],
            'S_test (Original)': round(raw_metrics['S_test'], 4),
            'S_deg (Dynamic Min)': round(raw_metrics['S_deg'], 4),
            'S_min (Applied Min)': round(raw_metrics['S_min'], 4),
            'S_res (Max)': round(raw_metrics['S_res'], 4)
        })

        real_img_np = evaluator.tensor2im(img_tensor)
        degraded_img_np = evaluator.tensor2im(fake_B_tensor)
        restored_img_np = evaluator.tensor2im(fake_A_tensor)
        
        flag = "🚨 兜底" if raw_metrics['Used_Ref'] else "✅ 放行"
        print(f"[{img_name}] 初筛: {raw_metrics['Dynamic_Score']:.2f} | {flag} ---> 最终分: {q_score:.2f}")
        
        eval_table.add_data(
            img_name,
            wandb.Image(real_img_np), wandb.Image(degraded_img_np), wandb.Image(restored_img_np),
            round(q_score, 2),
            round(raw_metrics['Dynamic_Score'], 2),
            str(raw_metrics['Used_Ref']),
            round(raw_metrics['S_min'], 4),
            round(raw_metrics['S_res'], 4)
        )

    print("\n" + "="*45)
    print("📁 正在导出本地 CSV 数据文件...")
    if csv_records:
        csv_filename = f"{opt.project_name}_results.csv"
        with open(csv_filename, mode='w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=csv_records[0].keys())
            writer.writeheader()
            writer.writerows(csv_records)
        print(f"✅ 数据已成功保存至当前目录: {csv_filename}")
    else:
        print("⚠️ 没有数据可供导出！")

    print("\n" + "="*45)
    print("📊 WandB 在线记录上传中...")
    
    total_imgs = len(all_quality_scores)
    if total_imgs > 0:
        scores_array = np.array(all_quality_scores)
        bins = list(range(0, 101, 10)) 
        hist, bin_edges = np.histogram(scores_array, bins=bins)
        
        dist_table = wandb.Table(columns=["Score Range", "Count", "Percentage (%)"])
        for i in range(len(hist)):
            dist_table.add_data(f"{bin_edges[i]}-{bin_edges[i+1]}", hist[i], round((hist[i] / total_imgs) * 100, 2))

        log_dict = {
            "0. Full Summary Table": eval_table,
            "1. Result / Final Quality Score": wandb.Histogram(all_quality_scores),
            "1. Result / Score Distribution": wandb.plot.bar(dist_table, "Score Range", "Count", title="Final Score Distribution")
        }
            
        wandb.log(log_dict)
        wandb.run.summary["mean_score"] = round(np.mean(scores_array), 2)
        wandb.run.summary["ref_trigger_rate"] = f"{(trigger_count/total_imgs)*100:.1f}%" if total_imgs > 0 else "0%"
        print(">> 日志上传完毕！")

    wandb.finish()

if __name__ == '__main__':
    main()