import os
import csv 
import numpy as np
import torch
import wandb
from option_iqa import IQAOptions
from core_evaluator import DualGeneratorIQAEngine
from model_factory import ModelFactory
from data_factory import DataPreprocessorFactory

def main():
    opt = IQAOptions().parse()

    model_GG_path = os.path.join(opt.checkpoints_dir, 'latest_net_G_A.pth')
    model_GF_path = os.path.join(opt.checkpoints_dir, 'latest_net_G_B.pth')
    model_DY_path = os.path.join(opt.checkpoints_dir, 'latest_net_D_B.pth')

    print(f"\n>> 初始化数据管线 (模式: {opt.metric_strategy})...")
    preprocessor = DataPreprocessorFactory.get_preprocessor(opt.input_nc)
    
    netG_G = ModelFactory.create_G_model(opt.model_type_A, model_GG_path, opt.device, opt.input_nc)
    netG_F = ModelFactory.create_G_model(opt.model_type_B, model_GF_path, opt.device, opt.input_nc)
    netD_X = ModelFactory.create_D_model(opt.netD, model_DY_path, opt.device, opt.input_nc, opt.ndf, opt.n_layers_D)

    # 替换掉原本传入的 eval_mode
    evaluator = DualGeneratorIQAEngine(
        netG_G=netG_G, 
        netG_F=netG_F, 
        netD_X=netD_X, 
        metric_strategy=opt.metric_strategy,         # 传入当前策略
        use_dynamic_bounds=opt.use_dynamic_bounds,   # 传入映射开关
        device=opt.device
    )

    valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tif')

        # 同步更新配置字典
    wandb_config_update={
        "Metric_Strategy": opt.metric_strategy, 
        "Use_Dynamic_Bounds": opt.use_dynamic_bounds,
        "Test_Directory": opt.test_dir
    }
    
    if opt.run_name:
        actual_run_name = opt.run_name
    else:
        # 如果未指定，则自动组合：策略名称 + 测试文件夹末尾名
        # 例如：residual_test_dir 或 area_weighted_us_good
        test_dir_tail = os.path.basename(opt.test_dir.strip('/'))
        actual_run_name = f"{opt.metric_strategy}_{test_dir_tail}"

    # 打印提示，方便在终端确认
    print(f"\n>> 📊 正在初始化 WandB 日志...")
    print(f"   [项目 Project]: {opt.project_name}")
    print(f"   [小分类 Group]: {opt.wandb_group if opt.wandb_group else '未分组合并'}")
    print(f"   [运行 Run Name]: {actual_run_name}")

    # 初始化 wandb，正式引入 group 参数进行小分类隔离
    wandb.init(
        project=opt.project_name, 
        group=opt.wandb_group,  # 💡 这里是实现小分类的关键
        name=actual_run_name
    )
    

    wandb.config.update(wandb_config_update)

    # 扫描低质量参考文件夹
    if hasattr(opt, 'ref_dir_deg') and opt.ref_dir_deg and os.path.exists(opt.ref_dir_deg):
        print(f"\n>> 🔍 正在扫描低质量参考文件夹: {opt.ref_dir_deg}")
        deg_scores = []
        for img_name in os.listdir(opt.ref_dir_deg):
            if img_name.lower().endswith(valid_extensions):
                p = os.path.join(opt.ref_dir_deg, img_name)
                t = DataPreprocessorFactory.load_and_process(p, preprocessor)
                with torch.no_grad():
                    d_out = evaluator.netD_X(t.to(evaluator.device))
                    if isinstance(d_out, list): d_out = d_out[-1]
                    score = evaluator._calculate_artifact_score(d_out)
                    deg_scores.append(score)
        if deg_scores:
            d_min, d_max, d_mean = evaluator.set_degraded_reference_bounds(deg_scores)
            print(f"🎯 [低界锁定] 范围: [{d_min:.4f}, {d_max:.4f}] | 触顶钳制点(最大值): {d_max:.4f} (下不封底)")
            wandb_config_update.update({"S_deg_ref_min": d_min, "S_deg_ref_max": d_max})
    else:
        print("\n⚠️ [提示] 未提供低质量参考文件夹，纯动态下界。")

    # 扫描高质量参考文件夹
    if hasattr(opt, 'ref_dir_res') and opt.ref_dir_res and os.path.exists(opt.ref_dir_res):
        print(f"\n>> 🔍 正在扫描高质量参考文件夹: {opt.ref_dir_res}")
        res_scores = []
        for img_name in os.listdir(opt.ref_dir_res):
            if img_name.lower().endswith(valid_extensions):
                p = os.path.join(opt.ref_dir_res, img_name)
                t = DataPreprocessorFactory.load_and_process(p, preprocessor)
                with torch.no_grad():
                    d_out = evaluator.netD_X(t.to(evaluator.device))
                    if isinstance(d_out, list): d_out = d_out[-1]
                    score = evaluator._calculate_artifact_score(d_out)
                    res_scores.append(score)
        if res_scores:
            r_min, r_max, r_mean = evaluator.set_restored_reference_bounds(res_scores)
            print(f"🎯 [高界锁定] 范围: [{r_min:.4f}, {r_max:.4f}] | 托底钳制点(最小值): {r_min:.4f} (上不封顶)")
            wandb_config_update.update({"S_res_ref_min": r_min, "S_res_ref_max": r_max})
    else:
        print("\n⚠️ [提示] 未提供高质量参考文件夹，纯动态上界。")

    wandb.init(project=opt.project_name, name=f"Eval_{opt.metric_strategy}_{os.path.basename(opt.checkpoints_dir.strip('/'))}")
    wandb.config.update(wandb_config_update) 
    
    eval_table = wandb.Table(columns=[
        "File Name", "Original", "Degraded (G_G)", "Restored (G_F)", 
        "Final Score", "Raw Dyn Score", "Bounds Clamped", "Applied Min", "Applied Max"
    ])
    
    all_quality_scores = []
    trigger_count = 0 
    csv_records = []

    print(f"\n>> 开始执行级联插值评估 (G_G: {opt.model_type_A}, G_F: {opt.model_type_B})...")
    
    for img_name in os.listdir(opt.test_dir):
        if not img_name.lower().endswith(valid_extensions):
            continue
            
        img_path = os.path.join(opt.test_dir, img_name)
        img_tensor = DataPreprocessorFactory.load_and_process(img_path, preprocessor)
        
        q_score, d_score, fake_Y_tensor, fake_X_tensor, raw_metrics = evaluator.evaluate_tensor(img_tensor)
        
        all_quality_scores.append(q_score)
        if raw_metrics['Used_Ref']:
            trigger_count += 1

        csv_records.append({
            'File Name': img_name,
            'Final Score': round(q_score, 4),
            'Raw Dynamic Score': round(raw_metrics['Dynamic_Score'], 4),
            'Bounds Clamped (Triggered)': raw_metrics['Used_Ref'],
            'S_test (Original)': round(raw_metrics['S_test'], 4),
            'S_deg (Raw Gen Y)': round(raw_metrics['S_deg'], 4),
            'S_min (Applied)': round(raw_metrics['S_min'], 4),
            'S_res (Raw Gen X)': round(raw_metrics['S_res'], 4),
            'S_max (Applied)': round(raw_metrics['S_max'], 4)
        })

        real_img_np = evaluator.tensor2im(img_tensor)
        degraded_img_np = evaluator.tensor2im(fake_Y_tensor)
        restored_img_np = evaluator.tensor2im(fake_X_tensor)
        
        flag = "🚨 发生越界钳制" if raw_metrics['Used_Ref'] else "✅ 双界健康"
        print(f"[{img_name}] {flag} ---> 最终分: {q_score:.2f}")
        
        eval_table.add_data(
            img_name,
            wandb.Image(real_img_np), wandb.Image(degraded_img_np), wandb.Image(restored_img_np),
            round(q_score, 2),
            round(raw_metrics['Dynamic_Score'], 2),
            str(raw_metrics['Used_Ref']),
            round(raw_metrics['S_min'], 4),
            round(raw_metrics['S_max'], 4)
        )

    print("\n" + "="*45)
    print("📁 正在导出本地 CSV 数据文件...")
    if csv_records:
        import datetime
        # 生成时间戳，格式如：20260415_143025
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 处理可能为空的 group 名称
        group_str = opt.wandb_group if opt.wandb_group else "NoGroup"
        
        # 拼接最终的 CSV 文件名
        csv_filename = f"NR_IQA/log/{opt.project_name}_{group_str}_{actual_run_name}_{timestamp}.csv"
        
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