# NR_IQA/main_iqa.py
import os
import csv 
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
    
    # 实例化非对称生成器和判别器
    netG_A = ModelFactory.create_G_model(opt.model_type_A, model_GA_path, opt.device, opt.input_nc)
    netG_B = ModelFactory.create_G_model(opt.model_type_B, model_GB_path, opt.device, opt.input_nc)
    netD_B = ModelFactory.create_D_model(opt.netD, model_DB_path, opt.device, opt.input_nc, opt.ndf, opt.n_layers_D)

    # 初始化评估引擎
    evaluator = DualGeneratorIQAEngine(netG_A, netG_B, netD_B=netD_B, eval_mode=opt.eval_mode, device=opt.device)

    # 载入极端伪影参考图
    if opt.ref_img_path and os.path.exists(opt.ref_img_path):
        print("\n>> 正在计算极端参考图的绝对底线 (S_ref)...")
        ref_tensor = DataPreprocessorFactory.load_and_process(opt.ref_img_path, preprocessor)
        global_S_ref = evaluator.set_reference_score(ref_tensor)
        print(f"🎯 [系统底线已锁定] S_ref = {global_S_ref:.6f}")
    else:
        print("\n⚠️ [提示] 未提供有效的 ref_img_path，将跳过 S_ref 兜底机制初始化。")
    
    csv_records = []
    valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tif')

    print(f"\n>> 开始执行级联插值评估 (G_A: {opt.model_type_A}, G_B: {opt.model_type_B})...")
    
    for img_name in os.listdir(opt.test_dir):
        if not img_name.lower().endswith(valid_extensions):
            continue
            
        img_path = os.path.join(opt.test_dir, img_name)
        img_tensor = DataPreprocessorFactory.load_and_process(img_path, preprocessor)
        
        # 核心推理代码
        q_score, d_score, fake_B_tensor, fake_A_tensor, raw_metrics = evaluator.evaluate_tensor(img_tensor)

        # 收集数据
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

        # 终端打印进度与结果
        flag = "🚨 兜底" if raw_metrics['Used_Ref'] else "✅ 放行"
        print(f"[{img_name}] 初筛: {raw_metrics['Dynamic_Score']:.2f} | {flag} ---> 最终分: {q_score:.2f}")

    print("\n" + "="*45)
    print("📁 正在导出本地 CSV 数据文件...")
    
    if csv_records:
        # 获取传入的 csv_output 路径，兼容旧版如果没配参数的话默认生成 results.csv
        csv_filename = getattr(opt, 'csv_output', 'results.csv')
        
        # 自动创建目标路径的文件夹（如果不存在的话）
        csv_dir = os.path.dirname(os.path.abspath(csv_filename))
        if csv_dir:
            os.makedirs(csv_dir, exist_ok=True)

        with open(csv_filename, mode='w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=csv_records[0].keys())
            writer.writeheader()
            writer.writerows(csv_records)
        print(f"✅ 数据已成功保存至: {csv_filename}")
    else:
        print("⚠️ 目录下没有找到有效的图片，没有数据可供导出！")

if __name__ == '__main__':
    main()