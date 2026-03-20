# NR_IQA/main_iqa.py
import os
import wandb
from option_iqa import IQAOptions
from core_evaluator import DualGeneratorIQAEngine
from model_factory import ModelFactory
from data_factory import DataPreprocessorFactory

def main():
    # 1. 解析命令行参数
    opt = IQAOptions().parse()

    # 自动拼接出 A 和 B 的完整权重路径
    model_A_path = os.path.join(opt.checkpoints_dir, 'latest_net_G_A.pth')
    model_B_path = os.path.join(opt.checkpoints_dir, 'latest_net_G_B.pth')

    # 2. 初始化预处理和模型工厂
    print("\n>> 初始化数据管线和自定义网络...")
    preprocessor = DataPreprocessorFactory.get_preprocessor(opt.input_nc)
    
    # 传入拼接好的路径
    netG_A = ModelFactory.create_model(opt.model_type, model_A_path, opt.device, opt.input_nc)
    netG_B = ModelFactory.create_model(opt.model_type, model_B_path, opt.device, opt.input_nc)

    # 3. 依赖注入：构建核心评估器
    evaluator = DualGeneratorIQAEngine(netG_A, netG_B, device=opt.device)

    # 4. 初始化 WandB
    wandb.init(project=opt.project_name, name=f"eval_nc{opt.input_nc}_{os.path.basename(opt.checkpoints_dir.strip('/'))}")
    eval_table = wandb.Table(columns=[
        "File Name", "Original", "Degraded (G_A)", "Restored (G_B)", 
        "Quality Score", "Defect Score"
    ])
    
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
        
        real_img_np = evaluator.tensor2im(img_tensor)
        degraded_img_np = evaluator.tensor2im(fake_B_tensor)
        restored_img_np = evaluator.tensor2im(fake_A_tensor)
        
        print(f"[{img_name}] -> 质量分: {q_score:.2f} | 缺陷分: {d_score:.2f}")
        
        eval_table.add_data(
            img_name,
            wandb.Image(real_img_np), wandb.Image(degraded_img_np), wandb.Image(restored_img_np),
            q_score, d_score
        )

    wandb.log({"Quality Evaluation Results": eval_table})
    wandb.finish()
    print(">> 评估任务完美收官！")

if __name__ == '__main__':
    main()