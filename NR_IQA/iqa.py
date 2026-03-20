import os
import sys
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import wandb

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

from models import networks

class UltrasoundQualityEvaluator:
    def __init__(self, model_A_path, model_B_path, device='cuda:0'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # 定义网络结构 (保持源码原始模型)
        def create_G():
            return networks.define_G(
                input_nc=1, output_nc=1, ngf=64, netG='resnet_9blocks',
                norm='instance', use_dropout=False, init_type='normal', init_gain=0.02
            ).to(self.device)

        print("正在加载网络架构...")
        self.netG_A = create_G() # 高质量转低质量
        self.netG_B = create_G() # 低质量转高质量
        
        # 加载权重辅助函数
        def load_weights(net, path):
            state_dict = torch.load(path, map_location=str(self.device), weights_only=True)
            if hasattr(state_dict, '_metadata'):
                del state_dict._metadata
            
            clean_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
            
            def patch_instance_norm_state_dict(state_dict, module, keys, i=0):
                key = keys[i]
                if i + 1 == len(keys):
                    if module.__class__.__name__.startswith('InstanceNorm') and (key in ['running_mean', 'running_var']):
                        if getattr(module, key) is None:
                            state_dict.pop('.'.join(keys), None)
                    if module.__class__.__name__.startswith('InstanceNorm') and (key == 'num_batches_tracked'):
                        state_dict.pop('.'.join(keys), None)
                else:
                    patch_instance_norm_state_dict(state_dict, getattr(module, key), keys, i + 1)
                    
            for key in list(clean_state_dict.keys()):
                patch_instance_norm_state_dict(clean_state_dict, net, key.split('.'))
                
            net.load_state_dict(clean_state_dict)
            net.eval()

        print(f"正在加载 G_A 权重: {model_A_path}")
        load_weights(self.netG_A, model_A_path)
        
        print(f"正在加载 G_B 权重: {model_B_path}")
        load_weights(self.netG_B, model_B_path)
        
        self.transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((256, 256), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])

    def evaluate_image(self, image_path):
        img_pil = Image.open(image_path).convert('RGB')
        img_tensor = self.transform(img_pil).unsqueeze(0).to(self.device)

        with torch.no_grad():
            # 获取两个方向的输出
            fake_B_tensor = self.netG_A(img_tensor) # 加伪影 (降级图)
            fake_A_tensor = self.netG_B(img_tensor) # 去伪影 (修复图)

        # 分别计算两个方向的残差距离
        loss_degrade = F.l1_loss(img_tensor, fake_B_tensor).item()
        loss_restore = F.l1_loss(img_tensor, fake_A_tensor).item()
        
        # 核心逻辑：计算相对质量得分 (加了 1e-8 防止分母为 0)
        # 分数严格在 0 到 100 之间，分数越高表示原图质量越好
        total_loss = loss_degrade + loss_restore + 1e-8
        quality_score = (loss_degrade / total_loss) * 100.0
        
        # 也可以同步返回缺陷分，缺陷分 = 100 - 质量分
        defect_score = (loss_restore / total_loss) * 100.0

        real_img_np = self._tensor2im(img_tensor)
        degraded_img_np = self._tensor2im(fake_B_tensor)
        restored_img_np = self._tensor2im(fake_A_tensor)

        return quality_score, defect_score, real_img_np, degraded_img_np, restored_img_np

    def _tensor2im(self, input_image, imtype=np.uint8):
        image_tensor = input_image.data[0]
        image_numpy = image_tensor.cpu().float().numpy()
        image_numpy = (np.transpose(image_numpy, (1, 2, 0)) + 1) / 2.0 * 255.0
        return image_numpy.astype(imtype)


if __name__ == '__main__':
    # ================= 配置区 =================
    MODEL_A_PATH = './checkpoints/face_img/latest_net_G_A.pth' 
    MODEL_B_PATH = './checkpoints/face_img/latest_net_G_B.pth' 
    TEST_IMAGE_DIR = './datasets/face_img/testB' 
    
    wandb.init(project="face_quality_eval", name="dual_cyclegan_ratio_scoring")
    
    # 我们把修复图和降级图都放进表格里，直观对比
    eval_table = wandb.Table(columns=[
        "File Name", "Original", "Degraded (G_A)", "Restored (G_B)", 
        "Quality Score (0-100) ▲", "Defect Score (0-100) ▼"
    ])
    
    evaluator = UltrasoundQualityEvaluator(model_A_path=MODEL_A_PATH, model_B_path=MODEL_B_PATH, device='cuda:0')
    
    print("\n开始双向质量评估并同步至 WandB...")
    
    for img_name in os.listdir(TEST_IMAGE_DIR):
        if not img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue
            
        img_path = os.path.join(TEST_IMAGE_DIR, img_name)
        
        q_score, d_score, real_img, degraded_img, restored_img = evaluator.evaluate_image(img_path)
        print(f"处理完毕: {img_name} | 质量分: {q_score:.2f} | 缺陷分: {d_score:.2f}")
        
        eval_table.add_data(
            img_name,
            wandb.Image(real_img, caption="Original"),
            wandb.Image(degraded_img, caption="Degraded by G_A"),
            wandb.Image(restored_img, caption="Restored by G_B"),
            q_score,
            d_score
        )

    wandb.log({"Quality Evaluation Results": eval_table})
    wandb.finish()
    
    print("\n评估完成！完美的 0-100 分制双向评估体系已建立。")