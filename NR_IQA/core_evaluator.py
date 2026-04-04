# NR_IQA/core_evaluator.py
import torch
import torch.nn.functional as F
import numpy as np

class DualGeneratorIQAEngine:
    def __init__(self, netG_A, netG_B, is_physical=False, device='cuda:0'):
        """
        is_physical: 核心控制开关。如果为 True，则忽略 G_A 的影响，仅使用 G_B 进行单臂打分。
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.is_physical = is_physical
        
        # G_A 必然存在，我们照常将其加载并放入设备
        self.netG_A = netG_A.to(self.device).eval() if netG_A is not None else None
        self.netG_B = netG_B.to(self.device).eval()

    def evaluate_tensor(self, img_tensor: torch.Tensor):
        img_tensor = img_tensor.to(self.device)

        with torch.no_grad():
            # 无论哪种模式，都需要 G_B 进行修复
            fake_A_tensor = self.netG_B(img_tensor) 
            loss_restore = F.l1_loss(img_tensor, fake_A_tensor).item() 

            # ================== 依赖 -p 参数进行强制判定 ==================
            if not self.is_physical:
                # 【模式 1：普通双向模式】
                fake_B_tensor = self.netG_A(img_tensor) 
                loss_degrade = F.l1_loss(img_tensor, fake_B_tensor).item()
                
                total_loss = loss_degrade + loss_restore + 1e-8
                raw_quality_score = (loss_degrade / total_loss) * 100.0
                
                # 双向映射阈值 (基于残差比例)
                t_min, t_max = 28.0, 75.0
                mapped_q = (raw_quality_score - t_min) / (t_max - t_min) * 100.0
                
            else:
                # 【模式 2：物理退化 (单臂 G_B) 模式】
                # 虽然 G_A 存在，但我们直接忽略它，不让它参与残差计算
                fake_B_tensor = img_tensor 
                
                # 单臂映射阈值 (直接基于 L1 绝对残差 Δ)
                d_min = 0.005
                d_max = 0.04
                
                # 反向映射：残差 Δ 越小（没被修改），说明原图质量越高
                mapped_q = (d_max - loss_restore) / (d_max - d_min) * 100.0

            # 通用截断逻辑
            quality_score = max(0.0, min(100.0, mapped_q))
            defect_score = 100.0 - quality_score

        return quality_score, defect_score, fake_B_tensor, fake_A_tensor

    @staticmethod
    def tensor2im(image_tensor, imtype=np.uint8):
        image_tensor = image_tensor.data[0] if len(image_tensor.shape) == 4 else image_tensor.data
        image_numpy = image_tensor.cpu().float().numpy()
        image_numpy = (np.transpose(image_numpy, (1, 2, 0)) + 1) / 2.0 * 255.0
        return np.clip(image_numpy, 0, 255).astype(imtype)