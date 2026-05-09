# NR_IQA/core_evaluator.py
import torch
import torch.nn.functional as F
import numpy as np
import math

class DualGeneratorIQAEngine:
    def __init__(self, netG_A, netG_B, netD_A=None, netD_B=None, is_physical=False, epsilon=0.1, device='cuda:0'):
        """
        netD_A: 判别器 A (判断是否属于高质量域)
        netD_B: 判别器 B (判断是否属于低质量伪影域)
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.is_physical = is_physical
        
        self.netG_A = netG_A.to(self.device).eval() if netG_A is not None else None
        self.netG_B = netG_B.to(self.device).eval()

        self.netD_A = netD_A.to(self.device).eval() if netD_A is not None else None
        self.netD_B = netD_B.to(self.device).eval() if netD_B is not None else None

        self.epsilon = epsilon 

    def _get_discriminator_score(self, netD, img_tensor):
        """解析 PatchGAN 输出为 0~1 标量"""
        if netD is None:
            return 0.5 
            
        d_out = netD(img_tensor)
        if isinstance(d_out, list):
            d_val = sum([torch.mean(out).item() for out in d_out]) / len(d_out)
        else:
            d_val = torch.mean(d_out).item()
            
        return max(0.0, min(1.0, d_val))

    def evaluate_tensor(self, img_tensor: torch.Tensor):
        img_tensor = img_tensor.to(self.device)

        with torch.no_grad():
            # ================== 1. 获取基础网络输出 ==================
            fake_A_tensor = self.netG_B(img_tensor) 
            loss_restore = F.l1_loss(img_tensor, fake_A_tensor).item() 
            d_A_val = self._get_discriminator_score(self.netD_A, img_tensor)
            
            # 防御性微小常量，防止 0^D 出现数学异常，也为极其完美的重构提供一个底线
            epsilon = 1e-4  
            
            # 将 L1 loss (理论最大值为 2.0) 归一化到 (0, 1] 区间
            # 这是乘幂公式能够完美运作的数学基石！
            norm_L_restore = min(1.0, (loss_restore / 2.0) + epsilon)

            # === 💡 核心：用户独创的【判别器指数加权法】 ===
            # D_A 越接近 0 (越像伪影)，F_restore 越会被强行拉升至 1.0 (最大惩罚)
            F_restore = math.pow(norm_L_restore, d_A_val)

            loss_degrade = None
            d_B_val = None
            raw_index = F_restore # 用于可视化记录

            # ================== 2. 分支计算 ==================
            if not self.is_physical:
                # 【普通双向对抗模式】
                fake_B_tensor = self.netG_A(img_tensor) 
                loss_degrade = F.l1_loss(img_tensor, fake_B_tensor).item()
                d_B_val = self._get_discriminator_score(self.netD_B, img_tensor)
                
                # 同理归一化
                norm_L_degrade = min(1.0, (loss_degrade / 2.0) + epsilon)
                
                # 依然使用你天才般的判别器指数加权法
                F_degrade = math.pow(norm_L_degrade, d_B_val)
                
                # 1. 算出原始的 0~1 比例 (此比例天然具有 Sigmoid 属性，中心陡峭)
                raw_ratio = F_degrade / (F_restore + F_degrade + 1e-8)
                
                # === 💡 核心数学重构：引入反S型多项式映射 (中间平缓，两端陡峭) ===
                # alpha 控制压平的范围与力度。
                # alpha = 1.0：完全线性（无变化）
                # alpha = 3.0：经典三次方（强效平滑中间地带）
                # alpha = 5.0：极度平滑（让 30~70 分的图极多，只有极品才给高分）
                alpha = 3.0 
                
                # 将 0~1 的比率平移到 -1~1 的对称区间
                centered_r = 2.0 * raw_ratio - 1.0
                
                # 执行奇次幂运算 (math.copysign 保留了正负号，极大拉平了接近 0 的中心区)
                mapped_r = math.copysign(math.pow(abs(centered_r), alpha), centered_r)
                
                # 2. 将 -1~1 重新映射回 0~100 的最终分数
                final_score = (mapped_r + 1.0) / 2.0 * 100.0
                
                raw_index = raw_ratio # 记录原始比例用于对比
                
            else:
                # 【物理单向模式】
                fake_B_tensor = img_tensor 
                
                # 单向模式同理：F_restore 原本是越小越好 (靠近0得100分)
                raw_ratio = 1.0 - F_restore
                
                alpha = 3.0
                centered_r = 2.0 * raw_ratio - 1.0
                mapped_r = math.copysign(math.pow(abs(centered_r), alpha), centered_r)
                final_score = (mapped_r + 1.0) / 2.0 * 100.0

            # 最终界限保护
            quality_score = max(0.0, min(100.0, final_score))
            defect_score = 100.0 - quality_score
            
            # === 💡 收集用于可视化的原始数据 ===
            raw_metrics = {
                'L_restore': loss_restore,
                'L_degrade': loss_degrade,
                'D_A': d_A_val,
                'D_B': d_B_val,
                'Raw_Index': raw_index # 记录中间变量
            }

        return quality_score, defect_score, fake_B_tensor, fake_A_tensor, raw_metrics
        
    @staticmethod
    def tensor2im(image_tensor, imtype=np.uint8):
        image_tensor = image_tensor.data[0] if len(image_tensor.shape) == 4 else image_tensor.data
        image_numpy = image_tensor.cpu().float().numpy()
        image_numpy = (np.transpose(image_numpy, (1, 2, 0)) + 1) / 2.0 * 255.0
        return np.clip(image_numpy, 0, 255).astype(imtype)