# NR_IQA/core_evaluator.py
import torch
import torch.nn.functional as F
import numpy as np

class DualGeneratorIQAEngine:
    """
    纯净的质量评估核心引擎。
    仅负责接收模型和 Tensor 进行残差计算，不关心模型的来源和数据的读取。
    """
    def __init__(self, netG_A: torch.nn.Module, netG_B: torch.nn.Module, device='cuda:0'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # 接收外部注入的模型，并设置为 eval 模式
        self.netG_A = netG_A.to(self.device).eval()
        self.netG_B = netG_B.to(self.device).eval()

    def evaluate_tensor(self, img_tensor: torch.Tensor):
        """
        处理单个图像 Tensor 并返回得分和可视化数据
        """
        img_tensor = img_tensor.to(self.device)

        with torch.no_grad():
            fake_B_tensor = self.netG_A(img_tensor) # 加伪影图
            fake_A_tensor = self.netG_B(img_tensor) # 修复图

        loss_degrade = F.l1_loss(img_tensor, fake_B_tensor).item()
        loss_restore = F.l1_loss(img_tensor, fake_A_tensor).item()
        
        # 核心计分逻辑
        total_loss = loss_degrade + loss_restore + 1e-8
        quality_score = (loss_degrade / total_loss) * 100.0
        defect_score = (loss_restore / total_loss) * 100.0

        return quality_score, defect_score, fake_B_tensor, fake_A_tensor

    @staticmethod
    def tensor2im(image_tensor, imtype=np.uint8):
        """辅助工具：将 Tensor 转回 numpy 图像便于保存/显示"""
        image_tensor = image_tensor.data[0] if len(image_tensor.shape) == 4 else image_tensor.data
        image_numpy = image_tensor.cpu().float().numpy()
        image_numpy = (np.transpose(image_numpy, (1, 2, 0)) + 1) / 2.0 * 255.0
        return np.clip(image_numpy, 0, 255).astype(imtype)