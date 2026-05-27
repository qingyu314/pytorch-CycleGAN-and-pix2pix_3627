import torch
import torch.nn.functional as F
import numpy as np
import scipy.ndimage as ndimage

class DualGeneratorIQAEngine:
    def __init__(self, netG_G, netG_F, netD_Y, eval_mode='rank_weighted', epsilon=1e-8, device='cuda:0'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        self.netG_G = netG_G.to(self.device).eval()
        self.netG_F = netG_F.to(self.device).eval()
        self.netD_Y = netD_Y.to(self.device).eval()

        self.epsilon = epsilon 
        self.eval_mode = eval_mode 
        
        # 💡 核心修改：保存用于边界钳制的极端阈值
        self.S_deg_max = None  # 低质量的上限 (最轻微的伪影边界)
        self.S_res_min = None  # 高质量的下限 (最严重的伪影边界)

    def set_degraded_reference_bounds(self, scores_list):
        """配置低质量参考范围，并锁定范围的最大值作为兜底上限"""
        if not scores_list:
            return None
        self.S_deg_max = float(np.max(scores_list))
        return float(np.min(scores_list)), self.S_deg_max, float(np.mean(scores_list))

    def set_restored_reference_bounds(self, scores_list):
        """配置高质量参考范围，并锁定范围的最小值作为兜底下限"""
        if not scores_list:
            return None
        self.S_res_min = float(np.min(scores_list))
        return self.S_res_min, float(np.max(scores_list)), float(np.mean(scores_list))

    def _calculate_artifact_score(self, d_out, min_area=5, alpha=0.5, lambda_weight=1.0):
        """降序积分与连通域面积过滤算法"""
        d_flat = d_out.view(-1)
        M = d_flat.size(0)
        
        mask_np = (d_out < 0).cpu().numpy()
        if mask_np.ndim == 4:
            mask_2d = mask_np[0, 0]
        elif mask_np.ndim == 3:
            mask_2d = mask_np[0]
        else:
            mask_2d = mask_np.squeeze()
        
        labeled_array, num_features = ndimage.label(mask_2d)
        valid_mask_2d = np.zeros_like(mask_2d, dtype=bool)
        for i in range(1, num_features + 1):
            component_mask = (labeled_array == i)
            if np.sum(component_mask) >= min_area:
                valid_mask_2d |= component_mask
                
        valid_mask_flat = torch.from_numpy(valid_mask_2d).to(d_out.device).view(-1)
        valid_vals = d_flat[valid_mask_flat]
        N = valid_vals.size(0)
        
        if N == 0:
            return 0.0
            
        A = N / M
        V_abs = torch.abs(valid_vals)
        V_sorted, _ = torch.sort(V_abs, descending=True)
        
        ranks = torch.arange(1, N + 1, device=d_out.device).float()
        weights = torch.pow(ranks / M, -alpha)
        
        integral_term = torch.sum((V_sorted / M) * weights)
        D = A + lambda_weight * integral_term.item()
        
        return -D

    def evaluate_tensor(self, img_tensor: torch.Tensor):
        img_tensor = img_tensor.to(self.device)

        with torch.no_grad():
            fake_Y_tensor = self.netG_G(img_tensor) 
            fake_X_tensor = self.netG_F(img_tensor) 

            # 计算各个基准点的动态得分
            d_out_test = self.netD_Y(img_tensor)
            if isinstance(d_out_test, list): d_out_test = d_out_test[-1]
            S_test = self._calculate_artifact_score(d_out_test)

            d_out_Y = self.netD_Y(fake_Y_tensor)
            if isinstance(d_out_Y, list): d_out_Y = d_out_Y[-1]
            S_deg = self._calculate_artifact_score(d_out_Y)

            d_out_X = self.netD_Y(fake_X_tensor)
            if isinstance(d_out_X, list): d_out_X = d_out_X[-1]
            S_res = self._calculate_artifact_score(d_out_X)

            # 仅作记录和对比使用的原始动态分 (不再作为触发条件)
            denominator_dyn = S_res - S_deg
            dynamic_score = 50.0 if abs(denominator_dyn) < self.epsilon else (S_test - S_deg) / denominator_dyn * 100.0

            # 💡 核心修改：动态边界钳制逻辑
            # 取 min: 如果 S_deg > S_deg_max，则被压制回 S_deg_max。如果极小(极差)，则保留原值(下不封底)。
            applied_min = min(S_deg, self.S_deg_max) if self.S_deg_max is not None else S_deg
            
            # 取 max: 如果 S_res < S_res_min，则被拉抬回 S_res_min。如果极大(极好)，则保留原值(上不封顶)。
            applied_max = max(S_res, self.S_res_min) if self.S_res_min is not None else S_res
            
            # 自动判断是否触发了兜底机制 (值被钳制即算触发)
            used_ref = (applied_min != S_deg) or (applied_max != S_res)

            # 最终分数结算
            denominator_ref = applied_max - applied_min
            if abs(denominator_ref) < self.epsilon:
                final_score = 50.0
            else:
                final_score = (S_test - applied_min) / denominator_ref * 100.0

            quality_score = max(0.0, min(100.0, final_score))
            defect_score = 100.0 - quality_score
            
            raw_metrics = {
                'S_test': S_test,
                'S_deg': S_deg,             # 原始生成器退化分
                'S_res': S_res,             # 原始生成器修复分
                'S_min': applied_min,       # 实际使用的计算下界
                'S_max': applied_max,       # 实际使用的计算上界
                'Dynamic_Score': dynamic_score,
                'Used_Ref': used_ref,       # 只要有一端越界，此标志即为 True
                'Final_Score': quality_score 
            }

        return quality_score, defect_score, fake_Y_tensor, fake_X_tensor, raw_metrics
    @staticmethod
    def tensor2im(image_tensor, imtype=np.uint8):
        image_tensor = image_tensor.data[0] if len(image_tensor.shape) == 4 else image_tensor.data
        image_numpy = image_tensor.cpu().float().numpy()
        image_numpy = (np.transpose(image_numpy, (1, 2, 0)) + 1) / 2.0 * 255.0
        return np.clip(image_numpy, 0, 255).astype(imtype)