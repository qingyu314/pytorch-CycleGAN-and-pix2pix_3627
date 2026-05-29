import torch
import torch.nn.functional as F
import numpy as np
import scipy.ndimage as ndimage

class DualGeneratorIQAEngine:
    def __init__(self, netG_G, netG_F, netD_X, metric_strategy='area_weighted', use_dynamic_bounds=True, epsilon=1e-8, device='cuda:0'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        self.netG_G = netG_G.to(self.device).eval()
        self.netG_F = netG_F.to(self.device).eval()
        self.netD_X = netD_X.to(self.device).eval()

        self.epsilon = epsilon 
        self.metric_strategy = metric_strategy          # 新增：特征聚合策略
        self.use_dynamic_bounds = use_dynamic_bounds    # 新增：双界映射开关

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
        # 💡 [变体 A] 全局均值：直接对整个特征矩阵取均值
        if self.metric_strategy == 'global_mean':
            return torch.mean(d_out).item() 

        # --- 以下为连通域面积提取共有逻辑 (对应变体B和C) ---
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
            
        A = N / M # 伪影面积占比

        # 💡 [变体 B] 仅面积：不看数值大小，面积越大返回的分数越负
        if self.metric_strategy == 'area_only':
            return -A 

        # 💡 [变体 C] 面积 + 强度降序积分 (原版完整逻辑)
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
            # 无论什么策略，先生成 Y域 (退化) 和 X域 (修复) 的两个基准图
            fake_Y_tensor = self.netG_G(img_tensor) 
            fake_X_tensor = self.netG_F(img_tensor) 

            # =========================================================
            # 💡 [Baseline] 纯像素残差双向打分 (彻底绕开判别器 D_X)
            # =========================================================
            if self.metric_strategy == 'residual':
                # 计算 L1 绝对值距离 (MAE)
                D_res = torch.mean(torch.abs(img_tensor - fake_X_tensor)).item()
                D_deg = torch.mean(torch.abs(img_tensor - fake_Y_tensor)).item()
                
                # 相对距离映射公式：若完美无瑕，像fake_X，D_res接近0，得分接近100
                final_score = (D_deg / (D_deg + D_res + self.epsilon)) * 100.0
                
                raw_metrics = {
                    'S_test': 0, 'S_deg': D_deg, 'S_res': D_res,
                    'S_min': 0, 'S_max': D_deg + D_res, 'Dynamic_Score': final_score,
                    'Used_Ref': False, 'Final_Score': final_score 
                }
                quality_score = max(0.0, min(100.0, final_score))
                return quality_score, 100.0 - quality_score, fake_Y_tensor, fake_X_tensor, raw_metrics

            # =========================================================
            # 💡 以下为经过判别器 D_X 的策略 (变体 A / B / C)
            # =========================================================
            d_out_test = self.netD_X(img_tensor)
            if isinstance(d_out_test, list): d_out_test = d_out_test[-1]
            S_test = self._calculate_artifact_score(d_out_test)

            # 防呆设计：如果用户关掉了双生成器映射，直接返回绝对分
            if not self.use_dynamic_bounds:
                raw_metrics = {
                    'S_test': S_test, 'S_deg': 0, 'S_res': 0, 'S_min': 0, 'S_max': 0, 
                    'Dynamic_Score': S_test, 'Used_Ref': False, 'Final_Score': S_test 
                }
                return S_test, 0.0, fake_Y_tensor, fake_X_tensor, raw_metrics

            # 正常执行双向打分及高级边界钳制策略
            d_out_Y = self.netD_X(fake_Y_tensor)
            if isinstance(d_out_Y, list): d_out_Y = d_out_Y[-1]
            S_deg = self._calculate_artifact_score(d_out_Y)

            d_out_X = self.netD_X(fake_X_tensor)
            if isinstance(d_out_X, list): d_out_X = d_out_X[-1]
            S_res = self._calculate_artifact_score(d_out_X)

            # --- 下方保留你原有的动态边界钳制逻辑 ---
            denominator_dyn = S_res - S_deg
            dynamic_score = 50.0 if abs(denominator_dyn) < self.epsilon else (S_test - S_deg) / denominator_dyn * 100.0

            applied_min = min(S_deg, self.S_deg_max) if self.S_deg_max is not None else S_deg
            applied_max = max(S_res, self.S_res_min) if self.S_res_min is not None else S_res
            used_ref = (applied_min != S_deg) or (applied_max != S_res)

            denominator_ref = applied_max - applied_min
            if abs(denominator_ref) < self.epsilon:
                final_score = 50.0
            else:
                final_score = (S_test - applied_min) / denominator_ref * 100.0

            quality_score = max(0.0, min(100.0, final_score))
            defect_score = 100.0 - quality_score
            
            raw_metrics = {
                'S_test': S_test, 'S_deg': S_deg, 'S_res': S_res, 'S_min': applied_min, 'S_max': applied_max,
                'Dynamic_Score': dynamic_score, 'Used_Ref': used_ref, 'Final_Score': quality_score 
            }

        return quality_score, defect_score, fake_Y_tensor, fake_X_tensor, raw_metrics

    @staticmethod
    def tensor2im(image_tensor, imtype=np.uint8):
        image_tensor = image_tensor.data[0] if len(image_tensor.shape) == 4 else image_tensor.data
        image_numpy = image_tensor.cpu().float().numpy()
        image_numpy = (np.transpose(image_numpy, (1, 2, 0)) + 1) / 2.0 * 255.0
        return np.clip(image_numpy, 0, 255).astype(imtype)