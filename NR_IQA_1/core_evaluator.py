# NR_IQA/core_evaluator.py
import torch
import torch.nn.functional as F
import numpy as np

class DualGeneratorIQAEngine:
    def __init__(self, netG_A, netG_B, netD_B, eval_mode='bottom_k', epsilon=1e-8, device='cuda:0'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        self.netG_A = netG_A.to(self.device).eval()
        self.netG_B = netG_B.to(self.device).eval()
        self.netD_B = netD_B.to(self.device).eval()

        self.epsilon = epsilon 
        self.eval_mode = eval_mode # 💡 记录评估策略
        self.S_ref = 0.0 

    def set_reference_score(self, ref_tensor: torch.Tensor):
        ref_tensor = ref_tensor.to(self.device)
        with torch.no_grad():
            scores = self._get_feature_scores(
                self.netD_B, 
                anchor_img=ref_tensor, 
                img_list=[ref_tensor], 
                anchor_mode='bottom', 
                k_ratio=0.50
            )
            self.S_ref = scores[0] + 0.05
        return self.S_ref

    def _get_feature_scores(self, netD, anchor_img, img_list, anchor_mode='bottom', k_ratio=0.30):
        """动态特征提取器：根据模式选择全局均值或局部锚定"""
        if netD is None:
            return [0.5] * len(img_list)
            
        # 💡 模式一：针对散斑噪声的全局均值 (Global Mean)
        if self.eval_mode == 'global_mean':
            scores = []
            for img in img_list:
                d_out = netD(img)
                if isinstance(d_out, list): d_out = d_out[-1]
                scores.append(torch.mean(d_out).item())
            return scores

        # 💡 模式二：针对局部伪影的靶向锚定 (Bottom-K Spatially Anchored)
        d_out_anchor = netD(anchor_img)
        if isinstance(d_out_anchor, list): d_out_anchor = d_out_anchor[-1]
            
        d_anchor_flat = d_out_anchor.view(-1)
        k = max(1, int(d_anchor_flat.size(0) * k_ratio))
        
        if anchor_mode == 'bottom':
            _, indices = torch.topk(d_anchor_flat, k, largest=False)
        else:
            _, indices = torch.topk(d_anchor_flat, k, largest=True)
            
        scores = []
        for img in img_list:
            d_out = netD(img)
            if isinstance(d_out, list): d_out = d_out[-1]
            d_flat = d_out.view(-1)
            anchored_vals = torch.gather(d_flat, 0, indices)
            scores.append(torch.mean(anchored_vals).item())
            
        return scores

    def evaluate_tensor(self, img_tensor: torch.Tensor):
        img_tensor = img_tensor.to(self.device)

        with torch.no_grad():
            fake_B_tensor = self.netG_A(img_tensor) 
            fake_A_tensor = self.netG_B(img_tensor) 

            # 调用动态特征提取器
            scores = self._get_feature_scores(
                self.netD_B, 
                anchor_img=fake_B_tensor, 
                img_list=[img_tensor, fake_B_tensor, fake_A_tensor],
                anchor_mode='bottom', 
                k_ratio=0.30
            )
            
            S_test = scores[0] 
            S_deg = scores[1]  
            S_res = scores[2]  

            denominator_dyn = S_res - S_deg
            if abs(denominator_dyn) < self.epsilon:
                dynamic_score = 50.0
            else:
                dynamic_score = (S_test - S_deg) / denominator_dyn * 100.0

            if dynamic_score >= 35.0:
                final_score = dynamic_score
                applied_min = S_deg
                used_ref = False
            else:
                applied_min = min(S_deg, self.S_ref)
                denominator_ref = S_res - applied_min
                if abs(denominator_ref) < self.epsilon:
                    final_score = 50.0
                else:
                    final_score = (S_test - applied_min) / denominator_ref * 100.0
                used_ref = True

            quality_score = max(0.0, min(100.0, final_score))
            defect_score = 100.0 - quality_score
            
            raw_metrics = {
                'S_test': S_test,
                'S_deg': S_deg,
                'S_res': S_res,
                'S_min': applied_min,
                'Dynamic_Score': dynamic_score,
                'Used_Ref': used_ref,
                'Final_Score': quality_score 
            }

        return quality_score, defect_score, fake_B_tensor, fake_A_tensor, raw_metrics
        
    @staticmethod
    def tensor2im(image_tensor, imtype=np.uint8):
        image_tensor = image_tensor.data[0] if len(image_tensor.shape) == 4 else image_tensor.data
        image_numpy = image_tensor.cpu().float().numpy()
        image_numpy = (np.transpose(image_numpy, (1, 2, 0)) + 1) / 2.0 * 255.0
        return np.clip(image_numpy, 0, 255).astype(imtype)