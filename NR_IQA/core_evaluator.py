import numpy as np
import torch

try:
    from metric_strategies import get_metric_strategy
except ImportError:
    from NR_IQA.metric_strategies import get_metric_strategy


class DualGeneratorIQAEngine:
    def __init__(
        self,
        netG_G,
        netG_F,
        netD_X=None,
        metric_strategy="area_weighted",
        use_dynamic_bounds=True,
        epsilon=1e-8,
        device="cuda:0",
        **legacy_kwargs,
    ):
        # 兼容旧脚本里的 netD_B / eval_mode 关键字，不改变 main_iqa.py 的新接口。
        if netD_X is None and "netD_B" in legacy_kwargs:
            netD_X = legacy_kwargs["netD_B"]
        if "eval_mode" in legacy_kwargs and metric_strategy == "area_weighted":
            metric_strategy = legacy_kwargs["eval_mode"]

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        self.netG_G = netG_G.to(self.device).eval()
        self.netG_F = netG_F.to(self.device).eval()
        self.netD_X = netD_X.to(self.device).eval() if netD_X is not None else None

        self.epsilon = epsilon
        self.metric_strategy = metric_strategy
        self.strategy = get_metric_strategy(metric_strategy, epsilon=epsilon)
        self.use_dynamic_bounds = use_dynamic_bounds

        if self.strategy.requires_discriminator and self.netD_X is None:
            raise ValueError(f"metric_strategy={metric_strategy} 需要判别器 netD_X")

        # 保存用于边界钳制的极端阈值。
        self.S_deg_max = None
        self.S_res_min = None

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

    def _calculate_artifact_score(self, d_out):
        """对单张判别器特征矩阵打分。

        main_iqa.py 的参考文件夹扫描仍然调用这个方法，所以保留这个兼容入口。
        三矩阵差分策略会在这里退化为单矩阵均值，真正评估时走 evaluate_features。
        """
        return self.strategy.score_single(d_out)

    def _run_discriminator(self, image_tensor):
        d_out = self.netD_X(image_tensor)
        if isinstance(d_out, list):
            d_out = d_out[-1]
        return d_out

    def _apply_dynamic_bounds(self, s_test, s_deg, s_res):
        denominator_dyn = s_res - s_deg
        if abs(denominator_dyn) < self.epsilon:
            dynamic_score = 50.0
        else:
            dynamic_score = (s_test - s_deg) / denominator_dyn * 100.0

        applied_min = min(s_deg, self.S_deg_max) if self.S_deg_max is not None else s_deg
        applied_max = max(s_res, self.S_res_min) if self.S_res_min is not None else s_res
        used_ref = (applied_min != s_deg) or (applied_max != s_res)

        denominator_ref = applied_max - applied_min
        if abs(denominator_ref) < self.epsilon:
            final_score = 50.0
        else:
            final_score = (s_test - applied_min) / denominator_ref * 100.0

        quality_score = max(0.0, min(100.0, final_score))
        defect_score = 100.0 - quality_score
        raw_metrics = {
            "S_test": s_test,
            "S_deg": s_deg,
            "S_res": s_res,
            "S_min": applied_min,
            "S_max": applied_max,
            "Dynamic_Score": dynamic_score,
            "Used_Ref": used_ref,
            "Final_Score": quality_score,
        }
        return quality_score, defect_score, raw_metrics

    def evaluate_tensor(self, img_tensor: torch.Tensor):
        img_tensor = img_tensor.to(self.device)

        with torch.no_grad():
            fake_Y_tensor = self.netG_G(img_tensor)
            fake_X_tensor = self.netG_F(img_tensor)

            if not self.strategy.requires_discriminator:
                quality_score, defect_score, raw_metrics = self.strategy.evaluate_pixels(
                    img_tensor,
                    fake_Y_tensor,
                    fake_X_tensor,
                )
                return quality_score, defect_score, fake_Y_tensor, fake_X_tensor, raw_metrics

            d_out_test = self._run_discriminator(img_tensor)

            if not self.use_dynamic_bounds and not self.strategy.uses_feature_triplet:
                s_test = self.strategy.score_single(d_out_test)
                raw_metrics = {
                    "S_test": s_test,
                    "S_deg": 0.0,
                    "S_res": 0.0,
                    "S_min": 0.0,
                    "S_max": 0.0,
                    "Dynamic_Score": s_test,
                    "Used_Ref": False,
                    "Final_Score": s_test,
                }
                return s_test, 0.0, fake_Y_tensor, fake_X_tensor, raw_metrics

            d_out_Y = self._run_discriminator(fake_Y_tensor)
            d_out_X = self._run_discriminator(fake_X_tensor)

            if self.strategy.uses_feature_triplet:
                quality_score, defect_score, raw_metrics = self.strategy.evaluate_features(
                    d_out_test,
                    d_out_Y,
                    d_out_X,
                )
                return quality_score, defect_score, fake_Y_tensor, fake_X_tensor, raw_metrics

            s_test = self.strategy.score_single(d_out_test)
            s_deg = self.strategy.score_single(d_out_Y)
            s_res = self.strategy.score_single(d_out_X)
            quality_score, defect_score, raw_metrics = self._apply_dynamic_bounds(s_test, s_deg, s_res)

        return quality_score, defect_score, fake_Y_tensor, fake_X_tensor, raw_metrics

    @staticmethod
    def tensor2im(image_tensor, imtype=np.uint8):
        image_tensor = image_tensor.data[0] if len(image_tensor.shape) == 4 else image_tensor.data
        image_numpy = image_tensor.cpu().float().numpy()
        image_numpy = (np.transpose(image_numpy, (1, 2, 0)) + 1) / 2.0 * 255.0
        return np.clip(image_numpy, 0, 255).astype(imtype)
