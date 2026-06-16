import torch

from .base import MetricStrategy


class ResidualStrategy(MetricStrategy):
    name = "residual"
    requires_discriminator = False

    def evaluate_pixels(self, img_tensor, fake_y_tensor, fake_x_tensor):
        d_res = torch.mean(torch.abs(img_tensor - fake_x_tensor)).item()
        d_deg = torch.mean(torch.abs(img_tensor - fake_y_tensor)).item()
        final_score = d_deg / (d_deg + d_res + self.epsilon) * 100.0
        quality_score = self.clamp_score(final_score)
        raw_metrics = self.base_raw_metrics(
            quality_score,
            S_test=0.0,
            S_deg=d_deg,
            S_res=d_res,
            S_min=0.0,
            S_max=d_deg + d_res,
            Dynamic_Score=final_score,
            Final_Score=quality_score,
        )
        return quality_score, 100.0 - quality_score, raw_metrics
