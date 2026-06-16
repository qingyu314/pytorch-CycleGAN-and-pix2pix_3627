import torch

from .base import MetricStrategy, mean_scalar


class LocalRatioStrategy(MetricStrategy):
    name = "local_ratio"
    uses_feature_triplet = True

    def __init__(self, epsilon=1e-8, keep_ratio=0.30, pooling="mean"):
        super().__init__(epsilon=epsilon)
        self.keep_ratio = keep_ratio
        self.pooling = pooling

    def score_single(self, d_out):
        return mean_scalar(d_out)

    def evaluate_features(self, d_test, d_deg, d_res):
        reference_direction = d_res - d_deg
        test_direction = d_test - d_deg

        direction_sign = torch.sign(reference_direction)
        reference_strength = torch.abs(reference_direction)
        aligned_test = test_direction * direction_sign
        ratio_map = torch.clamp(aligned_test / (reference_strength + self.epsilon), 0.0, 1.0)

        threshold = torch.quantile(reference_strength.flatten(), 1.0 - self.keep_ratio)
        mask = reference_strength >= threshold
        valid_ratios = ratio_map[mask]

        if valid_ratios.numel() == 0:
            final_score = 50.0
        elif self.pooling == "median":
            final_score = torch.median(valid_ratios).item() * 100.0
        else:
            final_score = torch.mean(valid_ratios).item() * 100.0

        raw_metrics = self.base_raw_metrics(
            final_score,
            S_test=mean_scalar(ratio_map),
            S_deg=float(mask.float().mean().item()),
            S_res=mean_scalar(reference_strength),
            S_min=0.0,
            S_max=1.0,
        )
        return final_score, 100.0 - final_score, raw_metrics
