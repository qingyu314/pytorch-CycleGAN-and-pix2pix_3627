import torch

from .base import MetricStrategy, mean_scalar


class MaskedContrastProjectionStrategy(MetricStrategy):
    name = "masked_contrast_projection"
    uses_feature_triplet = True

    def __init__(self, epsilon=1e-8, keep_ratio=0.30):
        super().__init__(epsilon=epsilon)
        self.keep_ratio = keep_ratio

    def score_single(self, d_out):
        return mean_scalar(d_out)

    def evaluate_features(self, d_test, d_deg, d_res):
        reference_direction = d_res - d_deg
        test_direction = d_test - d_deg

        strength = torch.abs(reference_direction)
        threshold = torch.quantile(strength.flatten(), 1.0 - self.keep_ratio)
        mask = strength >= threshold

        ref_vals = reference_direction[mask]
        test_vals = test_direction[mask]
        numerator = torch.sum(test_vals * ref_vals)
        denominator = torch.sum(ref_vals * ref_vals)
        alpha = numerator / (denominator + self.epsilon)
        final_score = torch.clamp(alpha, 0.0, 1.0).item() * 100.0

        raw_metrics = self.base_raw_metrics(
            final_score,
            S_test=numerator.item(),
            S_deg=float(mask.float().mean().item()),
            S_res=denominator.item(),
            S_min=0.0,
            S_max=denominator.item(),
        )
        return final_score, 100.0 - final_score, raw_metrics
