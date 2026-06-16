import torch

from .base import MetricStrategy, mean_scalar


class ContrastProjectionStrategy(MetricStrategy):
    name = "contrast_projection"
    uses_feature_triplet = True

    def score_single(self, d_out):
        return mean_scalar(d_out)

    def evaluate_features(self, d_test, d_deg, d_res):
        reference_direction = d_res - d_deg
        test_direction = d_test - d_deg

        numerator = torch.sum(test_direction * reference_direction)
        denominator = torch.sum(reference_direction * reference_direction)
        alpha = numerator / (denominator + self.epsilon)
        final_score = torch.clamp(alpha, 0.0, 1.0).item() * 100.0

        raw_metrics = self.base_raw_metrics(
            final_score,
            S_test=numerator.item(),
            S_deg=0.0,
            S_res=denominator.item(),
            S_min=0.0,
            S_max=denominator.item(),
        )
        return final_score, 100.0 - final_score, raw_metrics
