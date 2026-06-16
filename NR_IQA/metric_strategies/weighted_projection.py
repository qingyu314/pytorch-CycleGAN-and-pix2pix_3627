import torch

from .base import MetricStrategy, mean_scalar


class WeightedProjectionStrategy(MetricStrategy):
    name = "weighted_projection"
    uses_feature_triplet = True

    def __init__(self, epsilon=1e-8, gamma=1.0):
        super().__init__(epsilon=epsilon)
        self.gamma = gamma

    def score_single(self, d_out):
        return mean_scalar(d_out)

    def evaluate_features(self, d_test, d_deg, d_res):
        reference_direction = d_res - d_deg
        test_direction = d_test - d_deg

        weights = torch.abs(reference_direction).pow(self.gamma)
        numerator = torch.sum(weights * test_direction * reference_direction)
        denominator = torch.sum(weights * reference_direction * reference_direction)
        alpha = numerator / (denominator + self.epsilon)
        final_score = torch.clamp(alpha, 0.0, 1.0).item() * 100.0

        raw_metrics = self.base_raw_metrics(
            final_score,
            S_test=numerator.item(),
            S_deg=mean_scalar(weights),
            S_res=denominator.item(),
            S_min=0.0,
            S_max=denominator.item(),
        )
        return final_score, 100.0 - final_score, raw_metrics
