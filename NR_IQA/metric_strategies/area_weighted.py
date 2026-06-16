import torch

from .area_utils import extract_valid_artifact_values
from .base import MetricStrategy


class AreaWeightedStrategy(MetricStrategy):
    name = "area_weighted"

    def __init__(self, epsilon=1e-8, min_area=5, alpha=0.5, lambda_weight=1.0):
        super().__init__(epsilon=epsilon)
        self.min_area = min_area
        self.alpha = alpha
        self.lambda_weight = lambda_weight

    def score_single(self, d_out):
        valid_vals, total_count = extract_valid_artifact_values(d_out, min_area=self.min_area)
        valid_count = valid_vals.size(0)
        if valid_count == 0:
            return 0.0

        area_ratio = valid_count / total_count
        values_abs = torch.abs(valid_vals)
        values_sorted, _ = torch.sort(values_abs, descending=True)

        ranks = torch.arange(1, valid_count + 1, device=d_out.device).float()
        weights = torch.pow(ranks / total_count, -self.alpha)
        integral_term = torch.sum((values_sorted / total_count) * weights)
        artifact_score = area_ratio + self.lambda_weight * integral_term.item()
        return -artifact_score
