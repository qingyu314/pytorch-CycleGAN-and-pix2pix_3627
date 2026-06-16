from .area_utils import extract_valid_artifact_values
from .base import MetricStrategy


class AreaOnlyStrategy(MetricStrategy):
    name = "area_only"

    def __init__(self, epsilon=1e-8, min_area=5):
        super().__init__(epsilon=epsilon)
        self.min_area = min_area

    def score_single(self, d_out):
        valid_vals, total_count = extract_valid_artifact_values(d_out, min_area=self.min_area)
        valid_count = valid_vals.size(0)
        if valid_count == 0:
            return 0.0
        area_ratio = valid_count / total_count
        return -area_ratio
