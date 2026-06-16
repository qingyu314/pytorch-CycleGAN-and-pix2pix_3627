from .base import MetricStrategy, mean_scalar


class GlobalMeanStrategy(MetricStrategy):
    name = "global_mean"

    def score_single(self, d_out):
        return mean_scalar(d_out)
