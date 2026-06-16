from abc import ABC, abstractmethod

import torch


class MetricStrategy(ABC):
    name = None
    requires_discriminator = True
    uses_feature_triplet = False

    def __init__(self, epsilon=1e-8):
        self.epsilon = epsilon

    def score_single(self, d_out):
        raise NotImplementedError(f"{self.name} does not support single-feature scoring")

    def evaluate_features(self, d_test, d_deg, d_res):
        raise NotImplementedError(f"{self.name} does not support feature-triplet scoring")

    def evaluate_pixels(self, img_tensor, fake_y_tensor, fake_x_tensor):
        raise NotImplementedError(f"{self.name} does not support pixel scoring")

    def clamp_score(self, score):
        return max(0.0, min(100.0, float(score)))

    def base_raw_metrics(self, score, **extra):
        raw_metrics = {
            "S_test": 0.0,
            "S_deg": 0.0,
            "S_res": 0.0,
            "S_min": 0.0,
            "S_max": 0.0,
            "Dynamic_Score": float(score),
            "Used_Ref": False,
            "Final_Score": float(score),
        }
        raw_metrics.update(extra)
        return raw_metrics


def mean_scalar(tensor):
    return torch.mean(tensor).item()
