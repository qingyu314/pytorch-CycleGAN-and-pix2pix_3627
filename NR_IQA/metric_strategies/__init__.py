from .area_only import AreaOnlyStrategy
from .area_weighted import AreaWeightedStrategy
from .contrast_projection import ContrastProjectionStrategy
from .global_mean import GlobalMeanStrategy
from .local_ratio import LocalRatioStrategy
from .masked_contrast_projection import MaskedContrastProjectionStrategy
from .residual import ResidualStrategy
from .weighted_projection import WeightedProjectionStrategy


STRATEGY_REGISTRY = {
    ResidualStrategy.name: ResidualStrategy,
    GlobalMeanStrategy.name: GlobalMeanStrategy,
    AreaOnlyStrategy.name: AreaOnlyStrategy,
    AreaWeightedStrategy.name: AreaWeightedStrategy,
    ContrastProjectionStrategy.name: ContrastProjectionStrategy,
    MaskedContrastProjectionStrategy.name: MaskedContrastProjectionStrategy,
    WeightedProjectionStrategy.name: WeightedProjectionStrategy,
    LocalRatioStrategy.name: LocalRatioStrategy,
}


AVAILABLE_STRATEGIES = tuple(STRATEGY_REGISTRY.keys())


def get_metric_strategy(name, epsilon=1e-8):
    if name not in STRATEGY_REGISTRY:
        valid = ", ".join(AVAILABLE_STRATEGIES)
        raise ValueError(f"未知的 metric_strategy: {name}. 可选值: {valid}")
    return STRATEGY_REGISTRY[name](epsilon=epsilon)
