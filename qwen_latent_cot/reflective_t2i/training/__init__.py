"""Model-agnostic Window-Bounded Flow Bridge losses, re-anchored SOAR rollout, dataset, and loop."""

from .losses import (
    LossConfig,
    ReflectiveCorrectionLoss,
    delta_weighted_velocity_mse,
    spatial_gradient_l1_loss,
)
from .rollout import BridgeStepSample, RolloutConfig, build_training_batch_step

__all__ = [
    "BridgeStepSample",
    "LossConfig",
    "ReflectiveCorrectionLoss",
    "RolloutConfig",
    "build_training_batch_step",
    "delta_weighted_velocity_mse",
    "spatial_gradient_l1_loss",
]
