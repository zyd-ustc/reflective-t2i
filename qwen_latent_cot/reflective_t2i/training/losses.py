"""Task-agnostic delta-weighted Window-Bridge Velocity MSE loss."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F


def _align_valid_mask(valid: torch.Tensor | None, ref: torch.Tensor) -> torch.Tensor:
    if valid is None:
        return torch.ones((ref.shape[0], 1, *ref.shape[2:]), device=ref.device, dtype=torch.float32)
    mask = valid.to(device=ref.device, dtype=torch.float32)
    if mask.ndim == 3:
        mask = mask.unsqueeze(1)
    if mask.shape[-2:] != ref.shape[-2:]:
        mask = F.adaptive_avg_pool2d(mask, ref.shape[-2:])
    return mask.clamp(0.0, 1.0)


def delta_weighted_velocity_mse(
    predicted_v: torch.Tensor,
    target_v: torch.Tensor,
    target_clean: torch.Tensor,
    source_clean: torch.Tensor,
    valid: torch.Tensor | None = None,
    *,
    delta_lambda: float = 1.5,
    max_weight: float = 3.0,
    eps: float = 1e-4,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Spatially weighted velocity MSE driven purely by continuous ||T - S||_2 (task-agnostic, mask-free)."""
    mask = _align_valid_mask(valid, predicted_v)
    with torch.no_grad():
        delta_mag = (target_clean.float() - source_clean.float()).square().mean(dim=1, keepdim=True).sqrt()
        mean_delta = (delta_mag * mask).sum(dim=(1, 2, 3), keepdim=True) / mask.sum(dim=(1, 2, 3), keepdim=True).clamp_min(1.0)
        has_edit = (mean_delta > eps).to(dtype=delta_mag.dtype)
        rel_mag = (delta_mag / (mean_delta + eps)).clamp(0.0, float(max_weight))
        eff_weight = (1.0 + float(delta_lambda) * has_edit * rel_mag) * mask

    sq = (predicted_v.float() - target_v.float()).square().mean(dim=1, keepdim=True)
    per_sample = (sq * eff_weight).sum(dim=(1, 2, 3)) / eff_weight.sum(dim=(1, 2, 3)).clamp_min(1.0)
    loss = per_sample.mean()
    with torch.no_grad():
        w_ratio = float((eff_weight.sum() / mask.sum().clamp_min(1.0)).item())
        per_sample_list = [float(x) for x in per_sample.detach().cpu().tolist()]
    return loss, {"edit_weight_ratio": w_ratio, "per_sample_vel_loss": per_sample_list}


@dataclass
class LossConfig:
    delta_weight_lambda: float = 1.5
    delta_weight_max: float = 3.0


class ReflectiveCorrectionLoss:
    """Canonical delta-weighted velocity MSE over the early-window Flow Bridge."""

    def __init__(self, config: LossConfig | None = None):
        self.config = config or LossConfig()

    def __call__(
        self,
        predicted_v: torch.Tensor,
        target_v: torch.Tensor,
        *,
        target_clean: torch.Tensor,
        source_clean: torch.Tensor,
        valid: torch.Tensor | None = None,
        vel_loss_scale: float | torch.Tensor = 1.0,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        scale_t = torch.as_tensor(vel_loss_scale, device=predicted_v.device, dtype=torch.float32)
        if scale_t.ndim == 1:
            scale_t = scale_t.view(-1, *([1] * (predicted_v.ndim - 1)))
        vel_loss, v_stats = delta_weighted_velocity_mse(
            predicted_v.float() * scale_t,
            target_v.float() * scale_t,
            target_clean,
            source_clean,
            valid,
            delta_lambda=self.config.delta_weight_lambda,
            max_weight=self.config.delta_weight_max,
        )
        return vel_loss, {"loss_vel": float(vel_loss.detach().item()), **v_stats}
