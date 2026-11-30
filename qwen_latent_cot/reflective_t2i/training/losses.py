"""Task-agnostic Window-Bridge Velocity MSE + Noise-Free Spatial Gradient L1 loss."""

from __future__ import annotations

from dataclasses import dataclass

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
    delta_lambda: float = 1.0,
    max_weight: float = 3.0,
    eps: float = 1e-4,
) -> tuple[torch.Tensor, dict[str, float]]:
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
    return loss, {"edit_weight_ratio": w_ratio}


def spatial_gradient_l1_loss(
    implied_clean: torch.Tensor,
    target_clean: torch.Tensor,
    valid: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """L1 first-order spatial gradient matching on noise-free implied clean target.

    Directly penalizes MMSE low-pass blur, variance collapse, ghosting double-edges, and
    row/column striping anisotropy uniformly across all edit types.
    """
    mask = _align_valid_mask(valid, implied_clean)
    pred = implied_clean.float()
    tar = target_clean.float()

    dx_pred = pred[..., :, 1:] - pred[..., :, :-1]
    dx_true = tar[..., :, 1:] - tar[..., :, :-1]
    mx = mask[..., :, 1:] * mask[..., :, :-1]

    dy_pred = pred[..., 1:, :] - pred[..., :-1, :]
    dy_true = tar[..., 1:, :] - tar[..., :-1, :]
    my = mask[..., 1:, :] * mask[..., :-1, :]

    lx = ((dx_pred - dx_true).abs().mean(dim=1, keepdim=True) * mx).sum(dim=(1, 2, 3)) / mx.sum(dim=(1, 2, 3)).clamp_min(1.0)
    ly = ((dy_pred - dy_true).abs().mean(dim=1, keepdim=True) * my).sum(dim=(1, 2, 3)) / my.sum(dim=(1, 2, 3)).clamp_min(1.0)
    loss = 0.5 * (lx + ly).mean()

    with torch.no_grad():
        pred_g = 0.5 * (
            (dx_pred.abs().mean(dim=1, keepdim=True) * mx).sum() / mx.sum().clamp_min(1.0)
            + (dy_pred.abs().mean(dim=1, keepdim=True) * my).sum() / my.sum().clamp_min(1.0)
        )
        true_g = 0.5 * (
            (dx_true.abs().mean(dim=1, keepdim=True) * mx).sum() / mx.sum().clamp_min(1.0)
            + (dy_true.abs().mean(dim=1, keepdim=True) * my).sum() / my.sum().clamp_min(1.0)
        )
        grad_ratio = float((pred_g / true_g.clamp_min(1e-6)).item())
    return loss, {"loss_grad": float(loss.detach().item()), "pred_grad_ratio": grad_ratio}


@dataclass
class LossConfig:
    mode: str = "vel_mse_plus_grad_l1"
    delta_weight_lambda: float = 1.0
    delta_weight_max: float = 3.0
    grad_l1_lambda: float = 0.25


class ReflectiveCorrectionLoss:
    """Unified task-agnostic window-bridge loss: delta-weighted velocity MSE + spatial-gradient L1."""

    def __init__(self, config: LossConfig | None = None):
        self.config = config or LossConfig()

    def __call__(
        self,
        predicted_v: torch.Tensor,
        target_v: torch.Tensor,
        *,
        state: torch.Tensor,
        progress: float,
        stop_progress: float,
        eps: torch.Tensor,
        target_clean: torch.Tensor,
        source_clean: torch.Tensor,
        valid: torch.Tensor | None = None,
        vel_loss_scale: float = 1.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        scale_f = float(vel_loss_scale)
        vel_loss, v_stats = delta_weighted_velocity_mse(
            predicted_v * scale_f,
            target_v * scale_f,
            target_clean,
            source_clean,
            valid,
            delta_lambda=self.config.delta_weight_lambda,
            max_weight=self.config.delta_weight_max,
        )
        metrics: dict[str, float] = {"loss_vel": float(vel_loss.detach().item()), **v_stats}
        if self.config.mode == "vel_mse" or float(self.config.grad_l1_lambda) <= 0.0:
            return vel_loss, metrics

        # Exact noise-free implied clean target at window exit:
        # b_stop_pred = state + (p_stop - tau) * v_pred = p_stop * T_implied + (1 - p_stop) * eps
        b_stop_pred = state.float() + (float(stop_progress) - float(progress)) * predicted_v.float()
        implied_clean = (b_stop_pred - (1.0 - float(stop_progress)) * eps.float()) / float(stop_progress)
        g_loss, g_stats = spatial_gradient_l1_loss(implied_clean, target_clean, valid)
        total = vel_loss + float(self.config.grad_l1_lambda) * g_loss
        metrics.update(g_stats)
        return total, metrics
