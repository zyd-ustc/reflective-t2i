"""Unified Linear Flow Matching geometry over normalized denoising progress p in [0, 1].

Convention across reflective_t2i_v1:
  - p = 0.0 : pure noise manifold (z_0 = noise_scale * eps)
  - p = 1.0 : clean data/latent manifold (z_1 = x_0)
  - z_p = p * x_0 + (1 - p) * eps_scaled
  - v_to_clean = dz_p / dp = x_0 - eps_scaled = (x_0 - z_p) / (1 - p)

Supported native generator prediction parameterizations:
  - "clean_x"    : network directly predicts x_0 (SenseNova-U1.5 fm_head)
  - "v_to_clean" : network predicts v = x_0 - eps (Z-Image S3-DiT)
  - "v_to_noise" : network predicts v = eps - x_0 (Diffusers SD3.5 / FLUX FlowMatch)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .contracts import PredictionType


def _expand_p(p: float | torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    t = torch.as_tensor(p, device=ref.device, dtype=torch.float32)
    if t.ndim == 0:
        t = t.expand(ref.shape[0])
    while t.ndim < ref.ndim:
        t = t.unsqueeze(-1)
    return t


@dataclass(frozen=True)
class LinearFlowGeometry:
    """Exact algebraic conversions between z_p, x_0, eps, and native model predictions."""

    prediction_type: PredictionType = "v_to_clean"
    noise_scale: float = 1.0
    t_eps: float = 0.05

    def __post_init__(self) -> None:
        if self.prediction_type not in ("clean_x", "v_to_clean", "v_to_noise"):
            raise ValueError(f"Unsupported prediction_type: {self.prediction_type}")
        if self.noise_scale <= 0.0:
            raise ValueError(f"noise_scale must be positive, got {self.noise_scale}")
        if not 0.0 < self.t_eps < 0.5:
            raise ValueError(f"t_eps must lie in (0, 0.5), got {self.t_eps}")

    def sample_noise(
        self,
        shape: tuple[int, ...],
        *,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        gen_device = generator.device if generator is not None else device
        eps = torch.randn(shape, device=gen_device, dtype=torch.float32, generator=generator)
        return (eps * float(self.noise_scale)).to(device=device, dtype=dtype)

    def interpolate(
        self,
        x_clean: torch.Tensor,
        eps_scaled: torch.Tensor,
        p: float | torch.Tensor,
    ) -> torch.Tensor:
        """Forward noisy state z_p = p * x_clean + (1 - p) * eps_scaled."""
        pt = _expand_p(p, x_clean)
        return pt * x_clean.float() + (1.0 - pt) * eps_scaled.float()

    def to_clean(
        self,
        z: torch.Tensor,
        p: float | torch.Tensor,
        native_pred: torch.Tensor,
    ) -> torch.Tensor:
        """Convert any native prediction (clean_x / v_to_clean / v_to_noise) to clean x_0."""
        zf = z.float()
        pf = native_pred.float()
        pt = _expand_p(p, zf)
        if self.prediction_type == "clean_x":
            return pf
        if self.prediction_type == "v_to_clean":
            return zf + (1.0 - pt) * pf
        # v_to_noise: v = eps - x_0 => z_p - (1 - p) * v = x_0
        return zf - (1.0 - pt) * pf

    def to_v_clean(
        self,
        z: torch.Tensor,
        p: float | torch.Tensor,
        native_pred: torch.Tensor,
    ) -> torch.Tensor:
        """Convert any native prediction to v_to_clean = dz_p / dp = x_0 - eps_scaled."""
        zf = z.float()
        pf = native_pred.float()
        if self.prediction_type == "v_to_clean":
            return pf
        if self.prediction_type == "v_to_noise":
            return -pf
        pt = _expand_p(p, zf)
        denom = (1.0 - pt).clamp_min(self.t_eps)
        return (pf - zf) / denom

    def from_clean_to_v_clean(
        self,
        z: torch.Tensor,
        p: float | torch.Tensor,
        x_clean: torch.Tensor,
    ) -> torch.Tensor:
        """Convert clean estimate x_0 to flow velocity v_to_clean = (x_0 - z_p) / max(1 - p, t_eps)."""
        pt = _expand_p(p, z)
        denom = (1.0 - pt).clamp_min(self.t_eps)
        return (x_clean.float() - z.float()) / denom

    def extract_eps_anchor(
        self,
        z: torch.Tensor,
        p: float | torch.Tensor,
        x_clean: torch.Tensor,
    ) -> torch.Tensor:
        """Invert z_p = p * x_clean + (1 - p) * eps_anchor for eps_anchor."""
        pt = _expand_p(p, z)
        denom = (1.0 - pt).clamp_min(self.t_eps)
        return (z.float() - pt * x_clean.float()) / denom

    def to_eps(
        self,
        z: torch.Tensor,
        p: float | torch.Tensor,
        native_pred: torch.Tensor,
    ) -> torch.Tensor:
        """Extract scaled noise estimate eps_scaled directly from native prediction."""
        zf = z.float()
        pf = native_pred.float()
        pt = _expand_p(p, zf)
        if self.prediction_type == "v_to_clean":
            return zf - pt * pf
        if self.prediction_type == "v_to_noise":
            return zf + pt * pf
        return self.extract_eps_anchor(zf, pt, pf)

    def compose_state(
        self,
        x_clean: torch.Tensor,
        eps_anchor: torch.Tensor,
        p_out: float | torch.Tensor,
        *,
        eta: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Project clean estimate onto native noisy manifold at p_out with optional CPS noise refresh."""
        eta_f = float(eta)
        if not 0.0 <= eta_f <= 1.0:
            raise ValueError(f"eta must lie in [0, 1], got {eta}")
        eps_eff = eps_anchor.float()
        if eta_f > 0.0:
            xi = self.sample_noise(
                tuple(eps_eff.shape),
                device=eps_eff.device,
                dtype=torch.float32,
                generator=generator,
            )
            eps_eff = math.sqrt(max(0.0, 1.0 - eta_f * eta_f)) * eps_eff + eta_f * xi
        return self.interpolate(x_clean, eps_eff, p_out)

    def cps_step(
        self,
        z_curr: torch.Tensor,
        p_curr: float | torch.Tensor,
        p_next: float | torch.Tensor,
        x_pred: torch.Tensor,
        *,
        eta: float = 0.5,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Coefficients-preserving sampling step advancing p_curr -> p_next."""
        eps_est = self.extract_eps_anchor(z_curr, p_curr, x_pred)
        sin_term = math.sin(max(0.0, min(1.0, float(eta))) * math.pi * 0.5)
        return self.compose_state(x_pred, eps_est, p_next, eta=sin_term, generator=generator)

    def manifold_preserving_rewind(
        self,
        z_p0: torch.Tensor,
        p0: float,
        p_rewind: float,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Rewind z_{p0} back to p_rewind < p0 while preserving exact native marginal variance."""
        p0_f, pre_f = float(p0), float(p_rewind)
        if not 0.0 < pre_f < p0_f < 1.0:
            raise ValueError(f"Expected 0 < p_rewind ({pre_f}) < p0 ({p0_f}) < 1")
        alpha = pre_f / p0_f
        old_noise = alpha * (1.0 - p0_f)
        beta = math.sqrt(max(0.0, (1.0 - pre_f) ** 2 - old_noise ** 2))
        xi = self.sample_noise(
            tuple(z_p0.shape),
            device=z_p0.device,
            dtype=torch.float32,
            generator=generator,
        )
        return alpha * z_p0.float() + beta * xi

    @staticmethod
    def calibrate_channel_std(
        x: torch.Tensor,
        target_std: torch.Tensor | list[float] | tuple[float, ...],
        *,
        min_scale: float = 1.0,
        max_scale: float = 1.8,
        eps: float = 1e-6,
    ) -> tuple[torch.Tensor, float]:
        """Upward-only per-channel spatial variance calibration against a native channel-std prior."""
        xf = x.float()
        if xf.ndim < 3:
            raise ValueError(f"Expected tensor with spatial dims (ndim >= 3), got shape {tuple(xf.shape)}")
        ref = torch.as_tensor(target_std, device=xf.device, dtype=torch.float32)
        if ref.ndim == 0:
            ref = ref.view(1, 1, *([1] * (xf.ndim - 2)))
        elif ref.ndim == 1:
            if ref.numel() != xf.shape[1]:
                raise ValueError(f"target_std length ({ref.numel()}) != channel count ({xf.shape[1]})")
            ref = ref.view(1, -1, *([1] * (xf.ndim - 2)))
        spatial_dims = tuple(range(2, xf.ndim))
        mu = xf.mean(dim=spatial_dims, keepdim=True)
        std = xf.std(dim=spatial_dims, keepdim=True)
        ratio = float((std / ref.clamp_min(eps)).mean().item())
        scale = (ref / (std + eps)).clamp(min=float(min_scale), max=float(max_scale))
        return ((xf - mu) * scale + mu).to(dtype=x.dtype), ratio

    @staticmethod
    def trust_region_clip(
        delta: torch.Tensor,
        reference: torch.Tensor,
        rho: float,
        *,
        eps: float = 1e-8,
    ) -> torch.Tensor:
        """CorrFlow-style per-sample RMS trust-region clamping on edit displacement delta."""
        rho_f = float(rho)
        if rho_f <= 0.0:
            return delta
        df = delta.float()
        rf = reference.float()
        dims = tuple(range(1, df.ndim))
        d_rms = df.square().mean(dim=dims, keepdim=True).sqrt()
        r_rms = rf.square().mean(dim=dims, keepdim=True).sqrt()
        scale = (rho_f * r_rms / (d_rms + eps)).clamp(max=1.0)
        return (df * scale).to(dtype=delta.dtype)

    @staticmethod
    def spatial_diff_mask(
        x_edited: torch.Tensor,
        x_ref: torch.Tensor,
        *,
        kernel_size: int = 5,
        gain: float = 1.6,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        """Self-guided smooth spatial mask M in [0, 1]^(B,1,H,W) highlighting edited regions."""
        diff = (x_edited.float() - x_ref.float()).square().mean(dim=1, keepdim=True).sqrt()
        k = max(1, int(kernel_size) | 1)
        if k > 1 and diff.ndim == 4 and min(diff.shape[-2], diff.shape[-1]) >= k:
            pad = k // 2
            for _ in range(2):
                diff = torch.nn.functional.avg_pool2d(
                    torch.nn.functional.pad(diff, (pad, pad, pad, pad), mode="replicate"),
                    kernel_size=k,
                    stride=1,
                )
        spatial_dims = tuple(range(2, diff.ndim))
        ref_scale = x_ref.float().std(dim=tuple(range(1, x_ref.ndim)), keepdim=True).clamp_min(0.25)
        mean_diff = diff.mean(dim=spatial_dims, keepdim=True)
        denom = torch.maximum(mean_diff * 2.0, ref_scale * 0.45).clamp_min(eps)
        return (float(gain) * diff / denom).clamp(0.0, 1.0)

    @staticmethod
    def calibrate_self_referenced_std(
        x_edited: torch.Tensor,
        x_ref: torch.Tensor,
        mask: torch.Tensor | None = None,
        *,
        min_scale: float = 1.0,
        max_scale: float = 1.45,
        eps: float = 1e-6,
    ) -> tuple[torch.Tensor, float]:
        """Restore collapsed spatial std against the same image's own native reference `x_ref`."""
        xe = x_edited.float()
        xr = x_ref.float()
        spatial_dims = tuple(range(2, xe.ndim))
        mu_e = xe.mean(dim=spatial_dims, keepdim=True)
        std_e = xe.std(dim=spatial_dims, keepdim=True)
        std_r = xr.std(dim=spatial_dims, keepdim=True)
        ratio = float((std_e / std_r.clamp_min(eps)).mean().item())
        scale = (std_r / (std_e + eps)).clamp(min=float(min_scale), max=float(max_scale))
        x_cal = (xe - mu_e) * scale + mu_e
        if mask is not None:
            m = mask.to(device=xe.device, dtype=torch.float32)
            x_cal = m * x_cal + (1.0 - m) * xe
        return x_cal.to(dtype=x_edited.dtype), ratio

    @staticmethod
    def variance_preserving_noise_blend(
        eps_anchor: torch.Tensor,
        eps_fresh: torch.Tensor,
        mask: torch.Tensor,
        *,
        eps: float = 1e-8,
    ) -> torch.Tensor:
        """Blend anchor background noise and fresh edit-region noise with exact unit-scale variance."""
        m = mask.to(device=eps_anchor.device, dtype=torch.float32).clamp(0.0, 1.0)
        w_anc = 1.0 - m
        w_fr = m
        norm = (w_anc.square() + w_fr.square()).clamp_min(eps).sqrt()
        return (w_anc * eps_anchor.float() + w_fr * eps_fresh.float()) / norm
