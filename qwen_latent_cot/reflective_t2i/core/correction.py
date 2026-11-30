"""Window-Bounded Flow Bridge transition with optional shallow rewind and asymmetric restart projection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from .contracts import ConditionBundle, LatentState, TransitionResult


RestartSource = Literal["native_tail", "exit_clean"]


@dataclass
class TransitionConfig:
    read_progress: float = 0.36
    stop_progress: float = 0.60
    edit_cfg_scale: float = 1.0
    trust_region_rho: float = 0.65
    num_rollout_steps: int = 8
    rewind_progress: float | None = None
    restart_progress: float | None = None
    restart_source: RestartSource = "native_tail"
    restart_target_std: tuple[float, ...] | None = None
    restart_adain_max_scale: float = 1.8
    native_guidance_scale: float = 4.0
    native_cfg_interval: tuple[float, float] = (0.0, 0.80)


class IsochronicTransitionV2:
    """Window-bounded semantic transport with optional shallow rewind and training-free restart projection.

    1. Optional manifold-preserving shallow rewind (`p0 -> rewind_progress`) loosens geometric lock-in
       for large structural edits (e.g., object relocation) without leaving the native noisy manifold.
    2. Window bridge rollout (`p_start -> stop_progress`) transports semantics via the learned corrector.
    3. Optional asymmetric restart projection extracts the clean semantic draft (`native_tail` or
       `exit_clean`), restores collapsed per-channel spatial variance against a fixed image-agnostic
       native channel-std prior, and re-injects fresh isotropic noise at `restart_progress` so the
       frozen base T2I generator projects the edited layout back onto the sharp photorealistic manifold.
    """

    def __init__(self, config: TransitionConfig | None = None):
        self.config = config or TransitionConfig()

    def _rollout_grid(
        self,
        generator_adapter,
        p0: float,
        p_stop: float,
    ) -> list[float]:
        grid = generator_adapter.progress_grid()
        interior = [float(p) for p in grid if p0 + 1e-6 < float(p) < p_stop - 1e-6]
        if interior:
            return [p0] + interior + [p_stop]
        steps = max(1, int(self.config.num_rollout_steps))
        return [p0 + (p_stop - p0) * i / steps for i in range(steps + 1)]

    @torch.no_grad()
    def _guided_v(
        self,
        generator_adapter,
        z: torch.Tensor,
        p: float,
        edit_cond: ConditionBundle,
        null_cond: ConditionBundle,
    ) -> torch.Tensor:
        v_cond = generator_adapter.predict_v_clean(z, p, edit_cond, use_corrector=True)
        scale = float(self.config.edit_cfg_scale)
        if scale <= 1.0 + 1e-6:
            return v_cond
        v_null = generator_adapter.predict_v_clean(z, p, null_cond, use_corrector=True)
        delta = v_cond.float() - v_null.float()
        rho = float(self.config.trust_region_rho)
        if rho > 0.0:
            delta = generator_adapter.geometry.trust_region_clip(delta, v_null, rho)
        return v_null.float() + scale * delta

    @torch.no_grad()
    def apply(
        self,
        generator_adapter,
        state: LatentState,
        edit_cond: ConditionBundle,
        original_cond: ConditionBundle | None = None,
        null_cond: ConditionBundle | None = None,
        *,
        cached_native_clean: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
        native_guidance_scale: float | None = None,
        native_cfg_interval: tuple[float, float] | None = None,
    ) -> TransitionResult:
        cfg = self.config
        p0 = float(state.progress)
        p_stop = float(cfg.stop_progress)
        if not 0.0 < p0 < p_stop < 1.0:
            raise ValueError(f"Expected 0 < p0 ({p0}) < stop_progress ({p_stop}) < 1")

        q = state.tensor.detach().float().clone()
        p_start = p0
        rewound = False
        if cfg.rewind_progress is not None and float(cfg.rewind_progress) < p0 - 1e-6:
            p_start = float(cfg.rewind_progress)
            q = generator_adapter.geometry.manifold_preserving_rewind(q, p0, p_start, generator=generator)
            rewound = True

        times = self._rollout_grid(generator_adapter, p_start, p_stop)
        rollout_calls = 0
        use_cfg = float(cfg.edit_cfg_scale) > 1.0 + 1e-6
        if use_cfg and null_cond is None:
            null_cond = generator_adapter.encode_prompt(None)

        last_v = torch.zeros_like(q)
        for left, right in zip(times[:-1], times[1:]):
            v = self._guided_v(generator_adapter, q, left, edit_cond, null_cond)
            rollout_calls += 2 if use_cfg else 1
            q = q + (right - left) * v
            last_v = v

        # Zero-extra-NFE clean estimate at window exit from final step velocity
        clean_est = q + (1.0 - p_stop) * last_v
        state_delta_rms = float((q - state.tensor.detach().float()).square().mean().sqrt().item())
        edit_clean_rms = (
            float((clean_est - cached_native_clean.detach().float()).square().mean().sqrt().item())
            if cached_native_clean is not None
            else state_delta_rms
        )

        out_tensor = q
        out_progress = p_stop
        transition_name = "window_bridge"
        restart_std_ratio: float | None = None

        if cfg.restart_progress is not None:
            p_restart = float(cfg.restart_progress)
            if not 0.0 < p_restart < 1.0:
                raise ValueError(f"Expected 0 < restart_progress ({p_restart}) < 1")
            if cfg.restart_source not in ("native_tail", "exit_clean"):
                raise ValueError(f"Unsupported restart_source: {cfg.restart_source}")

            nat_cfg = float(cfg.native_guidance_scale if native_guidance_scale is None else native_guidance_scale)
            nat_interval = cfg.native_cfg_interval if native_cfg_interval is None else native_cfg_interval

            if cfg.restart_source == "native_tail":
                if original_cond is None:
                    raise ValueError("restart_source='native_tail' requires original_cond")
                if null_cond is None and nat_cfg > 1.0 + 1e-6:
                    null_cond = generator_adapter.encode_prompt(None)
                exit_state = LatentState(tensor=q, progress=p_stop, valid_mask=state.valid_mask)
                x_sem = generator_adapter.continue_native(
                    exit_state,
                    original_cond,
                    null_cond,
                    nat_cfg,
                    cfg_interval=nat_interval,
                ).float()
            else:
                x_sem = (
                    generator_adapter.predict_clean(q, p_stop, original_cond, use_corrector=False).float()
                    if original_cond is not None
                    else clean_est.float()
                )

            if cfg.restart_target_std is not None:
                x_cal, restart_std_ratio = generator_adapter.geometry.calibrate_channel_std(
                    x_sem,
                    cfg.restart_target_std,
                    min_scale=1.0,
                    max_scale=float(cfg.restart_adain_max_scale),
                )
            else:
                x_cal = x_sem

            eps_fresh = generator_adapter.geometry.sample_noise(
                tuple(x_cal.shape),
                device=x_cal.device,
                dtype=torch.float32,
                generator=generator,
            )
            out_tensor = generator_adapter.geometry.interpolate(x_cal, eps_fresh, p_restart)
            out_progress = p_restart
            clean_est = x_cal
            transition_name = "window_bridge_restart"

        out_state = LatentState(
            tensor=out_tensor,
            progress=out_progress,
            valid_mask=state.valid_mask,
            meta=dict(state.meta, transition=transition_name),
        )
        return TransitionResult(
            state=out_state,
            clean_target_est=clean_est,
            clean_source_est=cached_native_clean.detach().float() if cached_native_clean is not None else None,
            eps_anchor=None,
            telemetry={
                "transition": transition_name,
                "input_progress": p0,
                "start_progress": p_start,
                "rewound": rewound,
                "stop_progress": p_stop,
                "output_progress": out_progress,
                "restart_progress": float(cfg.restart_progress) if cfg.restart_progress is not None else None,
                "restart_source": cfg.restart_source if cfg.restart_progress is not None else None,
                "restart_std_ratio": round(restart_std_ratio, 4) if restart_std_ratio is not None else None,
                "edit_cfg_scale": float(cfg.edit_cfg_scale),
                "trust_region_rho": float(cfg.trust_region_rho),
                "correction_nfe": rollout_calls,
                "state_delta_rms": round(state_delta_rms, 5),
                "edit_clean_rms": round(edit_clean_rms, 5),
                "rollout_times": times,
            },
        )
