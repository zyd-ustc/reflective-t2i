"""Window-Bounded Flow Bridge transition with manifold-preserving rewind and exact NFE accounting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from .contracts import ConditionBundle, LatentState, TransitionResult, track_adapter_nfe


EditCfgMode = Literal["base_anchor", "null_cond", "none"]


@dataclass
class TransitionConfig:
    read_progress: float = 0.24
    rewind_progress: float | None = 0.06
    stop_progress: float = 0.16
    edit_cfg_scale: float = 1.45
    edit_cfg_mode: EditCfgMode = "base_anchor"
    edit_cfg_early_frac: float = 1.0
    trust_region_rho: float = 1.3
    num_rollout_steps: int = 8


class IsochronicTransitionV2:
    """Action-free early-window Flow Bridge (`p_0 -> p_rew -> p_stop`) over native solver nodes."""

    def __init__(self, config: TransitionConfig | None = None):
        self.config = config or TransitionConfig()

    def _rollout_grid(
        self,
        generator_adapter,
        p_start: float,
        p_stop: float,
    ) -> list[float]:
        grid = generator_adapter.progress_grid()
        interior = [float(p) for p in grid if p_start + 1e-6 < float(p) < p_stop - 1e-6]
        if interior:
            return [p_start] + interior + [p_stop]
        steps = max(1, int(self.config.num_rollout_steps))
        return [p_start + (p_stop - p_start) * i / steps for i in range(steps + 1)]

    @torch.no_grad()
    def _guided_v(
        self,
        generator_adapter,
        z: torch.Tensor,
        p: float,
        edit_cond: ConditionBundle,
        original_cond: ConditionBundle | None,
        null_cond: ConditionBundle | None,
        *,
        use_cfg_step: bool = True,
    ) -> torch.Tensor:
        v_cond = generator_adapter.predict_v_clean(z, p, edit_cond, use_corrector=True)
        scale = float(self.config.edit_cfg_scale)
        mode = str(self.config.edit_cfg_mode)
        if not use_cfg_step or scale <= 1.0 + 1e-6 or mode == "none":
            return v_cond
        if mode == "base_anchor" and original_cond is not None:
            v_ref = generator_adapter.predict_v_clean(z, p, original_cond, use_corrector=False)
        elif mode == "null_cond" and null_cond is not None:
            v_ref = generator_adapter.predict_v_clean(z, p, null_cond, use_corrector=True)
        elif original_cond is not None:
            v_ref = generator_adapter.predict_v_clean(z, p, original_cond, use_corrector=False)
        elif null_cond is not None:
            v_ref = generator_adapter.predict_v_clean(z, p, null_cond, use_corrector=True)
        else:
            return v_cond
        delta = v_cond.float() - v_ref.float()
        rho = float(self.config.trust_region_rho)
        if rho > 0.0:
            delta = generator_adapter.geometry.trust_region_clip(delta, v_ref, rho)
        return v_ref.float() + scale * delta

    @torch.no_grad()
    def apply(
        self,
        generator_adapter,
        state: LatentState,
        edit_cond: ConditionBundle,
        original_cond: ConditionBundle | None = None,
        null_cond: ConditionBundle | None = None,
        *,
        generator: torch.Generator | None = None,
    ) -> TransitionResult:
        cfg = self.config
        p0 = float(state.progress)
        p_stop = float(cfg.stop_progress)
        if not 0.0 < p0 < 1.0:
            raise ValueError(f"Expected 0 < p0 ({p0}) < 1")

        q = state.tensor.detach().float().clone()
        p_start = p0
        rewound = False
        if cfg.rewind_progress is not None and float(cfg.rewind_progress) < p0 - 1e-6:
            p_start = float(cfg.rewind_progress)
            q = generator_adapter.geometry.manifold_preserving_rewind(q, p0, p_start, generator=generator)
            rewound = True
        if not 0.0 < p_start < p_stop < 1.0:
            raise ValueError(f"Expected 0 < p_start ({p_start}) < stop_progress ({p_stop}) < 1")

        times = self._rollout_grid(generator_adapter, p_start, p_stop)
        n_intervals = max(1, len(times) - 1)
        rollout_calls = 0
        cfg_mode = str(cfg.edit_cfg_mode)
        if cfg_mode not in ("base_anchor", "null_cond", "none"):
            raise ValueError(f"Unsupported edit_cfg_mode: {cfg.edit_cfg_mode}")
        use_cfg = (
            cfg_mode != "none"
            and float(cfg.edit_cfg_scale) > 1.0 + 1e-6
            and float(cfg.edit_cfg_early_frac) > 0.0
        )
        if use_cfg and cfg_mode == "null_cond" and null_cond is None:
            null_cond = generator_adapter.encode_prompt(None)

        with track_adapter_nfe(generator_adapter) as bridge_nfe_hook:
            for step_idx, (left, right) in enumerate(zip(times[:-1], times[1:])):
                frac = step_idx / float(n_intervals)
                step_cfg = use_cfg and (frac < float(cfg.edit_cfg_early_frac) - 1e-6)
                v = self._guided_v(
                    generator_adapter,
                    q,
                    left,
                    edit_cond,
                    original_cond,
                    null_cond,
                    use_cfg_step=step_cfg,
                )
                has_ref = (original_cond is not None) if cfg_mode == "base_anchor" else (null_cond is not None)
                rollout_calls += 2 if (step_cfg and has_ref) else 1
                q = q + (right - left) * v

        bridge_nfe = bridge_nfe_hook["total"] if hasattr(generator_adapter, "track_nfe") else rollout_calls
        state_delta_rms = float((q - state.tensor.detach().float()).square().mean().sqrt().item())

        out_state = LatentState(
            tensor=q,
            progress=p_stop,
            valid_mask=state.valid_mask,
            meta=dict(state.meta, transition="window_bridge"),
        )
        return TransitionResult(
            state=out_state,
            clean_target_est=None,
            clean_source_est=None,
            eps_anchor=None,
            telemetry={
                "transition": "window_bridge",
                "input_progress": p0,
                "start_progress": p_start,
                "rewound": rewound,
                "stop_progress": p_stop,
                "output_progress": p_stop,
                "edit_cfg_scale": float(cfg.edit_cfg_scale),
                "edit_cfg_mode": cfg_mode,
                "edit_cfg_early_frac": float(cfg.edit_cfg_early_frac),
                "trust_region_rho": float(cfg.trust_region_rho),
                "bridge_nfe": bridge_nfe,
                "correction_nfe": bridge_nfe,
                "state_delta_rms": round(state_delta_rms, 5),
                "rollout_times": times,
            },
        )
