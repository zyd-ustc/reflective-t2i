"""Window-Bounded Flow Bridge transition with shallow rewind and exact forward-hook NFE accounting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from .contracts import ConditionBundle, LatentState, TransitionResult, track_adapter_nfe


RestartSource = Literal["native_tail", "fast_draft", "exit_clean", "corrector_clean"]


@dataclass
class TransitionConfig:
    read_progress: float = 0.24
    stop_progress: float = 0.32
    edit_cfg_scale: float = 1.5
    edit_cfg_early_frac: float = 1.0
    trust_region_rho: float = 2.0
    num_rollout_steps: int = 8
    max_rollout_steps: int | None = 4
    bridge_cps_eta: float = 0.0
    rewind_progress: float | None = 0.14
    restart_progress: float | None = None
    restart_source: RestartSource = "native_tail"
    draft_steps: int = 2
    restart_target_std: tuple[float, ...] | None = None
    restart_adain_max_scale: float = 1.8
    self_ref_calibration: bool = False
    spatial_mask_blend: bool = False
    native_guidance_scale: float = 4.0
    native_cfg_interval: tuple[float, float] = (0.0, 0.80)


class IsochronicTransitionV2:
    """Window-bounded semantic transport with shallow rewind and optional restart projection."""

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
            full = [p0] + interior + [p_stop]
            cap = self.config.max_rollout_steps
            if cap is not None and int(cap) >= 1 and len(full) - 1 > int(cap):
                eff_k = int(cap)
                indices = sorted({round(i * (len(full) - 1) / eff_k) for i in range(eff_k + 1)})
                return [float(full[i]) for i in indices]
            return full
        steps = max(1, int(self.config.num_rollout_steps))
        if self.config.max_rollout_steps is not None:
            steps = min(steps, max(1, int(self.config.max_rollout_steps)))
        return [p0 + (p_stop - p0) * i / steps for i in range(steps + 1)]

    @torch.no_grad()
    def _guided_v(
        self,
        generator_adapter,
        z: torch.Tensor,
        p: float,
        edit_cond: ConditionBundle,
        null_cond: ConditionBundle | None,
        *,
        use_cfg_step: bool = True,
    ) -> torch.Tensor:
        v_cond = generator_adapter.predict_v_clean(z, p, edit_cond, use_corrector=True)
        scale = float(self.config.edit_cfg_scale)
        if not use_cfg_step or scale <= 1.0 + 1e-6 or null_cond is None:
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
        tail_cond: ConditionBundle | None = None,
        cached_native_clean: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
        native_guidance_scale: float | None = None,
        native_cfg_interval: tuple[float, float] | None = None,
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
        use_cfg = float(cfg.edit_cfg_scale) > 1.0 + 1e-6 and float(cfg.edit_cfg_early_frac) > 0.0
        if use_cfg and null_cond is None:
            null_cond = generator_adapter.encode_prompt(None)

        cps_eta = float(cfg.bridge_cps_eta)
        last_v = torch.zeros_like(q)
        with track_adapter_nfe(generator_adapter) as bridge_nfe_hook:
            for step_idx, (left, right) in enumerate(zip(times[:-1], times[1:])):
                frac = step_idx / float(n_intervals)
                step_cfg = use_cfg and (frac < float(cfg.edit_cfg_early_frac) - 1e-6)
                v = self._guided_v(generator_adapter, q, left, edit_cond, null_cond, use_cfg_step=step_cfg)
                rollout_calls += 2 if step_cfg else 1
                if cps_eta > 0.0 and step_idx < max(1, n_intervals // 2):
                    x_implied = q + (1.0 - float(left)) * v
                    q = generator_adapter.geometry.cps_step(
                        q, left, right, x_implied, eta=cps_eta, generator=generator
                    )
                else:
                    q = q + (right - left) * v
                last_v = v

        bridge_nfe = bridge_nfe_hook["total"] if hasattr(generator_adapter, "track_nfe") else rollout_calls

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
        draft_nfe = 0

        if cfg.restart_progress is not None:
            p_restart = float(cfg.restart_progress)
            if not 0.0 < p_restart < 1.0:
                raise ValueError(f"Expected 0 < restart_progress ({p_restart}) < 1")
            if cfg.restart_source not in ("native_tail", "fast_draft", "exit_clean", "corrector_clean"):
                raise ValueError(f"Unsupported restart_source: {cfg.restart_source}")

            nat_cfg = float(cfg.native_guidance_scale if native_guidance_scale is None else native_guidance_scale)
            nat_interval = cfg.native_cfg_interval if native_cfg_interval is None else native_cfg_interval
            eff_tail_cond = tail_cond if tail_cond is not None else original_cond

            fallback_draft_calls = 0
            with track_adapter_nfe(generator_adapter) as draft_nfe_hook:
                if cfg.restart_source == "native_tail":
                    if eff_tail_cond is None:
                        raise ValueError("restart_source='native_tail' requires original_cond or tail_cond")
                    if null_cond is None and nat_cfg > 1.0 + 1e-6:
                        null_cond = generator_adapter.encode_prompt(None)
                    exit_state = LatentState(tensor=q, progress=p_stop, valid_mask=state.valid_mask)
                    x_sem = generator_adapter.continue_native(
                        exit_state,
                        eff_tail_cond,
                        null_cond,
                        nat_cfg,
                        cfg_interval=nat_interval,
                    ).float()
                elif cfg.restart_source == "fast_draft":
                    if eff_tail_cond is None:
                        x_sem = clean_est.float()
                    else:
                        if null_cond is None and nat_cfg > 1.0 + 1e-6:
                            null_cond = generator_adapter.encode_prompt(None)
                        exit_state = LatentState(tensor=q, progress=p_stop, valid_mask=state.valid_mask)
                        x_sem, fallback_draft_calls = generator_adapter.fast_draft_clean(
                            exit_state,
                            eff_tail_cond,
                            null_cond,
                            nat_cfg,
                            steps=int(cfg.draft_steps),
                            cfg_interval=nat_interval,
                        )
                        x_sem = x_sem.float()
                elif cfg.restart_source == "corrector_clean":
                    x_sem = generator_adapter.predict_clean(
                        q, p_stop, edit_cond, use_corrector=True
                    ).float()
                    fallback_draft_calls = 1
                else:
                    x_sem = (
                        generator_adapter.predict_clean(q, p_stop, eff_tail_cond, use_corrector=False).float()
                        if eff_tail_cond is not None
                        else clean_est.float()
                    )
                    fallback_draft_calls = 1 if eff_tail_cond is not None else 0

            draft_nfe = draft_nfe_hook["total"] if hasattr(generator_adapter, "track_nfe") else fallback_draft_calls

            x_ref = cached_native_clean.detach().float() if cached_native_clean is not None else None
            diff_mask = (
                generator_adapter.geometry.spatial_diff_mask(x_sem, x_ref)
                if (x_ref is not None and (cfg.self_ref_calibration or cfg.spatial_mask_blend))
                else None
            )

            if cfg.self_ref_calibration and x_ref is not None:
                x_cal, restart_std_ratio = generator_adapter.geometry.calibrate_self_referenced_std(
                    x_sem,
                    x_ref,
                    mask=diff_mask,
                    min_scale=1.0,
                    max_scale=float(cfg.restart_adain_max_scale),
                )
            elif cfg.restart_target_std is not None:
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
            if cfg.spatial_mask_blend and not rewound and x_ref is not None and diff_mask is not None:
                eps_anchor = generator_adapter.geometry.extract_eps_anchor(
                    state.tensor.detach().float(), p0, x_ref
                )
                eps_eff = generator_adapter.geometry.variance_preserving_noise_blend(
                    eps_anchor, eps_fresh, diff_mask
                )
            else:
                eps_eff = eps_fresh

            out_tensor = generator_adapter.geometry.interpolate(x_cal, eps_eff, p_restart)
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
                "bridge_nfe": bridge_nfe,
                "draft_nfe": draft_nfe,
                "correction_nfe": bridge_nfe + draft_nfe,
                "state_delta_rms": round(state_delta_rms, 5),
                "edit_clean_rms": round(edit_clean_rms, 5),
                "rollout_times": times,
            },
        )
