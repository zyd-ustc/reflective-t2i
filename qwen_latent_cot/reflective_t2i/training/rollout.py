"""Early-Window Flow Bridge + multi-step re-anchored rollout training state builder.

Defines an exact single-slope linear flow bridge between the native source noisy manifold
at `p_start = fixed_start_progress` (0.06) and the native target noisy manifold at `p_stop` (0.16):

    a_{p_start} = p_start * S + (1 - p_start) * eps
    b_{p_stop}  = p_stop  * T + (1 - p_stop)  * eps
    z_tau       = (1 - s) * a_{p_start} + s * b_{p_stop},   s = (tau - p_start) / (p_stop - p_start)

Note on training noise distribution: because inference applies manifold-preserving rewind
(`z_{p_start} = alpha * z_{p0} + beta * xi`), the marginal noise at `p_start` is exactly
unit-variance Gaussian (`eps ~ N(0, noise_scale^2 I)`). Sampling `eps` directly at `p_start`
during training is algebraically identical in distribution to rewinding a Gaussian `z_{p0}`.

Every intermediate state satisfies noise coefficient `(1 - tau) * eps` exactly, reaches
100% target manifold `b_{p_stop}` at `tau = p_stop`, and reduces identically to native
velocity `S - eps` wherever `T == S`.

On self-rollout steps, a detached 1..K-step Euler rollout from `a_{p_start}` produces an
on-policy state `q_tau`, and supervises the corrector toward `(b_{p_stop} - q_tau) / (p_stop - tau)`
with loss scaling `(p_stop - tau) / (p_stop - p_start)` to cancel the `1/(p_stop - tau)` factor.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any

import torch

from ..core.contracts import ConditionBundle
from ..core.noise_geometry import LinearFlowGeometry


@dataclass
class RolloutConfig:
    read_progress: float = 0.24
    fixed_start_progress: float = 0.06
    train_max_progress: float = 0.16
    tau_margin: float = 0.015
    bridge_start_prob: float = 0.30
    rollout_prob: float = 0.20
    rollout_warmup_steps: int = 600
    rollout_max_steps: int = 3
    rollout_use_native_grid: bool = True
    edit_prompt_dropout: float = 0.10


def _build_rollout_nodes(
    generator_adapter,
    p_start: float,
    tau: float,
    n_steps: int,
    *,
    use_native_grid: bool = True,
) -> list[float]:
    k = max(1, int(n_steps))
    if use_native_grid and hasattr(generator_adapter, "progress_grid"):
        grid = generator_adapter.progress_grid()
        interior = [float(p) for p in grid if p_start + 1e-6 < float(p) < tau - 1e-6]
        if len(interior) >= k - 1 and k > 1:
            full = [p_start] + interior + [tau]
            indices = [round(i * (len(full) - 1) / k) for i in range(k + 1)]
            # Preserve exact k intervals so DDP ranks execute identical forward counts.
            dedup: list[float] = [p_start]
            for j in range(1, k):
                cand = float(full[indices[j]])
                lo_fallback = p_start + (tau - p_start) * (j / float(k))
                dedup.append(cand if cand > dedup[-1] + 1e-6 else lo_fallback)
            dedup.append(tau)
            return dedup
    return [p_start + (tau - p_start) * (i / float(k)) for i in range(k + 1)]


@dataclass
class BridgeStepSample:
    """Single-step (B >= 1) training supervision tuple on the early-window flow bridge."""

    state: torch.Tensor
    progress: float | torch.Tensor
    stop_progress: float
    active_cond: ConditionBundle
    v_target: torch.Tensor
    clean_target: torch.Tensor
    eps: torch.Tensor
    stats: dict[str, Any]
    vel_loss_scale: float | torch.Tensor = 1.0


def build_training_batch_step(
    generator_adapter,
    source_clean: torch.Tensor,
    target_clean: torch.Tensor,
    edit_cond: ConditionBundle,
    null_cond: ConditionBundle,
    config: RolloutConfig,
    *,
    step: int = 1,
    rng: random.Random | None = None,
    branch_rng: random.Random | None = None,
    force_rollout: bool | None = None,
    rollout_steps_override: int | None = None,
    torch_generator: torch.Generator | None = None,
    per_sample_batch: bool | None = None,
) -> BridgeStepSample:
    """Construct exact single-slope window-bridge or re-anchored rollout supervision for B >= 1."""
    py_rng = rng or random
    sync_rng = branch_rng or py_rng
    geom: LinearFlowGeometry = generator_adapter.geometry
    p_start = float(config.fixed_start_progress)
    p_stop = float(config.train_max_progress)
    margin = float(config.tau_margin)
    if not 0.0 < p_start < p_stop < 1.0:
        raise ValueError(
            f"Expected 0 < fixed_start_progress ({p_start}) < train_max_progress ({p_stop}) < 1"
        )

    src = source_clean.float()
    tar = target_clean.float()
    bsz = int(src.shape[0])
    use_per_sample = bool(per_sample_batch) if per_sample_batch is not None else (bsz > 1)

    tau_hi_full = max(p_start + 1e-4, p_stop - 1e-4)
    tau_hi_rollout = max(p_start + 1e-3, p_stop - margin)
    tau_lo_rollout = min(tau_hi_rollout, p_start + margin)
    span = max(p_stop - p_start, 1e-4)

    u_rollout = sync_rng.random()
    n_steps = (
        max(1, int(rollout_steps_override))
        if rollout_steps_override is not None
        else sync_rng.randint(1, max(1, int(config.rollout_max_steps)))
    )
    rollout_enabled = int(step) > int(config.rollout_warmup_steps)
    do_rollout = (
        rollout_enabled
        and (
            bool(force_rollout)
            if force_rollout is not None
            else (config.rollout_prob > 0.0 and u_rollout < float(config.rollout_prob))
        )
    )

    eps = geom.sample_noise(
        tuple(src.shape),
        device=src.device,
        dtype=torch.float32,
        generator=torch_generator,
    )
    a_p0 = geom.interpolate(src, eps, p_start)
    b_stop = geom.interpolate(tar, eps, p_stop)

    if not use_per_sample:
        u_drop = py_rng.random()
        u_start = py_rng.random()
        u_tau = py_rng.random()
        meta = {"p_start": round(p_start, 4), "batch_size": bsz}

        if config.edit_prompt_dropout > 0.0 and u_drop < float(config.edit_prompt_dropout):
            if u_start < float(config.bridge_start_prob):
                tau = p_start
                state = a_p0
            else:
                tau = p_start + (tau_hi_full - p_start) * u_tau
                state = geom.interpolate(src, eps, tau)
            return BridgeStepSample(
                state=state,
                progress=tau,
                stop_progress=p_stop,
                active_cond=null_cond,
                v_target=src - eps,
                clean_target=src,
                eps=eps,
                stats={
                    **meta,
                    "branch": "dropout_identity",
                    "branch_tags": ["dropout_identity"] * bsz,
                    "progress": tau,
                    "prompt_dropped": bsz,
                    "rollout_used": 0,
                },
            )

        if do_rollout:
            tau = tau_lo_rollout + (tau_hi_rollout - tau_lo_rollout) * u_tau
            nodes = _build_rollout_nodes(
                generator_adapter,
                p_start,
                tau,
                n_steps,
                use_native_grid=bool(config.rollout_use_native_grid),
            )
            with torch.no_grad():
                q = a_p0.clone()
                for t_curr, t_next in zip(nodes[:-1], nodes[1:]):
                    v_curr = generator_adapter.predict_v_clean(q, t_curr, edit_cond, use_corrector=True)
                    q = q + (t_next - t_curr) * v_curr.float()
                q = q.detach()
            rem = max(p_stop - tau, 1e-4)
            return BridgeStepSample(
                state=q,
                progress=tau,
                stop_progress=p_stop,
                active_cond=edit_cond,
                v_target=(b_stop - q) / rem,
                clean_target=tar,
                eps=eps,
                stats={
                    **meta,
                    "branch": "rollout_reanchor",
                    "branch_tags": ["rollout_reanchor"] * bsz,
                    "progress": tau,
                    "prompt_dropped": 0,
                    "rollout_used": bsz,
                    "rollout_steps": n_steps,
                },
                vel_loss_scale=rem / span,
            )

        if u_start < float(config.bridge_start_prob):
            tau = p_start
            state = a_p0
            branch = "bridge_entry"
        else:
            tau = p_start + (tau_hi_full - p_start) * u_tau
            s = (tau - p_start) / span
            state = (1.0 - s) * a_p0 + s * b_stop
            branch = "bridge_mid"

        return BridgeStepSample(
            state=state,
            progress=tau,
            stop_progress=p_stop,
            active_cond=edit_cond,
            v_target=(b_stop - a_p0) / span,
            clean_target=tar,
            eps=eps,
            stats={
                **meta,
                "branch": branch,
                "branch_tags": [branch] * bsz,
                "progress": tau,
                "prompt_dropped": 0,
                "rollout_used": 0,
            },
        )

    # ------------------------------------------------------------------
    # Vectorized B > 1 micro-batch path (DDP-synchronized rollout steps)
    # ------------------------------------------------------------------
    u_drops = [py_rng.random() for _ in range(bsz)]
    u_starts = [py_rng.random() for _ in range(bsz)]
    u_taus = [py_rng.random() for _ in range(bsz)]
    is_drop = [
        bool(config.edit_prompt_dropout > 0.0 and u_drops[i] < float(config.edit_prompt_dropout))
        for i in range(bsz)
    ]

    taus = [0.0] * bsz
    vel_scales = [1.0] * bsz
    branch_tags: list[str] = [""] * bsz
    state = torch.empty_like(src)
    v_target = torch.empty_like(src)
    clean_target = tar.clone()

    if do_rollout:
        roll_nodes: list[list[float]] = []
        for i in range(bsz):
            tau_r = tau_lo_rollout + (tau_hi_rollout - tau_lo_rollout) * u_taus[i]
            taus[i] = tau_r
            roll_nodes.append(
                _build_rollout_nodes(
                    generator_adapter,
                    p_start,
                    tau_r,
                    n_steps,
                    use_native_grid=bool(config.rollout_use_native_grid),
                )
            )
        nodes_t = torch.tensor(roll_nodes, device=src.device, dtype=torch.float32)
        with torch.no_grad():
            q = a_p0.clone()
            for k in range(n_steps):
                t_curr = nodes_t[:, k]
                dt = (nodes_t[:, k + 1] - t_curr).view(bsz, 1, 1, 1)
                v_curr = generator_adapter.predict_v_clean(q, t_curr, edit_cond, use_corrector=True)
                q = q + dt * v_curr.float()
            q = q.detach()
        for i in range(bsz):
            if not is_drop[i]:
                rem = max(p_stop - taus[i], 1e-4)
                state[i] = q[i]
                v_target[i] = (b_stop[i] - q[i]) / rem
                vel_scales[i] = rem / span
                branch_tags[i] = "rollout_reanchor"

    for i in range(bsz):
        if is_drop[i]:
            if u_starts[i] < float(config.bridge_start_prob):
                tau_i = p_start
                state[i] = a_p0[i]
            else:
                tau_i = p_start + (tau_hi_full - p_start) * u_taus[i]
                state[i] = tau_i * src[i] + (1.0 - tau_i) * eps[i]
            taus[i] = tau_i
            v_target[i] = src[i] - eps[i]
            clean_target[i] = src[i]
            vel_scales[i] = 1.0
            branch_tags[i] = "dropout_identity"
        elif not do_rollout:
            if u_starts[i] < float(config.bridge_start_prob):
                tau_i = p_start
                state[i] = a_p0[i]
                branch_tags[i] = "bridge_entry"
            else:
                tau_i = p_start + (tau_hi_full - p_start) * u_taus[i]
                s = (tau_i - p_start) / span
                state[i] = (1.0 - s) * a_p0[i] + s * b_stop[i]
                branch_tags[i] = "bridge_mid"
            taus[i] = tau_i
            v_target[i] = (b_stop[i] - a_p0[i]) / span
            vel_scales[i] = 1.0

    active_cond = generator_adapter.select_condition_bundle(edit_cond, null_cond, is_drop)
    progress_t = torch.tensor(taus, device=src.device, dtype=torch.float32)
    vel_scale_t = torch.tensor(vel_scales, device=src.device, dtype=torch.float32)
    drop_cnt = sum(1 for f in is_drop if f)
    roll_cnt = sum(1 for tag in branch_tags if tag == "rollout_reanchor")
    uniq_tags = sorted(set(branch_tags))
    summary_branch = uniq_tags[0] if len(uniq_tags) == 1 else "mixed"

    return BridgeStepSample(
        state=state,
        progress=progress_t,
        stop_progress=p_stop,
        active_cond=active_cond,
        v_target=v_target,
        clean_target=clean_target,
        eps=eps,
        stats={
            "p_start": round(p_start, 4),
            "batch_size": bsz,
            "branch": summary_branch,
            "branch_tags": branch_tags,
            "progress": float(sum(taus) / float(bsz)),
            "prompt_dropped": drop_cnt,
            "rollout_used": roll_cnt,
            "rollout_steps": n_steps if roll_cnt > 0 else 0,
        },
        vel_loss_scale=vel_scale_t,
    )
