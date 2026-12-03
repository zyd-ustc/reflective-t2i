"""Window-Bounded Flow Bridge + multi-step re-anchored rollout training state builder.

Defines an exact linear flow bridge between the native source noisy manifold at `p0`
and the native target noisy manifold at `p_stop`:

    a_{p0}     = p0 * S + (1 - p0) * eps
    b_{p_stop} = p_stop * T + (1 - p_stop) * eps
    z_tau      = (1 - s) * a_{p0} + s * b_{p_stop},   s = (tau - p0) / (p_stop - p0)

Every intermediate state satisfies noise coefficient `(1 - tau) * eps` exactly, reaches
100% target manifold `b_{p_stop}` at `tau = p_stop` (eliminating source double-exposure
remnants), and reduces identically to native velocity `S - eps` wherever `T == S`.

On self-rollout steps, a detached 1..K-step Euler rollout from `a_{p0}` produces an
authentic on-policy state `q_tau`, and supervises the corrector toward the exact re-anchored
velocity `(b_{p_stop} - q_tau) / (p_stop - tau)` so mid-window drift is corrected before handoff.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Any

import torch

from ..core.contracts import ConditionBundle
from ..core.noise_geometry import LinearFlowGeometry


@dataclass
class RolloutConfig:
    read_progress: float = 0.32
    train_max_progress: float = 0.56
    tau_margin: float = 0.04
    bridge_start_prob: float = 0.25
    rollout_prob: float = 0.20
    rollout_warmup_steps: int = 1500
    rollout_max_steps: int = 3
    edit_prompt_dropout: float = 0.10
    rewind_min_progress: float | None = None
    rewind_prob: float = 0.0
    rewind_non_move_prob: float = 0.0
    rewind_actions: tuple[str, ...] = ("move", "spatial_move", "spatial")


def manifold_preserving_rewind_noise(eps_src, fresh_xi, p0, p_re) -> tuple[torch.Tensor, float, float]:
    if not 0.0 <= p_re <= p0 < 1.0 or p0 == 0.0:
        raise ValueError("Expected 0 <= p_re <= p0 < 1 with p0 > 0")
    alpha = p_re / p0
    old = alpha * (1.0 - p0)
    beta = math.sqrt(max(0.0, (1.0 - p_re) ** 2 - old ** 2))
    return (old * eps_src.float() + beta * fresh_xi.float()) / (1.0 - p_re), alpha, beta


@dataclass
class BridgeStepSample:
    """Single-step training supervision tuple on the window-bounded flow bridge."""

    state: torch.Tensor
    progress: float
    stop_progress: float
    active_cond: ConditionBundle
    v_target: torch.Tensor
    clean_target: torch.Tensor
    eps: torch.Tensor
    stats: dict[str, Any]
    vel_loss_scale: float = 1.0


def build_training_batch_step(
    generator_adapter,
    source_clean: torch.Tensor,
    target_clean: torch.Tensor,
    edit_cond: ConditionBundle,
    null_cond: ConditionBundle,
    config: RolloutConfig,
    *,
    step: int = 1,
    semantic_task: str = "",
    rng: random.Random | None = None,
    torch_generator: torch.Generator | None = None,
) -> BridgeStepSample:
    """Construct exact window-bridge or re-anchored rollout velocity supervision for one step."""
    py_rng = rng or random
    geom: LinearFlowGeometry = generator_adapter.geometry
    p0 = float(config.read_progress)
    p_stop = float(config.train_max_progress)
    margin = float(config.tau_margin)
    if not 0.0 < p0 < p_stop < 1.0:
        raise ValueError(f"Expected 0 < read_progress ({p0}) < train_max_progress ({p_stop}) < 1")
    # Draw before inspecting action tags so FSDP ranks share forward counts.
    u_drop, u_rollout, u_start, u_tau, u_rew, u_rew_p = (py_rng.random() for _ in range(6))
    n_steps = py_rng.randint(1, max(1, int(config.rollout_max_steps)))
    p_start = p0
    if config.rewind_min_progress is not None:
        low = float(config.rewind_min_progress)
        if not 0.0 < low < p0:
            raise ValueError("Expected 0 < rewind_min_progress < read_progress")
        is_move = semantic_task.strip().lower() in {a.lower() for a in config.rewind_actions}
        prob = config.rewind_prob if is_move else config.rewind_non_move_prob
        if u_rew < prob:
            p_start = low if u_rew_p < 0.6 else low + (p0 - low) * ((u_rew_p - 0.6) / 0.4)
    tau_hi = max(p_start + 1e-3, p_stop - margin)
    meta = {"p_start": round(p_start, 4), "rewound": int(p_start < p0 - 1e-6)}

    src = source_clean.float()
    tar = target_clean.float()
    eps = geom.sample_noise(
        tuple(src.shape),
        device=src.device,
        dtype=torch.float32,
        generator=torch_generator,
    )
    if p_start < p0:
        fresh = geom.sample_noise(tuple(src.shape), device=src.device, dtype=torch.float32, generator=torch_generator)
        eps, _, _ = manifold_preserving_rewind_noise(eps, fresh, p0, p_start)
    a_p0 = geom.interpolate(src, eps, p_start)

    # 1. Source-identity CFG dropout branch across [p0, p_stop): v* = S - eps
    if config.edit_prompt_dropout > 0.0 and u_drop < float(config.edit_prompt_dropout):
        if u_start < float(config.bridge_start_prob):
            tau = p_start
            state = a_p0
        else:
            tau = p_start + (tau_hi - p_start) * u_tau
            state = geom.interpolate(src, eps, tau)
        v_id = src - eps
        return BridgeStepSample(
            state=state,
            progress=tau,
            stop_progress=p_stop,
            active_cond=null_cond,
            v_target=v_id,
            clean_target=src,
            eps=eps,
            stats={**meta, "branch": "dropout_identity", "progress": tau, "prompt_dropped": 1, "rollout_used": 0},
        )

    b_stop = geom.interpolate(tar, eps, p_stop)

    # 2. Multi-step on-policy re-anchored self-rollout branch (endpoint-normalized, zero 1/(p_stop-tau) singularity)
    rollout_enabled = int(step) > int(config.rollout_warmup_steps)
    if rollout_enabled and config.rollout_prob > 0.0 and u_rollout < float(config.rollout_prob):
        tau_lo = min(tau_hi, p_start + margin)
        tau = tau_lo + (tau_hi - tau_lo) * u_tau
        dt = (tau - p_start) / float(n_steps)
        with torch.no_grad():
            q = a_p0.clone()
            for k in range(n_steps):
                t_curr = p_start + dt * k
                v_curr = generator_adapter.predict_v_clean(q, t_curr, edit_cond, use_corrector=True)
                q = q + dt * v_curr.float()
            q = q.detach()
        rem = max(p_stop - tau, 1e-4)
        v_reanchor = (b_stop - q) / rem
        # Exact algebraic cancellation of 1/(p_stop - tau):
        # vel_loss_scale * (v_pred - v_reanchor) == (q + (p_stop - tau) * v_pred - b_stop) / (p_stop - p_start)
        vel_scale = rem / (p_stop - p_start)
        return BridgeStepSample(
            state=q,
            progress=tau,
            stop_progress=p_stop,
            active_cond=edit_cond,
            v_target=v_reanchor,
            clean_target=tar,
            eps=eps,
            stats={**meta, "branch": "rollout_reanchor", "progress": tau, "prompt_dropped": 0, "rollout_used": 1, "rollout_steps": n_steps},
            vel_loss_scale=vel_scale,
        )

    # 3. Exact linear window bridge a_{p0} -> b_{p_stop}
    if u_start < float(config.bridge_start_prob):
        tau = p_start
        state = a_p0
        branch = "bridge_entry"
    else:
        tau = p_start + (tau_hi - p_start) * u_tau
        s = (tau - p_start) / (p_stop - p_start)
        state = (1.0 - s) * a_p0 + s * b_stop
        branch = "bridge_mid"

    v_bridge = (b_stop - a_p0) / (p_stop - p_start)
    return BridgeStepSample(
        state=state,
        progress=tau,
        stop_progress=p_stop,
        active_cond=edit_cond,
        v_target=v_bridge,
        clean_target=tar,
        eps=eps,
        stats={**meta, "branch": branch, "progress": tau, "prompt_dropped": 0, "rollout_used": 0},
    )
