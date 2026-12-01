"""Model-agnostic ReflectiveT2IPipeline supporting all 5 causal arms (A-E) and progressive escalation."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import time
from typing import Literal

import torch

from .contracts import (
    ConditionBundle,
    ConditionMode,
    ObserverBackend,
    PipelineResult,
    ReflectionDecision,
)
from .correction import IsochronicTransitionV2, TransitionConfig
from .reflection_policy import ReflectionPolicy, ReflectionPolicyConfig, compile_concise_imperative


ExperimentArm = Literal[
    "A_native",
    "B_rewrite_resample",
    "C_reflective",
    "D_oracle_feedback",
    "E_shuffled_feedback",
]


@dataclass
class PipelineConfig:
    read_progress: float = 0.24
    stop_progress: float = 0.52
    lookahead_steps: int = 3
    lookahead_use_heun: bool = False
    guidance_scale: float = 4.0
    cfg_interval: tuple[float, float] = (0.0, 0.80)
    max_corrections: int = 1
    escalation_rewind_progress: float | None = None
    condition_mode: ConditionMode = "feedback_only"
    concise_imperative: bool = True
    transition: TransitionConfig = field(default_factory=TransitionConfig)
    reflection: ReflectionPolicyConfig = field(default_factory=ReflectionPolicyConfig)


class ReflectiveT2IPipeline:
    """Unified Generate -> Preview -> Observe -> Reflect -> Correct -> Continue loop.

    When ``escalation_rewind_progress`` is configured (the recommended default for
    ``C_reflective``), correction uses action-label-free Progressive Reflective Escalation:
      1. First attempt a minimal-perturbation forward bridge (``p0 -> p_stop`` + asymmetric
         restart projection) to maximize background preservation.
      2. Re-audit the rendered candidate with the same VLM Observer + ``ReflectionPolicy``.
      3. Escalate from the saved ``z_{p0}`` to shallow manifold-preserving rewind
         (``escalation_rewind_progress -> p_stop`` + asymmetric restart projection) ONLY if
         the observer judges the forward candidate still unsatisfied.
    """

    def __init__(
        self,
        generator_adapter,
        observer: ObserverBackend | None,
        config: PipelineConfig | None = None,
    ):
        self.generator = generator_adapter
        self.observer = observer
        self.config = config or PipelineConfig()
        self.policy = ReflectionPolicy(self.config.reflection)
        self.transition = IsochronicTransitionV2(self.config.transition)

    def _build_edit_condition(
        self,
        original_prompt: str,
        decision: ReflectionDecision,
    ) -> ConditionBundle:
        if self.config.concise_imperative:
            instruction = compile_concise_imperative(
                decision.instruction,
                action=decision.action,
                coarse_region_hint=decision.coarse_region_hint,
            )
        else:
            instruction = decision.instruction
            if decision.coarse_region_hint and decision.coarse_region_hint.lower() not in instruction.lower():
                instruction = f"{instruction.rstrip('.')} ({decision.coarse_region_hint})."
        return self.generator.encode_edit_condition(
            feedback=instruction,
            original_prompt=original_prompt,
            target_rewrite=decision.target_rewrite or original_prompt,
            condition_mode=self.config.condition_mode,
        )

    def _lookahead_preview(
        self,
        state,
        orig_cond: ConditionBundle,
        null_cond: ConditionBundle | None,
    ):
        cfg = self.config
        return self.generator.lookahead_preview(
            state,
            orig_cond,
            null_cond,
            cfg.guidance_scale,
            steps=cfg.lookahead_steps,
            cfg_interval=cfg.cfg_interval,
            use_heun=bool(cfg.lookahead_use_heun),
        )

    @torch.no_grad()
    def run(
        self,
        prompt: str,
        *,
        seed: int,
        arm: ExperimentArm = "C_reflective",
        oracle_instruction: str | None = None,
        shuffled_instruction: str | None = None,
    ) -> PipelineResult:
        t_start = time.perf_counter()
        cfg = self.config
        p0 = float(cfg.read_progress)

        orig_cond = self.generator.encode_prompt(prompt)
        null_cond = self.generator.encode_prompt(None)

        z_init = self.generator.sample_initial_noise(seed=seed)

        # Arm A: Native T2I baseline (exact shared prefix + tail)
        if arm == "A_native":
            state_p0, _ = self.generator.sample_until(
                z_init,
                p0,
                orig_cond,
                null_cond,
                cfg.guidance_scale,
                cfg_interval=cfg.cfg_interval,
                return_clean_at_end=False,
            )
            final_tensor = self.generator.continue_native(
                state_p0,
                orig_cond,
                null_cond,
                cfg.guidance_scale,
                cfg_interval=cfg.cfg_interval,
            )
            return PipelineResult(
                image=self.generator.decode_preview(final_tensor),
                final_tensor=final_tensor,
                arm=arm,
                telemetry={"wall_seconds": round(time.perf_counter() - t_start, 4), "triggered": False},
            )

        # Shared native prefix 0 -> p0 (no extra clean-estimate NFE at p0)
        t_pref0 = time.perf_counter()
        state, cached_clean = self.generator.sample_until(
            z_init,
            p0,
            orig_cond,
            null_cond,
            cfg.guidance_scale,
            cfg_interval=cfg.cfg_interval,
            return_clean_at_end=False,
        )
        prefix_sec = time.perf_counter() - t_pref0

        previews = []
        decisions: list[ReflectionDecision] = []
        transitions = []

        # Arm B: Outer-loop VLM + Prompt Rewrite + Resample (same seed/noise budget baseline)
        if arm == "B_rewrite_resample":
            if self.observer is None:
                raise ValueError("Arm B_rewrite_resample requires an ObserverBackend")
            preview = self._lookahead_preview(state, orig_cond, null_cond)
            previews.append(preview)
            decision = self.policy.reflect(self.observer, preview, prompt)
            decisions.append(decision)
            if decision.outcome == "edit" and decision.target_rewrite:
                rewritten_cond = self.generator.encode_prompt(decision.target_rewrite)
                state_rw, _ = self.generator.sample_until(
                    z_init.clone(),
                    p0,
                    rewritten_cond,
                    null_cond,
                    cfg.guidance_scale,
                    cfg_interval=cfg.cfg_interval,
                    return_clean_at_end=False,
                )
                final_tensor = self.generator.continue_native(
                    state_rw,
                    rewritten_cond,
                    null_cond,
                    cfg.guidance_scale,
                    cfg_interval=cfg.cfg_interval,
                )
            else:
                final_tensor = self.generator.continue_native(
                    state, orig_cond, null_cond, cfg.guidance_scale, cfg_interval=cfg.cfg_interval
                )
            return PipelineResult(
                image=self.generator.decode_preview(final_tensor),
                final_tensor=final_tensor,
                preview_images=previews,
                decisions=decisions,
                arm=arm,
                telemetry={
                    "wall_seconds": round(time.perf_counter() - t_start, 4),
                    "triggered": decision.outcome == "edit",
                },
            )

        # Progressive Reflective Escalation (zero action tags) for Arm C when configured
        use_escalation = (
            arm == "C_reflective"
            and cfg.escalation_rewind_progress is not None
            and float(cfg.escalation_rewind_progress) < p0 - 1e-6
        )
        if use_escalation:
            if self.observer is None:
                raise ValueError("Arm C_reflective requires an ObserverBackend")
            state_p0 = state.detach_clone()
            t_prev0 = time.perf_counter()
            preview = self._lookahead_preview(state_p0, orig_cond, null_cond)
            preview_sec = time.perf_counter() - t_prev0
            previews.append(preview)

            t_v1 = time.perf_counter()
            decision = self.policy.reflect(self.observer, preview, prompt)
            vlm1_sec = time.perf_counter() - t_v1
            decisions.append(decision)

            if decision.outcome != "edit" or not decision.instruction:
                t_tail0 = time.perf_counter()
                final_tensor = self.generator.continue_native(
                    state_p0,
                    orig_cond,
                    null_cond,
                    cfg.guidance_scale,
                    cfg_interval=cfg.cfg_interval,
                )
                final_img = self.generator.decode_preview(final_tensor)
                tail_sec = time.perf_counter() - t_tail0
                return PipelineResult(
                    image=final_img,
                    final_tensor=final_tensor,
                    preview_images=previews,
                    decisions=decisions,
                    transitions=transitions,
                    arm=arm,
                    telemetry={
                        "wall_seconds": round(time.perf_counter() - t_start, 4),
                        "triggered": False,
                        "escalated": False,
                        "num_corrections": 0,
                        "stage_timings": {
                            "prefix_sec": round(prefix_sec, 4),
                            "preview_sec": round(preview_sec, 4),
                            "vlm_1_sec": round(vlm1_sec, 4),
                            "tail_sec": round(tail_sec, 4),
                        },
                    },
                )

            # Stage 1: minimal-perturbation forward bridge (p0 -> p_stop + restart projection)
            t_f0 = time.perf_counter()
            fwd_transition = IsochronicTransitionV2(replace(cfg.transition, rewind_progress=None))
            edit_cond = self._build_edit_condition(prompt, decision)
            tr_fwd = fwd_transition.apply(
                self.generator,
                state_p0,
                edit_cond,
                orig_cond,
                null_cond,
                cached_native_clean=cached_clean,
                generator=torch.Generator(device="cpu").manual_seed(int(seed) * 97),
                native_guidance_scale=cfg.guidance_scale,
                native_cfg_interval=cfg.cfg_interval,
            )
            transitions.append(tr_fwd)
            fwd_tensor = self.generator.continue_native(
                tr_fwd.state,
                orig_cond,
                null_cond,
                cfg.guidance_scale,
                cfg_interval=cfg.cfg_interval,
            )
            fwd_img = self.generator.decode_preview(fwd_tensor)
            fwd_sec = time.perf_counter() - t_f0
            previews.append(fwd_img)

            # Stage 2: closed-loop verification; escalate to shallow rewind ONLY if still unsatisfied
            t_v2 = time.perf_counter()
            verify_decision = self.policy.reflect(self.observer, fwd_img, prompt)
            vlm2_sec = time.perf_counter() - t_v2
            decisions.append(verify_decision)
            if verify_decision.outcome != "edit":
                return PipelineResult(
                    image=fwd_img,
                    final_tensor=fwd_tensor,
                    preview_images=previews,
                    decisions=decisions,
                    transitions=transitions,
                    arm=arm,
                    telemetry={
                        "wall_seconds": round(time.perf_counter() - t_start, 4),
                        "triggered": True,
                        "escalated": False,
                        "num_corrections": 1,
                        "stage_timings": {
                            "prefix_sec": round(prefix_sec, 4),
                            "preview_sec": round(preview_sec, 4),
                            "vlm_1_sec": round(vlm1_sec, 4),
                            "fwd_sec": round(fwd_sec, 4),
                            "vlm_2_sec": round(vlm2_sec, 4),
                        },
                    },
                )

            t_r0 = time.perf_counter()
            rew_transition = IsochronicTransitionV2(
                replace(cfg.transition, rewind_progress=float(cfg.escalation_rewind_progress))
            )
            tr_rew = rew_transition.apply(
                self.generator,
                state_p0,
                edit_cond,
                orig_cond,
                null_cond,
                cached_native_clean=cached_clean,
                generator=torch.Generator(device="cpu").manual_seed(int(seed) * 97 + 1),
                native_guidance_scale=cfg.guidance_scale,
                native_cfg_interval=cfg.cfg_interval,
            )
            transitions.append(tr_rew)
            final_tensor = self.generator.continue_native(
                tr_rew.state,
                orig_cond,
                null_cond,
                cfg.guidance_scale,
                cfg_interval=cfg.cfg_interval,
            )
            final_img = self.generator.decode_preview(final_tensor)
            rewind_sec = time.perf_counter() - t_r0
            return PipelineResult(
                image=final_img,
                final_tensor=final_tensor,
                preview_images=previews,
                decisions=decisions,
                transitions=transitions,
                arm=arm,
                telemetry={
                    "wall_seconds": round(time.perf_counter() - t_start, 4),
                    "triggered": True,
                    "escalated": True,
                    "num_corrections": 2,
                    "stage_timings": {
                        "prefix_sec": round(prefix_sec, 4),
                        "preview_sec": round(preview_sec, 4),
                        "vlm_1_sec": round(vlm1_sec, 4),
                        "fwd_sec": round(fwd_sec, 4),
                        "vlm_2_sec": round(vlm2_sec, 4),
                        "rewind_sec": round(rewind_sec, 4),
                    },
                },
            )

        # Standard single/multi-round loop (Arms C without escalation, D_oracle, E_shuffled)
        for round_idx in range(max(1, int(cfg.max_corrections))):
            if arm == "D_oracle_feedback":
                if not oracle_instruction:
                    raise ValueError("Arm D_oracle_feedback requires oracle_instruction")
                decision = ReflectionDecision(
                    outcome="edit",
                    action="other",
                    instruction=oracle_instruction,
                    target_rewrite=prompt,
                    confidence=1.0,
                )
            elif arm == "E_shuffled_feedback":
                if not shuffled_instruction:
                    raise ValueError("Arm E_shuffled_feedback requires shuffled_instruction")
                decision = ReflectionDecision(
                    outcome="edit",
                    action="other",
                    instruction=shuffled_instruction,
                    target_rewrite=prompt,
                    confidence=1.0,
                )
            else:
                if self.observer is None:
                    raise ValueError("Arm C_reflective requires an ObserverBackend")
                preview = self._lookahead_preview(state, orig_cond, null_cond)
                previews.append(preview)
                decision = self.policy.reflect(self.observer, preview, prompt)

            decisions.append(decision)
            if decision.outcome != "edit" or not decision.instruction:
                break

            edit_cond = self._build_edit_condition(prompt, decision)
            tr_gen = torch.Generator(device="cpu").manual_seed(int(seed) * 97 + round_idx)
            tr = self.transition.apply(
                self.generator,
                state,
                edit_cond,
                orig_cond,
                null_cond,
                cached_native_clean=cached_clean if round_idx == 0 else None,
                generator=tr_gen,
                native_guidance_scale=cfg.guidance_scale,
                native_cfg_interval=cfg.cfg_interval,
            )
            transitions.append(tr)
            state = tr.state
            cached_clean = None
            if arm in ("D_oracle_feedback", "E_shuffled_feedback"):
                break

        final_tensor = self.generator.continue_native(
            state,
            orig_cond,
            null_cond,
            cfg.guidance_scale,
            cfg_interval=cfg.cfg_interval,
        )
        return PipelineResult(
            image=self.generator.decode_preview(final_tensor),
            final_tensor=final_tensor,
            preview_images=previews,
            decisions=decisions,
            transitions=transitions,
            arm=arm,
            telemetry={
                "wall_seconds": round(time.perf_counter() - t_start, 4),
                "triggered": len(transitions) > 0,
                "escalated": False,
                "num_corrections": len(transitions),
            },
        )
