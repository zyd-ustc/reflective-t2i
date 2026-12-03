"""Model-agnostic ReflectiveT2IPipeline supporting all 5 causal arms (A-E) with unified state transition and NFE accounting."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import time
from typing import Any, Literal

import torch

from .contracts import (
    ConditionBundle,
    ConditionMode,
    LatentState,
    ObserverBackend,
    PipelineResult,
    ReflectionDecision,
    track_adapter_nfe,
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


def _format_nfe_telemetry(
    total_hook: dict[str, int],
    *,
    prefix_nfe: int = 0,
    preview_nfe: int = 0,
    bridge_nfe: int = 0,
    restart_draft_nfe: int = 0,
    tail_nfe: int = 0,
) -> dict[str, Any]:
    return {
        "convention": "backbone_forwards_cond_and_uncond_separate",
        "prefix_nfe": int(prefix_nfe),
        "preview_nfe": int(preview_nfe),
        "bridge_nfe": int(bridge_nfe),
        "restart_draft_nfe": int(restart_draft_nfe),
        "tail_nfe": int(tail_nfe),
        "total_nfe": int(total_hook["total"]),
        "base_nfe": int(total_hook["base"]),
        "corrector_nfe": int(total_hook["corrector"]),
    }


@dataclass
class PipelineConfig:
    read_progress: float = 0.24
    stop_progress: float = 0.32
    lookahead_steps: int = 2
    lookahead_use_heun: bool = False
    reuse_preview_step: bool = True
    guidance_scale: float = 4.0
    cfg_interval: tuple[float, float] = (0.0, 0.80)
    max_corrections: int = 2
    escalation_rewind_progress: float | None = None
    condition_mode: ConditionMode = "native_prompt_plus_feedback"
    concise_imperative: bool = True
    use_rewrite_in_tail: bool = True
    transition: TransitionConfig = field(
        default_factory=lambda: TransitionConfig(
            read_progress=0.24,
            stop_progress=0.32,
            rewind_progress=0.14,
            restart_progress=None,
        )
    )
    reflection: ReflectionPolicyConfig = field(default_factory=ReflectionPolicyConfig)


class ReflectiveT2IPipeline:
    """Unified action-label-free, seed-preserving Generate -> Preview -> Reflect -> Correct -> Continue loop."""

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
        instruction = (
            compile_concise_imperative(decision.instruction)
            if self.config.concise_imperative
            else " ".join(decision.instruction.split()).strip()
        )
        return self.generator.encode_edit_condition(
            feedback=instruction,
            original_prompt=original_prompt,
            target_rewrite=decision.target_rewrite or original_prompt,
            condition_mode=self.config.condition_mode,
        )

    def _resolve_tail_condition(
        self,
        original_prompt: str,
        orig_cond: ConditionBundle,
        decision: ReflectionDecision,
    ) -> ConditionBundle:
        if not self.config.use_rewrite_in_tail:
            return orig_cond
        rw = " ".join(str(decision.target_rewrite or "").split()).strip()
        if not rw or rw == " ".join(original_prompt.split()).strip():
            return orig_cond
        return self.generator.encode_prompt(rw)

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

        with track_adapter_nfe(self.generator) as total_nfe_hook:
            # Arm A: Native T2I baseline (exact shared prefix + tail)
            if arm == "A_native":
                with track_adapter_nfe(self.generator) as pref_hook:
                    state_p0, _ = self.generator.sample_until(
                        z_init,
                        p0,
                        orig_cond,
                        null_cond,
                        cfg.guidance_scale,
                        cfg_interval=cfg.cfg_interval,
                        return_clean_at_end=False,
                    )
                with track_adapter_nfe(self.generator) as tail_hook:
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
                    telemetry={
                        "wall_seconds": round(time.perf_counter() - t_start, 4),
                        "triggered": False,
                        "nfe": _format_nfe_telemetry(
                            total_nfe_hook,
                            prefix_nfe=pref_hook["total"],
                            tail_nfe=tail_hook["total"],
                        ),
                    },
                )

            # Shared native prefix 0 -> p0 (computed once, never resampled from p=0 in Arm C)
            t_pref0 = time.perf_counter()
            with track_adapter_nfe(self.generator) as pref_hook:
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
            prefix_nfe = pref_hook["total"]

            previews = []
            decisions: list[ReflectionDecision] = []
            transitions = []

            # Arm B: Outer-loop VLM + Prompt Rewrite + Resample
            if arm == "B_rewrite_resample":
                if self.observer is None:
                    raise ValueError("Arm B_rewrite_resample requires an ObserverBackend")
                with track_adapter_nfe(self.generator) as prev_hook:
                    preview = self._lookahead_preview(state, orig_cond, null_cond)
                previews.append(preview)
                decision = self.policy.reflect(self.observer, preview, prompt)
                decisions.append(decision)
                with track_adapter_nfe(self.generator) as tail_hook:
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
                        "nfe": _format_nfe_telemetry(
                            total_nfe_hook,
                            prefix_nfe=prefix_nfe,
                            preview_nfe=prev_hook["total"],
                            tail_nfe=tail_hook["total"],
                        ),
                    },
                )

            # Optional two-stage forward-then-rewind escalation when escalation_rewind_progress is set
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
                with track_adapter_nfe(self.generator) as prev_hook:
                    if cfg.reuse_preview_step and not cfg.lookahead_use_heun:
                        preview, next_native_state, cached_p0 = self.generator.lookahead_preview_with_cache(
                            state_p0,
                            orig_cond,
                            null_cond,
                            cfg.guidance_scale,
                            steps=cfg.lookahead_steps,
                            cfg_interval=cfg.cfg_interval,
                        )
                        cached_clean = cached_p0
                    else:
                        preview = self._lookahead_preview(state_p0, orig_cond, null_cond)
                        next_native_state = state_p0
                preview_sec = time.perf_counter() - t_prev0
                previews.append(preview)

                t_v1 = time.perf_counter()
                decision = self.policy.reflect(self.observer, preview, prompt)
                vlm1_sec = time.perf_counter() - t_v1
                decisions.append(decision)

                if decision.outcome != "edit" or not decision.instruction:
                    t_tail0 = time.perf_counter()
                    with track_adapter_nfe(self.generator) as tail_hook:
                        final_tensor = self.generator.continue_native(
                            next_native_state,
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
                            "nfe": _format_nfe_telemetry(
                                total_nfe_hook,
                                prefix_nfe=prefix_nfe,
                                preview_nfe=prev_hook["total"],
                                tail_nfe=tail_hook["total"],
                            ),
                            "stage_timings": {
                                "prefix_sec": round(prefix_sec, 4),
                                "preview_sec": round(preview_sec, 4),
                                "vlm_1_sec": round(vlm1_sec, 4),
                                "tail_sec": round(tail_sec, 4),
                            },
                        },
                    )

                t_f0 = time.perf_counter()
                fwd_transition = IsochronicTransitionV2(replace(cfg.transition, rewind_progress=None))
                edit_cond = self._build_edit_condition(prompt, decision)
                tail_cond_1 = self._resolve_tail_condition(prompt, orig_cond, decision)
                tr_fwd = fwd_transition.apply(
                    self.generator,
                    state_p0,
                    edit_cond,
                    orig_cond,
                    null_cond,
                    tail_cond=tail_cond_1,
                    cached_native_clean=cached_clean,
                    generator=torch.Generator(device="cpu").manual_seed(int(seed) * 97),
                    native_guidance_scale=cfg.guidance_scale,
                    native_cfg_interval=cfg.cfg_interval,
                )
                transitions.append(tr_fwd)
                with track_adapter_nfe(self.generator) as tail1_hook:
                    fwd_tensor = self.generator.continue_native(
                        tr_fwd.state,
                        tail_cond_1,
                        null_cond,
                        cfg.guidance_scale,
                        cfg_interval=cfg.cfg_interval,
                    )
                fwd_img = self.generator.decode_preview(fwd_tensor)
                fwd_sec = time.perf_counter() - t_f0
                previews.append(fwd_img)

                t_v2 = time.perf_counter()
                verify_decision = self.policy.reflect(self.observer, fwd_img, prompt)
                vlm2_sec = time.perf_counter() - t_v2
                decisions.append(verify_decision)
                if verify_decision.outcome != "edit" or not verify_decision.instruction:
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
                            "nfe": _format_nfe_telemetry(
                                total_nfe_hook,
                                prefix_nfe=prefix_nfe,
                                preview_nfe=prev_hook["total"],
                                bridge_nfe=tr_fwd.telemetry["bridge_nfe"],
                                restart_draft_nfe=tr_fwd.telemetry["draft_nfe"],
                                tail_nfe=tail1_hook["total"],
                            ),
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
                edit_cond_2 = self._build_edit_condition(prompt, verify_decision)
                tail_cond_2 = self._resolve_tail_condition(prompt, orig_cond, verify_decision)
                rew_transition = IsochronicTransitionV2(
                    replace(cfg.transition, rewind_progress=float(cfg.escalation_rewind_progress))
                )
                tr_rew = rew_transition.apply(
                    self.generator,
                    state_p0,
                    edit_cond_2,
                    orig_cond,
                    null_cond,
                    tail_cond=tail_cond_2,
                    cached_native_clean=cached_clean,
                    generator=torch.Generator(device="cpu").manual_seed(int(seed) * 97 + 1),
                    native_guidance_scale=cfg.guidance_scale,
                    native_cfg_interval=cfg.cfg_interval,
                )
                transitions.append(tr_rew)
                with track_adapter_nfe(self.generator) as tail2_hook:
                    final_tensor = self.generator.continue_native(
                        tr_rew.state,
                        tail_cond_2,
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
                        "nfe": _format_nfe_telemetry(
                            total_nfe_hook,
                            prefix_nfe=prefix_nfe,
                            preview_nfe=prev_hook["total"],
                            bridge_nfe=sum(t.telemetry["bridge_nfe"] for t in transitions),
                            restart_draft_nfe=sum(t.telemetry["draft_nfe"] for t in transitions),
                            tail_nfe=tail1_hook["total"] + tail2_hook["total"],
                        ),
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

            # Canonical Unified Action-Free, Seed-Preserving State-Transition Loop for Arm C
            if arm == "C_reflective":
                if self.observer is None:
                    raise ValueError("Arm C_reflective requires an ObserverBackend")
                state_p0 = state.detach_clone()
                t_prev0 = time.perf_counter()
                with track_adapter_nfe(self.generator) as prev_hook:
                    if cfg.reuse_preview_step and not cfg.lookahead_use_heun:
                        preview, next_native_state, cached_p0 = self.generator.lookahead_preview_with_cache(
                            state_p0,
                            orig_cond,
                            null_cond,
                            cfg.guidance_scale,
                            steps=cfg.lookahead_steps,
                            cfg_interval=cfg.cfg_interval,
                        )
                        cached_clean = cached_p0
                    else:
                        preview = self._lookahead_preview(state_p0, orig_cond, null_cond)
                        next_native_state = state_p0
                        cached_p0 = cached_clean
                preview_sec = time.perf_counter() - t_prev0
                previews.append(preview)

                t_v1 = time.perf_counter()
                decision = self.policy.reflect(self.observer, preview, prompt)
                vlm_sec_total = time.perf_counter() - t_v1
                decisions.append(decision)

                if decision.outcome != "edit" or not decision.instruction:
                    t_tail0 = time.perf_counter()
                    with track_adapter_nfe(self.generator) as tail_hook:
                        final_tensor = self.generator.continue_native(
                            next_native_state,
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
                            "nfe": _format_nfe_telemetry(
                                total_nfe_hook,
                                prefix_nfe=prefix_nfe,
                                preview_nfe=prev_hook["total"],
                                tail_nfe=tail_hook["total"],
                            ),
                            "stage_timings": {
                                "prefix_sec": round(prefix_sec, 4),
                                "preview_sec": round(preview_sec, 4),
                                "vlm_sec": round(vlm_sec_total, 4),
                                "tail_sec": round(tail_sec, 4),
                            },
                        },
                    )

                ref_clean = (
                    cached_p0
                    if cached_p0 is not None
                    else self.generator.predict_clean(state_p0.tensor, p0, orig_cond, use_corrector=False)
                )
                eps_anchor = self.generator.geometry.extract_eps_anchor(state_p0.tensor, p0, ref_clean)

                curr_state = state_p0
                curr_ref = ref_clean
                curr_decision = decision
                curr_tensor = ref_clean
                curr_img = preview
                edit_sec_total = 0.0
                tail_nfe_total = 0
                max_rounds = max(1, int(cfg.max_corrections))

                for round_idx in range(max_rounds):
                    t_e0 = time.perf_counter()
                    edit_cond = self._build_edit_condition(prompt, curr_decision)
                    tail_cond = self._resolve_tail_condition(prompt, orig_cond, curr_decision)
                    tr = self.transition.apply(
                        self.generator,
                        curr_state,
                        edit_cond,
                        orig_cond,
                        null_cond,
                        tail_cond=tail_cond,
                        cached_native_clean=curr_ref,
                        generator=torch.Generator(device="cpu").manual_seed(int(seed) * 97 + round_idx),
                        native_guidance_scale=cfg.guidance_scale,
                        native_cfg_interval=cfg.cfg_interval,
                    )
                    transitions.append(tr)
                    with track_adapter_nfe(self.generator) as tail_hook:
                        curr_tensor = self.generator.continue_native(
                            tr.state,
                            tail_cond,
                            null_cond,
                            cfg.guidance_scale,
                            cfg_interval=cfg.cfg_interval,
                        )
                    tail_nfe_total += tail_hook["total"]
                    curr_img = self.generator.decode_preview(curr_tensor)
                    edit_sec_total += time.perf_counter() - t_e0

                    if round_idx + 1 >= max_rounds:
                        break

                    previews.append(curr_img)
                    t_vn = time.perf_counter()
                    next_dec = self.policy.reflect(self.observer, curr_img, prompt)
                    vlm_sec_total += time.perf_counter() - t_vn
                    decisions.append(next_dec)
                    if next_dec.outcome != "edit" or not next_dec.instruction:
                        break

                    curr_state = LatentState(
                        tensor=self.generator.geometry.interpolate(curr_tensor, eps_anchor, p0),
                        progress=p0,
                        valid_mask=state_p0.valid_mask,
                    )
                    curr_ref = curr_tensor
                    curr_decision = next_dec

                return PipelineResult(
                    image=curr_img,
                    final_tensor=curr_tensor,
                    preview_images=previews,
                    decisions=decisions,
                    transitions=transitions,
                    arm=arm,
                    telemetry={
                        "wall_seconds": round(time.perf_counter() - t_start, 4),
                        "triggered": True,
                        "escalated": len(transitions) > 1,
                        "num_corrections": len(transitions),
                        "nfe": _format_nfe_telemetry(
                            total_nfe_hook,
                            prefix_nfe=prefix_nfe,
                            preview_nfe=prev_hook["total"],
                            bridge_nfe=sum(t.telemetry["bridge_nfe"] for t in transitions),
                            restart_draft_nfe=sum(t.telemetry["draft_nfe"] for t in transitions),
                            tail_nfe=tail_nfe_total,
                        ),
                        "stage_timings": {
                            "prefix_sec": round(prefix_sec, 4),
                            "preview_sec": round(preview_sec, 4),
                            "vlm_sec": round(vlm_sec_total, 4),
                            "edit_sec": round(edit_sec_total, 4),
                        },
                    },
                )

            # Controlled causal arms (D_oracle_feedback, E_shuffled_feedback)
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
                raise ValueError(f"Unsupported arm: {arm}")

            decisions.append(decision)
            edit_cond = self._build_edit_condition(prompt, decision)
            tr = self.transition.apply(
                self.generator,
                state,
                edit_cond,
                orig_cond,
                null_cond,
                cached_native_clean=cached_clean,
                generator=torch.Generator(device="cpu").manual_seed(int(seed) * 97),
                native_guidance_scale=cfg.guidance_scale,
                native_cfg_interval=cfg.cfg_interval,
            )
            transitions.append(tr)
            with track_adapter_nfe(self.generator) as tail_hook:
                final_tensor = self.generator.continue_native(
                    tr.state,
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
                    "triggered": True,
                    "escalated": False,
                    "num_corrections": 1,
                    "nfe": _format_nfe_telemetry(
                        total_nfe_hook,
                        prefix_nfe=prefix_nfe,
                        bridge_nfe=tr.telemetry["bridge_nfe"],
                        restart_draft_nfe=tr.telemetry["draft_nfe"],
                        tail_nfe=tail_hook["total"],
                    ),
                },
            )
