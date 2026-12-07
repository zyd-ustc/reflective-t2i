"""Model-agnostic ReflectiveT2IPipeline supporting causal arms (A-E) with decoupled observation/editing and exact NFE accounting."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Literal

import torch

from .contracts import (
    ConditionBundle,
    ConditionMode,
    KeepBestMode,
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
    tail_nfe: int = 0,
) -> dict[str, Any]:
    return {
        "convention": "backbone_forwards_cond_and_uncond_separate",
        "prefix_nfe": int(prefix_nfe),
        "preview_nfe": int(preview_nfe),
        "bridge_nfe": int(bridge_nfe),
        "tail_nfe": int(tail_nfe),
        "total_nfe": int(total_hook["total"]),
        "base_nfe": int(total_hook["base"]),
        "corrector_nfe": int(total_hook["corrector"]),
    }


@dataclass
class PipelineConfig:
    read_progress: float = 0.24
    stop_progress: float = 0.16
    lookahead_steps: int = 3
    reuse_preview_step: bool = True
    guidance_scale: float = 4.0
    cfg_interval: tuple[float, float] = (0.0, 0.80)
    max_corrections: int = 2
    condition_mode: ConditionMode = "native_prompt_plus_feedback"
    concise_imperative: bool = True
    use_rewrite_in_tail: bool = True
    stateful_r2: bool = True
    keep_best_mode: KeepBestMode = "r2_only"
    keep_best_max_tokens: int = 48
    transition: TransitionConfig = field(default_factory=TransitionConfig)
    reflection: ReflectionPolicyConfig = field(default_factory=ReflectionPolicyConfig)


class ReflectiveT2IPipeline:
    """Action-free closed-loop pipeline with Observation–Editing Noise-Level Decoupling.

    Flow:
      1. High-SNR observation at `read_progress` (e.g. `p0 = 0.24`) with 3-step cached lookahead preview.
      2. Compact VLM visual audit (single pass, no CoT) -> early exit from cached `z_{p_next}` if satisfied.
      3. Manifold-preserving rewind (`p0 -> rewind_progress = 0.06`) -> early-window Flow Bridge LoRA
         (`[0.06, 0.16]`) -> frozen native tail (`0.16 -> 1.0`).
      4. Optional Round-2 closed-loop verification with stateful <=16-word refinement, fresh-noise
         re-projection to `p0`, and conservative zero-train pairwise Keep-Best (`r2_only`).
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
        state: LatentState,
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

            # Shared native prefix 0 -> p0
            t_pref0 = time.perf_counter()
            with track_adapter_nfe(self.generator) as pref_hook:
                state, _ = self.generator.sample_until(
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

            # Arm B: Outer-loop VLM + Prompt Rewrite + Independent-Seed Resample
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
                        z_resample = self.generator.sample_initial_noise(seed=int(seed) + 1000)
                        state_rw, _ = self.generator.sample_until(
                            z_resample,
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

            # Arm C: Unified Action-Free Reflective Closed-Loop Pipeline
            if arm == "C_reflective":
                if self.observer is None:
                    raise ValueError("Arm C_reflective requires an ObserverBackend")
                state_p0 = state.detach_clone()
                t_prev0 = time.perf_counter()
                with track_adapter_nfe(self.generator) as prev_hook:
                    if cfg.reuse_preview_step:
                        preview, next_native_state, _ = self.generator.lookahead_preview_with_cache(
                            state_p0,
                            orig_cond,
                            null_cond,
                            cfg.guidance_scale,
                            steps=cfg.lookahead_steps,
                            cfg_interval=cfg.cfg_interval,
                        )
                    else:
                        preview = self._lookahead_preview(state_p0, orig_cond, null_cond)
                        next_native_state = state_p0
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

                curr_state = state_p0
                curr_decision = decision
                curr_tensor = state_p0.tensor
                curr_img = preview
                attempted_instructions: list[str] = []
                keep_best_judgments: list[dict[str, Any]] = []
                rolled_back_rounds: list[int] = []
                edit_sec_total = 0.0
                vlm_judge_sec_total = 0.0
                tail_nfe_total = 0
                max_rounds = max(1, int(cfg.max_corrections))
                kb_mode = str(cfg.keep_best_mode or "none")

                for round_idx in range(max_rounds):
                    prev_round_tensor = curr_tensor
                    prev_round_img = curr_img
                    t_e0 = time.perf_counter()
                    edit_cond = self._build_edit_condition(prompt, curr_decision)
                    tail_cond = self._resolve_tail_condition(prompt, orig_cond, curr_decision)
                    attempted_instructions.append(curr_decision.instruction)
                    tr = self.transition.apply(
                        self.generator,
                        curr_state,
                        edit_cond,
                        orig_cond,
                        null_cond,
                        generator=torch.Generator(device="cpu").manual_seed(int(seed) * 97 + round_idx),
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

                    if kb_mode == "r1_and_r2" and round_idx == 0:
                        t_nat_kb = time.perf_counter()
                        with track_adapter_nfe(self.generator) as nat_tail_hook:
                            nat_tensor = self.generator.continue_native(
                                next_native_state,
                                orig_cond,
                                null_cond,
                                cfg.guidance_scale,
                                cfg_interval=cfg.cfg_interval,
                            )
                        tail_nfe_total += nat_tail_hook["total"]
                        nat_img = self.generator.decode_preview(nat_tensor)
                        edit_sec_total += time.perf_counter() - t_nat_kb
                        t_j0 = time.perf_counter()
                        judge = self.policy.choose_better(
                            self.observer,
                            nat_img,
                            curr_img,
                            prompt,
                            round_idx=1,
                            max_new_tokens=cfg.keep_best_max_tokens,
                        )
                        vlm_judge_sec_total += time.perf_counter() - t_j0
                        keep_best_judgments.append(judge.__dict__)
                        if judge.rolled_back:
                            curr_tensor = nat_tensor
                            curr_img = nat_img
                            rolled_back_rounds.append(1)
                    elif kb_mode in ("r2_only", "r1_and_r2") and round_idx >= 1:
                        t_j0 = time.perf_counter()
                        judge = self.policy.choose_better(
                            self.observer,
                            prev_round_img,
                            curr_img,
                            prompt,
                            round_idx=round_idx + 1,
                            max_new_tokens=cfg.keep_best_max_tokens,
                        )
                        vlm_judge_sec_total += time.perf_counter() - t_j0
                        keep_best_judgments.append(judge.__dict__)
                        if judge.rolled_back:
                            curr_tensor = prev_round_tensor
                            curr_img = prev_round_img
                            rolled_back_rounds.append(round_idx + 1)

                    if round_idx + 1 >= max_rounds:
                        break

                    previews.append(curr_img)
                    t_vn = time.perf_counter()
                    next_dec = self.policy.reflect(
                        self.observer,
                        curr_img,
                        prompt,
                        previous_attempts=attempted_instructions if cfg.stateful_r2 else (),
                    )
                    vlm_sec_total += time.perf_counter() - t_vn
                    decisions.append(next_dec)
                    if next_dec.outcome != "edit" or not next_dec.instruction:
                        break

                    # Re-project clean Round-(r) image to p0 using exact unit-variance fresh Gaussian noise
                    # so Round-(r+1) starts cleanly on the native marginal without ghosting Round-0 artifacts.
                    r_gen = torch.Generator(device="cpu").manual_seed(int(seed) + 10007 * (round_idx + 1))
                    eps_fresh = self.generator.geometry.sample_noise(
                        tuple(curr_tensor.shape),
                        device=curr_tensor.device,
                        dtype=torch.float32,
                        generator=r_gen,
                    )
                    curr_state = LatentState(
                        tensor=self.generator.geometry.interpolate(curr_tensor, eps_fresh, p0),
                        progress=p0,
                        valid_mask=state_p0.valid_mask,
                    )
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
                        "num_corrections": len(transitions),
                        "stateful_r2": bool(cfg.stateful_r2),
                        "keep_best_mode": kb_mode,
                        "keep_best_judgments": keep_best_judgments,
                        "rolled_back_rounds": rolled_back_rounds,
                        "nfe": _format_nfe_telemetry(
                            total_nfe_hook,
                            prefix_nfe=prefix_nfe,
                            preview_nfe=prev_hook["total"],
                            bridge_nfe=sum(t.telemetry["bridge_nfe"] for t in transitions),
                            tail_nfe=tail_nfe_total,
                        ),
                        "stage_timings": {
                            "prefix_sec": round(prefix_sec, 4),
                            "preview_sec": round(preview_sec, 4),
                            "vlm_sec": round(vlm_sec_total, 4),
                            "vlm_judge_sec": round(vlm_judge_sec_total, 4),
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
                generator=torch.Generator(device="cpu").manual_seed(int(seed) * 97),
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
                    "num_corrections": 1,
                    "nfe": _format_nfe_telemetry(
                        total_nfe_hook,
                        prefix_nfe=prefix_nfe,
                        bridge_nfe=tr.telemetry["bridge_nfe"],
                        tail_nfe=tail_hook["total"],
                    ),
                },
            )
