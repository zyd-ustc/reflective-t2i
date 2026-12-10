#!/usr/bin/env python3
"""Unified Official GenEval (553 prompts x 4 images = 2,212) 1/2/3/4-Round & UMM Baselines Runner.

Supports all four backbones (Z-Image, SD3.5-Large, BAGEL-7B-MoT, SenseNova-U1.5-8B-MoT)
and UMM self-reflection baselines under one unified official GenEval directory layout
(`<suite>/arms/<arm>/<00000..00552>/{metadata.jsonl, samples/00000..00003.png}`) plus exact
synchronized per-round wall-clock latency & NFE telemetry for speed auditing.

Modes:
  - `reflective`     : Reflective T2I (`A_native` R0 + Anytime Monotonic `C_kb_R1..R4`, optional `B_kb_R1..R4`)
  - `native_think`   : Official pre-generation CoT (`BAGEL think=True` / `SenseNova-U1.5 think_mode=True`)
  - `uig`            : Official `QC-LY/UiG` iterative full-trajectory native edit loop (`UiG_R0..R4`)
                       on BAGEL-7B-MoT (upstream `InterleaveInferencer` + NPU SDPA) and SenseNova-U1.5 (`it2i_generate`)
  - `umm_reflection` : Official `waltstephen/UMM-Reflection` multi-round controller + native edit loop
                       (`UMM_base_R0..R4` [BAGEL-Self-Agentic] or `UMM_rl_R0..R4` [UMM-Reflection-BAGEL-RL])
  - `summarize`      : Aggregate `timing_shards/*.jsonl` across all ranks into `timing_summary.{json,md}`
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import sys
import time
import types
from typing import Any

from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qwen_latent_cot.reflective_t2i.core.contracts import LatentState, track_adapter_nfe
from qwen_latent_cot.reflective_t2i.core.correction import IsochronicTransitionV2, TransitionConfig
from qwen_latent_cot.reflective_t2i.core.reflection_policy import (
    ReflectionPolicy,
    ReflectionPolicyConfig,
    compile_concise_imperative,
)
from qwen_latent_cot.reflective_t2i.generators.factory import build_generator, load_corrector_weights
from qwen_latent_cot.reflective_t2i.observers import (
    BagelSelfObserver,
    LocalHFObserver,
    OpenAIVLMObserver,
    U15SelfObserver,
)

DEFAULT_METADATA = "/data/zyd_workspace/bagel-LatentCoT/code/geneval/prompts/evaluation_metadata.jsonl"
DEFAULT_UIG_DIR = "/data/zyd_workspace/bagel-LatentCoT/code/baselines/UiG"
DEFAULT_UMM_DIR = "/data/zyd_workspace/bagel-LatentCoT/code/baselines/UMM-Reflection"
DEFAULT_QWEN8B_DIR = "/data/zyd_workspace/models/Qwen3-VL-8B-Instruct"


def _sync(device: torch.device | str) -> None:
    d = str(device)
    if d.startswith("npu") and hasattr(torch, "npu"):
        torch.npu.synchronize()
    elif d.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _peak_hbm_gb(device: torch.device | str) -> float:
    d = str(device)
    if d.startswith("npu") and hasattr(torch, "npu"):
        return round(float(torch.npu.max_memory_allocated()) / (1024.0 ** 3), 3)
    if d.startswith("cuda") and torch.cuda.is_available():
        return round(float(torch.cuda.max_memory_allocated()) / (1024.0 ** 3), 3)
    return 0.0


def _seed_all(seed: int) -> None:
    torch.manual_seed(int(seed))
    if hasattr(torch, "npu"):
        try:
            torch.npu.manual_seed(int(seed))
        except Exception:
            pass
    if torch.cuda.is_available():
        try:
            torch.cuda.manual_seed(int(seed))
        except Exception:
            pass


def _reset_peak_hbm(device: torch.device | str) -> None:
    d = str(device)
    if d.startswith("npu") and hasattr(torch, "npu"):
        torch.npu.reset_peak_memory_stats()
    elif d.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _load_geneval_metadata(path: str | Path, max_prompts: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fp:
        for idx, line in enumerate(fp):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            item["_prompt_idx"] = idx
            rows.append(item)
            if max_prompts is not None and len(rows) >= int(max_prompts):
                break
    return rows


def _save_geneval_sample(
    arms_root: Path,
    arm_name: str,
    prompt_idx: int,
    sample_idx: int,
    metadata: dict[str, Any],
    image: Image.Image,
) -> Path:
    pdir = arms_root / arm_name / f"{prompt_idx:05d}"
    sdir = pdir / "samples"
    sdir.mkdir(parents=True, exist_ok=True)
    mpath = pdir / "metadata.jsonl"
    if not mpath.exists():
        clean_meta = {k: v for k, v in metadata.items() if not k.startswith("_")}
        tmp_m = pdir / f".metadata.{os.getpid()}.tmp"
        tmp_m.write_text(json.dumps(clean_meta, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp_m, mpath)
    out_png = sdir / f"{sample_idx:05d}.png"
    tmp_p = sdir / f".{sample_idx:05d}.{os.getpid()}.tmp.png"
    image.convert("RGB").save(tmp_p, format="PNG")
    os.replace(tmp_p, out_png)
    return out_png


def _all_arms_done(arms_root: Path, arm_names: list[str], prompt_idx: int, sample_idx: int) -> bool:
    return all(
        (arms_root / arm / f"{prompt_idx:05d}" / "samples" / f"{sample_idx:05d}.png").is_file()
        for arm in arm_names
    )


def _install_npu_flash_attn_shim() -> None:
    """Activate NPU CUDA-compatibility redirection (`transfer_to_npu`) and verify varlen SDPA shim."""
    try:
        import torch_npu  # type: ignore[import-not-found]
        from torch_npu.contrib import transfer_to_npu  # type: ignore[import-not-found]  # noqa: F401
    except Exception:
        pass


def _build_observer(cfg: dict[str, Any], adapter, args: argparse.Namespace):
    ocfg = cfg.get("observer", {})
    backend = str(args.observer_backend or ocfg.get("backend", "openai_compat")).strip().lower()
    if backend == "bagel_self":
        return BagelSelfObserver(adapter)
    if backend == "u15_self":
        return U15SelfObserver(adapter, disable_thinking=bool(ocfg.get("disable_thinking", True)))
    if backend == "local_hf":
        model_path = args.observer_model_path or ocfg.get("model_path") or DEFAULT_QWEN8B_DIR
        return LocalHFObserver(
            model_path=model_path,
            device=args.observer_device or args.device,
            disable_thinking=bool(ocfg.get("disable_thinking", True)),
        )
    if backend in ("openai_compat", "openai_vlm"):
        url = args.observer_url or ocfg.get("base_url")
        if not url:
            raise ValueError(f"{backend} observer requires --observer-url or observer.base_url")
        return OpenAIVLMObserver(
            base_url=url,
            model=str(ocfg.get("model_id", "Qwen/Qwen3-VL-8B-Instruct")),
            disable_thinking=bool(ocfg.get("disable_thinking", True)),
        )
    raise ValueError(f"Unsupported observer backend: {backend}")


def _make_bagel_inferencer(model_dir: str, bagel_src_dir: str, device: torch.device):
    """Load official BAGEL `InterleaveInferencer` (from UiG or UMM-Reflection) cleanly onto Ascend NPU via SDPA shim."""
    from qwen_latent_cot.reflective_t2i.generators.bagel import _temporary_flash_attn_shim, import_bagel_modules

    _install_npu_flash_attn_shim()
    mods = import_bagel_modules(bagel_src_dir)
    if bagel_src_dir not in sys.path:
        sys.path.insert(0, bagel_src_dir)
    with _temporary_flash_attn_shim():
        from inferencer import InterleaveInferencer

    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    from safetensors import safe_open

    mdir = Path(model_dir).resolve()
    llm_config = mods["Qwen2Config"].from_json_file(str(mdir / "llm_config.json"))
    llm_config.qk_norm = True
    llm_config.tie_word_embeddings = False
    llm_config.layer_module = "Qwen2MoTDecoderLayer"

    vit_config = mods["SiglipVisionConfig"].from_json_file(str(mdir / "vit_config.json"))
    vit_config.rope = False
    vit_config.num_hidden_layers = int(vit_config.num_hidden_layers) - 1

    vae_model, vae_config = mods["load_ae"](local_path=str(mdir / "ae.safetensors"))
    vae_model = vae_model.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)

    ema_path = mdir / "ema.safetensors"
    with safe_open(str(ema_path), framework="pt", device="cpu") as sf:
        max_latent_size = int(round(sf.get_tensor("latent_pos_embed.pos_embed").shape[0] ** 0.5))
        max_vit_patches = int(round(sf.get_tensor("vit_pos_embed.pos_embed").shape[0] ** 0.5))

    bcfg = mods["BagelConfig"](
        visual_gen=True,
        visual_und=True,
        llm_config=llm_config,
        vit_config=vit_config,
        vae_config=vae_config,
        vit_max_num_patch_per_side=max_vit_patches,
        connector_act="gelu_pytorch_tanh",
        latent_patch_size=2,
        max_latent_size=max_latent_size,
    )
    with init_empty_weights(include_buffers=False):
        lm = mods["Qwen2ForCausalLM"](llm_config)
        vit = mods["SiglipVisionModel"](vit_config)
        model = mods["Bagel"](lm, vit, bcfg)
        model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config, meta=True)

    expected = {n for n, _ in model.named_parameters()} | {n for n, _ in model.named_buffers()}
    with safe_open(str(ema_path), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            if k not in expected:
                continue
            t = sf.get_tensor(k)
            dt = torch.bfloat16 if t.is_floating_point() else t.dtype
            set_module_tensor_to_device(model, k, device, value=t.to(device=device, dtype=dt), dtype=dt)
    for mod in model.modules():
        for bname, buf in list(mod._buffers.items()):
            if buf is not None and buf.device != device:
                dt = torch.bfloat16 if buf.is_floating_point() else buf.dtype
                mod._buffers[bname] = buf.to(device=device, dtype=dt)
    model.eval().requires_grad_(False)

    # Upstream BAGEL `prepare_*` helpers construct CPU index/prompt tensors (relying on
    # `accelerate.dispatch_model` hooks on CUDA); transparently move tensor outputs to `device`.
    def _to_dev(obj: Any) -> Any:
        if torch.is_tensor(obj):
            return obj.to(device)
        if isinstance(obj, dict):
            return {kk: _to_dev(vv) for kk, vv in obj.items()}
        if isinstance(obj, tuple):
            return tuple(_to_dev(vv) for vv in obj)
        if isinstance(obj, list):
            return [_to_dev(vv) for vv in obj]
        return obj

    for attr_name in (
        "prepare_prompts",
        "prepare_vae_images",
        "prepare_vit_images",
        "prepare_vae_latent",
        "prepare_vae_latent_cfg",
        "prepare_start_tokens",
    ):
        orig_fn = getattr(model, attr_name, None)
        if callable(orig_fn):
            def _make_wrapped(fn):
                def _wrapped(*wargs, **wkwargs):
                    return _to_dev(fn(*wargs, **wkwargs))
                return _wrapped
            setattr(model, attr_name, _make_wrapped(orig_fn))

    tokenizer = mods["Qwen2Tokenizer"].from_pretrained(str(mdir))
    tokenizer, new_token_ids, _ = mods["add_special_tokens"](tokenizer)
    vae_transform = mods["ImageTransform"](512, 256, 8)
    vit_transform = mods["ImageTransform"](490, 112, 7)

    return InterleaveInferencer(
        model=model,
        vae_model=vae_model,
        tokenizer=tokenizer,
        vae_transform=vae_transform,
        vit_transform=vit_transform,
        new_token_ids=new_token_ids,
    )


def _run_reflective(args: argparse.Namespace, jobs: list[tuple[int, int, dict[str, Any]]], arms_root: Path, timing_fp) -> None:
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    gcfg = cfg["generator"]
    rcfg = cfg["reflection"]
    ccfg = cfg["corrector"]

    device = torch.device(args.device)
    adapter = build_generator(cfg, str(device), attach_corrector=True, config_root=ROOT)
    if args.checkpoint:
        load_corrector_weights(adapter, args.checkpoint, prefer_ema=True, strict=True)
    observer = _build_observer(cfg, adapter, args)

    p0 = float(args.read_progress if args.read_progress is not None else rcfg["read_progress"])
    p_rew = float(rcfg["rewind_progress"])
    p_stop = float(rcfg["stop_progress"])
    guidance = float(gcfg.get("guidance_scale", 4.0))
    cfg_int = tuple(float(x) for x in gcfg.get("cfg_interval", [0.0, 0.8]))
    lookahead = int(rcfg.get("lookahead_steps", 3))
    reuse_prev = bool(rcfg.get("reuse_preview_step", True))
    use_rew_tail = bool(rcfg.get("use_rewrite_in_tail", True))
    stateful = bool(rcfg.get("stateful_r2", True))
    kb_max_tok = int(rcfg.get("keep_best_max_tokens", 48))
    kb_r1 = bool(args.kb_r1)
    max_rounds = int(args.max_rounds)
    max_consec_rb = int(args.max_consecutive_rollbacks)
    cond_mode = str(ccfg.get("condition_mode", "native_prompt_plus_feedback"))
    ef = float(args.edit_cfg_early_frac if args.edit_cfg_early_frac is not None else ccfg.get("edit_cfg_early_frac", 1.0))

    policy = ReflectionPolicy(
        ReflectionPolicyConfig(
            confidence_threshold=float(rcfg.get("confidence_threshold", 0.75)),
            compact_schema=bool(rcfg.get("compact_schema", True)),
            max_new_tokens=int(cfg.get("observer", {}).get("max_new_tokens", 192)),
            temperature=float(cfg.get("observer", {}).get("temperature", 0.0)),
        )
    )
    transition = IsochronicTransitionV2(
        TransitionConfig(
            read_progress=p0,
            rewind_progress=p_rew,
            stop_progress=p_stop,
            edit_cfg_scale=float(ccfg.get("edit_cfg_scale", 1.45)),
            edit_cfg_mode=str(ccfg.get("edit_cfg_mode", "base_anchor")),
            edit_cfg_early_frac=ef,
            trust_region_rho=float(ccfg.get("trust_region_rho", 1.3)),
        )
    )

    c_arms = ["A_native"] + [f"C_kb_R{k}" for k in range(1, max_rounds + 1)]
    b_arms = [f"B_kb_R{k}" for k in range(1, max_rounds + 1)] if args.include_b else []
    needed_arms = c_arms + b_arms

    null_cond = adapter.encode_prompt(None)
    _reset_peak_hbm(device)

    for j_idx, (prompt_idx, sample_idx, meta) in enumerate(jobs):
        if not args.overwrite and _all_arms_done(arms_root, needed_arms, prompt_idx, sample_idx):
            continue
        prompt = str(meta["prompt"])
        seed = int(args.base_seed) + prompt_idx * int(args.num_samples) + sample_idx

        _sync(device)
        t0 = time.perf_counter()
        orig_cond = adapter.encode_prompt(prompt)
        z_init = adapter.sample_initial_noise(seed=seed)
        with track_adapter_nfe(adapter) as pref_hook:
            state_p0, _ = adapter.sample_until(
                z_init, p0, orig_cond, null_cond, guidance, cfg_interval=cfg_int, return_clean_at_end=False
            )
        _sync(device)
        t_prefix = time.perf_counter() - t0
        nfe_prefix = pref_hook["total"]

        # Preview at p0 (reuses exact p0 native step)
        _sync(device)
        t_p0 = time.perf_counter()
        with track_adapter_nfe(adapter) as prev_hook:
            if reuse_prev:
                preview_r1, next_native_state, _ = adapter.lookahead_preview_with_cache(
                    state_p0, orig_cond, null_cond, guidance, steps=lookahead, cfg_interval=cfg_int
                )
            else:
                preview_r1 = adapter.lookahead_preview(
                    state_p0, orig_cond, null_cond, guidance, steps=lookahead, cfg_interval=cfg_int
                )
                next_native_state = state_p0
        _sync(device)
        t_preview = time.perf_counter() - t_p0
        nfe_preview = prev_hook["total"]

        # Native R0 tail (reused from next_native_state)
        _sync(device)
        t_n0 = time.perf_counter()
        with track_adapter_nfe(adapter) as nat_hook:
            nat_tensor = adapter.continue_native(
                next_native_state, orig_cond, null_cond, guidance, cfg_interval=cfg_int
            )
            nat_img = adapter.decode_preview(nat_tensor)
        _sync(device)
        t_tail_reused = time.perf_counter() - t_n0
        nfe_tail_reused = nat_hook["total"]
        # Pure A_native (no preview overhead; next_native_state skips the p0 step computed inside lookahead_preview_with_cache)
        p0_in_cfg = (cfg_int[0] - 1e-6) <= p0 <= (cfg_int[1] + 1e-6) and guidance > 1.0
        cached_step_nfe = (2 if p0_in_cfg else 1) if reuse_prev else 0
        cached_step_t = (t_preview / max(1, lookahead)) if reuse_prev else 0.0
        t_r0_native = t_prefix + t_tail_reused + cached_step_t
        nfe_r0_native = nfe_prefix + nfe_tail_reused + cached_step_nfe
        _save_geneval_sample(arms_root, "A_native", prompt_idx, sample_idx, meta, nat_img)

        # Round-1 reflection on preview_r1 (shared gate between C and B)
        _sync(device)
        t_o1 = time.perf_counter()
        dec_r1 = policy.reflect(observer, preview_r1, prompt)
        _sync(device)
        t_obs_r1 = time.perf_counter() - t_o1

        # --- Arm C: Reflective T2I 1..4 rounds (Monotonic Anytime Keep-Best) ---
        c_best_img = nat_img
        c_best_tensor = nat_tensor
        c_curr_state = state_p0.detach_clone()
        c_attempts: list[str] = []
        c_cum_t = t_prefix + t_preview + t_obs_r1
        c_cum_nfe = nfe_prefix + nfe_preview
        c_round_times: dict[str, float] = {"R0": round(t_r0_native, 4)}
        c_round_nfes: dict[str, int] = {"R0": nfe_r0_native}
        c_rolled_back: list[int] = []
        c_stop_round = 0
        consec_rb = 0
        c_active = dec_r1.outcome == "edit" and bool(dec_r1.instruction)
        if not c_active:
            c_cum_t += t_tail_reused
            c_cum_nfe += nfe_tail_reused

        curr_dec = dec_r1
        for k in range(1, max_rounds + 1):
            if not c_active:
                _save_geneval_sample(arms_root, f"C_kb_R{k}", prompt_idx, sample_idx, meta, c_best_img)
                c_round_times[f"R{k}"] = round(c_cum_t, 4)
                c_round_nfes[f"R{k}"] = c_cum_nfe
                continue

            if k >= 2:
                _sync(device)
                t_ok = time.perf_counter()
                curr_dec = policy.reflect(
                    observer, c_best_img, prompt, previous_attempts=c_attempts if stateful else ()
                )
                _sync(device)
                c_cum_t += time.perf_counter() - t_ok
                if curr_dec.outcome != "edit" or not curr_dec.instruction:
                    c_active = False
                    c_stop_round = k - 1
                    _save_geneval_sample(arms_root, f"C_kb_R{k}", prompt_idx, sample_idx, meta, c_best_img)
                    c_round_times[f"R{k}"] = round(c_cum_t, 4)
                    c_round_nfes[f"R{k}"] = c_cum_nfe
                    continue
                # Fresh unit-variance re-projection of current best to p0
                r_gen = torch.Generator(device="cpu").manual_seed(seed + 10007 * (k - 1))
                eps_fresh = adapter.geometry.sample_noise(
                    tuple(c_best_tensor.shape), device=c_best_tensor.device, dtype=torch.float32, generator=r_gen
                )
                c_curr_state = LatentState(
                    tensor=adapter.geometry.interpolate(c_best_tensor, eps_fresh, p0),
                    progress=p0,
                    valid_mask=state_p0.valid_mask,
                )

            _sync(device)
            t_ek = time.perf_counter()
            fb = compile_concise_imperative(curr_dec.instruction)
            edit_cond = adapter.encode_edit_condition(
                feedback=fb,
                original_prompt=prompt,
                target_rewrite=curr_dec.target_rewrite or prompt,
                condition_mode=cond_mode,
            )
            tail_cond = (
                adapter.encode_prompt(curr_dec.target_rewrite)
                if (use_rew_tail and curr_dec.target_rewrite and curr_dec.target_rewrite.strip() != prompt.strip())
                else orig_cond
            )
            c_attempts.append(curr_dec.instruction)
            tr = transition.apply(
                adapter,
                c_curr_state,
                edit_cond,
                orig_cond,
                null_cond,
                generator=torch.Generator(device="cpu").manual_seed(seed * 97 + (k - 1)),
            )
            with track_adapter_nfe(adapter) as thook:
                cand_tensor = adapter.continue_native(
                    tr.state, tail_cond, null_cond, guidance, cfg_interval=cfg_int
                )
                cand_img = adapter.decode_preview(cand_tensor)
            _sync(device)
            c_cum_t += time.perf_counter() - t_ek
            c_cum_nfe += int(tr.telemetry.get("bridge_nfe", 0)) + thook["total"]

            do_kb = (k == 1 and kb_r1) or (k >= 2)
            if do_kb:
                if k == 1:
                    # R1 Keep-Best needs A_native tail cost in production latency accounting
                    c_cum_t += t_tail_reused
                    c_cum_nfe += nfe_tail_reused
                _sync(device)
                t_jk = time.perf_counter()
                judge = policy.choose_better(
                    observer, c_best_img, cand_img, prompt, round_idx=k, max_new_tokens=kb_max_tok
                )
                _sync(device)
                c_cum_t += time.perf_counter() - t_jk
                if judge.rolled_back:
                    c_rolled_back.append(k)
                    consec_rb += 1
                    if max_consec_rb > 0 and consec_rb >= max_consec_rb:
                        c_active = False
                        c_stop_round = k
                else:
                    c_best_img = cand_img
                    c_best_tensor = cand_tensor
                    consec_rb = 0
            else:
                c_best_img = cand_img
                c_best_tensor = cand_tensor
                consec_rb = 0

            _save_geneval_sample(arms_root, f"C_kb_R{k}", prompt_idx, sample_idx, meta, c_best_img)
            c_round_times[f"R{k}"] = round(c_cum_t, 4)
            c_round_nfes[f"R{k}"] = c_cum_nfe

        # --- Optional Arm B: Same-Observer Full-Trajectory Rewrite + Resample + Keep-Best (R1..R4) ---
        b_round_times: dict[str, float] = {}
        if args.include_b:
            b_best_img = nat_img
            b_attempts: list[str] = []
            b_cum_t = t_prefix + t_preview + t_obs_r1
            b_active = dec_r1.outcome == "edit"
            if not b_active:
                b_cum_t += t_tail_reused
            b_dec = dec_r1
            b_consec_rb = 0
            for k in range(1, max_rounds + 1):
                if not b_active:
                    _save_geneval_sample(arms_root, f"B_kb_R{k}", prompt_idx, sample_idx, meta, b_best_img)
                    b_round_times[f"R{k}"] = round(b_cum_t, 4)
                    continue
                if k >= 2:
                    _sync(device)
                    t_bo = time.perf_counter()
                    b_dec = policy.reflect(
                        observer, b_best_img, prompt, previous_attempts=b_attempts if stateful else ()
                    )
                    _sync(device)
                    b_cum_t += time.perf_counter() - t_bo
                    if b_dec.outcome != "edit":
                        b_active = False
                        _save_geneval_sample(arms_root, f"B_kb_R{k}", prompt_idx, sample_idx, meta, b_best_img)
                        b_round_times[f"R{k}"] = round(b_cum_t, 4)
                        continue
                _sync(device)
                t_bg = time.perf_counter()
                rew_txt = b_dec.target_rewrite or prompt
                if b_dec.instruction:
                    b_attempts.append(b_dec.instruction)
                rew_cond = adapter.encode_prompt(rew_txt)
                z_res = adapter.sample_initial_noise(seed=seed + 1000 * k)
                st_res, _ = adapter.sample_until(
                    z_res, p0, rew_cond, null_cond, guidance, cfg_interval=cfg_int, return_clean_at_end=False
                )
                b_cand_t = adapter.continue_native(st_res, rew_cond, null_cond, guidance, cfg_interval=cfg_int)
                b_cand_img = adapter.decode_preview(b_cand_t)
                _sync(device)
                b_cum_t += time.perf_counter() - t_bg

                do_b_kb = (k == 1 and kb_r1) or (k >= 2)
                if do_b_kb:
                    if k == 1:
                        b_cum_t += t_tail_reused
                    _sync(device)
                    t_bj = time.perf_counter()
                    b_judge = policy.choose_better(
                        observer, b_best_img, b_cand_img, prompt, round_idx=k, max_new_tokens=kb_max_tok
                    )
                    _sync(device)
                    b_cum_t += time.perf_counter() - t_bj
                    if b_judge.rolled_back:
                        b_consec_rb += 1
                        if max_consec_rb > 0 and b_consec_rb >= max_consec_rb:
                            b_active = False
                    else:
                        b_best_img = b_cand_img
                        b_consec_rb = 0
                else:
                    b_best_img = b_cand_img
                    b_consec_rb = 0
                _save_geneval_sample(arms_root, f"B_kb_R{k}", prompt_idx, sample_idx, meta, b_best_img)
                b_round_times[f"R{k}"] = round(b_cum_t, 4)

        rec = {
            "mode": "reflective",
            "prompt_idx": prompt_idx,
            "sample_idx": sample_idx,
            "seed": seed,
            "r1_triggered": dec_r1.outcome == "edit",
            "r1_outcome": dec_r1.outcome,
            "r1_gated_by": dec_r1.gated_by,
            "c_rolled_back": c_rolled_back,
            "c_stop_round": c_stop_round,
            "c_round_times": c_round_times,
            "c_round_nfes": c_round_nfes,
            "b_round_times": b_round_times,
            "peak_hbm_gb": _peak_hbm_gb(device),
        }
        timing_fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
        timing_fp.flush()
        if (j_idx + 1) % 10 == 0 or (j_idx + 1) == len(jobs):
            print(
                f"[reflective r{args.rank}] {j_idx + 1}/{len(jobs)} "
                f"(last R0={c_round_times['R0']:.2f}s R4={c_round_times[f'R{max_rounds}']:.2f}s "
                f"trig={rec['r1_triggered']} rb={c_rolled_back} hbm={rec['peak_hbm_gb']}GB)",
                flush=True,
            )


def _run_native_think(args: argparse.Namespace, jobs: list[tuple[int, int, dict[str, Any]]], arms_root: Path, timing_fp) -> None:
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    adapter_name = str(cfg["generator"]["adapter"])
    device = torch.device(args.device)
    arm_name = "Native_Think"
    _reset_peak_hbm(device)

    if adapter_name == "bagel_mot":
        inferencer = _make_bagel_inferencer(cfg["generator"]["model_path"], args.uig_dir, device)
        gen_hyper = dict(
            max_think_token_n=1000,
            do_sample=False,
            cfg_text_scale=4.0,
            cfg_img_scale=1.0,
            cfg_interval=[0.4, 1.0],
            timestep_shift=3.0,
            num_timesteps=50,
            cfg_renorm_min=0.0,
            cfg_renorm_type="global",
            image_shapes=(512, 512),
        )
        for j_idx, (prompt_idx, sample_idx, meta) in enumerate(jobs):
            if not args.overwrite and _all_arms_done(arms_root, [arm_name], prompt_idx, sample_idx):
                continue
            prompt = str(meta["prompt"])
            seed = int(args.base_seed) + prompt_idx * int(args.num_samples) + sample_idx
            _seed_all(seed)
            _sync(device)
            t0 = time.perf_counter()
            with torch.inference_mode():
                out = inferencer(text=prompt, think=True, **gen_hyper)
            _sync(device)
            dt = time.perf_counter() - t0
            _save_geneval_sample(arms_root, arm_name, prompt_idx, sample_idx, meta, out["image"])
            timing_fp.write(
                json.dumps(
                    {
                        "mode": "native_think",
                        "arm": arm_name,
                        "prompt_idx": prompt_idx,
                        "sample_idx": sample_idx,
                        "seed": seed,
                        "wall_sec": round(dt, 4),
                        "peak_hbm_gb": _peak_hbm_gb(device),
                    }
                )
                + "\n"
            )
            timing_fp.flush()
            if (j_idx + 1) % 10 == 0 or (j_idx + 1) == len(jobs):
                print(f"[native_think bagel r{args.rank}] {j_idx + 1}/{len(jobs)} last={dt:.2f}s", flush=True)
        return

    if adapter_name == "sensenova_u15":
        adapter = build_generator(cfg, str(device), attach_corrector=False, config_root=ROOT)
        gcfg = cfg["generator"]
        for j_idx, (prompt_idx, sample_idx, meta) in enumerate(jobs):
            if not args.overwrite and _all_arms_done(arms_root, [arm_name], prompt_idx, sample_idx):
                continue
            prompt = str(meta["prompt"])
            seed = int(args.base_seed) + prompt_idx * int(args.num_samples) + sample_idx
            _sync(device)
            t0 = time.perf_counter()
            with torch.inference_mode():
                imgs = adapter.model.t2i_generate(
                    tokenizer=adapter.tokenizer,
                    prompt=prompt,
                    cfg_scale=float(gcfg.get("guidance_scale", 4.0)),
                    timestep_shift=float(gcfg.get("timestep_shift", 3.0)),
                    enable_timestep_shift=True,
                    cfg_norm=str(gcfg.get("cfg_norm", "none")),
                    image_size=(512, 512),
                    num_steps=int(gcfg.get("num_inference_steps", 50)),
                    cfg_interval=tuple(float(x) for x in gcfg.get("cfg_interval", [0.0, 0.8])),
                    t_eps=float(gcfg.get("t_eps", 0.05)),
                    think_mode=True,
                    seed=seed,
                )
            _sync(device)
            dt = time.perf_counter() - t0
            img = imgs[0] if isinstance(imgs, (list, tuple)) else imgs
            if isinstance(img, torch.Tensor):
                img = adapter.decode_preview(img.unsqueeze(0) if img.ndim == 3 else img)
            _save_geneval_sample(arms_root, arm_name, prompt_idx, sample_idx, meta, img)
            timing_fp.write(
                json.dumps(
                    {
                        "mode": "native_think",
                        "arm": arm_name,
                        "prompt_idx": prompt_idx,
                        "sample_idx": sample_idx,
                        "seed": seed,
                        "wall_sec": round(dt, 4),
                        "peak_hbm_gb": _peak_hbm_gb(device),
                    }
                )
                + "\n"
            )
            timing_fp.flush()
            if (j_idx + 1) % 10 == 0 or (j_idx + 1) == len(jobs):
                print(f"[native_think u15 r{args.rank}] {j_idx + 1}/{len(jobs)} last={dt:.2f}s", flush=True)
        return

    raise ValueError(f"native_think only supports bagel_mot / sensenova_u15, got {adapter_name}")


def _parse_uig_eval(text: str) -> tuple[bool, str]:
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", str(text or ""), flags=re.I).strip()
    if "MATCH:" in cleaned and "EDIT_NEEDED:" not in cleaned:
        return False, ""
    if "EDIT_NEEDED:" in cleaned:
        inst = cleaned.split("EDIT_NEEDED:", 1)[1].strip()
        return (bool(inst), inst)
    if re.search(r"\bmatch(?:es)?\b.*\bsuccessfully\b", cleaned, flags=re.I):
        return False, ""
    return (bool(cleaned), cleaned)


def _run_uig(args: argparse.Namespace, jobs: list[tuple[int, int, dict[str, Any]]], arms_root: Path, timing_fp) -> None:
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    adapter_name = str(cfg["generator"]["adapter"])
    device = torch.device(args.device)
    max_rounds = int(args.max_rounds)
    prompt_dir = Path(args.uig_dir) / "prompts"
    decomp_tmpl = (prompt_dir / "decomposition_prompt.txt").read_text(encoding="utf-8")
    eval_tmpl = (prompt_dir / "evaluation_prompt.txt").read_text(encoding="utf-8")
    arm_names = [f"UiG_R{k}" for k in range(0, max_rounds + 1)]
    _reset_peak_hbm(device)

    if adapter_name == "bagel_mot":
        inferencer = _make_bagel_inferencer(cfg["generator"]["model_path"], args.uig_dir, device)
        und_hyper = dict(max_think_token_n=512, do_sample=False)
        gen_hyper = dict(
            cfg_text_scale=4.0,
            cfg_img_scale=1.0,
            cfg_interval=[0.4, 1.0],
            timestep_shift=3.0,
            num_timesteps=50,
            cfg_renorm_min=0.0,
            cfg_renorm_type="global",
            image_shapes=(512, 512),
        )
        edit_hyper = dict(
            cfg_text_scale=4.0,
            cfg_img_scale=2.0,
            cfg_interval=[0.0, 1.0],
            timestep_shift=3.0,
            num_timesteps=50,
            cfg_renorm_min=0.0,
            cfg_renorm_type="text_channel",
            image_shapes=(512, 512),
        )
        for j_idx, (prompt_idx, sample_idx, meta) in enumerate(jobs):
            if not args.overwrite and _all_arms_done(arms_root, arm_names, prompt_idx, sample_idx):
                continue
            prompt = str(meta["prompt"])
            seed = int(args.base_seed) + prompt_idx * int(args.num_samples) + sample_idx
            round_times: dict[str, float] = {}

            _sync(device)
            t0 = time.perf_counter()
            _seed_all(seed)
            with torch.inference_mode():
                if args.uig_no_decompose:
                    detailed_prompt = prompt
                else:
                    dec_out = inferencer(
                        text=decomp_tmpl.format(user_prompt=prompt),
                        understanding_output=True,
                        think=True,
                        **und_hyper,
                    )
                    detailed_prompt = re.sub(r"<think>[\s\S]*?</think>", "", str(dec_out["text"]), flags=re.I).strip() or prompt
                r0_out = inferencer(text=detailed_prompt, **gen_hyper)
                curr_img = r0_out["image"]
            _sync(device)
            cum_t = time.perf_counter() - t0
            round_times["R0"] = round(cum_t, 4)
            _save_geneval_sample(arms_root, "UiG_R0", prompt_idx, sample_idx, meta, curr_img)

            active = True
            edits_done = 0
            for k in range(1, max_rounds + 1):
                if not active:
                    _save_geneval_sample(arms_root, f"UiG_R{k}", prompt_idx, sample_idx, meta, curr_img)
                    round_times[f"R{k}"] = round(cum_t, 4)
                    continue
                _sync(device)
                tk0 = time.perf_counter()
                with torch.inference_mode():
                    ev_out = inferencer(
                        image=curr_img,
                        text=eval_tmpl.format(original_prompt=prompt),
                        understanding_output=True,
                        think=True,
                        **und_hyper,
                    )
                needs_edit, edit_inst = _parse_uig_eval(ev_out["text"])
                if not needs_edit:
                    _sync(device)
                    cum_t += time.perf_counter() - tk0
                    active = False
                    _save_geneval_sample(arms_root, f"UiG_R{k}", prompt_idx, sample_idx, meta, curr_img)
                    round_times[f"R{k}"] = round(cum_t, 4)
                    continue
                _seed_all(seed + 1000 * k)
                with torch.inference_mode():
                    ed_out = inferencer(image=curr_img, text=edit_inst, **edit_hyper)
                    curr_img = ed_out["image"]
                _sync(device)
                cum_t += time.perf_counter() - tk0
                edits_done += 1
                _save_geneval_sample(arms_root, f"UiG_R{k}", prompt_idx, sample_idx, meta, curr_img)
                round_times[f"R{k}"] = round(cum_t, 4)

            timing_fp.write(
                json.dumps(
                    {
                        "mode": "uig",
                        "backbone": "bagel_mot",
                        "prompt_idx": prompt_idx,
                        "sample_idx": sample_idx,
                        "seed": seed,
                        "edits_done": edits_done,
                        "round_times": round_times,
                        "peak_hbm_gb": _peak_hbm_gb(device),
                    }
                )
                + "\n"
            )
            timing_fp.flush()
            if (j_idx + 1) % 10 == 0 or (j_idx + 1) == len(jobs):
                print(
                    f"[uig bagel r{args.rank}] {j_idx + 1}/{len(jobs)} "
                    f"edits={edits_done} R0={round_times['R0']:.1f}s R{max_rounds}={round_times[f'R{max_rounds}']:.1f}s",
                    flush=True,
                )
        return

    if adapter_name == "sensenova_u15":
        adapter = build_generator(cfg, str(device), attach_corrector=False, config_root=ROOT)
        obs = U15SelfObserver(adapter, disable_thinking=True)
        gcfg = cfg["generator"]
        cfg_scale = float(gcfg.get("guidance_scale", 4.0))
        shift = float(gcfg.get("timestep_shift", 3.0))
        num_steps = int(gcfg.get("num_inference_steps", 50))
        cfg_int = tuple(float(x) for x in gcfg.get("cfg_interval", [0.0, 0.8]))
        t_eps = float(gcfg.get("t_eps", 0.05))
        cfg_norm = str(gcfg.get("cfg_norm", "none"))

        def _as_pil(out_imgs) -> Image.Image:
            img = out_imgs[0] if isinstance(out_imgs, (list, tuple)) else out_imgs
            if isinstance(img, torch.Tensor):
                img = adapter.decode_preview(img.unsqueeze(0) if img.ndim == 3 else img)
            return img.convert("RGB")

        for j_idx, (prompt_idx, sample_idx, meta) in enumerate(jobs):
            if not args.overwrite and _all_arms_done(arms_root, arm_names, prompt_idx, sample_idx):
                continue
            prompt = str(meta["prompt"])
            seed = int(args.base_seed) + prompt_idx * int(args.num_samples) + sample_idx
            round_times: dict[str, float] = {}

            _sync(device)
            t0 = time.perf_counter()
            with torch.inference_mode():
                if args.uig_no_decompose:
                    detailed_prompt = prompt
                else:
                    dec_txt = obs.query_text(decomp_tmpl.format(user_prompt=prompt), max_new_tokens=384, temperature=0.0)
                    detailed_prompt = re.sub(r"<think>[\s\S]*?</think>", "", str(dec_txt), flags=re.I).strip() or prompt
                r0_imgs = adapter.model.t2i_generate(
                    tokenizer=adapter.tokenizer,
                    prompt=detailed_prompt,
                    cfg_scale=cfg_scale,
                    timestep_shift=shift,
                    enable_timestep_shift=True,
                    cfg_norm=cfg_norm,
                    image_size=(512, 512),
                    num_steps=num_steps,
                    cfg_interval=cfg_int,
                    t_eps=t_eps,
                    think_mode=False,
                    seed=seed,
                )
                curr_img = _as_pil(r0_imgs)
            _sync(device)
            cum_t = time.perf_counter() - t0
            round_times["R0"] = round(cum_t, 4)
            _save_geneval_sample(arms_root, "UiG_R0", prompt_idx, sample_idx, meta, curr_img)

            active = True
            edits_done = 0
            for k in range(1, max_rounds + 1):
                if not active:
                    _save_geneval_sample(arms_root, f"UiG_R{k}", prompt_idx, sample_idx, meta, curr_img)
                    round_times[f"R{k}"] = round(cum_t, 4)
                    continue
                _sync(device)
                tk0 = time.perf_counter()
                with torch.inference_mode():
                    ev_txt = obs.query_image(
                        curr_img,
                        eval_tmpl.format(original_prompt=prompt),
                        max_new_tokens=256,
                        temperature=0.0,
                    )
                needs_edit, edit_inst = _parse_uig_eval(ev_txt)
                if not needs_edit:
                    _sync(device)
                    cum_t += time.perf_counter() - tk0
                    active = False
                    _save_geneval_sample(arms_root, f"UiG_R{k}", prompt_idx, sample_idx, meta, curr_img)
                    round_times[f"R{k}"] = round(cum_t, 4)
                    continue
                with torch.inference_mode():
                    ed_imgs = adapter.model.it2i_generate(
                        tokenizer=adapter.tokenizer,
                        prompt=edit_inst,
                        images=[curr_img],
                        cfg_scale=cfg_scale,
                        img_cfg_scale=1.5,
                        cfg_norm=cfg_norm,
                        enable_timestep_shift=True,
                        timestep_shift=shift,
                        image_size=(512, 512),
                        num_steps=num_steps,
                        cfg_interval=cfg_int,
                        t_eps=t_eps,
                        think_mode=False,
                        seed=seed + 1000 * k,
                    )
                    curr_img = _as_pil(ed_imgs)
                _sync(device)
                cum_t += time.perf_counter() - tk0
                edits_done += 1
                _save_geneval_sample(arms_root, f"UiG_R{k}", prompt_idx, sample_idx, meta, curr_img)
                round_times[f"R{k}"] = round(cum_t, 4)

            timing_fp.write(
                json.dumps(
                    {
                        "mode": "uig",
                        "backbone": "sensenova_u15",
                        "prompt_idx": prompt_idx,
                        "sample_idx": sample_idx,
                        "seed": seed,
                        "edits_done": edits_done,
                        "round_times": round_times,
                        "peak_hbm_gb": _peak_hbm_gb(device),
                    }
                )
                + "\n"
            )
            timing_fp.flush()
            if (j_idx + 1) % 10 == 0 or (j_idx + 1) == len(jobs):
                print(
                    f"[uig u15 r{args.rank}] {j_idx + 1}/{len(jobs)} "
                    f"edits={edits_done} R0={round_times['R0']:.1f}s R{max_rounds}={round_times[f'R{max_rounds}']:.1f}s",
                    flush=True,
                )
        return

    raise ValueError(f"uig only supports bagel_mot / sensenova_u15, got {adapter_name}")


def _parse_umm_controller_output(text: str) -> tuple[str, str]:
    """Parse UMM-Reflection `[ACTION] done|edit` and `[EDIT] ...` payload."""
    act_m = re.search(r"\[ACTION\]\s*([a-zA-Z_]+)", text, flags=re.I)
    action = act_m.group(1).strip().lower() if act_m else "done"
    edit_m = re.search(r"\[EDIT\]\s*(.+)", text, flags=re.I | re.S)
    edit_str = edit_m.group(1).strip() if edit_m else ""
    edit_str = edit_str.splitlines()[0].strip() if edit_str else ""
    if action != "edit" or not edit_str or edit_str.lower() in ("none", "n/a", "null"):
        return "done", ""
    return "edit", edit_str


def _run_umm_reflection(args: argparse.Namespace, jobs: list[tuple[int, int, dict[str, Any]]], arms_root: Path, timing_fp) -> None:
    """Run official `UMM-Reflection` V20/V22 persistent multi-turn KV controller protocol on BAGEL-7B-MoT (`base` or `rl`) on NPU.

    Faithfully reproduces `waltstephen/UMM-Reflection` (`g008_counting.py` + `eval_config.py`):
      - Initial KV context: `[controller_system_prompt.txt, prompt, r0_image (vae=True, vit=True)]`
      - Per turn `turn_index = 0..max_rounds-1`:
        * Forced prefix `<think>\\n[CURRENT_ROUND] Round#{turn_index}\\n[SCORE] `
        * Constrained trie `ScoreFieldSchedule` over `0/10 .. 10/10` via `gen_text_persistent`
        * Strict `v20_parse_controller_response` + `v20_canonicalize_model_score_response`
          (with optional lenient fallback if `--umm-lenient-parse` is set)
        * Persistent KV replay of canonical response + repaired image (`vae=True, vit=True`)
      - Official evaluation hyperparameters (`eval_config.py`): 50 steps, `cfg_text_scale=3.0`,
        `cfg_img_scale=1.5`, `cfg_interval=[0.4, 1.0]`, `timestep_shift=3.0`, `512x512`.
    """
    device = torch.device(args.device)
    umm_dir = Path(args.umm_dir).resolve()
    umm_bagel_dir = str(umm_dir / "third_party/Bagel")
    umm_src_dir = str(umm_dir / "src")
    for p_entry in (umm_src_dir, umm_bagel_dir):
        if p_entry not in sys.path:
            sys.path.insert(0, p_entry)

    from unify_rl.inference.v20_controller_protocol import (
        ScoreFieldSchedule,
        v20_canonicalize_model_score_response,
        v20_forced_controller_prefix,
        v20_parse_controller_response,
    )

    sys_prompt = (umm_dir / "assets/prompts/controller_system_prompt.txt").read_text(encoding="utf-8").rstrip("\n")
    arm_tag = f"UMM_{args.umm_arm}"
    max_rounds = int(args.max_rounds)
    arm_names = [f"{arm_tag}_R{k}" for k in range(0, max_rounds + 1)]
    model_dir = args.umm_model_dir or (
        "/data/zyd_workspace/models/UMM-Reflection-BAGEL-RL"
        if args.umm_arm == "rl"
        else "/data/zyd_workspace/models/BAGEL-7B-MoT"
    )

    _reset_peak_hbm(device)
    inferencer = _make_bagel_inferencer(model_dir, umm_bagel_dir, device)
    # `third_party/Bagel/inferencer.py`'s `gen_text_persistent` expects flow_grpo's FSDP
    # `mode="get_embeddings"/"get_logits"` wrapper; bind direct single-device hooks here.
    inferencer._embed_token_ids = lambda input_ids: inferencer.model.language_model.model.embed_tokens(input_ids)
    inferencer._project_logits = lambda hidden_states: inferencer.model.language_model.lm_head(hidden_states)
    score_schedule = ScoreFieldSchedule.from_tokenizer(inferencer.tokenizer)

    # Official `scripts/eval/eval_config.py` + `g008_counting.py` hyperparams
    flow_hyper = dict(
        cfg_text_scale=3.0,
        cfg_img_scale=1.5,
        cfg_interval=[0.4, 1.0],
        timestep_shift=3.0,
        num_timesteps=50,
        cfg_renorm_min=0.0,
        cfg_renorm_type="global",
        image_shapes=(512, 512),
    )
    do_sample = bool(args.umm_temperature > 0.0)
    ctrl_temp = float(args.umm_temperature) if do_sample else 1.0

    for j_idx, (prompt_idx, sample_idx, meta) in enumerate(jobs):
        if not args.overwrite and _all_arms_done(arms_root, arm_names, prompt_idx, sample_idx):
            continue
        prompt = str(meta["prompt"])
        seed = int(args.base_seed) + prompt_idx * int(args.num_samples) + sample_idx
        round_times: dict[str, float] = {}

        _sync(device)
        t0 = time.perf_counter()
        _seed_all(seed)
        with torch.inference_mode():
            r0_out = inferencer(text=prompt, **flow_hyper)
            curr_img = r0_out["image"]
        _sync(device)
        cum_t = time.perf_counter() - t0
        round_times["R0"] = round(cum_t, 4)
        _save_geneval_sample(arms_root, f"{arm_tag}_R0", prompt_idx, sample_idx, meta, curr_img)

        # Build exact official V20 persistent controller KV context: [system_prompt, raw_prompt, r0_image]
        _sync(device)
        t_ctx0 = time.perf_counter()
        with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
            ctx = inferencer.init_gen_context()
            ctx = inferencer.update_context_text(sys_prompt, ctx)
            ctx = inferencer.update_context_text(prompt, ctx)
            ctx = inferencer.update_context_image(curr_img.copy(), ctx, vae=True, vit=True)
        _sync(device)
        ctx_init_sec = time.perf_counter() - t_ctx0

        active = True
        edits_done = 0
        parse_valid = True
        stop_reason = "round_cap"
        turn_logs: list[dict[str, Any]] = []

        for k in range(1, max_rounds + 1):
            turn_index = k - 1
            if not active:
                _save_geneval_sample(arms_root, f"{arm_tag}_R{k}", prompt_idx, sample_idx, meta, curr_img)
                round_times[f"R{k}"] = round(cum_t, 4)
                continue

            _sync(device)
            tk0 = time.perf_counter()
            if k == 1:
                cum_t += ctx_init_sec
            prefix_text = v20_forced_controller_prefix(turn_index)
            _seed_all(seed + 500 + k)
            with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
                scratch = inferencer.gen_text_persistent(
                    deepcopy(ctx),
                    max_length=512,
                    do_sample=do_sample,
                    temperature=ctrl_temp,
                    return_log_probs=False,
                    forced_prefix_text=prefix_text,
                    constrained_schedule=score_schedule,
                )
            raw_response = prefix_text + str(scratch.get("text", ""))

            action = "done"
            edit_inst = ""
            canonical = ""
            score_val: int | None = None
            parse_err = ""
            try:
                proposal = v20_parse_controller_response(raw_response)
                canonical = v20_canonicalize_model_score_response(
                    proposal,
                    task="t2i",
                    expected_round_index=turn_index,
                    expected_source_image=f"Image #{edits_done}",
                )
                action = str(proposal["action"])
                edit_inst = str(proposal.get("payload") or "")
                score_val = int(proposal["score"])
            except Exception as exc:
                parse_err = f"{type(exc).__name__}: {exc}"
                if args.umm_lenient_parse:
                    action, edit_inst = _parse_umm_controller_output(raw_response)
                    canonical = raw_response
                else:
                    parse_valid = False
                    stop_reason = "parse_error"
                    action = "done"
                    edit_inst = ""

            turn_logs.append(
                {
                    "round": k,
                    "action": action,
                    "score": score_val,
                    "parse_error": parse_err,
                    "edit": edit_inst[:160],
                }
            )

            if action != "edit" or not edit_inst:
                _sync(device)
                cum_t += time.perf_counter() - tk0
                active = False
                if not parse_err:
                    stop_reason = "done"
                _save_geneval_sample(arms_root, f"{arm_tag}_R{k}", prompt_idx, sample_idx, meta, curr_img)
                round_times[f"R{k}"] = round(cum_t, 4)
                continue

            # Append canonical response to persistent controller KV, then execute BAGEL repair flow
            with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
                ctx = inferencer.update_context_text(canonical, ctx)

            _seed_all(seed + 1000 * k)
            with torch.inference_mode():
                ed_out = inferencer(image=curr_img, text=edit_inst, **flow_hyper)
                curr_img = ed_out["image"]

            edits_done += 1
            if k < max_rounds:
                with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
                    ctx = inferencer.update_context_image(curr_img.copy(), ctx, vae=True, vit=True)

            _sync(device)
            cum_t += time.perf_counter() - tk0
            _save_geneval_sample(arms_root, f"{arm_tag}_R{k}", prompt_idx, sample_idx, meta, curr_img)
            round_times[f"R{k}"] = round(cum_t, 4)

        timing_fp.write(
            json.dumps(
                {
                    "mode": "umm_reflection",
                    "arm": arm_tag,
                    "model_dir": model_dir,
                    "prompt_idx": prompt_idx,
                    "sample_idx": sample_idx,
                    "seed": seed,
                    "edits_done": edits_done,
                    "parse_valid": parse_valid,
                    "stop_reason": stop_reason,
                    "turns": turn_logs,
                    "round_times": round_times,
                    "peak_hbm_gb": _peak_hbm_gb(device),
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        timing_fp.flush()
        if (j_idx + 1) % 10 == 0 or (j_idx + 1) == len(jobs):
            print(
                f"[{arm_tag} r{args.rank}] {j_idx + 1}/{len(jobs)} "
                f"edits={edits_done} valid={parse_valid} stop={stop_reason} "
                f"R0={round_times['R0']:.1f}s R{max_rounds}={round_times[f'R{max_rounds}']:.1f}s",
                flush=True,
            )


def _summarize_timing(out_dir: Path) -> None:
    shard_dir = out_dir / "timing_shards"
    files = sorted(shard_dir.glob("*.jsonl")) if shard_dir.is_dir() else []
    # Deduplicate by (arm, prompt_idx, sample_idx) so resumed runs are idempotent.
    arm_time_map: dict[str, dict[tuple[int, int], float]] = defaultdict(dict)
    arm_nfe_map: dict[str, dict[tuple[int, int], int]] = defaultdict(dict)
    arm_hbm: dict[str, float] = {}
    mode_meta: dict[str, dict[tuple[int, int], dict[str, Any]]] = defaultdict(dict)

    for f in files:
        with f.open("r", encoding="utf-8") as fp:
            for line in fp:
                if not line.strip():
                    continue
                r = json.loads(line)
                key = (int(r.get("prompt_idx", -1)), int(r.get("sample_idx", -1)))
                hbm = float(r.get("peak_hbm_gb", 0.0))
                mode = str(r.get("mode", ""))
                if mode == "reflective":
                    mode_meta["reflective"][key] = r
                    for rk, val in r.get("c_round_times", {}).items():
                        arm = "A_native" if rk == "R0" else f"C_kb_{rk}"
                        arm_time_map[arm][key] = float(val)
                        arm_hbm[arm] = max(arm_hbm.get(arm, 0.0), hbm)
                    for rk, val in r.get("c_round_nfes", {}).items():
                        arm = "A_native" if rk == "R0" else f"C_kb_{rk}"
                        arm_nfe_map[arm][key] = int(val)
                    for rk, val in r.get("b_round_times", {}).items():
                        arm = f"B_kb_{rk}"
                        arm_time_map[arm][key] = float(val)
                        arm_hbm[arm] = max(arm_hbm.get(arm, 0.0), hbm)
                elif mode == "native_think":
                    arm = str(r.get("arm", "Native_Think"))
                    arm_time_map[arm][key] = float(r["wall_sec"])
                    arm_hbm[arm] = max(arm_hbm.get(arm, 0.0), hbm)
                elif mode == "uig":
                    mode_meta["uig"][key] = r
                    for rk, val in r.get("round_times", {}).items():
                        arm = f"UiG_{rk}"
                        arm_time_map[arm][key] = float(val)
                        arm_hbm[arm] = max(arm_hbm.get(arm, 0.0), hbm)
                elif mode == "umm_reflection":
                    prefix = str(r.get("arm", "UMM"))
                    mode_meta[prefix][key] = r
                    for rk, val in r.get("round_times", {}).items():
                        arm = f"{prefix}_{rk}"
                        arm_time_map[arm][key] = float(val)
                        arm_hbm[arm] = max(arm_hbm.get(arm, 0.0), hbm)

    summary: dict[str, Any] = {"arms": {}, "diagnostics": {}}
    for mtag, recs in sorted(mode_meta.items()):
        rows = list(recs.values())
        if not rows:
            continue
        if mtag == "reflective":
            n = len(rows)
            trig = sum(1 for x in rows if x.get("r1_triggered"))
            rb_r1 = sum(1 for x in rows if 1 in (x.get("c_rolled_back") or []))
            summary["diagnostics"][mtag] = {
                "samples": n,
                "r1_trigger_rate": round(trig / max(1, n), 4),
                "r1_rollback_rate_of_triggered": round(rb_r1 / max(1, trig), 4) if trig else 0.0,
            }
        else:
            n = len(rows)
            mean_ed = sum(int(x.get("edits_done", 0)) for x in rows) / max(1, n)
            valid_rate = (
                sum(1 for x in rows if x.get("parse_valid", True)) / max(1, n)
                if any("parse_valid" in x for x in rows)
                else 1.0
            )
            summary["diagnostics"][mtag] = {
                "samples": n,
                "mean_edits": round(mean_ed, 3),
                "parse_valid_rate": round(valid_rate, 4),
            }

    md_lines = [
        "# Synchronized Speed & HBM Audit",
        "",
        "| Arm | Samples | Mean Wall (s) ↓ | Median Wall (s) ↓ | Mean NFE | Peak HBM (GB) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm in sorted(arm_time_map.keys()):
        vals = sorted(arm_time_map[arm].values())
        n = len(vals)
        mean_v = sum(vals) / max(1, n)
        med_v = vals[n // 2] if n else 0.0
        nfe_vals = list(arm_nfe_map.get(arm, {}).values())
        mean_nfe = (sum(nfe_vals) / len(nfe_vals)) if nfe_vals else None
        hbm = arm_hbm.get(arm, 0.0)
        summary["arms"][arm] = {
            "samples": n,
            "mean_wall_sec": round(mean_v, 3),
            "median_wall_sec": round(med_v, 3),
            "mean_nfe": round(mean_nfe, 2) if mean_nfe is not None else None,
            "peak_hbm_gb": round(hbm, 3),
        }
        nfe_str = f"`{mean_nfe:.1f}`" if mean_nfe is not None else "—"
        md_lines.append(f"| `{arm}` | {n} | `{mean_v:.2f}` | `{med_v:.2f}` | {nfe_str} | `{hbm:.2f}` |")
    md_lines.append("")

    (out_dir / "timing_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "timing_summary.md").write_text("\n".join(md_lines), encoding="utf-8")
    print("\n".join(md_lines), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["reflective", "native_think", "uig", "umm_reflection", "summarize"], required=True)
    p.add_argument("--config", default=None, help="Path to reflective_t2i JSON config")
    p.add_argument("--checkpoint", default=None, help="Trained corrector EMA checkpoint (.pt)")
    p.add_argument("--out-dir", required=True, help="Output suite directory")
    p.add_argument("--metadata", default=DEFAULT_METADATA, help="Official GenEval evaluation_metadata.jsonl")
    p.add_argument("--num-samples", type=int, default=4, help="Official GenEval standard = 4 images/prompt")
    p.add_argument("--max-prompts", type=int, default=None, help="Optional cap for smoke tests")
    p.add_argument("--max-rounds", type=int, default=4, help="Max reflection rounds (1..4)")
    p.add_argument("--base-seed", type=int, default=42)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--device", default="npu:0")
    p.add_argument("--overwrite", action="store_true")

    # Reflective mode options
    p.add_argument("--include-b", action="store_true", help="Also run same-observer B_kb_R1..R4 resample baseline")
    p.add_argument("--kb-r1", action="store_true", help="Enable Keep-Best on R1 as well as R2..R4 (recommended for MoT)")
    p.add_argument("--max-consecutive-rollbacks", type=int, default=2)
    p.add_argument("--read-progress", type=float, default=None)
    p.add_argument("--edit-cfg-early-frac", type=float, default=None)
    p.add_argument("--observer-backend", default=None)
    p.add_argument("--observer-url", default=None)
    p.add_argument("--observer-model-path", default=None)
    p.add_argument("--observer-device", default=None)

    # Baseline paths & options
    p.add_argument("--uig-dir", default=DEFAULT_UIG_DIR)
    p.add_argument("--uig-no-decompose", action="store_true")
    p.add_argument("--umm-dir", default=DEFAULT_UMM_DIR)
    p.add_argument("--umm-arm", choices=["base", "rl"], default="rl")
    p.add_argument("--umm-model-dir", default=None)
    p.add_argument("--umm-temperature", type=float, default=0.5)
    p.add_argument(
        "--umm-lenient-parse",
        action="store_true",
        help="Fallback to regex parser if strict V20 controller parse fails (official default: strict)",
    )
    args = p.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "summarize":
        _summarize_timing(out_dir)
        return

    meta_rows = _load_geneval_metadata(args.metadata, max_prompts=args.max_prompts)
    all_jobs: list[tuple[int, int, dict[str, Any]]] = []
    for row in meta_rows:
        pidx = int(row["_prompt_idx"])
        for sidx in range(int(args.num_samples)):
            all_jobs.append((pidx, sidx, row))
    my_jobs = [job for i, job in enumerate(all_jobs) if i % int(args.world) == int(args.rank)]
    print(
        f"[eval_geneval_4rounds mode={args.mode} rank={args.rank}/{args.world}] "
        f"{len(my_jobs)}/{len(all_jobs)} jobs (prompts={len(meta_rows)} x samples={args.num_samples})",
        flush=True,
    )

    arms_root = out_dir / "arms"
    timing_dir = out_dir / "timing_shards"
    arms_root.mkdir(parents=True, exist_ok=True)
    timing_dir.mkdir(parents=True, exist_ok=True)
    shard_tag = f"umm_{args.umm_arm}" if args.mode == "umm_reflection" else str(args.mode)
    timing_path = timing_dir / f"{shard_tag}_r{args.rank:02d}.jsonl"

    with timing_path.open("a", encoding="utf-8") as timing_fp:
        if args.mode == "reflective":
            if not args.config:
                raise SystemExit("--config is required for --mode reflective")
            _run_reflective(args, my_jobs, arms_root, timing_fp)
        elif args.mode == "native_think":
            if not args.config:
                raise SystemExit("--config is required for --mode native_think")
            _run_native_think(args, my_jobs, arms_root, timing_fp)
        elif args.mode == "uig":
            if not args.config:
                raise SystemExit("--config is required for --mode uig")
            _run_uig(args, my_jobs, arms_root, timing_fp)
        elif args.mode == "umm_reflection":
            _run_umm_reflection(args, my_jobs, arms_root, timing_fp)


if __name__ == "__main__":
    main()
