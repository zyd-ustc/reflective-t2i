"""Strict Clean Estimate Source Ablation (D / A / B / C + C0 & optional Guided controls).

Shares a single prefix, observer decision, Corrector Bridge exit state `q` at `p_stop`,
restart noise `eps_restart`, and `tail_cond` across all arms to isolate the effect of the
clean estimate source before restart:
  - D (`no_restart`):      q -> Native Tail (p_stop -> 1.0) [current default]
  - A (`native_tail`):     x_A = Native Full Tail(q, tail_cond) -> Restart(p_r) -> Native Tail
  - B (`exit_clean`):      x_B = Native 1-step predict_clean(q, p_stop, tail_cond) -> Restart(p_r) -> Native Tail
  - C (`corrector_clean`): x_C = Corrector 1-step predict_clean(q, p_stop, edit_cond) -> Restart(p_r) -> Native Tail
  - C0 (diagnostic):       tr.clean_target_est = q + (1 - p_stop) * v_last (zero extra NFE)
  - Optional `--include-guided`: B_guided (Native CFG=4.0) & C_guided (Edit CFG=1.5 + Trust Region)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import glob
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qwen_latent_cot.reflective_t2i.core import (
    IsochronicTransitionV2,
    LatentState,
    ReflectionDecision,
    TransitionConfig,
    compile_concise_imperative,
)
from qwen_latent_cot.reflective_t2i.core.contracts import track_adapter_nfe
from qwen_latent_cot.reflective_t2i.evaluation import compute_hf_grad
from qwen_latent_cot.reflective_t2i.generators import build_generator, load_corrector_weights
from qwen_latent_cot.reflective_t2i.observers import LocalHFObserver

DEFAULT_ZIMAGE_CORE = "/data/zyd_workspace/zimage-isochronic-correction/src"


def _setup_device(device: str) -> str:
    if device.startswith("npu"):
        import torch_npu  # noqa: F401
        torch.npu.set_device(device)
    return device


def _classify_action(action: str, instruction: str, category: str) -> str:
    low = f"{action} {instruction} {category}".lower()
    if any(k in low for k in ("remove", "delete", "extra", "fewer", "reduce")):
        return "remove"
    if any(k in low for k in ("move", "left", "right", "above", "below", "behind", "front", "position", "spatial", "swap")):
        return "move"
    if any(k in low for k in ("add", "count", "missing", "more", "another", "increase")):
        return "add"
    return "attr"


def _select_stratified_cases(
    bench_dir: Path,
    *,
    per_bucket: int = 6,
) -> list[dict[str, Any]]:
    """Select stratified triggered prompts (add / remove / attr / move) with saved R1 VLM decisions."""
    cases_raw = json.loads((bench_dir / "cases.json").read_text(encoding="utf-8"))["cases"]
    ref1: dict[str, dict[str, Any]] = {}
    for p in sorted(glob.glob(str(bench_dir / "ref_r1_shards" / "*.jsonl"))):
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            ref1[row["case_id"]] = row

    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in cases_raw:
        cid = c["case_id"]
        r1 = ref1.get(cid)
        if not r1 or not r1.get("triggered") or not r1.get("instruction"):
            continue
        b = _classify_action(str(r1.get("action", "")), str(r1.get("instruction", "")), str(c.get("category", "")))
        buckets[b].append(
            {
                "case_id": cid,
                "benchmark": c.get("benchmark", ""),
                "category": c.get("category", ""),
                "prompt": c["prompt"],
                "seed": int(c.get("seed", 42)),
                "action_bucket": b,
                "observer_decision": {
                    "outcome": "edit",
                    "action": str(r1.get("action") or "other"),
                    "instruction": str(r1.get("instruction") or ""),
                    "target_rewrite": str(r1.get("target_rewrite") or c["prompt"]),
                    "coarse_region_hint": str(r1.get("coarse_region_hint") or ""),
                    "confidence": float(r1.get("confidence", 0.95)),
                },
            }
        )

    selected: list[dict[str, Any]] = []
    for key in ("add", "remove", "attr", "move"):
        pool = buckets.get(key, [])
        if not pool:
            continue
        # Evenly spread across pool so all benchmarks/categories are represented
        if len(pool) <= per_bucket:
            chosen = pool
        else:
            idxs = [round(i * (len(pool) - 1) / max(1, per_bucket - 1)) for i in range(per_bucket)]
            chosen = [pool[i] for i in idxs]
        selected.extend(chosen)
    return selected


@torch.no_grad()
def _vae_roundtrip_energy(generator, x_clean: torch.Tensor) -> tuple[float, Image.Image]:
    img = generator.decode_preview(x_clean)
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
    rgb = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(generator.device)
    x_rt = generator.encode_clean(rgb).float()
    xf = x_clean.detach().float()
    num = float((x_rt - xf).square().sum().item())
    den = float(xf.square().sum().item()) + 1e-8
    return num / den, img


def _pil_hf(img: Image.Image) -> float:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return float(compute_hf_grad(t))


def _build_edit_and_tail_conds(
    generator,
    prompt: str,
    orig_cond,
    decision: ReflectionDecision,
    *,
    condition_mode: str,
    use_rewrite_in_tail: bool,
):
    fb = compile_concise_imperative(decision.instruction)
    edit_cond = generator.encode_edit_condition(
        feedback=fb,
        original_prompt=prompt,
        target_rewrite=decision.target_rewrite,
        condition_mode=condition_mode,
    )
    tail_text = (decision.target_rewrite or "").strip() if use_rewrite_in_tail else ""
    tail_cond = generator.encode_prompt(tail_text) if (tail_text and tail_text != prompt.strip()) else orig_cond
    return edit_cond, tail_cond, fb


def cmd_run(args: argparse.Namespace) -> None:
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    gcfg, rcfg, ccfg = cfg["generator"], cfg["reflection"], cfg["corrector"]
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.cases_json:
        samples = json.loads(Path(args.cases_json).read_text(encoding="utf-8"))
    else:
        samples = _select_stratified_cases(Path(args.bench_dir), per_bucket=int(args.per_bucket))
    if args.rank == 0:
        (out_dir / "selected_samples.json").write_text(
            json.dumps(samples, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    device = _setup_device(args.device)
    adapter = build_generator(
        cfg, device, attach_corrector=True, default_zimage_src=DEFAULT_ZIMAGE_CORE, config_root=ROOT
    )
    load_corrector_weights(adapter, args.checkpoint, prefer_ema=True, strict=True)
    null_cond = adapter.encode_prompt(None)

    p0 = float(rcfg["read_progress"])
    p_stop = float(rcfg["stop_progress"])
    p_rewind = float(rcfg.get("rewind_progress", 0.14))
    p_restart = float(args.restart_progress)
    gscale = float(gcfg.get("guidance_scale", 4.0))
    cfg_int = tuple(float(v) for v in gcfg.get("cfg_interval", (0.0, 0.80)))
    edit_cfg = float(ccfg.get("edit_cfg_scale", 1.5))
    rho = float(ccfg.get("trust_region_rho", 2.0))
    cond_mode = str(ccfg.get("condition_mode", "native_prompt_plus_feedback"))
    use_rewrite_in_tail = bool(rcfg.get("use_rewrite_in_tail", True))

    # Strict control: restart_progress=None during shared bridge, all calibration/masking OFF
    bridge_transition = IsochronicTransitionV2(
        TransitionConfig(
            read_progress=p0,
            stop_progress=p_stop,
            edit_cfg_scale=edit_cfg,
            trust_region_rho=rho,
            max_rollout_steps=int(rcfg.get("max_rollout_steps", 4)),
            rewind_progress=p_rewind,
            restart_progress=None,
            restart_target_std=None,
            self_ref_calibration=False,
            spatial_mask_blend=False,
            native_guidance_scale=gscale,
            native_cfg_interval=cfg_int,
        )
    )

    mine = [(idx, s) for idx, s in enumerate(samples, 1) if (idx - 1) % args.world == args.rank]
    with torch.no_grad():
        for idx, sample in mine:
            sdir = out_dir / f"sample_{idx:03d}"
            if (sdir / "metrics.json").exists() and not args.overwrite:
                continue
            sdir.mkdir(parents=True, exist_ok=True)
            prompt = sample["prompt"]
            seed = int(sample["seed"])
            dec_raw = sample["observer_decision"]
            decision = ReflectionDecision(
                outcome="edit",
                action=str(dec_raw.get("action", "other")),
                instruction=str(dec_raw["instruction"]),
                target_rewrite=str(dec_raw.get("target_rewrite") or prompt),
                coarse_region_hint=str(dec_raw.get("coarse_region_hint") or ""),
                confidence=float(dec_raw.get("confidence", 0.95)),
            )

            orig_cond = adapter.encode_prompt(prompt)
            edit_cond, tail_cond, concise_fb = _build_edit_and_tail_conds(
                adapter, prompt, orig_cond, decision, condition_mode=cond_mode, use_rewrite_in_tail=use_rewrite_in_tail
            )

            # 1. Shared native prefix (0 -> p0) + A_native reference
            t0 = time.perf_counter()
            z_init = adapter.sample_initial_noise(seed=seed)
            with track_adapter_nfe(adapter) as pref_hook:
                state_p0, _ = adapter.sample_until(
                    z_init, p0, orig_cond, null_cond, gscale, cfg_interval=cfg_int, return_clean_at_end=False
                )
            t_prefix = time.perf_counter() - t0
            native_full = adapter.continue_native(state_p0, orig_cond, null_cond, gscale, cfg_interval=cfg_int)
            img_native = adapter.decode_preview(native_full)
            img_native.save(sdir / "A_native.png")

            # 2. Shared Corrector Bridge ONCE (p0 -> rewind 0.14 -> p_stop 0.32)
            t_b0 = time.perf_counter()
            bridge_rng = torch.Generator(device="cpu").manual_seed(seed * 97)
            tr = bridge_transition.apply(
                adapter,
                state_p0,
                edit_cond,
                original_cond=orig_cond,
                null_cond=null_cond,
                tail_cond=tail_cond,
                generator=bridge_rng,
                native_guidance_scale=gscale,
                native_cfg_interval=cfg_int,
            )
            t_bridge = time.perf_counter() - t_b0
            q = tr.state.tensor.detach().float().clone()
            p_exit = float(tr.state.progress)
            x_C0 = tr.clean_target_est.detach().float().clone()

            # 3. Shared fresh restart noise eps_restart
            restart_rng = torch.Generator(device="cpu").manual_seed(seed * 131 + 7)
            eps_restart = adapter.geometry.sample_noise(
                tuple(q.shape), device=q.device, dtype=torch.float32, generator=restart_rng
            )

            torch.save(
                {"q": q.cpu(), "p_stop": p_exit, "eps_restart": eps_restart.cpu(), "x_C0": x_C0.cpu()},
                sdir / "corrector_state.pt",
            )

            def _restart_and_tail(x_clean: torch.Tensor) -> tuple[torch.Tensor, int, float]:
                t_s = time.perf_counter()
                z_r = adapter.geometry.interpolate(x_clean.float(), eps_restart, p_restart)
                with track_adapter_nfe(adapter) as hk:
                    final_lat = adapter.continue_native(
                        LatentState(tensor=z_r, progress=p_restart, valid_mask=state_p0.valid_mask),
                        tail_cond,
                        null_cond,
                        gscale,
                        cfg_interval=cfg_int,
                    ).float()
                return final_lat, int(hk["total"]), time.perf_counter() - t_s

            arm_metrics: dict[str, Any] = {}

            # --- Arm D (no_restart) & Clean Estimate A (native_tail) ---
            t_a0 = time.perf_counter()
            with track_adapter_nfe(adapter) as hk_a_clean:
                x_A = adapter.continue_native(
                    LatentState(tensor=q, progress=p_exit, valid_mask=state_p0.valid_mask),
                    tail_cond,
                    null_cond,
                    gscale,
                    cfg_interval=cfg_int,
                ).float()
            t_a_clean = time.perf_counter() - t_a0
            e_vae_A, img_clean_A = _vae_roundtrip_energy(adapter, x_A)
            img_clean_A.save(sdir / "clean_A_native_tail.png")
            img_clean_A.save(sdir / "final_D_no_restart.png")
            arm_metrics["D_no_restart"] = {
                "clean_nfe": 0,
                "tail_nfe": int(hk_a_clean["total"]),
                "extra_nfe": int(hk_a_clean["total"]),
                "latency_sec": round(t_a_clean, 4),
                "hf_grad": round(_pil_hf(img_clean_A), 5),
                "vae_roundtrip_energy": round(e_vae_A, 6),
            }

            final_A, nfe_A_tail, t_A_tail = _restart_and_tail(x_A)
            img_final_A = adapter.decode_preview(final_A)
            img_final_A.save(sdir / "final_A.png")
            arm_metrics["A_native_tail"] = {
                "clean_nfe": int(hk_a_clean["total"]),
                "tail_nfe": nfe_A_tail,
                "extra_nfe": int(hk_a_clean["total"]) + nfe_A_tail,
                "clean_sec": round(t_a_clean, 4),
                "tail_sec": round(t_A_tail, 4),
                "latency_sec": round(t_a_clean + t_A_tail, 4),
                "hf_grad": round(_pil_hf(img_final_A), 5),
                "vae_roundtrip_energy": round(e_vae_A, 6),
            }

            # --- Arm B: Native DiT 1-step Clean Estimate (exit_clean) ---
            t_b1 = time.perf_counter()
            with track_adapter_nfe(adapter) as hk_b_clean:
                x_B = adapter.predict_clean(q, p_exit, tail_cond, use_corrector=False).float()
            t_b_clean = time.perf_counter() - t_b1
            e_vae_B, img_clean_B = _vae_roundtrip_energy(adapter, x_B)
            img_clean_B.save(sdir / "clean_B_exit_clean.png")
            final_B, nfe_B_tail, t_B_tail = _restart_and_tail(x_B)
            img_final_B = adapter.decode_preview(final_B)
            img_final_B.save(sdir / "final_B.png")
            arm_metrics["B_exit_clean"] = {
                "clean_nfe": int(hk_b_clean["total"]),
                "tail_nfe": nfe_B_tail,
                "extra_nfe": int(hk_b_clean["total"]) + nfe_B_tail,
                "clean_sec": round(t_b_clean, 4),
                "tail_sec": round(t_B_tail, 4),
                "latency_sec": round(t_b_clean + t_B_tail, 4),
                "hf_grad": round(_pil_hf(img_final_B), 5),
                "vae_roundtrip_energy": round(e_vae_B, 6),
            }

            # --- Arm C: Corrector 1-step Clean Estimate (corrector_clean) ---
            t_c1 = time.perf_counter()
            with track_adapter_nfe(adapter) as hk_c_clean:
                x_C = adapter.predict_clean(q, p_exit, edit_cond, use_corrector=True).float()
            t_c_clean = time.perf_counter() - t_c1
            e_vae_C, img_clean_C = _vae_roundtrip_energy(adapter, x_C)
            img_clean_C.save(sdir / "clean_C_corrector.png")
            final_C, nfe_C_tail, t_C_tail = _restart_and_tail(x_C)
            img_final_C = adapter.decode_preview(final_C)
            img_final_C.save(sdir / "final_C.png")
            arm_metrics["C_corrector_clean"] = {
                "clean_nfe": int(hk_c_clean["total"]),
                "tail_nfe": nfe_C_tail,
                "extra_nfe": int(hk_c_clean["total"]) + nfe_C_tail,
                "clean_sec": round(t_c_clean, 4),
                "tail_sec": round(t_C_tail, 4),
                "latency_sec": round(t_c_clean + t_C_tail, 4),
                "hf_grad": round(_pil_hf(img_final_C), 5),
                "vae_roundtrip_energy": round(e_vae_C, 6),
            }

            # --- Diagnostic C0: zero-extra-NFE velocity extrapolation ---
            e_vae_C0, img_clean_C0 = _vae_roundtrip_energy(adapter, x_C0)
            img_clean_C0.save(sdir / "clean_C0_vel_extrap.png")
            arm_metrics["C0_vel_extrap_diag"] = {
                "clean_nfe": 0,
                "vae_roundtrip_energy": round(e_vae_C0, 6),
            }

            # --- Optional Guided Controls (B-Guided & C-Guided) ---
            if args.include_guided:
                t_bg0 = time.perf_counter()
                with track_adapter_nfe(adapter) as hk_bg:
                    v_b_cond = adapter.predict_v_clean(q, p_exit, tail_cond, use_corrector=False).float()
                    v_b_null = adapter.predict_v_clean(q, p_exit, null_cond, use_corrector=False).float()
                    v_b_cfg = v_b_null + gscale * (v_b_cond - v_b_null)
                    x_Bg = (q + (1.0 - p_exit) * v_b_cfg).float()
                t_bg_clean = time.perf_counter() - t_bg0
                e_vae_Bg, img_clean_Bg = _vae_roundtrip_energy(adapter, x_Bg)
                img_clean_Bg.save(sdir / "clean_B_guided.png")
                final_Bg, nfe_Bg_tail, t_Bg_tail = _restart_and_tail(x_Bg)
                img_final_Bg = adapter.decode_preview(final_Bg)
                img_final_Bg.save(sdir / "final_B_guided.png")
                arm_metrics["B_guided"] = {
                    "clean_nfe": int(hk_bg["total"]),
                    "tail_nfe": nfe_Bg_tail,
                    "extra_nfe": int(hk_bg["total"]) + nfe_Bg_tail,
                    "latency_sec": round(t_bg_clean + t_Bg_tail, 4),
                    "hf_grad": round(_pil_hf(img_final_Bg), 5),
                    "vae_roundtrip_energy": round(e_vae_Bg, 6),
                }

                t_cg0 = time.perf_counter()
                with track_adapter_nfe(adapter) as hk_cg:
                    v_c_cfg = bridge_transition._guided_v(adapter, q, p_exit, edit_cond, null_cond, use_cfg_step=True).float()
                    x_Cg = (q + (1.0 - p_exit) * v_c_cfg).float()
                t_cg_clean = time.perf_counter() - t_cg0
                e_vae_Cg, img_clean_Cg = _vae_roundtrip_energy(adapter, x_Cg)
                img_clean_Cg.save(sdir / "clean_C_guided.png")
                final_Cg, nfe_Cg_tail, t_Cg_tail = _restart_and_tail(x_Cg)
                img_final_Cg = adapter.decode_preview(final_Cg)
                img_final_Cg.save(sdir / "final_C_guided.png")
                arm_metrics["C_guided"] = {
                    "clean_nfe": int(hk_cg["total"]),
                    "tail_nfe": nfe_Cg_tail,
                    "extra_nfe": int(hk_cg["total"]) + nfe_Cg_tail,
                    "latency_sec": round(t_cg_clean + t_Cg_tail, 4),
                    "hf_grad": round(_pil_hf(img_final_Cg), 5),
                    "vae_roundtrip_energy": round(e_vae_Cg, 6),
                }

            meta = {
                "sample_index": idx,
                "case_id": sample["case_id"],
                "benchmark": sample.get("benchmark", ""),
                "category": sample.get("category", ""),
                "action_bucket": sample.get("action_bucket", ""),
                "prompt": prompt,
                "concise_feedback": concise_fb,
                "seed": seed,
                "controls": {
                    "read_progress": p0,
                    "stop_progress": p_exit,
                    "rewind_progress": p_rewind,
                    "restart_progress": p_restart,
                    "guidance_scale": gscale,
                    "cfg_interval": list(cfg_int),
                    "edit_cfg_scale": edit_cfg,
                    "trust_region_rho": rho,
                    "use_rewrite_in_tail": use_rewrite_in_tail,
                    "restart_target_std": None,
                    "self_ref_calibration": False,
                    "spatial_mask_blend": False,
                },
                "shared_stage": {
                    "prefix_nfe": int(pref_hook["total"]),
                    "prefix_sec": round(t_prefix, 4),
                    "bridge_nfe": int(tr.telemetry["bridge_nfe"]),
                    "bridge_sec": round(t_bridge, 4),
                    "A_native_hf_grad": round(_pil_hf(img_native), 5),
                },
            }
            (sdir / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            (sdir / "observer_decision.json").write_text(
                json.dumps(dec_raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            (sdir / "metrics.json").write_text(
                json.dumps(arm_metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            print(
                f"[rank {args.rank}] sample_{idx:03d} ({sample['action_bucket']}) "
                f"E_VAE: A={e_vae_A:.4f} B={e_vae_B:.4f} C={e_vae_C:.4f} C0={e_vae_C0:.4f}",
                flush=True,
            )


def _extract_json(text: str) -> dict[str, Any]:
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}


def cmd_score(args: argparse.Namespace) -> None:
    """Prompt-only blind VLM scoring for Ghosting (0-3), Sharpness (1-10), Edit Fidelity (0-1), Preservation (1-10)."""
    out_dir = Path(args.out).resolve()
    sample_dirs = sorted(d for d in out_dir.iterdir() if d.is_dir() and d.name.startswith("sample_"))
    device = _setup_device(args.device)
    observer = LocalHFObserver(args.judge_model, device=device, disable_thinking=True)

    arms = [
        ("D_no_restart", "final_D_no_restart.png"),
        ("A_native_tail", "final_A.png"),
        ("B_exit_clean", "final_B.png"),
        ("C_corrector_clean", "final_C.png"),
        ("B_guided", "final_B_guided.png"),
        ("C_guided", "final_C_guided.png"),
    ]

    agg: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for sdir in sample_dirs:
        meta = json.loads((sdir / "metadata.json").read_text(encoding="utf-8"))
        metrics = json.loads((sdir / "metrics.json").read_text(encoding="utf-8"))
        prompt = meta["prompt"]
        fb = meta["concise_feedback"]

        vlm_scores: dict[str, Any] = {}
        for arm_key, fname in arms:
            img_path = sdir / fname
            if not img_path.exists():
                continue
            with Image.open(img_path) as im:
                pil_im = im.convert("RGB")
            judge_prompt = (
                f"Target prompt: {prompt}\n"
                f"Requested edit: {fb}\n\n"
                "Evaluate this generated image strictly and output ONLY valid JSON with keys:\n"
                "- ghosting_score: integer 0-3 (0=no ghosting/double contour, 1=minor detail repetition, "
                "2=clear double contour or object remnant, 3=severe ghosting/broken structure)\n"
                "- sharpness: integer 1-10 (10=crisp natural details, 1=very blurry/hazy)\n"
                "- edit_fidelity: integer 0 or 1 (1=requested edit & target prompt clearly satisfied, 0=failed)\n"
                "- preservation: integer 1-10 (10=all other prompt elements preserved cleanly, 1=severely distorted)\n"
                "- note: brief 1-sentence reason"
            )
            raw = observer.query(pil_im, judge_prompt, max_new_tokens=160)
            parsed = _extract_json(raw)
            vlm_scores[arm_key] = parsed
            if arm_key in metrics:
                metrics[arm_key]["vlm"] = parsed
                for k in ("ghosting_score", "sharpness", "edit_fidelity", "preservation"):
                    if k in parsed and parsed[k] is not None:
                        agg[arm_key][k].append(float(parsed[k]))
                for k in ("vae_roundtrip_energy", "hf_grad", "extra_nfe", "latency_sec"):
                    if k in metrics[arm_key]:
                        agg[arm_key][k].append(float(metrics[arm_key][k]))

        (sdir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Scored {sdir.name}: " + ", ".join(f"{k}=G{v.get('ghosting_score')}/F{v.get('edit_fidelity')}" for k, v in vlm_scores.items()), flush=True)

    summary = {}
    for arm_key, cols in agg.items():
        summary[arm_key] = {
            "n": len(cols.get("ghosting_score", [])),
            "ghosting_mean": round(float(np.mean(cols["ghosting_score"])), 3) if cols["ghosting_score"] else None,
            "sharpness_mean": round(float(np.mean(cols["sharpness"])), 3) if cols["sharpness"] else None,
            "edit_fidelity_rate": round(float(np.mean(cols["edit_fidelity"])), 4) if cols["edit_fidelity"] else None,
            "preservation_mean": round(float(np.mean(cols["preservation"])), 3) if cols["preservation"] else None,
            "vae_energy_mean": round(float(np.mean(cols["vae_roundtrip_energy"])), 5) if cols["vae_roundtrip_energy"] else None,
            "hf_grad_mean": round(float(np.mean(cols["hf_grad"])), 5) if cols["hf_grad"] else None,
            "extra_nfe_mean": round(float(np.mean(cols["extra_nfe"])), 2) if cols["extra_nfe"] else None,
            "latency_sec_mean": round(float(np.mean(cols["latency_sec"])), 3) if cols["latency_sec"] else None,
        }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    sr = sub.add_parser("run")
    sr.add_argument("--config", required=True)
    sr.add_argument("--checkpoint", required=True)
    sr.add_argument("--out", required=True)
    sr.add_argument("--bench-dir", default="/data/zyd_workspace/outputs/bench_zimage_lora_1ep_col4_20261202")
    sr.add_argument("--cases-json", default=None)
    sr.add_argument("--per-bucket", type=int, default=6)
    sr.add_argument("--restart-progress", type=float, default=0.24)
    sr.add_argument("--include-guided", action="store_true")
    sr.add_argument("--overwrite", action="store_true")
    sr.add_argument("--rank", type=int, default=0)
    sr.add_argument("--world", type=int, default=1)
    sr.add_argument("--device", default="npu:0")
    sr.set_defaults(func=cmd_run)

    ss = sub.add_parser("score")
    ss.add_argument("--out", required=True)
    ss.add_argument("--judge-model", default="/data/zyd_workspace/models/Qwen3-VL-8B-Instruct")
    ss.add_argument("--device", default="npu:0")
    ss.set_defaults(func=cmd_score)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
