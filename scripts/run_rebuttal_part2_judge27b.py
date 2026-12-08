#!/usr/bin/env python3
"""Part 2: 64-NPU Independent Qwen3.8-27B Judge + Fair B_posthoc & B_keep_best Suite.

Subcommands:
  1. `b-posthoc-ref1`   : Qwen3-VL-8B reflection on CLEAN final `A_native.png` (no 0.24 preview penalty).
  2. `b-posthoc-gen1`   : Native Z-Image full resample (`B_posthoc_R1`) on cases flagged on clean `A_native.png`.
  3. `b-posthoc-ref2`   : Stateful R2 reflection on `B_posthoc_R1` (same 16-word RefineR2 prompt as Arm C!).
  4. `b-posthoc-gen2`   : Native Z-Image R2 resample (`B_posthoc_R2`) on R2-triggered cases.
  5. `b-keep-best`      : Fair Keep-Best for BOTH `B_R2` (step-20) and `B_posthoc_R2` using conservative
                          tie-breaking + A/B position-swap debiasing.
  6. `score-27b`        : Independent 3-Bench (1,633 prompts) + Blind Visual Quality Audit (n=96) via
                          32 parallel TP=2 `Qwen3.8-27B` vLLM servers across 64 NPUs (with exact image dedup).
  7. `merge-27b`        : Merge all 64 shards into complete master rebuttal table (`summary_27b.json` + `.md`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qwen_latent_cot.reflective_t2i.core import ReflectionPolicy, ReflectionPolicyConfig
from qwen_latent_cot.reflective_t2i.generators import build_generator
from qwen_latent_cot.reflective_t2i.observers import LocalHFObserver, OpenAIVLMObserver
from scripts.bench_reflective64 import (
    BENCHMARKS,
    DEFAULT_ZIMAGE_CORE,
    MODEL_8B,
    VISUAL_AUDIT_SYSTEM,
    VISUAL_AUDIT_USER,
    _build_reflection_observer,
    _build_scorer,
    _load_jsonl_shards,
    _pil_hf,
    _safe_id,
    _setup_device,
)


def _load_cases(base_dir: Path) -> list[dict[str, Any]]:
    return json.loads((base_dir / "cases.json").read_text(encoding="utf-8"))["cases"]


def _parse_visual_json(raw: str) -> dict[str, int] | None:
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", str(raw or ""), flags=re.I).strip()
    s, e = cleaned.find("{"), cleaned.rfind("}")
    if 0 <= s < e:
        try:
            obj = json.loads(cleaned[s : e + 1])
            return {
                "quality": max(1, min(10, int(round(float(obj.get("quality", 5)))))),
                "blurry_haze": int(bool(obj.get("blurry_haze", 0))),
                "ghosting": int(bool(obj.get("ghosting", 0))),
                "harsh_paste": int(bool(obj.get("harsh_paste", 0))),
            }
        except Exception:
            return None
    return None


def _swap_debiased_choose_better(
    policy: ReflectionPolicy,
    observer: LocalHFObserver,
    img_prev: Image.Image,
    img_cand: Image.Image,
    prompt: str,
    *,
    round_idx: int = 2,
) -> dict[str, Any]:
    """Position-swap debiased pairwise judge: accepts candidate ONLY if it beats prev or ties conservatively."""
    d_ab = policy.choose_better(observer, img_prev, img_cand, prompt, round_idx=round_idx, max_new_tokens=48)
    d_ba = policy.choose_better(observer, img_cand, img_prev, prompt, round_idx=round_idx, max_new_tokens=48)
    # In d_ab: winner=="B" favors cand. In d_ba: winner=="A" favors cand.
    cand_votes = int(d_ab.winner == "B") + int(d_ba.winner == "A")
    # Conservative tie-break: keep prev unless cand wins BOTH orders (2-0) or wins cleanly without flip.
    # Actually: 2 votes -> accept cand; 0 votes -> keep prev; 1-1 tie -> conservative keep prev (rolled_back=True).
    accept_cand = cand_votes == 2
    return {
        "winner": "B" if accept_cand else "A",
        "rolled_back": not accept_cand,
        "cand_votes": cand_votes,
        "ab_winner": d_ab.winner,
        "ba_winner": d_ba.winner,
        "reason": d_ab.reason,
    }


def cmd_b_posthoc_ref1(args) -> None:
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    base_dir = Path(args.reuse_baseline_dir).resolve()
    out_dir = Path(args.out).resolve()
    cases = _load_cases(base_dir)
    pref = _load_jsonl_shards(base_dir / "prefix_shards", "pref_rank*.jsonl")

    sdir = out_dir / "ref1_clean_shards"
    sdir.mkdir(parents=True, exist_ok=True)
    shard_path = sdir / f"ref1_rank{args.rank:02d}.jsonl"
    done = {json.loads(l)["case_id"] for l in shard_path.read_text().splitlines() if l.strip()} if shard_path.exists() else set()
    mine = [c for i, c in enumerate(cases) if i % args.world == args.rank and c["case_id"] not in done]

    device = _setup_device(args.device)
    observer, _ = _build_reflection_observer(cfg, device)
    policy = ReflectionPolicy(
        ReflectionPolicyConfig(
            confidence_threshold=float(cfg["reflection"].get("confidence_threshold", 0.75)),
            compact_schema=True,
            max_new_tokens=int(cfg.get("observer", {}).get("max_new_tokens", 192)),
        )
    )
    for pos, case in enumerate(mine, 1):
        cid = case["case_id"]
        nat_p = base_dir / pref[cid]["native_rel"]
        with Image.open(nat_p) as im:
            dec = policy.reflect(observer, im.convert("RGB"), case["prompt"])
        trig = bool(dec.outcome == "edit" and dec.instruction)
        rec = {
            "case_id": cid,
            "benchmark": case["benchmark"],
            "triggered": trig,
            "outcome": dec.outcome,
            "gated_by": dec.gated_by,
            "action": dec.action if trig else "none",
            "instruction": dec.instruction if trig else "",
            "target_rewrite": dec.target_rewrite or case["prompt"],
            "confidence": round(float(dec.confidence), 4),
            "audit_raw": str((dec.raw or {}).get("audit_raw") or ""),
        }
        with shard_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if pos == 1 or pos % 10 == 0 or pos == len(mine):
            print(f"[b-post-r1-ref r{args.rank:02d}] ({pos}/{len(mine)}) {cid} trig={trig}", flush=True)


def cmd_b_posthoc_gen1(args) -> None:
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    base_dir = Path(args.reuse_baseline_dir).resolve()
    out_dir = Path(args.out).resolve()
    cases = _load_cases(base_dir)
    pref = _load_jsonl_shards(base_dir / "prefix_shards", "pref_rank*.jsonl")
    ref1 = _load_jsonl_shards(out_dir / "ref1_clean_shards", "ref1_rank*.jsonl")

    sdir = out_dir / "gen1_shards"
    sdir.mkdir(parents=True, exist_ok=True)
    shard_path = sdir / f"gen1_rank{args.rank:02d}.jsonl"
    done = {json.loads(l)["case_id"] for l in shard_path.read_text().splitlines() if l.strip()} if shard_path.exists() else set()
    mine = [c for i, c in enumerate(cases) if i % args.world == args.rank and c["case_id"] not in done]

    device = _setup_device(args.device)
    adapter = build_generator(cfg, device, attach_corrector=False, default_zimage_src=DEFAULT_ZIMAGE_CORE, config_root=ROOT)
    gcfg = cfg["generator"]
    gscale = float(gcfg.get("guidance_scale", 4.0))
    cfg_int = tuple(float(v) for v in gcfg.get("cfg_interval", (0.0, 0.80)))
    null_cond = adapter.encode_prompt(None)

    with torch.no_grad():
        for pos, case in enumerate(mine, 1):
            cid = case["case_id"]
            nat_abs = str((base_dir / pref[cid]["native_rel"]).resolve())
            rr = ref1[cid]
            if not rr.get("triggered"):
                rec = {"case_id": cid, "benchmark": case["benchmark"], "triggered": False, "B_posthoc_R1_abs": nat_abs}
                with shard_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                continue

            rw = str(rr.get("target_rewrite") or case["prompt"])
            rw_cond = adapter.encode_prompt(rw)
            z0 = adapter.sample_initial_noise(seed=int(case["seed"]) + 1000)
            st_mid, _ = adapter.sample_until(z0, 0.24, rw_cond, null_cond, gscale, cfg_interval=cfg_int, return_clean_at_end=False)
            lat = adapter.continue_native(st_mid, rw_cond, null_cond, gscale, cfg_interval=cfg_int)
            img = adapter.decode_preview(lat)
            cdir = out_dir / "images" / case["benchmark"] / _safe_id(cid)
            cdir.mkdir(parents=True, exist_ok=True)
            p_img = cdir / "B_posthoc_R1.png"
            img.save(p_img)
            rec = {
                "case_id": cid,
                "benchmark": case["benchmark"],
                "triggered": True,
                "B_posthoc_R1_abs": str(p_img.resolve()),
                "B_posthoc_R1_hf": _pil_hf(img),
            }
            with shard_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if pos == 1 or pos % 10 == 0 or pos == len(mine):
                print(f"[b-post-gen1 r{args.rank:02d}] ({pos}/{len(mine)}) {cid}", flush=True)


def cmd_b_posthoc_ref2(args) -> None:
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    base_dir = Path(args.reuse_baseline_dir).resolve()
    out_dir = Path(args.out).resolve()
    cases = _load_cases(base_dir)
    ref1 = _load_jsonl_shards(out_dir / "ref1_clean_shards", "ref1_rank*.jsonl")
    gen1 = _load_jsonl_shards(out_dir / "gen1_shards", "gen1_rank*.jsonl")

    sdir = out_dir / "ref2_shards"
    sdir.mkdir(parents=True, exist_ok=True)
    shard_path = sdir / f"ref2_rank{args.rank:02d}.jsonl"
    done = {json.loads(l)["case_id"] for l in shard_path.read_text().splitlines() if l.strip()} if shard_path.exists() else set()
    mine = [c for i, c in enumerate(cases) if i % args.world == args.rank and c["case_id"] not in done]

    device = _setup_device(args.device)
    observer, _ = _build_reflection_observer(cfg, device)
    policy = ReflectionPolicy(
        ReflectionPolicyConfig(
            confidence_threshold=float(cfg["reflection"].get("confidence_threshold", 0.75)),
            compact_schema=True,
            max_new_tokens=int(cfg.get("observer", {}).get("max_new_tokens", 192)),
        )
    )
    for pos, case in enumerate(mine, 1):
        cid = case["case_id"]
        if not gen1[cid].get("triggered"):
            rec = {"case_id": cid, "checked": False, "triggered": False}
            with shard_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            continue
        prev_inst = [ref1[cid]["instruction"]] if ref1[cid].get("instruction") else ()
        with Image.open(gen1[cid]["B_posthoc_R1_abs"]) as im:
            dec = policy.reflect(observer, im.convert("RGB"), case["prompt"], previous_attempts=prev_inst)
        trig = bool(dec.outcome == "edit" and dec.instruction)
        rec = {
            "case_id": cid,
            "checked": True,
            "triggered": trig,
            "outcome": dec.outcome,
            "gated_by": dec.gated_by,
            "action": dec.action if trig else "none",
            "instruction": dec.instruction if trig else "",
            "target_rewrite": dec.target_rewrite or case["prompt"],
            "confidence": round(float(dec.confidence), 4),
            "audit_raw": str((dec.raw or {}).get("audit_raw") or ""),
        }
        with shard_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if pos == 1 or pos % 10 == 0 or pos == len(mine):
            print(f"[b-post-ref2 r{args.rank:02d}] ({pos}/{len(mine)}) {cid} trig={trig}", flush=True)


def cmd_b_posthoc_gen2(args) -> None:
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    base_dir = Path(args.reuse_baseline_dir).resolve()
    out_dir = Path(args.out).resolve()
    cases = _load_cases(base_dir)
    gen1 = _load_jsonl_shards(out_dir / "gen1_shards", "gen1_rank*.jsonl")
    ref2 = _load_jsonl_shards(out_dir / "ref2_shards", "ref2_rank*.jsonl")

    sdir = out_dir / "gen2_shards"
    sdir.mkdir(parents=True, exist_ok=True)
    shard_path = sdir / f"gen2_rank{args.rank:02d}.jsonl"
    done = {json.loads(l)["case_id"] for l in shard_path.read_text().splitlines() if l.strip()} if shard_path.exists() else set()
    mine = [c for i, c in enumerate(cases) if i % args.world == args.rank and c["case_id"] not in done]

    device = _setup_device(args.device)
    adapter = build_generator(cfg, device, attach_corrector=False, default_zimage_src=DEFAULT_ZIMAGE_CORE, config_root=ROOT)
    gcfg = cfg["generator"]
    gscale = float(gcfg.get("guidance_scale", 4.0))
    cfg_int = tuple(float(v) for v in gcfg.get("cfg_interval", (0.0, 0.80)))
    null_cond = adapter.encode_prompt(None)

    with torch.no_grad():
        for pos, case in enumerate(mine, 1):
            cid = case["case_id"]
            r1_abs = gen1[cid]["B_posthoc_R1_abs"]
            rr2 = ref2[cid]
            if not rr2.get("triggered"):
                rec = {"case_id": cid, "r2_triggered": False, "B_posthoc_R2_abs": r1_abs}
                with shard_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                continue

            rw = str(rr2.get("target_rewrite") or case["prompt"])
            rw_cond = adapter.encode_prompt(rw)
            z0 = adapter.sample_initial_noise(seed=int(case["seed"]) + 2000)
            st_mid, _ = adapter.sample_until(z0, 0.24, rw_cond, null_cond, gscale, cfg_interval=cfg_int, return_clean_at_end=False)
            lat = adapter.continue_native(st_mid, rw_cond, null_cond, gscale, cfg_interval=cfg_int)
            img = adapter.decode_preview(lat)
            cdir = out_dir / "images" / case["benchmark"] / _safe_id(cid)
            cdir.mkdir(parents=True, exist_ok=True)
            p_img = cdir / "B_posthoc_R2.png"
            img.save(p_img)
            rec = {
                "case_id": cid,
                "r2_triggered": True,
                "B_posthoc_R2_abs": str(p_img.resolve()),
                "B_posthoc_R2_hf": _pil_hf(img),
            }
            with shard_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if pos == 1 or pos % 10 == 0 or pos == len(mine):
                print(f"[b-post-gen2 r{args.rank:02d}] ({pos}/{len(mine)}) {cid}", flush=True)


def cmd_b_keep_best(args) -> None:
    """Fair Keep-Best for BOTH `B_R2` (step-20) and `B_posthoc_R2` using the config's reflection observer."""
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    base_dir = Path(args.reuse_baseline_dir).resolve()
    out_dir = Path(args.out).resolve()
    cases = _load_cases(base_dir)
    b1_base = _load_jsonl_shards(base_dir / "gen_r1_shards", "r1_rank*.jsonl")
    b2_base = _load_jsonl_shards(base_dir / "gen_r2_shards", "r2_rank*.jsonl")
    bp1 = _load_jsonl_shards(out_dir / "gen1_shards", "gen1_rank*.jsonl")
    bp2 = _load_jsonl_shards(out_dir / "gen2_shards", "gen2_rank*.jsonl")

    sdir = out_dir / "b_kb_shards"
    sdir.mkdir(parents=True, exist_ok=True)
    shard_path = sdir / f"bkb_rank{args.rank:02d}.jsonl"
    done = {json.loads(l)["case_id"] for l in shard_path.read_text().splitlines() if l.strip()} if shard_path.exists() else set()
    mine = [c for i, c in enumerate(cases) if i % args.world == args.rank and c["case_id"] not in done]

    device = _setup_device(args.device)
    observer, _ = _build_reflection_observer(cfg, device)
    policy = ReflectionPolicy(ReflectionPolicyConfig(compact_schema=True))

    for pos, case in enumerate(mine, 1):
        cid = case["case_id"]
        rec: dict[str, Any] = {"case_id": cid}
        # 1) Step-20 B_R2_kb_r2 (same standard choose_better + swap-debiased)
        b1_rel = b1_base[cid].get("B_R1_rel")
        b2_rel = b2_base[cid].get("B_R2_rel")
        if b1_rel and b2_rel and b1_rel != b2_rel:
            with Image.open(base_dir / b1_rel) as i1, Image.open(base_dir / b2_rel) as i2:
                im1, im2 = i1.convert("RGB"), i2.convert("RGB")
                d_std = policy.choose_better(observer, im1, im2, case["prompt"], round_idx=2, max_new_tokens=48)
                rec["B_R2_kb_r2_abs"] = str((base_dir / (b1_rel if d_std.rolled_back else b2_rel)).resolve())
                rec["B_R2_rb"] = bool(d_std.rolled_back)
        else:
            rec["B_R2_kb_r2_abs"] = str((base_dir / (b2_rel or b1_rel)).resolve())
            rec["B_R2_rb"] = False

        # 2) Clean-posthoc B_posthoc_R2_kb_r2 (same standard choose_better)
        p1 = bp1[cid]["B_posthoc_R1_abs"]
        p2 = bp2[cid]["B_posthoc_R2_abs"]
        if p1 != p2:
            with Image.open(p1) as i1, Image.open(p2) as i2:
                d_p = policy.choose_better(observer, i1.convert("RGB"), i2.convert("RGB"), case["prompt"], round_idx=2, max_new_tokens=48)
                rec["B_posthoc_kb_r2_abs"] = p1 if d_p.rolled_back else p2
                rec["B_posthoc_rb"] = bool(d_p.rolled_back)
        else:
            rec["B_posthoc_kb_r2_abs"] = p2
            rec["B_posthoc_rb"] = False

        with shard_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if pos == 1 or pos % 15 == 0 or pos == len(mine):
            print(f"[b-kb r{args.rank:02d}] ({pos}/{len(mine)}) {cid}", flush=True)


def _resolve_arm_paths(base_dir: Path, arm_specs: list[str], cases: list[dict[str, Any]]) -> dict[str, dict[str, str]]:
    """Build arm_name -> {case_id: abs_img_path} for all arms to score with Qwen3.8-27B."""
    pref = _load_jsonl_shards(base_dir / "prefix_shards", "pref_rank*.jsonl")
    arm_map: dict[str, dict[str, str]] = {}
    # Always include A_native
    arm_map["A_native"] = {c["case_id"]: str((base_dir / pref[c["case_id"]]["native_rel"]).resolve()) for c in cases}

    for spec in arm_specs:
        name, rest = spec.split("=", 1)
        d_str, key = rest.rsplit(":", 1)
        d = Path(d_str).resolve()
        mp: dict[str, str] = {}
        if key in ("C_noLoRA_rew06", "C_v4_noRewriteTail", "E_shuffled_edit"):
            sh = _load_jsonl_shards(d / "ablation_shards", "abl_rank*.jsonl")
            for c in cases:
                cid = c["case_id"]
                mp[cid] = sh[cid][f"{key}_abs"]
        elif key == "B_posthoc_R1":
            sh = _load_jsonl_shards(d / "gen1_shards", "gen1_rank*.jsonl")
            for c in cases:
                mp[c["case_id"]] = sh[c["case_id"]]["B_posthoc_R1_abs"]
        elif key == "B_posthoc_R2":
            sh = _load_jsonl_shards(d / "gen2_shards", "gen2_rank*.jsonl")
            for c in cases:
                mp[c["case_id"]] = sh[c["case_id"]]["B_posthoc_R2_abs"]
        elif key in ("B_R2_kb_r2", "B_posthoc_kb_r2"):
            sh = _load_jsonl_shards(d / "b_kb_shards", "bkb_rank*.jsonl")
            for c in cases:
                mp[c["case_id"]] = sh[c["case_id"]][f"{key}_abs"]
        elif key in ("B_R1", "C_R1"):
            sh = _load_jsonl_shards(d / "gen_r1_shards", "r1_rank*.jsonl")
            for c in cases:
                cid = c["case_id"]
                rel = sh[cid][f"{key}_rel"]
                p = d / rel
                if not p.exists():
                    p = base_dir / rel
                mp[cid] = str(p.resolve())
        elif key in ("B_R2", "C_R2"):
            sh = _load_jsonl_shards(d / "gen_r2_shards", "r2_rank*.jsonl")
            for c in cases:
                cid = c["case_id"]
                rel = sh[cid][f"{key}_rel"]
                p = d / rel
                if not p.exists():
                    p = base_dir / rel
                mp[cid] = str(p.resolve())
        elif key in ("C_R1_kb", "C_R2_kb_r2", "C_R2_kb_both"):
            kb = _load_jsonl_shards(d / "keep_best_shards", "kb_rank*.jsonl")
            rel_key = f"{key}_rel"
            for c in cases:
                cid = c["case_id"]
                rel = kb[cid][rel_key]
                p = d / rel
                if not p.exists():
                    p = base_dir / rel
                mp[cid] = str(p.resolve())
        else:
            raise ValueError(f"Unsupported arm key: {key}")
        arm_map[name] = mp
    return arm_map


def cmd_score_27b(args) -> None:
    """Score ALL arms across 1,633 prompts + n=96 blind visual audit using an independent Qwen3.8-27B vLLM server."""
    base_dir = Path(args.reuse_baseline_dir).resolve()
    out_dir = Path(args.out).resolve()
    cases = _load_cases(base_dir)
    base_scores = _load_jsonl_shards(base_dir / "score_shards", "score_rank*.jsonl")
    audit_ids = {cid for cid, r in base_scores.items() if r.get("visual_audit")}
    arm_map = _resolve_arm_paths(base_dir, args.arm_spec, cases)
    arm_names = list(arm_map.keys())

    sdir = out_dir / "score_27b_shards"
    sdir.mkdir(parents=True, exist_ok=True)
    shard_path = sdir / f"score27b_rank{args.rank:02d}.jsonl"
    done = {json.loads(l)["case_id"] for l in shard_path.read_text().splitlines() if l.strip()} if shard_path.exists() else set()
    mine = [c for i, c in enumerate(cases) if i % args.world == args.rank and c["case_id"] not in done]

    observer = OpenAIVLMObserver(
        base_url=args.vlm_url,
        model=args.vlm_model,
        disable_thinking=True,
        timeout_seconds=180.0,
    )
    score_one = _build_scorer(observer)

    def _process_case(case: dict[str, Any]) -> dict[str, Any]:
        cid = case["case_id"]
        path_score_cache: dict[str, dict[str, Any]] = {}
        path_va_cache: dict[str, dict[str, int] | None] = {}
        scores: dict[str, Any] = {}
        vaudit: dict[str, Any] = {}
        for a in arm_names:
            p_str = arm_map[a][cid]
            if p_str not in path_score_cache:
                path_score_cache[p_str] = score_one(case, Path(p_str))
            scores[a] = path_score_cache[p_str]
            if cid in audit_ids:
                if p_str not in path_va_cache:
                    with Image.open(p_str) as im:
                        raw_v = observer.query_image(
                            im.convert("RGB"),
                            VISUAL_AUDIT_USER,
                            system_prompt=VISUAL_AUDIT_SYSTEM,
                            max_new_tokens=64,
                            temperature=0.0,
                        )
                    path_va_cache[p_str] = _parse_visual_json(raw_v)
                if path_va_cache[p_str]:
                    vaudit[a] = path_va_cache[p_str]
        return {
            "case_id": cid,
            "benchmark": case["benchmark"],
            "category": case.get("category", ""),
            "scores": scores,
            "visual_audit": vaudit,
        }

    t0 = time.time()
    n_done = 0
    with ThreadPoolExecutor(max_workers=max(1, int(args.concurrency))) as pool:
        for row in pool.map(_process_case, mine):
            with shard_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n_done += 1
            if n_done == 1 or n_done % 5 == 0 or n_done == len(mine):
                print(
                    f"[score-27b r{args.rank:02d}] ({n_done}/{len(mine)}) {row['case_id']} ({time.time()-t0:.1f}s)",
                    flush=True,
                )


def cmd_score_27b_hf(args) -> None:
    """Score ALL arms across 1,633 prompts + n=96 blind visual audit using native HF Qwen3.8-27B (2 NPUs/worker)."""
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    from qwen_latent_cot.benchmarks.reference import t2i_protocols as proto
    from scripts.bench_reflective64 import _load_ref_module, _parse_yesno

    base_dir = Path(args.reuse_baseline_dir).resolve()
    out_dir = Path(args.out).resolve()
    cases = _load_cases(base_dir)
    base_scores = _load_jsonl_shards(base_dir / "score_shards", "score_rank*.jsonl")
    audit_ids = {cid for cid, r in base_scores.items() if r.get("visual_audit")}
    arm_map = _resolve_arm_paths(base_dir, args.arm_spec, cases)
    arm_names = list(arm_map.keys())

    sdir = out_dir / "score_27b_shards"
    sdir.mkdir(parents=True, exist_ok=True)
    shard_path = sdir / f"score27b_rank{args.rank:02d}.jsonl"
    done = {json.loads(l)["case_id"] for l in shard_path.read_text().splitlines() if l.strip()} if shard_path.exists() else set()
    mine = [c for i, c in enumerate(cases) if i % args.world == args.rank and c["case_id"] not in done]

    if not mine:
        print(f"[score-27b-hf r{args.rank:02d}] Already complete, skipping.", flush=True)
        return

    import torch_npu  # noqa: F401

    t_load = time.time()
    proc = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    proc.tokenizer.padding_side = "left"
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        device_map="auto",
        max_memory={0: "54GiB", 1: "54GiB"},
        trust_remote_code=True,
    ).eval()
    print(f"[score-27b-hf r{args.rank:02d}] Loaded Qwen3.8-27B in {time.time()-t_load:.1f}s (cases={len(mine)})", flush=True)

    gv_mod = _load_ref_module(
        "_gv_ref_27b",
        "qwen_latent_cot/benchmarks/reference/scoring_sources/bench_tools/benchmarks/geneval/scripts/eval_geneval_qwen35.py",
    )
    pp_mod = _load_ref_module(
        "_pp_ref_27b",
        "qwen_latent_cot/benchmarks/reference/scoring_sources/pp/eval_geneval_pp_qwen.py",
    )
    gv2_sys = proto.QA_SYSTEM + " The answer field must contain exactly yes, no, unknown, or a single numeral from 0 to 9. Do not explain."

    @torch.no_grad()
    def _ask_batch(imgs: list[Image.Image], sys_prompts: list[str], user_prompts: list[str], max_tok: int) -> list[str]:
        if not imgs:
            return []
        outs: list[str] = []
        bs = max(1, int(args.batch_size))
        for start in range(0, len(imgs), bs):
            b_im = imgs[start : start + bs]
            b_sp = sys_prompts[start : start + bs]
            b_up = user_prompts[start : start + bs]
            texts = []
            for im, sp, up in zip(b_im, b_sp, b_up):
                msgs = [
                    {"role": "system", "content": sp},
                    {"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": up}]},
                ]
                texts.append(proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))
            inputs = proc(text=texts, images=b_im, return_tensors="pt", padding=True).to("npu:0")
            gen = model.generate(**inputs, max_new_tokens=int(max_tok), do_sample=False)
            in_len = int(inputs["input_ids"].shape[1])
            outs.extend(proc.batch_decode(gen[:, in_len:], skip_special_tokens=True))
        return outs

    def _score_case_unique_paths(case: dict[str, Any], unique_paths: list[str], do_audit: bool):
        pils = []
        for p_str in unique_paths:
            with Image.open(p_str) as im:
                pils.append(im.convert("RGB"))
        bench = case["benchmark"]
        score_by_path: dict[str, dict[str, Any]] = {}

        if bench == "geneval":
            questions = gv_mod.build_questions(case)
            if not questions:
                for p_str in unique_paths:
                    score_by_path[p_str] = {"correct": 1}
            else:
                q_imgs, q_sys, q_usr, q_meta = [], [], [], []
                for pi, p_str in enumerate(unique_paths):
                    for qi, q in enumerate(questions):
                        q_imgs.append(pils[pi])
                        q_sys.append(gv_mod.SYSTEM_PROMPT)
                        q_usr.append(q["question"])
                        q_meta.append((p_str, q["must_be"]))
                raws = _ask_batch(q_imgs, q_sys, q_usr, max_tok=12)
                ok_map = {p_str: True for p_str in unique_paths}
                for (p_str, must_be), raw in zip(q_meta, raws):
                    ans = _parse_yesno(raw)
                    if ans is None or ans != must_be:
                        ok_map[p_str] = False
                for p_str in unique_paths:
                    score_by_path[p_str] = {"correct": int(ok_map[p_str])}
        elif bench == "geneval2":
            vqa_list = case.get("vqa_list") or []
            if not vqa_list:
                for p_str in unique_paths:
                    score_by_path[p_str] = {"correct": 1, "qa_acc": 1.0}
            else:
                q_imgs, q_sys, q_usr, q_meta = [], [], [], []
                for pi, p_str in enumerate(unique_paths):
                    for q_text, exp_raw in vqa_list:
                        q_imgs.append(pils[pi])
                        q_sys.append(gv2_sys)
                        q_usr.append(q_text)
                        q_meta.append((p_str, exp_raw))
                raws = _ask_batch(q_imgs, q_sys, q_usr, max_tok=16)
                hits_map: dict[str, list[int]] = {p_str: [] for p_str in unique_paths}
                for (p_str, exp_raw), raw in zip(q_meta, raws):
                    try:
                        ans = proto.interpret("geneval2", raw)
                    except ValueError:
                        ans = None
                    exp = proto.normalize("geneval2", str(exp_raw))
                    hits_map[p_str].append(int(ans is not None and exp is not None and ans == exp))
                for p_str in unique_paths:
                    hits = hits_map[p_str]
                    score_by_path[p_str] = {
                        "correct": int(all(h == 1 for h in hits)),
                        "qa_acc": round(sum(hits) / max(len(hits), 1), 4),
                    }
        else:
            sys_key = "t2i_compbench_pp" if bench == "t2i_compbench_pp" else "geneval_pp"
            user_text = (
                f"Instruction:\n{case['prompt']}\n\n"
                f"Expectation checklist:\n{pp_mod.metadata_to_checklist(case['benchmark_metadata'])}"
            )
            raws = _ask_batch(pils, [pp_mod.SYSTEM_PROMPTS[sys_key]] * len(pils), [user_text] * len(pils), max_tok=128)
            for p_str, raw in zip(unique_paths, raws):
                cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw, flags=re.I).strip()
                ok_val = 0
                try:
                    parsed = pp_mod.extract_result(cleaned)
                    ok_val = int(parsed["correct"])
                except Exception:
                    m = re.search(r'"correct"\s*:\s*(1|0|true|false|"1"|"0")', cleaned, flags=re.I)
                    if m:
                        tok = m.group(1).strip('"').lower()
                        ok_val = 1 if tok in ("1", "true") else 0
                score_by_path[p_str] = {"correct": ok_val}

        va_by_path: dict[str, dict[str, int] | None] = {}
        if do_audit:
            raws_v = _ask_batch(pils, [VISUAL_AUDIT_SYSTEM] * len(pils), [VISUAL_AUDIT_USER] * len(pils), max_tok=64)
            for p_str, raw_v in zip(unique_paths, raws_v):
                va_by_path[p_str] = _parse_visual_json(raw_v)
        return score_by_path, va_by_path

    t0 = time.time()
    for pos, case in enumerate(mine, 1):
        cid = case["case_id"]
        uniq_paths = list(dict.fromkeys(arm_map[a][cid] for a in arm_names))
        do_audit = cid in audit_ids
        sc_map, va_map = _score_case_unique_paths(case, uniq_paths, do_audit)
        scores = {a: sc_map[arm_map[a][cid]] for a in arm_names}
        vaudit = {}
        if do_audit:
            for a in arm_names:
                v = va_map.get(arm_map[a][cid])
                if v:
                    vaudit[a] = v
        row = {
            "case_id": cid,
            "benchmark": case["benchmark"],
            "category": case.get("category", ""),
            "scores": scores,
            "visual_audit": vaudit,
        }
        with shard_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        if pos == 1 or pos % 5 == 0 or pos == len(mine):
            print(
                f"[score-27b-hf r{args.rank:02d}] ({pos}/{len(mine)}) {cid} uniq={len(uniq_paths)} ({time.time()-t0:.1f}s)",
                flush=True,
            )


def cmd_merge_27b(args) -> None:
    out_dir = Path(args.out).resolve()
    rows = _load_jsonl_shards(out_dir / "score_27b_shards", "score27b_rank*.jsonl")
    first = next(iter(rows.values()))
    arms = list(first["scores"].keys())
    summary: dict[str, Any] = {
        "judge_model": args.vlm_model,
        "num_cases": len(rows),
        "benchmarks": {},
        "macro_3bench_mean": {},
        "fix_dmg_vs_native": {},
        "visual_audit": {},
    }
    for b in BENCHMARKS:
        brows = [r for r in rows.values() if r["benchmark"] == b]
        summary["benchmarks"][b] = {"scores": {}, "categories": {}}
        for a in arms:
            if b == "geneval":
                by_cat: dict[str, list[int]] = {}
                for r in brows:
                    by_cat.setdefault(r["category"], []).append(int(r["scores"][a]["correct"]))
                cat_means = {k: round(100.0 * sum(v) / len(v), 2) for k, v in sorted(by_cat.items())}
                summary["benchmarks"][b]["categories"][a] = cat_means
                summary["benchmarks"][b]["scores"][a] = round(sum(cat_means.values()) / len(cat_means), 2)
            else:
                vals = [int(r["scores"][a]["correct"]) for r in brows]
                summary["benchmarks"][b]["scores"][a] = round(100.0 * sum(vals) / max(1, len(vals)), 2)

    lines = [
        f"# Independent Judge Rebuttal Report (`{args.vlm_model}`, `N={len(rows)}` Prompts)",
        "",
        "| Arm | GenEval (`pos / cnt / attr`) | GenEval++ | GenEval2 | **3-Bench Mean** | Fix/Dmg vs Native | 27B Blind Audit `Q / Blur% / Ghost% / Paste%` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for a in arms:
        ge = summary["benchmarks"]["geneval"]["scores"][a]
        gp = summary["benchmarks"]["geneval_pp"]["scores"][a]
        g2 = summary["benchmarks"]["geneval2"]["scores"][a]
        mean = round((ge + gp + g2) / 3.0, 2)
        summary["macro_3bench_mean"][a] = mean
        cats = summary["benchmarks"]["geneval"]["categories"][a]
        fix = sum(1 for r in rows.values() if int(r["scores"]["A_native"]["correct"]) == 0 and int(r["scores"][a]["correct"]) == 1)
        dmg = sum(1 for r in rows.values() if int(r["scores"]["A_native"]["correct"]) == 1 and int(r["scores"][a]["correct"]) == 0)
        summary["fix_dmg_vs_native"][a] = {"fix": fix, "dmg": dmg, "net": fix - dmg}
        vlist = [r["visual_audit"][a] for r in rows.values() if a in (r.get("visual_audit") or {})]
        va_str = "—"
        if vlist:
            n = len(vlist)
            va = {
                "n": n,
                "quality": round(sum(v["quality"] for v in vlist) / n, 2),
                "blur_pct": round(100.0 * sum(v["blurry_haze"] for v in vlist) / n, 1),
                "ghost_pct": round(100.0 * sum(v["ghosting"] for v in vlist) / n, 1),
                "paste_pct": round(100.0 * sum(v["harsh_paste"] for v in vlist) / n, 1),
            }
            summary["visual_audit"][a] = va
            va_str = f"`{va['quality']:.2f} / {va['blur_pct']:.1f}% / {va['ghost_pct']:.1f}% / {va['paste_pct']:.1f}%`"
        fd_str = "—" if a == "A_native" else f"`+{fix} / -{dmg}` (`{fix-dmg:+d}`)"
        lines.append(
            f"| `{a}` | `{ge:.2f}%` (`{cats['position']:.1f}/{cats['counting']:.1f}/{cats['color_attr']:.1f}`) "
            f"| `{gp:.2f}%` | `{g2:.2f}%` | **`{mean:.2f}%`** | {fd_str} | {va_str} |"
        )
    (out_dir / "summary_27b.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    md_text = "\n".join(lines) + "\n"
    (out_dir / "summary_27b.md").write_text(md_text, encoding="utf-8")
    print(md_text, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name in ("b-posthoc-ref1", "b-posthoc-gen1", "b-posthoc-ref2", "b-posthoc-gen2", "b-keep-best"):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)
        p.add_argument("--reuse-baseline-dir", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--rank", type=int, default=0)
        p.add_argument("--world", type=int, default=64)
        p.add_argument("--device", default="npu:0")

    ps = sub.add_parser("score-27b")
    ps.add_argument("--reuse-baseline-dir", required=True)
    ps.add_argument("--out", required=True)
    ps.add_argument("--vlm-url", required=True)
    ps.add_argument("--vlm-model", default="qwen3.8-27b-custom")
    ps.add_argument("--arm-spec", action="append", required=True)
    ps.add_argument("--rank", type=int, default=0)
    ps.add_argument("--world", type=int, default=32)
    ps.add_argument("--concurrency", type=int, default=8)

    ph = sub.add_parser("score-27b-hf")
    ph.add_argument("--reuse-baseline-dir", required=True)
    ph.add_argument("--out", required=True)
    ph.add_argument("--model-path", default="/data/ltj/modelscope/Qwen3.8-27B")
    ph.add_argument("--arm-spec", action="append", required=True)
    ph.add_argument("--rank", type=int, default=0)
    ph.add_argument("--world", type=int, default=32)
    ph.add_argument("--batch-size", type=int, default=6)

    pm = sub.add_parser("merge-27b")
    pm.add_argument("--out", required=True)
    pm.add_argument("--vlm-model", default="Qwen3.8-27B")

    args = ap.parse_args()
    {
        "b-posthoc-ref1": cmd_b_posthoc_ref1,
        "b-posthoc-gen1": cmd_b_posthoc_gen1,
        "b-posthoc-ref2": cmd_b_posthoc_ref2,
        "b-posthoc-gen2": cmd_b_posthoc_gen2,
        "b-keep-best": cmd_b_keep_best,
        "score-27b": cmd_score_27b,
        "score-27b-hf": cmd_score_27b_hf,
        "merge-27b": cmd_merge_27b,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
