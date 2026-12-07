#!/usr/bin/env python3
"""Phase 3.1: Step-axis reflection point calibration on shift=6 (or any native flow schedule).

Scans candidate native compute steps (default: 10,12,14,16,18,20 on Z-Image 30-step shift=6)
using 3-step lookahead previews + optional frozen Qwen3-VL-8B R1 reflection against known
`A_native` pass/fail labels, outputting exact prefix/tail compute split, preview L1,
VLM Fail-Recall, and Pass-FP curves so the earliest high-recall reflection point p0* can
be chosen rigorously before launching Phase 3 training.

Supports optional `--rank / --world` sharding across multiple NPUs and `--merge-world` aggregation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qwen_latent_cot.reflective_t2i.evaluation.benchmark import probe_read_progress
from qwen_latent_cot.reflective_t2i.generators import build_generator
from qwen_latent_cot.reflective_t2i.observers import LocalHFObserver


DEFAULT_VLM = "/data/zyd_workspace/models/Qwen3-VL-8B-Instruct"
DEFAULT_ZIMAGE_CORE = "/data/zyd_workspace/zimage-isochronic-correction/src"


def _load_stratified_cases(
    cases_json: Path,
    score_dir: Path | None,
    num_prompts: int,
    *,
    seed: int = 42,
) -> tuple[list[str], list[int], list[int] | None]:
    cases = json.loads(cases_json.read_text(encoding="utf-8"))["cases"]
    if score_dir is None or not score_dir.exists():
        sub = cases[:num_prompts]
        return [c["prompt"] for c in sub], [int(c["seed"]) for c in sub], None

    score_map: dict[str, int] = {}
    for fp in sorted(score_dir.glob("score_rank*.jsonl")):
        for line in fp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                score_map[r["case_id"]] = int(r["scores"]["A_native"]["correct"])

    fails = [c for c in cases if score_map.get(c["case_id"]) == 0]
    passes = [c for c in cases if score_map.get(c["case_id"]) == 1]
    rng = random.Random(int(seed))
    rng.shuffle(fails)
    rng.shuffle(passes)
    half = num_prompts // 2
    sel_f = fails[:half]
    sel_p = passes[: num_prompts - half]
    # Interleave fail/pass so every `--rank / --world` shard gets a balanced mix.
    sel: list[dict[str, Any]] = []
    for i in range(max(len(sel_f), len(sel_p))):
        if i < len(sel_f):
            sel.append(sel_f[i])
        if i < len(sel_p):
            sel.append(sel_p[i])
    return (
        [c["prompt"] for c in sel],
        [int(c["seed"]) for c in sel],
        [score_map[c["case_id"]] for c in sel],
    )


def _render_md(report: dict[str, Any], *, config: str, lookahead: int) -> str:
    md = [
        "# Step-Axis Reflection Point Calibration Report",
        "",
        f"- Config: `{config}` | Lookahead: `{lookahead}` steps | Prompts: `{report['num_prompts']}`",
        "",
        "| Step | `read_progress` ($p_0$) | Prefix % | Frozen Tail Steps | Preview L1 ↓ | VLM Trigger % | Fail Recall % ↑ | Pass FP % ↓ |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, info in report["candidates"].items():
        trig = f"{info['vlm_trigger_rate']:.1f}%" if "vlm_trigger_rate" in info else "—"
        rec = f"{info['vlm_fail_recall_pct']:.1f}%" if "vlm_fail_recall_pct" in info else "—"
        fp = f"{info['vlm_pass_fp_pct']:.1f}%" if "vlm_pass_fp_pct" in info else "—"
        md.append(
            f"| {info['prefix_steps']} / {report['total_native_steps']} | `{info['read_progress']:.4f}` | "
            f"{100.0 * info['prefix_frac']:.1f}% | **{info['tail_steps']}** | "
            f"{info['mean_preview_to_final_l1']:.4f} | {trig} | **{rec}** | {fp} |"
        )
    return "\n".join(md) + "\n"


def _merge_shards(out_dir: Path, world: int, *, config: str, lookahead: int) -> None:
    shards = []
    for r in range(world):
        fp = out_dir / f"shard_{r:02d}" / "probe_summary.json"
        if not fp.exists():
            raise FileNotFoundError(f"Missing probe shard summary: {fp}")
        shards.append(json.loads(fp.read_text(encoding="utf-8")))

    base = shards[0]
    total_prompts = sum(int(s["num_prompts"]) for s in shards)
    merged_cands: dict[str, Any] = {}
    for k, ref in base["candidates"].items():
        w_l1 = w_hf = w_trig = w_fail_trig = w_pass_trig = 0.0
        n_tot = n_trig_tot = n_fail_tot = n_pass_tot = 0
        for s in shards:
            n_s = int(s["num_prompts"])
            c = s["candidates"][k]
            w_l1 += float(c["mean_preview_to_final_l1"]) * n_s
            w_hf += float(c["mean_preview_hf_grad"]) * n_s
            n_tot += n_s
            if "vlm_trigger_rate" in c:
                w_trig += float(c["vlm_trigger_rate"]) * n_s
                n_trig_tot += n_s
            nf = int(s.get("num_fails", 0))
            np_ = int(s.get("num_passes", 0))
            if nf > 0 and "vlm_fail_recall_pct" in c:
                w_fail_trig += float(c["vlm_fail_recall_pct"]) * nf
                n_fail_tot += nf
            if np_ > 0 and "vlm_pass_fp_pct" in c:
                w_pass_trig += float(c["vlm_pass_fp_pct"]) * np_
                n_pass_tot += np_
        entry = {
            "read_progress": ref["read_progress"],
            "prefix_steps": ref["prefix_steps"],
            "prefix_frac": ref["prefix_frac"],
            "midband_steps_plus_0.24": ref["midband_steps_plus_0.24"],
            "tail_steps": ref["tail_steps"],
            "mean_preview_to_final_l1": round(w_l1 / max(1, n_tot), 4),
            "mean_preview_hf_grad": round(w_hf / max(1, n_tot), 5),
        }
        if n_trig_tot > 0:
            entry["vlm_trigger_rate"] = round(w_trig / n_trig_tot, 2)
        if n_fail_tot > 0:
            entry["vlm_fail_recall_pct"] = round(w_fail_trig / n_fail_tot, 2)
        if n_pass_tot > 0:
            entry["vlm_pass_fp_pct"] = round(w_pass_trig / n_pass_tot, 2)
        merged_cands[k] = entry

    report = {
        "total_native_steps": int(base["total_native_steps"]),
        "lookahead_steps": int(base["lookahead_steps"]),
        "num_prompts": total_prompts,
        "num_fails": sum(int(s.get("num_fails", 0)) for s in shards),
        "num_passes": sum(int(s.get("num_passes", 0)) for s in shards),
        "candidates": merged_cands,
    }
    (out_dir / "probe_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_text = _render_md(report, config=config, lookahead=lookahead)
    (out_dir / "probe_report.md").write_text(md_text, encoding="utf-8")
    print(md_text, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", default="10,12,14,16,18,20", help="Comma-separated native compute step indices")
    ap.add_argument("--lookahead-steps", type=int, default=3)
    ap.add_argument("--cases-json", default="/data/zyd_workspace/outputs/full_suite_v1_20261201/suite_a/zimage/cases.json")
    ap.add_argument("--score-dir", default="/data/zyd_workspace/outputs/bench_zimage_v31_p1_cfg13ba_20261206/score_shards")
    ap.add_argument("--num-prompts", type=int, default=48)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--vlm-model", default=DEFAULT_VLM, help="Pass empty string to skip VLM recall/FP scoring")
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--vlm-device", default=None)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--merge-world", type=int, default=0, help="If > 0, merge shard_00..shard_{W-1} summaries and exit")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if int(args.merge_world) > 0:
        _merge_shards(out_dir, int(args.merge_world), config=args.config, lookahead=int(args.lookahead_steps))
        return

    if args.device.startswith("npu"):
        import torch
        import torch_npu  # noqa: F401
        torch.npu.set_device(args.device)

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    adapter = build_generator(
        cfg,
        args.device,
        attach_corrector=False,
        default_zimage_src=DEFAULT_ZIMAGE_CORE,
        config_root=ROOT,
    )
    observer = (
        LocalHFObserver(args.vlm_model, device=args.vlm_device or args.device, disable_thinking=True)
        if args.vlm_model
        else None
    )

    step_indices = [int(s.strip()) for s in args.steps.split(",") if s.strip()]
    score_dir = Path(args.score_dir) if args.score_dir else None
    prompts, seeds, labels = _load_stratified_cases(
        Path(args.cases_json), score_dir, int(args.num_prompts), seed=int(args.seed)
    )
    if int(args.world) > 1:
        prompts = prompts[int(args.rank) :: int(args.world)]
        seeds = seeds[int(args.rank) :: int(args.world)]
        if labels is not None:
            labels = labels[int(args.rank) :: int(args.world)]
        run_out = out_dir / f"shard_{int(args.rank):02d}"
    else:
        run_out = out_dir

    report = probe_read_progress(
        adapter,
        prompts,
        step_indices=step_indices,
        observer=observer,
        native_correct_labels=labels,
        confidence_threshold=float(cfg["reflection"].get("confidence_threshold", 0.75)),
        guidance_scale=float(cfg["generator"].get("guidance_scale", 4.0)),
        cfg_interval=tuple(float(v) for v in cfg["generator"].get("cfg_interval", (0.0, 0.80))),
        lookahead_steps=int(args.lookahead_steps),
        seeds=seeds,
        out_dir=run_out,
    )
    if labels is not None:
        report["num_fails"] = sum(1 for y in labels if int(y) == 0)
        report["num_passes"] = sum(1 for y in labels if int(y) == 1)
        (run_out / "probe_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if int(args.world) <= 1:
        md_text = _render_md(report, config=args.config, lookahead=int(args.lookahead_steps))
        (out_dir / "probe_report.md").write_text(md_text, encoding="utf-8")
        print(md_text, flush=True)
    else:
        print(f"[probe rank {args.rank}/{args.world}] DONE ({len(prompts)} prompts) -> {run_out}", flush=True)


if __name__ == "__main__":
    main()
