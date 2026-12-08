#!/usr/bin/env python3
"""200-case acceptance probe for fixed Self-Observers (`U15SelfObserver` & `BagelSelfObserver`).

Reuses existing `cases.json`, `preview.png`, `A_native.png`, and `C_R1.png` from a completed
benchmark directory (zero DiT denoising, zero LoRA retraining) to measure:
  1. R1 trigger rate (`outcome == "edit"`), `satisfied`, and `gated_noop` breakdown by `gated_by`
     plus confidence histogram across 200 stratified cases.
  2. Pairwise Keep-Best R1 rollback rate (`A_native` vs `C_R1`) on triggered cases, plus
     parse-failure / empty-reason audit.

Acceptance targets (from external Qwen3-VL-8B decoupling control):
  - U1.5  (`u15_self`):   R1 trigger ~38%, R1 Keep-Best rollback ~22%, gated_noop < 5%
  - BAGEL (`bagel_self`): R1 trigger ~55%, gated_noop < 5%
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time
from typing import Any

from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qwen_latent_cot.reflective_t2i.core import ReflectionPolicy, ReflectionPolicyConfig
from scripts.bench_reflective64 import (
    _build_reflection_observer,
    _load_jsonl_shards,
    _setup_device,
)


def _select_stratified(cases: list[dict[str, Any]], total: int = 200) -> list[dict[str, Any]]:
    by_b: dict[str, list[dict[str, Any]]] = {}
    for c in cases:
        by_b.setdefault(c["benchmark"], []).append(c)
    n_all = max(1, len(cases))
    chosen: list[dict[str, Any]] = []
    for bench in sorted(by_b.keys()):
        rows = by_b[bench]
        quota = max(1, round(total * len(rows) / n_all))
        step = max(1, len(rows) // quota)
        picked = rows[::step][:quota]
        chosen.extend(picked)
    return chosen[:total]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--bench-dir", required=True, help="Existing bench dir with cases.json, prefix_shards, images/")
    p.add_argument(
        "--kb-source-dir",
        default="",
        help="Optional bench dir containing C_R1 images + gen_r1_shards for Keep-Best rollback check (defaults to --bench-dir)",
    )
    p.add_argument("--out", required=True)
    p.add_argument("--num-cases", type=int, default=200)
    p.add_argument("--max-kb-cases", type=int, default=80)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--device", default="npu:0")
    p.add_argument("--merge-only", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    bench_dir = Path(args.bench_dir).resolve()
    kb_dir = Path(args.kb_source_dir).resolve() if args.kb_source_dir else bench_dir

    if not args.merge_only:
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
        rcfg = cfg["reflection"]
        all_cases = json.loads((bench_dir / "cases.json").read_text(encoding="utf-8"))["cases"]
        selected = _select_stratified(all_cases, total=int(args.num_cases))
        pref_by_id = _load_jsonl_shards(bench_dir / "prefix_shards", "pref_rank*.jsonl")
        gen1_by_id = _load_jsonl_shards(kb_dir / "gen_r1_shards", "r1_rank*.jsonl")

        mine = [c for i, c in enumerate(selected) if i % args.world == args.rank]
        shard_path = out_dir / f"r1_rank{args.rank:02d}.jsonl"
        done_r1 = (
            {json.loads(l)["case_id"] for l in shard_path.read_text(encoding="utf-8").splitlines() if l.strip()}
            if shard_path.exists()
            else set()
        )
        kb_shard_path = out_dir / f"kb_rank{args.rank:02d}.jsonl"
        done_kb = (
            {json.loads(l)["case_id"] for l in kb_shard_path.read_text(encoding="utf-8").splitlines() if l.strip()}
            if kb_shard_path.exists()
            else set()
        )

        # Pick triggered C_R1 cases for Keep-Best evaluation (apples-to-apples on actual edited images)
        kb_pool = [c for c in all_cases if gen1_by_id.get(c["case_id"], {}).get("r1_triggered")]
        kb_step = max(1, len(kb_pool) // max(1, int(args.max_kb_cases)))
        kb_selected = kb_pool[::kb_step][: int(args.max_kb_cases)]
        kb_mine = [c for i, c in enumerate(kb_selected) if i % args.world == args.rank and c["case_id"] not in done_kb]
        r1_mine = [c for c in mine if c["case_id"] not in done_r1]

        if r1_mine or kb_mine:
            device = _setup_device(args.device)
            observer, obs_label = _build_reflection_observer(cfg, device)
            policy = ReflectionPolicy(
                ReflectionPolicyConfig(
                    confidence_threshold=float(rcfg.get("confidence_threshold", 0.75)),
                    compact_schema=True,
                    max_new_tokens=int(cfg.get("observer", {}).get("max_new_tokens", 192)),
                )
            )
            kb_max_tok = int(rcfg.get("keep_best_max_tokens", 48))
            t0 = time.perf_counter()
            for idx, case in enumerate(r1_mine, 1):
                cid = case["case_id"]
                with Image.open(bench_dir / pref_by_id[cid]["preview_rel"]) as im:
                    dec = policy.reflect(observer, im.convert("RGB"), case["prompt"])
                rec = {
                    "case_id": cid,
                    "benchmark": case["benchmark"],
                    "triggered": bool(dec.outcome == "edit" and dec.instruction),
                    "outcome": dec.outcome,
                    "gated_by": dec.gated_by,
                    "action": dec.action,
                    "confidence": round(float(dec.confidence), 4),
                    "instruction": dec.instruction,
                    "audit_raw": str((dec.raw or {}).get("audit_raw") or ""),
                }
                with shard_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if idx == 1 or idx % 20 == 0 or idx == len(r1_mine):
                    print(
                        f"[probe-r1 r{args.rank:02d}] ({idx}/{len(r1_mine)}) {cid} "
                        f"out={dec.outcome} gate={dec.gated_by} conf={dec.confidence:.2f} ({time.perf_counter()-t0:.1f}s)",
                        flush=True,
                    )

            for idx, case in enumerate(kb_mine, 1):
                cid = case["case_id"]
                nat_p = bench_dir / pref_by_id[cid]["native_rel"]
                c1_rel = gen1_by_id[cid]["C_R1_rel"]
                c1_p = kb_dir / c1_rel
                if not c1_p.exists():
                    c1_p = bench_dir / c1_rel
                with Image.open(nat_p) as im_a, Image.open(c1_p) as im_b:
                    j = policy.choose_better(
                        observer,
                        im_a.convert("RGB"),
                        im_b.convert("RGB"),
                        case["prompt"],
                        round_idx=1,
                        max_new_tokens=kb_max_tok,
                    )
                rec = {
                    "case_id": cid,
                    "benchmark": case["benchmark"],
                    "winner": j.winner,
                    "rolled_back": bool(j.rolled_back),
                    "reason": j.reason,
                    "raw": j.raw,
                }
                with kb_shard_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if idx == 1 or idx % 20 == 0 or idx == len(kb_mine):
                    print(
                        f"[probe-kb r{args.rank:02d}] ({idx}/{len(kb_mine)}) {cid} "
                        f"winner={j.winner} rb={j.rolled_back}",
                        flush=True,
                    )
            del observer
            if args.device.startswith("npu") and hasattr(torch, "npu"):
                torch.npu.empty_cache()

    if args.rank == 0 or args.merge_only:
        r1_rows = list(_load_jsonl_shards(out_dir, "r1_rank*.jsonl").values())
        kb_rows = list(_load_jsonl_shards(out_dir, "kb_rank*.jsonl").values())
        n_r1 = max(1, len(r1_rows))
        n_kb = max(1, len(kb_rows))
        outcomes = Counter(r["outcome"] for r in r1_rows)
        gates = Counter(str(r.get("gated_by")) for r in r1_rows if r["outcome"] == "gated_noop")
        actions = Counter(r["action"] for r in r1_rows if r["triggered"])
        conf_buckets = Counter(
            "0.0"
            if r["confidence"] == 0.0
            else ("(0,0.75)" if r["confidence"] < 0.75 else "[0.75,0.9)" if r["confidence"] < 0.9 else "[0.9,1.0]")
            for r in r1_rows
        )
        rb_cnt = sum(1 for r in kb_rows if r["rolled_back"])
        empty_rb = sum(1 for r in kb_rows if r["rolled_back"] and not str(r.get("reason") or "").strip())
        summary = {
            "r1_total": len(r1_rows),
            "r1_triggered": sum(1 for r in r1_rows if r["triggered"]),
            "r1_trigger_pct": round(100.0 * sum(1 for r in r1_rows if r["triggered"]) / n_r1, 2),
            "r1_outcomes": dict(outcomes),
            "r1_gated_noop_pct": round(100.0 * outcomes.get("gated_noop", 0) / n_r1, 2),
            "r1_gated_by": dict(gates),
            "r1_actions": dict(actions),
            "r1_conf_buckets": dict(conf_buckets),
            "kb_total": len(kb_rows),
            "kb_r1_rollback_count": rb_cnt,
            "kb_r1_rollback_pct": round(100.0 * rb_cnt / n_kb, 2),
            "kb_r1_empty_reason_rollback": empty_rb,
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
