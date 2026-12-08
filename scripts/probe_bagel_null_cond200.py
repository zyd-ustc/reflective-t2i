#!/usr/bin/env python3
"""Zero-retrain 200-case `position + counting` inference sweep for BAGEL-7B-MoT.

Sweeps `edit_cfg_mode = "null_cond"` and higher `edit_cfg_scale` (`1.45, 1.75, 2.0`) vs
`base_anchor 1.45` using existing v4.1 `step_005000` weights (NO retraining!) and clean
external `Qwen3-VL-8B` R1 reflection instructions from `bench_bagel_qwen8b_ctrl_20261208`.

Measures:
  - 200-case `position` (geneval:position=100 + geneval_pp position) & `counting` (geneval:counting=80 + geneval_pp counting)
    accuracy scored by `Qwen3-VL-8B`
  - Visual quality audit (`Ghost%`, `Blur%`, `Quality`)
  - Quantitative preservation (`Layout16`, `DINOv3`, `SSIM`) vs `A_native`

Subcommands:
  - `init`     : Select the 200 `position + counting` cases into `out/cases200.json`
  - `gen`      : 64-NPU generation of `ba_145`, `null_145`, `null_175`, `null_200` (single model load per NPU!)
  - `score`    : 64-NPU `Qwen3-VL-8B` benchmark scoring + blind visual quality audit
  - `preserve` : Single-NPU DINOv3 / SSIM / Layout16 preservation vs `A_native` + final summary table
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qwen_latent_cot.reflective_t2i.core import ReflectiveT2IPipeline
from qwen_latent_cot.reflective_t2i.generators import build_generator, load_corrector_weights
from qwen_latent_cot.reflective_t2i.observers import LocalHFObserver
from scripts.bench_reflective64 import (
    DEFAULT_ZIMAGE_CORE,
    MODEL_8B,
    _ScriptedObserver,
    _audit_visual_quality,
    _build_pipeline_config,
    _build_scorer,
    _decision_to_compact_json,
    _load_jsonl_shards,
    _pil_hf,
    _safe_id,
    _setup_device,
)

SWEEP_ARMS: tuple[tuple[str, str, float], ...] = (
    ("ba_145", "base_anchor", 1.45),
    ("null_145", "null_cond", 1.45),
    ("null_175", "null_cond", 1.75),
    ("null_200", "null_cond", 2.00),
)


def _case_bucket(case: dict[str, Any]) -> str | None:
    bench = case.get("benchmark", "")
    tag = str(case.get("tag") or case.get("category") or "").lower()
    meta = case.get("benchmark_metadata") or {}
    if bench == "geneval":
        if tag == "position":
            return "position"
        if tag == "counting":
            return "counting"
        return None
    if bench == "geneval_pp":
        # Check metadata for explicit position / count expectations
        meta_s = json.dumps(meta).lower()
        if "position" in tag or "spatial" in tag or '"position"' in meta_s:
            return "position"
        if "count" in tag or '"count"' in meta_s:
            return "counting"
    return None


def cmd_init(args) -> None:
    base_dir = Path(args.base_dir).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    all_cases = json.loads((base_dir / "cases.json").read_text(encoding="utf-8"))["cases"]
    gv_pos = [c for c in all_cases if c["benchmark"] == "geneval" and _case_bucket(c) == "position"]
    gv_cnt = [c for c in all_cases if c["benchmark"] == "geneval" and _case_bucket(c) == "counting"]
    pp_extra = [c for c in all_cases if c["benchmark"] == "geneval_pp" and _case_bucket(c) in ("position", "counting")]
    need_extra = max(0, int(args.num_cases) - len(gv_pos) - len(gv_cnt))
    selected = gv_pos + gv_cnt + pp_extra[:need_extra]
    for c in selected:
        c["probe_bucket"] = _case_bucket(c) or "other"
    (out_dir / "cases200.json").write_text(
        json.dumps(
            {
                "total": len(selected),
                "geneval_position": len(gv_pos),
                "geneval_counting": len(gv_cnt),
                "geneval_pp_extra": min(len(pp_extra), need_extra),
                "cases": selected,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"[probe-init] Selected {len(selected)} cases "
        f"(gv_pos={len(gv_pos)}, gv_cnt={len(gv_cnt)}, pp_extra={min(len(pp_extra), need_extra)}) -> {out_dir / 'cases200.json'}",
        flush=True,
    )


def cmd_gen(args) -> None:
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    # Allow testing v4.1 checkpoint (without text-KV adapter) cleanly
    if args.no_text_kv_adapter:
        cfg.setdefault("corrector", {})["enable_text_kv_adapter"] = False
    if args.rewind_progress is not None:
        cfg.setdefault("reflection", {})["rewind_progress"] = float(args.rewind_progress)
    if args.stop_progress is not None:
        cfg.setdefault("reflection", {})["stop_progress"] = float(args.stop_progress)

    base_dir = Path(args.base_dir).resolve()
    out_dir = Path(args.out).resolve()
    cases = json.loads((out_dir / "cases200.json").read_text(encoding="utf-8"))["cases"]
    pref_by_id = _load_jsonl_shards(base_dir / "prefix_shards", "pref_rank*.jsonl")
    ref1_by_id = _load_jsonl_shards(base_dir / "ref_r1_shards", "ref1_rank*.jsonl")
    gen1_by_id = _load_jsonl_shards(base_dir / "gen_r1_shards", "r1_rank*.jsonl")

    sdir = out_dir / "gen_shards"
    sdir.mkdir(parents=True, exist_ok=True)
    shard_path = sdir / f"gen_rank{args.rank:02d}.jsonl"
    done = (
        {json.loads(l)["case_id"] for l in shard_path.read_text(encoding="utf-8").splitlines() if l.strip()}
        if shard_path.exists()
        else set()
    )
    mine = [c for i, c in enumerate(cases) if i % args.world == args.rank and c["case_id"] not in done]
    if not mine:
        print(f"[sweep-gen r{args.rank:02d}] already done.", flush=True)
        return

    need_model = any(ref1_by_id[c["case_id"]].get("triggered") for c in mine)
    device = _setup_device(args.device)
    adapter = None
    if need_model:
        adapter = build_generator(
            cfg, device, attach_corrector=True, default_zimage_src=DEFAULT_ZIMAGE_CORE, config_root=ROOT
        )
        load_corrector_weights(adapter, args.checkpoint, prefer_ema=True, strict=True)

    arm_pcfgs = {
        name: _build_pipeline_config(
            cfg,
            max_corrections=1,
            edit_cfg_mode=mode,
            edit_cfg_scale=scale,
            edit_cfg_early_frac=1.0,
            keep_best_mode="none",
        )
        for name, mode, scale in SWEEP_ARMS
    }

    with torch.no_grad():
        for pos, case in enumerate(mine, 1):
            cid = case["case_id"]
            pr = pref_by_id[cid]
            rr = ref1_by_id[cid]
            g1 = gen1_by_id.get(cid, {})
            nat_abs = str((base_dir / pr["native_rel"]).resolve())
            b1_rel = g1.get("B_R1_rel") or pr["native_rel"]
            b1_abs = str((base_dir / b1_rel).resolve())
            rec: dict[str, Any] = {
                "case_id": cid,
                "benchmark": case["benchmark"],
                "probe_bucket": case.get("probe_bucket", ""),
                "triggered": bool(rr.get("triggered")),
                "A_native_abs": nat_abs,
                "B_R1_abs": b1_abs,
            }
            if not rr.get("triggered"):
                for name, _, _ in SWEEP_ARMS:
                    rec[f"{name}_abs"] = nat_abs
                    rec[f"{name}_hf"] = pr["native_hf"]
            else:
                assert adapter is not None
                seed = int(case["seed"])
                prompt = case["prompt"]
                script_json = _decision_to_compact_json(rr, prompt)
                cdir = out_dir / "images" / _safe_id(cid)
                cdir.mkdir(parents=True, exist_ok=True)
                for name, _, _ in SWEEP_ARMS:
                    pipe = ReflectiveT2IPipeline(adapter, _ScriptedObserver([script_json]), arm_pcfgs[name])
                    res = pipe.run(prompt, seed=seed, arm="C_reflective")
                    p_img = cdir / f"{name}.png"
                    res.image.save(p_img)
                    rec[f"{name}_abs"] = str(p_img.resolve())
                    rec[f"{name}_hf"] = _pil_hf(res.image)
            with shard_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if pos == 1 or pos % 5 == 0 or pos == len(mine):
                print(f"[sweep-gen r{args.rank:02d}] ({pos}/{len(mine)}) {cid} trig={rec['triggered']}", flush=True)


def cmd_score(args) -> None:
    out_dir = Path(args.out).resolve()
    cases = json.loads((out_dir / "cases200.json").read_text(encoding="utf-8"))["cases"]
    gen_by_id = _load_jsonl_shards(out_dir / "gen_shards", "gen_rank*.jsonl")

    sdir = out_dir / "score_shards"
    sdir.mkdir(parents=True, exist_ok=True)
    shard_path = sdir / f"score_rank{args.rank:02d}.jsonl"
    done = (
        {json.loads(l)["case_id"] for l in shard_path.read_text(encoding="utf-8").splitlines() if l.strip()}
        if shard_path.exists()
        else set()
    )
    mine = [c for i, c in enumerate(cases) if i % args.world == args.rank and c["case_id"] not in done]
    if not mine:
        print(f"[sweep-score r{args.rank:02d}] already done.", flush=True)
        return

    device = _setup_device(args.device)
    observer = LocalHFObserver(MODEL_8B, device=device, disable_thinking=True)
    scorer = _build_scorer(observer)
    arms = ["A_native", "B_R1"] + [a[0] for a in SWEEP_ARMS]

    for pos, case in enumerate(mine, 1):
        cid = case["case_id"]
        gr = gen_by_id[cid]
        cache_sc: dict[str, dict[str, Any]] = {}
        cache_vis: dict[str, dict[str, Any]] = {}
        scores: dict[str, int] = {}
        vis: dict[str, dict[str, Any]] = {}
        for arm in arms:
            p_str = gr[f"{arm}_abs"]
            if p_str not in cache_sc:
                cache_sc[p_str] = scorer(case, Path(p_str))
            scores[arm] = int(cache_sc[p_str]["correct"])
            if gr["triggered"]:
                if p_str not in cache_vis:
                    cache_vis[p_str] = _audit_visual_quality(observer, Path(p_str))
                vis[arm] = cache_vis[p_str]
        rec = {
            "case_id": cid,
            "benchmark": case["benchmark"],
            "probe_bucket": case.get("probe_bucket", ""),
            "triggered": bool(gr["triggered"]),
            "scores": scores,
            "visual": vis,
        }
        with shard_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if pos == 1 or pos % 5 == 0 or pos == len(mine):
            print(f"[sweep-score r{args.rank:02d}] ({pos}/{len(mine)}) {cid}", flush=True)


def _layout16_corr(img_a: Image.Image, img_b: Image.Image) -> float:
    a = np.asarray(img_a.convert("RGB").resize((16, 16), Image.Resampling.BILINEAR), dtype=np.float32).reshape(-1)
    b = np.asarray(img_b.convert("RGB").resize((16, 16), Image.Resampling.BILINEAR), dtype=np.float32).reshape(-1)
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 1e-8 else 1.0


def cmd_merge(args) -> None:
    out_dir = Path(args.out).resolve()
    gen_by_id = _load_jsonl_shards(out_dir / "gen_shards", "gen_rank*.jsonl")
    sc_rows = list(_load_jsonl_shards(out_dir / "score_shards", "score_rank*.jsonl").values())
    arms = ["A_native", "B_R1"] + [a[0] for a in SWEEP_ARMS]

    pos_rows = [r for r in sc_rows if r.get("probe_bucket") == "position"]
    cnt_rows = [r for r in sc_rows if r.get("probe_bucket") == "counting"]
    trig_rows = [r for r in sc_rows if r.get("triggered")]

    table: dict[str, dict[str, Any]] = {}
    for arm in arms:
        all_acc = 100.0 * sum(r["scores"][arm] for r in sc_rows) / max(1, len(sc_rows))
        pos_acc = 100.0 * sum(r["scores"][arm] for r in pos_rows) / max(1, len(pos_rows))
        cnt_acc = 100.0 * sum(r["scores"][arm] for r in cnt_rows) / max(1, len(cnt_rows))
        l16_vals: list[float] = []
        ghost_vals: list[int] = []
        blur_vals: list[int] = []
        qual_vals: list[int] = []
        for r in trig_rows:
            cid = r["case_id"]
            p_a = Path(gen_by_id[cid]["A_native_abs"])
            p_x = Path(gen_by_id[cid][f"{arm}_abs"])
            if p_a == p_x:
                l16_vals.append(1.0)
            else:
                with Image.open(p_a) as ia, Image.open(p_x) as ix:
                    l16_vals.append(_layout16_corr(ia, ix))
            v = (r.get("visual") or {}).get(arm)
            if v:
                ghost_vals.append(int(v["ghosting"]))
                blur_vals.append(int(v["blurry_haze"]))
                qual_vals.append(int(v["quality"]))
        table[arm] = {
            "overall_200_pct": round(all_acc, 2),
            "position_pct": round(pos_acc, 2),
            "counting_pct": round(cnt_acc, 2),
            "delta_vs_A_pp": round(all_acc - (100.0 * sum(r["scores"]["A_native"] for r in sc_rows) / max(1, len(sc_rows))), 2),
            "layout16_trig": round(float(np.mean(l16_vals)), 4) if l16_vals else 1.0,
            "ghost_pct": round(100.0 * sum(ghost_vals) / max(1, len(ghost_vals)), 2),
            "blur_pct": round(100.0 * sum(blur_vals) / max(1, len(blur_vals)), 2),
            "quality_10": round(float(np.mean(qual_vals)), 2) if qual_vals else 0.0,
        }

    summary = {
        "total_cases": len(sc_rows),
        "position_cases": len(pos_rows),
        "counting_cases": len(cnt_rows),
        "triggered_cases": len(trig_rows),
        "arms": table,
    }
    md_lines = [
        "# BAGEL-7B-MoT Zero-Retrain 200-Case (`position + counting`) Inference Sweep",
        f"- Total cases: `{len(sc_rows)}` (`position={len(pos_rows)}`, `counting={len(cnt_rows)}`, `R1 triggered={len(trig_rows)}`)",
        "",
        "| Arm | Position | Counting | Overall 200 | Δ vs A | Layout16 (trig) | Ghost% | Blur% | Quality |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in arms:
        t = table[arm]
        md_lines.append(
            f"| `{arm}` | {t['position_pct']:.2f}% | {t['counting_pct']:.2f}% | **{t['overall_200_pct']:.2f}%** | "
            f"{t['delta_vs_A_pp']:+.2f} pp | `{t['layout16_trig']:.4f}` | {t['ghost_pct']:.1f}% | {t['blur_pct']:.1f}% | {t['quality_10']:.2f} |"
        )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n".join(md_lines), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s0 = sub.add_parser("init")
    s0.add_argument("--base-dir", required=True)
    s0.add_argument("--out", required=True)
    s0.add_argument("--num-cases", type=int, default=200)

    s1 = sub.add_parser("gen")
    s1.add_argument("--config", required=True)
    s1.add_argument("--checkpoint", required=True)
    s1.add_argument("--base-dir", required=True)
    s1.add_argument("--out", required=True)
    s1.add_argument("--no-text-kv-adapter", action="store_true")
    s1.add_argument("--rewind-progress", type=float, default=None)
    s1.add_argument("--stop-progress", type=float, default=None)
    s1.add_argument("--rank", type=int, required=True)
    s1.add_argument("--world", type=int, required=True)
    s1.add_argument("--device", required=True)

    s2 = sub.add_parser("score")
    s2.add_argument("--out", required=True)
    s2.add_argument("--rank", type=int, required=True)
    s2.add_argument("--world", type=int, required=True)
    s2.add_argument("--device", required=True)

    s3 = sub.add_parser("merge")
    s3.add_argument("--out", required=True)

    args = p.parse_args()
    {"init": cmd_init, "gen": cmd_gen, "score": cmd_score, "merge": cmd_merge}[args.cmd](args)


if __name__ == "__main__":
    main()
