#!/usr/bin/env python3
"""Official GenEval 2 Soft-TIFA (`facebookresearch/GenEval2`) 64-NPU scorer.

Faithfully implements the exact upstream `facebookresearch/GenEval2` (`evaluation.py` +
`soft_tifa_analysis.py`) Soft-TIFA metric across all arms of a 4-round evaluation suite:
  - Per-atom VQA prompt: `"{question} Answer in one word."`
  - Soft probability sum over exact upstream `answer_list` (`['Yes', 'yes', ' yes', ' Yes']`
    or `[word, Word, ' '+word, ' '+Word, digit, ' '+digit]` for `"How many..."`)
  - Official primary prompt-level score: `Soft-TIFA GM` = `100 * mean(gmean(score_list))`
  - Official atom-level score: `Soft-TIFA AM` = `100 * mean(mean(score_list))`
  - Official per-skill `Soft-TIFA AM`: `Object`, `Attribute`, `Count`, `Position`, `Verb`
  - Official per-atomicity `Soft-TIFA GM`: `Atomicity 3 .. 10`
  - Plus hard `TIFA` accuracy and strict all-atoms pass rate (`exact_pass`).

Supports:
  - `--judge-family qwen3vl_8b` : Official `Qwen/Qwen3-VL-8B-Instruct` (1 NPU/worker -> 64 workers)
  - `--judge-family qwen38_27b` : Independent `Qwen3.8-27B` (2 NPUs/worker -> 32 TP=2 workers,
                                  `enable_thinking=False`) for observer-independent cross-check.

Deduplicates byte-identical PNGs across all arms via SHA256 (0 approximation, ~40-55% fewer forwards).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any

from PIL import Image
import torch

DEFAULT_MODEL_8B = "/data/zyd_workspace/models/Qwen3-VL-8B-Instruct"
DEFAULT_MODEL_27B = "/data/ltj/modelscope/Qwen3.8-27B"
DEFAULT_BENCHMARK_JSONL = "/data/zyd_workspace/bagel-LatentCoT/datasets/official_benchmarks/geneval2_data.jsonl"

SKILLS = ("object", "attribute", "count", "position", "verb")
ATOMICITIES = tuple(range(3, 11))

_NUM_MAP = {
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}


def return_numeric_string(number: str) -> str:
    return _NUM_MAP.get(str(number).strip().lower(), "other")


def answer_candidates(question: str, answer: str) -> list[str]:
    """Exact upstream `facebookresearch/GenEval2/evaluation.py` answer candidate list."""
    if str(question).startswith("How many"):
        ans = str(answer)
        num = return_numeric_string(ans)
        return [ans, ans.capitalize(), " " + ans, " " + ans.capitalize(), num, " " + num]
    return ["Yes", "yes", " yes", " Yes"]


def gmean_safe(vals: list[float]) -> float:
    if not vals:
        return 0.0
    for v in vals:
        if v <= 0.0:
            return 0.0
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _discover_suite_arms(suite_root: Path) -> list[Path]:
    arms_dir = suite_root / "arms" if (suite_root / "arms").is_dir() else suite_root
    return sorted(
        d
        for d in arms_dir.iterdir()
        if d.is_dir() and any((sub / "metadata.jsonl").is_file() for sub in d.iterdir() if sub.is_dir())
    )


def _collect_arm_samples(
    arm_dirs: list[Path],
    benchmark_rows: list[dict[str, Any]],
) -> tuple[dict[str, list[tuple[int, int, str, str]]], list[tuple[int, str, str]]]:
    """Scan all arms and deduplicate `(prompt_idx, sha256)` scoring targets."""
    arm_records: dict[str, list[tuple[int, int, str, str]]] = {}
    unique_map: dict[tuple[int, str], str] = {}
    for adir in arm_dirs:
        recs: list[tuple[int, int, str, str]] = []
        for pdir in sorted(adir.iterdir()):
            if not pdir.is_dir() or not pdir.name.isdigit():
                continue
            pidx = int(pdir.name)
            if pidx < 0 or pidx >= len(benchmark_rows):
                continue
            sdir = pdir / "samples"
            if not sdir.is_dir():
                continue
            for img_p in sorted(sdir.iterdir()):
                if not img_p.is_file() or img_p.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
                    continue
                if not img_p.stem.isdigit():
                    continue
                sidx = int(img_p.stem)
                digest = _sha256_file(img_p)
                recs.append((pidx, sidx, digest, str(img_p.resolve())))
                unique_map.setdefault((pidx, digest), str(img_p.resolve()))
        arm_records[adir.name] = recs
    unique_jobs = sorted((pidx, dig, path) for (pidx, dig), path in unique_map.items())
    return arm_records, unique_jobs


def _load_judge(judge_family: str, model_path: str, device: str):
    try:
        import torch_npu  # noqa: F401
    except Exception:
        pass
    from transformers import AutoProcessor

    if judge_family == "qwen3vl_8b":
        from transformers import Qwen3VLForConditionalGeneration

        proc = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            trust_remote_code=True,
        ).to(device).eval()
        return proc, model, torch.device(device), False

    if judge_family == "qwen38_27b":
        from transformers import Qwen3_5ForConditionalGeneration

        proc = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            device_map="auto",
            max_memory={0: "54GiB", 1: "54GiB"},
            trust_remote_code=True,
        ).eval()
        return proc, model, torch.device("npu:0"), True

    raise ValueError(f"Unsupported judge_family: {judge_family}")


@torch.no_grad()
def _score_one_image_soft_tifa(
    proc,
    model,
    input_device: torch.device,
    use_disable_thinking: bool,
    image_path: str,
    vqa_list: list[list[str]],
    batch_size: int = 8,
) -> tuple[list[float], list[int]]:
    """Compute exact Soft-TIFA atom probabilities and hard TIFA flags for one image."""
    if not vqa_list:
        return [], []
    with Image.open(image_path) as raw_im:
        pil_img = raw_im.convert("RGB")

    tok = proc.tokenizer
    tok.padding_side = "left"

    soft_scores: list[float] = []
    hard_flags: list[int] = []
    bs = max(1, int(batch_size))

    for start in range(0, len(vqa_list), bs):
        chunk = vqa_list[start : start + bs]
        texts: list[str] = []
        cand_lists: list[list[str]] = []
        for question, answer in chunk:
            cands = answer_candidates(question, answer)
            cand_lists.append(cands)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": pil_img},
                        {"type": "text", "text": f"{question} Answer in one word."},
                    ],
                }
            ]
            if use_disable_thinking:
                txt = proc.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            else:
                txt = proc.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            texts.append(txt)

        inputs = proc(
            text=texts,
            images=[pil_img] * len(chunk),
            return_tensors="pt",
            padding=True,
        ).to(input_device)
        out = model(**inputs)
        # Left-padding guarantees the final position [-1] is the exact next-token logit
        # identical to `generate(max_new_tokens=1, do_sample=False, output_scores=True).scores[0]`.
        next_logits = out.logits[:, -1, :].float()
        probs = torch.softmax(next_logits, dim=-1)

        for i, cands in enumerate(cand_lists):
            seen_ids: set[int] = set()
            lm_prob = 0.0
            for ans in cands:
                ids = tok.encode(ans, add_special_tokens=False)
                if not ids:
                    continue
                tid = int(ids[0])
                if tid in seen_ids:
                    continue
                seen_ids.add(tid)
                lm_prob += float(probs[i, tid].item())
            lm_prob = min(1.0, max(0.0, lm_prob))
            soft_scores.append(lm_prob)

            argmax_id = int(torch.argmax(probs[i]).item())
            pred = tok.decode([argmax_id])
            cands_lower = {c.lower() for c in cands}
            hard_flags.append(1 if pred.lower() in cands_lower else 0)

    return soft_scores, hard_flags


def summarize_arm(
    records: list[tuple[int, int, str, str]],
    score_map: dict[tuple[int, str], dict[str, Any]],
    benchmark_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute official `facebookresearch/GenEval2` GM/AM/Per-Skill/Per-Atomicity metrics."""
    gm_vals: list[float] = []
    am_vals: list[float] = []
    tifa_am_vals: list[float] = []
    exact_vals: list[float] = []

    skill_sum = {s: 0.0 for s in SKILLS}
    skill_cnt = {s: 0 for s in SKILLS}
    atom_sum = {k: 0.0 for k in ATOMICITIES}
    atom_cnt = {k: 0 for k in ATOMICITIES}

    missing = 0
    for pidx, _sidx, dig, _path in records:
        rec = score_map.get((pidx, dig))
        if rec is None:
            missing += 1
            continue
        s_list = [float(x) for x in rec["soft_scores"]]
        h_list = [int(x) for x in rec["hard_flags"]]
        brow = benchmark_rows[pidx]
        skills = brow.get("skills") or []
        atom_c = int(brow.get("atom_count", len(s_list)))

        gm = gmean_safe(s_list)
        am = sum(s_list) / max(1, len(s_list))
        tifa_am = sum(h_list) / max(1, len(h_list))
        exact = 1.0 if (h_list and all(x == 1 for x in h_list)) else 0.0

        gm_vals.append(gm)
        am_vals.append(am)
        tifa_am_vals.append(tifa_am)
        exact_vals.append(exact)

        for val, sk in zip(s_list, skills):
            if sk in skill_sum:
                skill_sum[sk] += val
                skill_cnt[sk] += 1
        if atom_c in atom_sum:
            atom_sum[atom_c] += gm
            atom_cnt[atom_c] += 1

    n = len(gm_vals)
    per_skill = {
        s: round(100.0 * skill_sum[s] / max(1, skill_cnt[s]), 2) if skill_cnt[s] else 0.0
        for s in SKILLS
    }
    per_atom = {
        str(k): round(100.0 * atom_sum[k] / max(1, atom_cnt[k]), 2) if atom_cnt[k] else 0.0
        for k in ATOMICITIES
    }
    return {
        "total_images": n,
        "missing_images": missing,
        "soft_tifa_gm": round(100.0 * sum(gm_vals) / max(1, n), 2) if n else 0.0,
        "soft_tifa_am": round(100.0 * sum(am_vals) / max(1, n), 2) if n else 0.0,
        "tifa_hard": round(100.0 * sum(tifa_am_vals) / max(1, n), 2) if n else 0.0,
        "exact_pass": round(100.0 * sum(exact_vals) / max(1, n), 2) if n else 0.0,
        "skills_am": per_skill,
        "atomicity_gm": per_atom,
    }


def _format_markdown(
    suite_summaries: dict[str, dict[str, Any]],
    timing_map: dict[str, Any],
    judge_label: str,
) -> str:
    lines = [
        f"# Official GenEval 2 Soft-TIFA Leaderboard (`{judge_label}`)",
        "",
        "| Arm | Images | **Soft-TIFA GM ↑** | Soft-TIFA AM ↑ | TIFA Hard ↑ | Exact ↑ | Object | Attr | Count | Position | Verb | Avg Wall (s) ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, s in sorted(suite_summaries.items()):
        sk = s.get("skills_am", {})
        wall = timing_map.get(arm, {}).get("mean_wall_sec")
        wall_str = f"`{wall:.2f} s`" if isinstance(wall, (int, float)) else "—"
        lines.append(
            f"| `{arm}` | {s['total_images']} | **`{s['soft_tifa_gm']:.2f}%`** | "
            f"`{s['soft_tifa_am']:.2f}%` | `{s['tifa_hard']:.2f}%` | `{s['exact_pass']:.2f}%` | "
            f"`{sk.get('object', 0.0):.2f}%` | `{sk.get('attribute', 0.0):.2f}%` | "
            f"`{sk.get('count', 0.0):.2f}%` | `{sk.get('position', 0.0):.2f}%` | "
            f"`{sk.get('verb', 0.0):.2f}%` | {wall_str} |"
        )
    lines.append("")
    lines.append("## Per-Atomicity Soft-TIFA GM (3..10 Atoms)")
    lines.append("")
    lines.append("| Arm | A3 | A4 | A5 | A6 | A7 | A8 | A9 | A10 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm, s in sorted(suite_summaries.items()):
        at = s.get("atomicity_gm", {})
        cols = " | ".join(f"`{at.get(str(k), 0.0):.2f}%`" for k in ATOMICITIES)
        lines.append(f"| `{arm}` | {cols} |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite-root", required=True, help="Suite dir containing `arms/<arm>/<00000>/samples/*.png`")
    p.add_argument("--benchmark-data", default=DEFAULT_BENCHMARK_JSONL)
    p.add_argument("--judge-family", choices=["qwen3vl_8b", "qwen38_27b"], default="qwen3vl_8b")
    p.add_argument("--model-path", default=None)
    p.add_argument("--tag", default=None, help="Output suffix tag (default: soft_tifa_8b or soft_tifa_27b)")
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--device", default="npu:0")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--merge-only", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    suite_root = Path(args.suite_root).resolve()
    tag = args.tag or ("soft_tifa_8b" if args.judge_family == "qwen3vl_8b" else "soft_tifa_27b")
    model_path = args.model_path or (
        DEFAULT_MODEL_8B if args.judge_family == "qwen3vl_8b" else DEFAULT_MODEL_27B
    )
    benchmark_rows = [
        json.loads(line)
        for line in Path(args.benchmark_data).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    arm_dirs = _discover_suite_arms(suite_root)
    if not arm_dirs:
        raise SystemExit(f"No valid arms found under {suite_root}")

    score_dir = suite_root / f"geneval2_{tag}_shards"
    score_dir.mkdir(parents=True, exist_ok=True)
    arm_records, unique_jobs = _collect_arm_samples(arm_dirs, benchmark_rows)

    if args.merge_only:
        score_map: dict[tuple[int, str], dict[str, Any]] = {}
        for sf in sorted(score_dir.glob("shard_r*.jsonl")):
            for line in sf.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                score_map[(int(row["prompt_idx"]), str(row["sha256"]))] = row

        suite_summaries: dict[str, dict[str, Any]] = {}
        for arm_name, recs in sorted(arm_records.items()):
            suite_summaries[arm_name] = summarize_arm(recs, score_map, benchmark_rows)

        timing_map: dict[str, Any] = {}
        tpath = suite_root / "timing_summary.json"
        if tpath.is_file():
            try:
                timing_map = json.loads(tpath.read_text(encoding="utf-8")).get("arms", {})
            except Exception:
                timing_map = {}

        judge_label = f"{args.judge_family} ({Path(model_path).name})"
        out_json = suite_root / f"summary_geneval2_{tag}.json"
        out_md = suite_root / f"summary_geneval2_{tag}.md"
        out_json.write_text(json.dumps(suite_summaries, indent=2) + "\n", encoding="utf-8")
        md = _format_markdown(suite_summaries, timing_map, judge_label)
        out_md.write_text(md, encoding="utf-8")
        print(md, flush=True)
        return

    shard_path = score_dir / f"shard_r{args.rank:02d}.jsonl"
    done_keys: set[tuple[int, str]] = set()
    if shard_path.is_file() and not args.overwrite:
        for line in shard_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            done_keys.add((int(r["prompt_idx"]), str(r["sha256"])))
    elif args.overwrite and shard_path.is_file():
        shard_path.unlink()

    my_jobs = [
        j for i, j in enumerate(unique_jobs)
        if i % int(args.world) == int(args.rank) and (j[0], j[1]) not in done_keys
    ]
    print(
        f"[gv2-{tag} r{args.rank}/{args.world}] {len(my_jobs)} pending / {len(unique_jobs)} unique imgs "
        f"across {len(arm_dirs)} arms",
        flush=True,
    )
    if not my_jobs:
        return

    t_load = time.perf_counter()
    proc, model, input_dev, use_disable_thinking = _load_judge(args.judge_family, model_path, args.device)
    print(
        f"[gv2-{tag} r{args.rank}] Loaded {Path(model_path).name} in {time.perf_counter() - t_load:.1f}s",
        flush=True,
    )

    t0 = time.perf_counter()
    with shard_path.open("a", encoding="utf-8") as fp:
        for idx, (pidx, dig, img_path) in enumerate(my_jobs, 1):
            vqa_list = benchmark_rows[pidx].get("vqa_list") or []
            soft_scores, hard_flags = _score_one_image_soft_tifa(
                proc,
                model,
                input_dev,
                use_disable_thinking,
                img_path,
                vqa_list,
                batch_size=args.batch_size,
            )
            rec = {
                "prompt_idx": pidx,
                "sha256": dig,
                "soft_scores": [round(float(x), 6) for x in soft_scores],
                "hard_flags": hard_flags,
            }
            fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fp.flush()
            if idx == 1 or idx % 20 == 0 or idx == len(my_jobs):
                print(
                    f"[gv2-{tag} r{args.rank}] {idx}/{len(my_jobs)} done "
                    f"({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )


if __name__ == "__main__":
    main()
