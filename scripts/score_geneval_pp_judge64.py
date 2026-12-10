#!/usr/bin/env python3
"""Official GenEval++ (`yejy53/Echo-4o`) Checklist Scorer via 64-NPU Independent Qwen3.8-27B.

Uses the exact verbatim `SYSTEM_PROMPT`, `metadata_to_explanation` checklist formatter, JSON parser,
and per-tag macro-average (`overall = mean of 7 tag accuracies`) from upstream
`yejy53/Echo-4o/main/test_scripts/Eval-gpt-4.1-geneval++.py`, substituting the closed OpenAI GPT-4.1
API with our independent local `Qwen3.8-27B` VLM (32 parallel TP=2 workers across 64 Ascend NPUs,
`enable_thinking=False`, greedy `temperature=0.0`).

Deduplicates byte-identical PNGs across all arms via SHA256 (0 approximation, ~40-55% fewer forwards).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any

from PIL import Image
import torch

DEFAULT_MODEL_27B = "/data/ltj/modelscope/Qwen3.8-27B"
DEFAULT_BENCHMARK_JSONL = "/data/zyd_workspace/bagel-LatentCoT/datasets/official_benchmarks/geneval_pp_data.jsonl"

OFFICIAL_TAGS = (
    "color_attr",
    "color_count_attr",
    "color_spatial_attr",
    "counting",
    "multi_object_count_attr",
    "size_spatial_attr",
    "spatial_count_attr",
)

# Exact verbatim SYSTEM_PROMPT from `yejy53/Echo-4o/main/test_scripts/Eval-gpt-4.1-geneval++.py`
OFFICIAL_SYSTEM_PROMPT = """You are an expert image evaluator.

Your task is to determine whether the given image faithfully satisfies the visual instruction and the expectation checklist.

Follow these rules strictly:
1. The image must match **all** expectations, including:
   - Object classes
   - Counts of each object
   - Colors of each object
   - Spatial position within the image (e.g., "above", "below", based on real pixel position)
   - Size and relative scale of objects
2. The image must appear as a **natural, coherent, photo-like single image**.
   - Do NOT allow stylized images (e.g., cartoons, sketches, anime).
   - Do NOT allow collage-style or multi-panel images. Only one consistent, realistic scene is acceptable.
3. Be very strict and conservative in your judgment. 

Return your result as a JSON object using this format:
{
  "correct": 1 if the image fully satisfies all expectations, else 0,
  "reason": "You may explain in detail what is missing or incorrect"
}
"""


def metadata_to_explanation(metadata: dict[str, Any]) -> str:
    """Exact verbatim `metadata_to_explanation` from `Eval-gpt-4.1-geneval++.py`."""
    parts: list[str] = []

    def format_item(item: dict[str, Any]) -> str:
        obj = item["class"]
        count = item.get("count", 1)
        color = item.get("color", None)
        region = item.get("region", None)
        size = item.get("size", None)
        noun = f"{count} {obj + 's' if count > 1 else obj}"
        desc_parts = []
        if color:
            desc_parts.append(f"{color}-colored")
        if size:
            desc_parts.append(size)
        if desc_parts:
            noun = f"{' '.join(desc_parts)} {noun}"
        if region:
            return f"{noun} located in the {region} part of the image"
        return f"{noun} present in the image"

    for item in metadata.get("include", []):
        parts.append(f"- {format_item(item)}.")
    for item in metadata.get("exclude", []):
        obj = item["class"]
        count = item.get("count", 1)
        noun = f"{obj + 's' if count > 1 else obj}"
        parts.append(f"- No more than {count - 1} {noun} should appear.")

    return "This image should contain:\n" + "\n".join(parts)


def parse_geneval_pp_response(raw: str) -> tuple[int, str, bool]:
    """Parse `{"correct": 0|1, "reason": "..."}` robustly."""
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", str(raw or ""), flags=re.I).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.I).strip()
    match = re.search(r"\{[\s\S]*\}", cleaned)
    if match:
        try:
            obj = json.loads(match.group(0))
            val = obj.get("correct")
            if val in (0, 1, True, False):
                return int(bool(val)), str(obj.get("reason", "")).strip(), True
        except Exception:
            pass
    m = re.search(r'"correct"\s*:\s*(1|0|true|false|"1"|"0")', cleaned, flags=re.I)
    if m:
        tok = m.group(1).strip('"').lower()
        return (1 if tok in ("1", "true") else 0), cleaned[:200], True
    return 0, f"parse_failed: {cleaned[:160]}", False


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


def summarize_arm(
    records: list[tuple[int, int, str, str]],
    score_map: dict[tuple[int, str], dict[str, Any]],
    benchmark_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    tag_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"correct": 0, "total": 0})
    parse_ok = 0
    missing = 0
    for pidx, _sidx, dig, _path in records:
        rec = score_map.get((pidx, dig))
        if rec is None:
            missing += 1
            continue
        tag = str(benchmark_rows[pidx].get("tag", ""))
        tag_stats[tag]["total"] += 1
        if int(rec.get("correct", 0)) == 1:
            tag_stats[tag]["correct"] += 1
        if rec.get("parse_ok", True):
            parse_ok += 1

    tasks: dict[str, dict[str, Any]] = {}
    tag_accs: list[float] = []
    total_all = 0
    correct_all = 0
    for tag in OFFICIAL_TAGS:
        st = tag_stats.get(tag, {"correct": 0, "total": 0})
        t_n, t_c = st["total"], st["correct"]
        total_all += t_n
        correct_all += t_c
        acc = (t_c / t_n) if t_n else 0.0
        if t_n:
            tag_accs.append(acc)
        tasks[tag] = {"accuracy_pct": round(100.0 * acc, 2), "correct": t_c, "total": t_n}

    overall = (sum(tag_accs) / len(tag_accs)) if tag_accs else 0.0
    return {
        "total_images": total_all,
        "missing_images": missing,
        "overall": round(100.0 * overall, 2),
        "overall_all_samples": round(100.0 * correct_all / max(1, total_all), 2) if total_all else 0.0,
        "parse_ok_rate": round(parse_ok / max(1, total_all), 4) if total_all else 0.0,
        "tasks": tasks,
    }


def _format_markdown(
    suite_summaries: dict[str, dict[str, Any]],
    timing_map: dict[str, Any],
    judge_label: str,
) -> str:
    short_hdr = {
        "color_attr": "Color",
        "color_count_attr": "Col+Cnt",
        "color_spatial_attr": "Col+Pos",
        "counting": "Count",
        "multi_object_count_attr": "Multi+Cnt",
        "size_spatial_attr": "Size+Pos",
        "spatial_count_attr": "Pos+Cnt",
    }
    cols_hdr = " | ".join(short_hdr[t] for t in OFFICIAL_TAGS)
    lines = [
        f"# Official GenEval++ Checklist Leaderboard (`{judge_label}`)",
        "",
        f"| Arm | Images | **Overall ↑** | {cols_hdr} | Avg Wall (s) ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, s in sorted(suite_summaries.items()):
        tasks = s.get("tasks", {})
        vals = " | ".join(f"`{tasks.get(t, {}).get('accuracy_pct', 0.0):.2f}%`" for t in OFFICIAL_TAGS)
        wall = timing_map.get(arm, {}).get("mean_wall_sec")
        wall_str = f"`{wall:.2f} s`" if isinstance(wall, (int, float)) else "—"
        lines.append(
            f"| `{arm}` | {s['total_images']} | **`{s['overall']:.2f}%`** | {vals} | {wall_str} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite-root", required=True)
    p.add_argument("--benchmark-data", default=DEFAULT_BENCHMARK_JSONL)
    p.add_argument("--model-path", default=DEFAULT_MODEL_27B)
    p.add_argument("--tag", default="27b")
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=6)
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--merge-only", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    suite_root = Path(args.suite_root).resolve()
    benchmark_rows = [
        json.loads(line)
        for line in Path(args.benchmark_data).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    arm_dirs = _discover_suite_arms(suite_root)
    if not arm_dirs:
        raise SystemExit(f"No valid arms found under {suite_root}")

    score_dir = suite_root / f"geneval_pp_{args.tag}_shards"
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

        judge_label = f"{Path(args.model_path).name} (Official Echo-4o Checklist)"
        out_json = suite_root / f"summary_geneval_pp_{args.tag}.json"
        out_md = suite_root / f"summary_geneval_pp_{args.tag}.md"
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
        f"[gvpp-{args.tag} r{args.rank}/{args.world}] {len(my_jobs)} pending / {len(unique_jobs)} unique imgs "
        f"across {len(arm_dirs)} arms",
        flush=True,
    )
    if not my_jobs:
        return

    try:
        import torch_npu  # noqa: F401
    except Exception:
        pass
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    t_load = time.perf_counter()
    proc = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    proc.tokenizer.padding_side = "left"
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        device_map="auto",
        max_memory={0: "54GiB", 1: "54GiB"},
        trust_remote_code=True,
    ).eval()
    print(
        f"[gvpp-{args.tag} r{args.rank}] Loaded {Path(args.model_path).name} in {time.perf_counter() - t_load:.1f}s",
        flush=True,
    )

    t0 = time.perf_counter()
    bs = max(1, int(args.batch_size))
    with shard_path.open("a", encoding="utf-8") as fp:
        for start in range(0, len(my_jobs), bs):
            batch = my_jobs[start : start + bs]
            pils: list[Image.Image] = []
            texts: list[str] = []
            for pidx, _dig, img_path in batch:
                meta = benchmark_rows[pidx]
                inst = str(meta.get("prompt", "")).strip()
                explanation = metadata_to_explanation(meta)
                user_text = f"Instruction:\n{inst}\n\nExpectation checklist:\n{explanation}"
                with Image.open(img_path) as raw_im:
                    im = raw_im.convert("RGB")
                pils.append(im)
                msgs = [
                    {"role": "system", "content": OFFICIAL_SYSTEM_PROMPT},
                    {"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": user_text}]},
                ]
                texts.append(
                    proc.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                )

            with torch.no_grad():
                inputs = proc(text=texts, images=pils, return_tensors="pt", padding=True).to("npu:0")
                gen = model.generate(**inputs, max_new_tokens=int(args.max_new_tokens), do_sample=False)
                in_len = int(inputs["input_ids"].shape[1])
                raws = proc.batch_decode(gen[:, in_len:], skip_special_tokens=True)

            for (pidx, dig, _img_path), raw in zip(batch, raws):
                ok, reason, parsed_ok = parse_geneval_pp_response(raw)
                rec = {
                    "prompt_idx": pidx,
                    "sha256": dig,
                    "correct": ok,
                    "parse_ok": parsed_ok,
                    "reason": reason[:300],
                }
                fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fp.flush()
            done_n = min(start + bs, len(my_jobs))
            if done_n == len(batch) or done_n % (bs * 4) == 0 or done_n == len(my_jobs):
                print(
                    f"[gvpp-{args.tag} r{args.rank}] {done_n}/{len(my_jobs)} done "
                    f"({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )


if __name__ == "__main__":
    main()
