#!/usr/bin/env python3
"""Phase 2 Stage 4: Merge Stage 1 joined shards + Stage 2 VLM captions + Stage 3 text cleaning.

Writes final 64 clean shards into:
  <root>/final_manifests/manifest_000..063.jsonl
without touching the original `planA_clean1m_20261130` manifests, and verifies strict invariants:
  - 0% missing target_caption / tail_condition
  - 0% missing short_target_prompt
  - 0 cross-split source_family or prompt_family leaks
  - val/test edit_instruction kept verbatim for apples-to-apples benchmark comparability
"""

from __future__ import annotations

import argparse
from collections import Counter
import glob
import hashlib
import json
from pathlib import Path
import time


DEFAULT_ROOT = "/data/zyd_workspace/isochronic_data_20261107/planA_clean1m_phase2_20261206"


def _fallback_short_prompt(caption: str) -> str:
    """Deterministic fallback if a single JSON parse failed: first sentence capped at 24 words."""
    s = " ".join(str(caption or "").split()).strip()
    if not s:
        return ""
    first = s.split(". ")[0].strip()
    words = first.split()
    if len(words) > 24:
        first = " ".join(words[:24]).rstrip(",;:") + "."
    return first


def _resolve_prompt_family(raw: dict) -> str:
    explicit = str(raw.get("prompt_family") or "").strip()
    if explicit:
        return explicit
    scene = " ".join(
        str(
            raw.get("source_caption")
            or raw.get("original_prompt")
            or raw.get("target_caption")
            or raw.get("tail_condition")
            or ""
        )
        .lower()
        .split()
    )
    if scene:
        return "prompt_sha1:" + hashlib.sha1(scene.encode("utf-8")).hexdigest()[:16]
    return ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=DEFAULT_ROOT)
    args = ap.parse_args()

    t0 = time.time()
    root = Path(args.root)
    stage1_dir = root / "stage1_joined"
    stage2_dir = root / "stage2_vlm"
    stage3_dir = root / "stage3_text"
    final_dir = root / "final_manifests"
    final_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Stage 2 VLM outputs (~40k rows, small in RAM)
    vlm_map: dict[str, dict] = {}
    for fn in sorted(glob.glob(str(stage2_dir / "vlm_shard_*.jsonl"))):
        with open(fn, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                uid = str(r.get("uid") or "")
                if uid:
                    vlm_map[uid] = r
    print(f"[stage4] Loaded Stage 2 VLM map: {len(vlm_map):,} rows ({time.time()-t0:.1f}s)", flush=True)

    # 2. Stream shards 0..63, joining corresponding text_shard_NNN.jsonl
    shards = sorted(glob.glob(str(stage1_dir / "manifest_*.jsonl")))
    if len(shards) != 64:
        raise RuntimeError(f"Expected 64 stage1 shards, found {len(shards)}")

    stats = Counter()
    split_counts = Counter()
    train_filter_by_ds = Counter()
    short_word_lens: list[int] = []
    sfam_splits: dict[str, str] = {}
    pfam_splits: dict[str, str] = {}
    cross_split_leaks = 0

    for idx, fn in enumerate(shards):
        text_path = stage3_dir / f"text_shard_{idx:03d}.jsonl"
        text_map: dict[str, dict] = {}
        if text_path.exists():
            with text_path.open("r", encoding="utf-8") as ft:
                for line in ft:
                    if not line.strip():
                        continue
                    tr = json.loads(line)
                    uid = str(tr.get("uid") or "")
                    if uid:
                        text_map[uid] = tr

        out_path = final_dir / Path(fn).name
        with open(fn, "r", encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
            for line in fin:
                if not line.strip():
                    continue
                r = json.loads(line)
                uid = str(r.get("uid") or "")
                split = str(r.get("split", "train"))
                ds = str(r.get("dataset", "unknown"))
                raw_inst = " ".join(str(r.get("edit_instruction") or "").split()).strip()
                r["raw_edit_instruction"] = raw_inst

                sc = str(r.get("source_caption") or r.get("original_prompt") or "").strip()
                tc = str(r.get("target_caption") or r.get("tail_condition") or "").strip()

                short = ""
                cinst = raw_inst
                is_style = False
                is_ambig = False

                v = vlm_map.get(uid)
                t = text_map.get(uid)

                if v is not None:
                    if not sc and v.get("source_caption"):
                        sc = str(v["source_caption"]).strip()
                    if not tc and v.get("target_caption"):
                        tc = str(v["target_caption"]).strip()
                    if v.get("short_target_prompt"):
                        short = str(v["short_target_prompt"]).strip()
                    if v.get("clean_instruction"):
                        cinst = str(v["clean_instruction"]).strip()
                    is_style = bool(v.get("is_global_style_filter", False))
                    is_ambig = bool(v.get("is_ambiguous", False))
                    if r.get("caption_source") == "needs_vlm" and tc:
                        r["caption_source"] = "qwen3_vl_8b"
                    stats["merged_vlm"] += 1

                if t is not None:
                    if not short and t.get("short_target_prompt"):
                        short = str(t["short_target_prompt"]).strip()
                    if t.get("clean_instruction") and v is None:
                        cinst = str(t["clean_instruction"]).strip()
                    if v is None:
                        is_style = bool(t.get("is_global_style_filter", False))
                        is_ambig = bool(t.get("is_ambiguous", False))
                    stats["merged_text"] += 1

                if not tc:
                    stats["still_missing_target_caption"] += 1
                    is_ambig = True
                    tc = short or raw_inst
                if not sc:
                    stats["still_missing_source_caption"] += 1
                    sc = tc
                if not short:
                    short = _fallback_short_prompt(tc)
                    stats["used_short_fallback"] += 1

                r["source_caption"] = sc
                r["target_caption"] = tc
                r["tail_condition"] = tc
                r["short_target_prompt"] = short
                r["clean_instruction"] = cinst or raw_inst
                r["is_global_style_filter"] = bool(is_style)
                r["is_ambiguous"] = bool(is_ambig)

                # Keep val/test edit_instruction verbatim for apples-to-apples eval comparability
                if split == "train" and cinst:
                    r["edit_instruction"] = cinst

                # Check split isolation invariants
                sfam = str(
                    r.get("source_family")
                    or hashlib.sha1(str(r.get("source_image", "")).encode("utf-8")).hexdigest()[:16]
                )
                prev_s = sfam_splits.setdefault(sfam, split)
                if prev_s != split:
                    cross_split_leaks += 1
                pfam = _resolve_prompt_family(r)
                if pfam:
                    prev_p = pfam_splits.setdefault(pfam, split)
                    if prev_p != split:
                        cross_split_leaks += 1

                stats["total_rows"] += 1
                split_counts[split] += 1
                if is_style:
                    stats[f"{split}_style_flagged"] += 1
                    if split == "train":
                        train_filter_by_ds[f"style:{ds}"] += 1
                if is_ambig:
                    stats[f"{split}_ambig_flagged"] += 1
                    if split == "train":
                        train_filter_by_ds[f"ambig:{ds}"] += 1
                if split == "train" and not is_style and not is_ambig:
                    stats["train_clean_kept"] += 1
                short_word_lens.append(len(short.split()))

                fout.write(json.dumps(r, ensure_ascii=False) + "\n")

    short_word_lens.sort()
    n = max(1, len(short_word_lens))
    summary = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_seconds": round(time.time() - t0, 2),
        "manifest_glob": str(final_dir / "manifest_*.jsonl"),
        "num_shards": len(shards),
        "splits": dict(split_counts),
        "stats": dict(stats),
        "cross_split_leaks": cross_split_leaks,
        "short_prompt_words": {
            "p10": short_word_lens[int(0.10 * (n - 1))],
            "p50": short_word_lens[int(0.50 * (n - 1))],
            "p90": short_word_lens[int(0.90 * (n - 1))],
            "mean": round(sum(short_word_lens) / n, 2),
        },
        "train_filter_by_dataset_top20": dict(train_filter_by_ds.most_common(20)),
    }
    (root / "SUMMARY.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[stage4] COMPLETE:\n" + json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    if cross_split_leaks > 0:
        raise RuntimeError(f"Detected {cross_split_leaks} cross-split family leaks!")


if __name__ == "__main__":
    main()
