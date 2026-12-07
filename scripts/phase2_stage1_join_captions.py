#!/usr/bin/env python3
"""Phase 2 Stage 1: Zero-cost caption recovery by joining planA manifests against L_edit_final.jsonl.

Recovers missing `source_caption` (parent_condition) and `target_caption` (tail_condition)
for rows originating from `prod_1m_glm53_20261118` without overwriting the original manifests,
and exports the small residual (~3.3% v2_T* synthetic pairs) that genuinely need VLM captioning.
"""

from __future__ import annotations

import argparse
from collections import Counter
import glob
import json
from pathlib import Path
import time


DEFAULT_INPUT_GLOB = (
    "/data/zyd_workspace/isochronic_data_20261107/planA_clean1m_20261130/final_manifests/manifest_*.jsonl"
)
DEFAULT_LEDIT = "/data/zyd_workspace/isochronic_data_20261107/unimoe_edit/L_edit_final.jsonl"
DEFAULT_OUT_DIR = "/data/zyd_workspace/isochronic_data_20261107/planA_clean1m_phase2_20261206"


def _extract_fast_uid(line: str) -> str | None:
    if line.startswith('{"uid": "'):
        end = line.find('"', 9)
        if end > 9:
            return line[9:end]
    if line.startswith('{"uid":"'):
        end = line.find('"', 8)
        if end > 8:
            return line[8:end]
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-glob", default=DEFAULT_INPUT_GLOB)
    ap.add_argument("--ledit", default=DEFAULT_LEDIT)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    args = ap.parse_args()

    t0 = time.time()
    shards = sorted(glob.glob(args.input_glob))
    if not shards:
        raise FileNotFoundError(f"No manifest shards matched: {args.input_glob}")

    out_root = Path(args.out_dir)
    stage1_dir = out_root / "stage1_joined"
    stage1_dir.mkdir(parents=True, exist_ok=True)
    needs_vlm_path = out_root / "stage1_needs_vlm.jsonl"

    # Pass 1: find every UID missing source_caption or target_caption
    needed_uids: set[str] = set()
    total_rows = 0
    orig_miss_tgt = 0
    orig_miss_src = 0
    for fn in shards:
        with open(fn, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                total_rows += 1
                r = json.loads(line)
                tc = str(r.get("target_caption") or r.get("tail_condition") or "").strip()
                sc = str(r.get("source_caption") or r.get("original_prompt") or "").strip()
                if not tc:
                    orig_miss_tgt += 1
                if not sc:
                    orig_miss_src += 1
                if (not tc or not sc) and r.get("uid"):
                    needed_uids.add(str(r["uid"]))

    print(
        f"[stage1] Pass 1 done in {time.time()-t0:.1f}s: total={total_rows:,} "
        f"orig_miss_tgt={orig_miss_tgt:,} orig_miss_src={orig_miss_src:,} needed_uids={len(needed_uids):,}",
        flush=True,
    )

    # Pass 2: stream L_edit_final.jsonl once to recover parent_condition / tail_condition
    t1 = time.time()
    recovered: dict[str, tuple[str, str]] = {}
    scanned_ledit = 0
    with open(args.ledit, "r", encoding="utf-8") as f:
        for line in f:
            scanned_ledit += 1
            uid = _extract_fast_uid(line)
            if uid is not None:
                if uid not in needed_uids:
                    continue
                r = json.loads(line)
            else:
                if not line.strip():
                    continue
                r = json.loads(line)
                uid = str(r.get("uid") or "")
                if uid not in needed_uids:
                    continue
            parent = str(r.get("parent_condition") or r.get("source_caption") or "").strip()
            tail = str(r.get("tail_condition") or r.get("target_caption") or "").strip()
            if parent or tail:
                recovered[uid] = (parent, tail)
            if len(recovered) == len(needed_uids):
                break

    print(
        f"[stage1] Pass 2 done in {time.time()-t1:.1f}s: scanned_ledit={scanned_ledit:,} "
        f"matched_uids={len(recovered):,}/{len(needed_uids):,}",
        flush=True,
    )

    # Pass 3: write joined shards + residual needs_vlm manifest
    t2 = time.time()
    caption_source_counts = Counter()
    still_miss_tgt_by_ds = Counter()
    still_miss_src_by_ds = Counter()
    needs_vlm_count = 0
    still_miss_tgt = 0
    still_miss_src = 0

    with open(needs_vlm_path, "w", encoding="utf-8") as fvlm:
        for shard_idx, fn in enumerate(shards):
            out_shard = stage1_dir / Path(fn).name
            with open(fn, "r", encoding="utf-8") as fin, open(out_shard, "w", encoding="utf-8") as fout:
                for line in fin:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    uid = str(r.get("uid") or "")
                    ds = str(r.get("dataset") or "unknown")
                    sc = str(r.get("source_caption") or r.get("original_prompt") or "").strip()
                    tc = str(r.get("target_caption") or r.get("tail_condition") or "").strip()

                    had_tc = bool(tc)
                    joined_hit = False
                    if (not sc or not tc) and uid in recovered:
                        rec_sc, rec_tc = recovered[uid]
                        if not sc and rec_sc:
                            sc = rec_sc
                            joined_hit = True
                        if not tc and rec_tc:
                            tc = rec_tc
                            joined_hit = True

                    if sc:
                        r["source_caption"] = sc
                    if tc:
                        r["target_caption"] = tc
                        r["tail_condition"] = tc

                    if had_tc and sc:
                        cap_src = "orig"
                    elif tc and sc and joined_hit:
                        cap_src = "l_edit_join"
                    elif tc and not sc:
                        cap_src = "orig_no_src"
                    else:
                        cap_src = "needs_vlm"

                    r["caption_source"] = cap_src
                    caption_source_counts[cap_src] += 1

                    if not tc:
                        still_miss_tgt += 1
                        still_miss_tgt_by_ds[ds] += 1
                    if not sc:
                        still_miss_src += 1
                        still_miss_src_by_ds[ds] += 1

                    if not tc or not sc:
                        needs_vlm_count += 1
                        fvlm.write(
                            json.dumps(
                                {
                                    "uid": uid,
                                    "shard": Path(fn).name,
                                    "split": r.get("split", "train"),
                                    "dataset": ds,
                                    "source_image": r.get("source_image", ""),
                                    "target_image": r.get("target_image", ""),
                                    "edit_instruction": r.get("edit_instruction", ""),
                                    "source_caption": sc,
                                    "target_caption": tc,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )

                    fout.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "input_glob": args.input_glob,
        "ledit": args.ledit,
        "out_dir": str(out_root),
        "num_shards": len(shards),
        "total_rows": total_rows,
        "orig_miss_tgt": orig_miss_tgt,
        "orig_miss_src": orig_miss_src,
        "recovered_uids": len(recovered),
        "still_miss_tgt": still_miss_tgt,
        "still_miss_src": still_miss_src,
        "needs_vlm_rows": needs_vlm_count,
        "caption_source_counts": dict(caption_source_counts),
        "still_miss_tgt_by_dataset": dict(still_miss_tgt_by_ds.most_common()),
        "still_miss_src_by_dataset": dict(still_miss_src_by_ds.most_common()),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (out_root / "stage1_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[stage1] Pass 3 done in {time.time()-t2:.1f}s. Summary:\n" + json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
