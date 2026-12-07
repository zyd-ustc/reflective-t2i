#!/usr/bin/env python3
"""Phase 2 Stage 3: 64-NPU local Qwen3 text cleaning & short_target_prompt distillation.

Maps 64 shards (`manifest_000..063.jsonl`) 1-to-1 across 64 Ascend 910C NPUs.
For every row with a `target_caption`, generates:
  - `short_target_prompt`: 10-22 word GenEval-style declarative target scene prompt
  - `clean_instruction`: concise single-sentence imperative edit preserving WHICH & WHERE anchors
  - `is_global_style_filter`: true ONLY for whole-image style transfer / global filter / unrelated scene swap
  - `is_ambiguous`: true ONLY for empty/meaningless/vague no-op or garbled instructions
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import time


DEFAULT_STAGE1_DIR = "/data/zyd_workspace/isochronic_data_20261107/planA_clean1m_phase2_20261206/stage1_joined"
DEFAULT_OUT_DIR = "/data/zyd_workspace/isochronic_data_20261107/planA_clean1m_phase2_20261206/stage3_text"
DEFAULT_MODEL = "/data/ltj/modelscope/Qwen3-8B"

SYSTEM_PROMPT = (
    "You clean training captions and edit instructions for a text-to-image self-correction model.\n"
    "Given Target caption and Edit instruction, output ONLY one compact JSON object (no markdown, no explanation):\n"
    '{"short":"...","inst":"...","style":false,"ambig":false}\n'
    "Strict rules:\n"
    "1. short: MUST be ONE single concise English sentence of 10-20 words (NEVER copy multiple sentences!) describing the TARGET scene after the edit. "
    "Include key subjects, counts, colors/attributes, and spatial relations. Strip photography/camera/quality fluff and never mention 'edited', 'added', or 'changed'.\n"
    "2. inst: One concise imperative English edit sentence starting with a verb (Add/Remove/Change/Replace/Move/Make/Put/...), preserving WHICH object and WHERE location; strip conversational filler ('Can you', 'Please') and 'keep everything else unchanged' boilerplate.\n"
    "3. style: true ONLY for whole-image artistic style transfer (painting/anime/cartoon/sketch/paper-cutting/Irasutoya/Jojo/watercolor/pixel art), global color/film filters (sepia/B&W/vintage/HDR), or unrelated full-scene replacement. false for normal object/count/color/spatial/clothing/weather/background edits.\n"
    "4. ambig: true ONLY for empty, garbled, or meaningless no-op instructions ('make it better', 'enhance', 'fix image'). Otherwise false.\n"
    "Example 1:\n"
    "Input: Target caption: A bright kitchen with white cabinets and white subway tiles. On the right, an open shelving unit holds a copper mug, a stack of books, and a green leafy plant on the top shelf. The floor is light wood. | Edit instruction: Can you add a green plant to the top shelf in the kitchen?\n"
    'Output: {"short":"A bright white kitchen with a green leafy plant on the top shelf of an open wooden unit.","inst":"Add a green leafy plant to the top shelf of the kitchen shelving unit.","style":false,"ambig":false}\n'
    "Example 2:\n"
    "Input: Target caption: A cozy bedroom rendered in intricate paper-cut art style with a white bed and laptop. | Edit instruction: Convert image to paper cutting style\n"
    'Output: {"short":"A cozy bedroom with a white bed and laptop in paper-cut art style.","inst":"Convert the image to paper cutting style.","style":true,"ambig":false}'
)


def _clean_str(val: object, max_chars: int = 400) -> str:
    if not isinstance(val, str):
        return ""
    s = " ".join(val.split()).strip().strip('"').strip()
    return s[:max_chars]


def _parse_json(raw: str) -> dict | None:
    text = (raw or "").strip()
    if "</think>" in text:
        text = text.split("</think>", 1)[1].strip()
    a, b = text.find("{"), text.rfind("}")
    if a >= 0 and b > a:
        cand = text[a : b + 1]
        try:
            d = json.loads(cand)
            if isinstance(d, dict):
                return d
        except Exception:
            cand2 = re.sub(r",\s*}", "}", cand.replace("\n", " "))
            try:
                d = json.loads(cand2)
                if isinstance(d, dict):
                    return d
            except Exception:
                pass
    return None


def _load_done(path: Path) -> set[str]:
    done: set[str] = set()
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                    if r.get("uid") and r.get("short_target_prompt"):
                        done.add(str(r["uid"]))
                except Exception:
                    pass
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage1-dir", default=DEFAULT_STAGE1_DIR)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--shard-idx", type=int, required=True, help="Shard index 0..63")
    ap.add_argument("--sub-rank", type=int, default=0, help="Optional sub-shard rank within shard-idx")
    ap.add_argument("--sub-world", type=int, default=1, help="Optional sub-shard world size within shard-idx")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--max-tokens", type=int, default=180)
    ap.add_argument("--gpu-util", type=float, default=0.85)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    in_path = Path(args.stage1_dir) / f"manifest_{args.shard_idx:03d}.jsonl"
    if not in_path.exists():
        raise FileNotFoundError(f"Missing stage1 shard: {in_path}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if int(args.sub_world) > 1:
        out_path = out_dir / f"text_shard_{args.shard_idx:03d}_sub{int(args.sub_rank):02d}.jsonl"
    else:
        out_path = out_dir / f"text_shard_{args.shard_idx:03d}.jsonl"
    done_uids = _load_done(out_path)

    rows: list[dict] = []
    skipped_needs_vlm = 0
    with in_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            uid = str(r.get("uid") or "")
            tc = str(r.get("target_caption") or r.get("tail_condition") or "").strip()
            if not tc:
                skipped_needs_vlm += 1
                continue
            if uid in done_uids:
                continue
            rows.append(
                {
                    "uid": uid,
                    "target_caption": tc,
                    "edit_instruction": str(r.get("edit_instruction") or "").strip(),
                }
            )
            if args.limit > 0 and len(rows) >= args.limit:
                break

    if int(args.sub_world) > 1:
        rows = [r for idx, r in enumerate(rows) if idx % int(args.sub_world) == int(args.sub_rank)]

    print(
        f"[stage3-text s{args.shard_idx:03d}] todo={len(rows)} already_done={len(done_uids)} "
        f"skipped_vlm={skipped_needs_vlm} model={args.model}",
        flush=True,
    )
    if not rows:
        print(f"[stage3-text s{args.shard_idx:03d}] DONE (nothing left)", flush=True)
        return

    from vllm import LLM, SamplingParams

    t0 = time.time()
    llm = LLM(
        model=args.model,
        trust_remote_code=True,
        enforce_eager=True,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_util,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    print(f"[stage3-text s{args.shard_idx:03d}] model loaded in {time.time()-t0:.1f}s", flush=True)

    t_gen = time.time()
    ok_parse = 0
    style_cnt = 0
    ambig_cnt = 0
    processed = 0

    with out_path.open("a", encoding="utf-8") as fout:
        for start in range(0, len(rows), args.batch_size):
            chunk = rows[start : start + args.batch_size]
            messages = []
            for r in chunk:
                tc_trunc = _clean_str(r["target_caption"], max_chars=900)
                inst_trunc = _clean_str(r["edit_instruction"], max_chars=400)
                messages.append(
                    [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": f"Target caption: {tc_trunc}\nEdit instruction: {inst_trunc}",
                        },
                    ]
                )

            outs = llm.chat(
                messages,
                sampling_params=sp,
                use_tqdm=False,
                chat_template_kwargs={"enable_thinking": False},
            )
            for r, o in zip(chunk, outs):
                raw_txt = o.outputs[0].text
                parsed = _parse_json(raw_txt)
                orig_inst = _clean_str(r["edit_instruction"], max_chars=360)
                if parsed:
                    short = _clean_str(parsed.get("short"), max_chars=360)
                    cinst = _clean_str(parsed.get("inst"), max_chars=360) or orig_inst
                    style = bool(parsed.get("style", False))
                    ambig = bool(parsed.get("ambig", False))
                    is_ok = bool(short)
                    if is_ok:
                        ok_parse += 1
                    if style:
                        style_cnt += 1
                    if ambig:
                        ambig_cnt += 1
                else:
                    short = ""
                    cinst = orig_inst
                    style = False
                    ambig = False
                    is_ok = False

                fout.write(
                    json.dumps(
                        {
                            "uid": r["uid"],
                            "ok": is_ok,
                            "short_target_prompt": short,
                            "clean_instruction": cinst,
                            "is_global_style_filter": style,
                            "is_ambiguous": ambig,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                processed += 1

            fout.flush()
            if processed % 1024 == 0 or start + args.batch_size >= len(rows):
                dt = max(1e-3, time.time() - t_gen)
                print(
                    f"[stage3-text s{args.shard_idx:03d}] {min(start+args.batch_size, len(rows))}/{len(rows)} "
                    f"({processed/dt:.1f} rows/s, ok={ok_parse}/{processed}, "
                    f"style={100*style_cnt/max(1,processed):.2f}%, ambig={100*ambig_cnt/max(1,processed):.2f}%)",
                    flush=True,
                )

    dt_all = max(1e-3, time.time() - t_gen)
    print(
        f"[stage3-text s{args.shard_idx:03d}] COMPLETE processed={processed} ok={ok_parse} "
        f"style={style_cnt} ambig={ambig_cnt} wall={dt_all:.1f}s ({processed/dt_all:.1f} rows/s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
