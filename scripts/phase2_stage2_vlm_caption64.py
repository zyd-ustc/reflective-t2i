#!/usr/bin/env python3
"""Phase 2 Stage 2: 64-NPU local Qwen3-VL-8B-Instruct captioning & cleaning for rows missing captions.

Uses native PyTorch/Transformers `AutoModelForImageTextToText` on `u15-NPU` with left-padded
batched greedy decoding (`enable_thinking=False`) — zero vLLM-Ascend Triton issues, deterministic,
resumable per rank across all 64 NPUs (~740 pairs/NPU -> ~4-6 minutes wall clock!).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import time

from PIL import Image
import torch


DEFAULT_INPUT = "/data/zyd_workspace/isochronic_data_20261107/planA_clean1m_phase2_20261206/stage1_needs_vlm.jsonl"
DEFAULT_OUT_DIR = "/data/zyd_workspace/isochronic_data_20261107/planA_clean1m_phase2_20261206/stage2_vlm"
DEFAULT_MODEL = "/data/zyd_workspace/models/Qwen3-VL-8B-Instruct"

PATH_REMAPS = (("/mnt/sfs/unimoe_dataset", "/data/unimoe_dataset"),)

SYSTEM_PROMPT = (
    "You inspect an image edit pair: Picture A (before edit) and Picture B (after edit), plus the edit request.\n"
    "Output ONLY one valid compact JSON object with these exact keys (no markdown, no explanation):\n"
    "{\n"
    '  "src": "20-35 word factual English description of Picture A (main subjects, counts, colors, positions, setting)",\n'
    '  "tgt": "20-35 word factual English description of Picture B reflecting its actual visual state",\n'
    '  "short": "10-22 word concise declarative T2I prompt for Picture B (key objects, exact counts, colors, spatial relations; no photo/camera fluff, NEVER use words like edited/added/moved/relocated/now/unchanged)",\n'
    '  "inst": "one concise imperative English edit sentence describing the visual change from A to B (keep WHICH object and WHERE location; strip boilerplate)",\n'
    '  "style": false,\n'
    '  "ambig": false\n'
    "}\n"
    "Rules:\n"
    "- Set style=true ONLY for whole-image artistic style transfer (painting/anime/cartoon/sketch/watercolor/pixel art), global color filter (B&W/sepia/vintage), or unrelated scene replacement. Otherwise false.\n"
    "- Set ambig=true ONLY if the edit request is completely vague/meaningless/no-op or totally unrelated to Picture B. Otherwise false."
)


def _resolve_path(raw_path: str) -> str:
    if os.path.exists(raw_path):
        return raw_path
    for old_p, new_p in PATH_REMAPS:
        if raw_path.startswith(old_p):
            cand = new_p + raw_path[len(old_p) :]
            if os.path.exists(cand):
                return cand
    return raw_path


def _load_pil(path: str, max_edge: int = 448) -> Image.Image:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        rgb.thumbnail((max_edge, max_edge), Image.Resampling.BILINEAR)
        return rgb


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


def _clean_str(val: object, max_chars: int = 500) -> str:
    if not isinstance(val, str):
        return ""
    return " ".join(val.split()).strip().strip('"').strip()[:max_chars]


def _load_done(path: Path) -> set[str]:
    done: set[str] = set()
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                    if r.get("uid") and r.get("target_caption") and r.get("short_target_prompt"):
                        done.add(str(r["uid"]))
                except Exception:
                    pass
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default=DEFAULT_INPUT)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-edge", type=int, default=448)
    ap.add_argument("--max-tokens", type=int, default=240)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"vlm_shard_{args.rank:02d}.jsonl"
    done_uids = _load_done(out_path)

    rows: list[dict] = []
    with open(args.input, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            if idx % args.world != args.rank:
                continue
            r = json.loads(line)
            if str(r.get("uid")) in done_uids:
                continue
            rows.append(r)
            if args.limit > 0 and len(rows) >= args.limit:
                break

    print(
        f"[stage2-vlm r{args.rank:02d}/{args.world}] todo={len(rows)} already_done={len(done_uids)} "
        f"model={args.model} device={args.device} bsz={args.batch_size}",
        flush=True,
    )
    if not rows:
        print(f"[stage2-vlm r{args.rank:02d}] DONE (nothing left)", flush=True)
        return

    if str(args.device).startswith("npu"):
        import torch_npu  # noqa: F401
        torch.npu.set_device(args.device)
    dev = torch.device(args.device)

    from transformers import AutoModelForImageTextToText, AutoProcessor

    t0 = time.time()
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        processor.tokenizer.padding_side = "left"
    model = (
        AutoModelForImageTextToText.from_pretrained(
            args.model,
            dtype=torch.bfloat16,
            trust_remote_code=True,
        )
        .to(dev)
        .eval()
    )
    print(f"[stage2-vlm r{args.rank:02d}] model loaded in {time.time()-t0:.1f}s", flush=True)

    t_gen = time.time()
    ok_parse = 0
    bad_img = 0
    processed = 0

    with out_path.open("a", encoding="utf-8") as fout, torch.no_grad():
        for start in range(0, len(rows), args.batch_size):
            chunk = rows[start : start + args.batch_size]
            valid_chunk = []
            texts = []
            images_nested = []
            for r in chunk:
                sp_img = _resolve_path(str(r.get("source_image") or ""))
                tp_img = _resolve_path(str(r.get("target_image") or ""))
                try:
                    im_a = _load_pil(sp_img, max_edge=args.max_edge)
                    im_b = _load_pil(tp_img, max_edge=args.max_edge)
                except Exception as exc:
                    bad_img += 1
                    fout.write(
                        json.dumps(
                            {
                                "uid": r["uid"],
                                "ok": False,
                                "error": f"img_load: {exc}",
                                "source_caption": r.get("source_caption", ""),
                                "target_caption": r.get("target_caption", ""),
                                "short_target_prompt": "",
                                "clean_instruction": _clean_str(r.get("edit_instruction", "")),
                                "is_global_style_filter": False,
                                "is_ambiguous": True,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    continue

                inst = _clean_str(r.get("edit_instruction", ""), max_chars=360)
                user_text = (
                    f"Edit request: {inst}\n"
                    "Return ONLY the compact JSON with keys src, tgt, short, inst, style, ambig."
                )
                messages = [
                    {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Picture A (before):"},
                            {"type": "image", "image": im_a},
                            {"type": "text", "text": "Picture B (after):"},
                            {"type": "image", "image": im_b},
                            {"type": "text", "text": user_text},
                        ],
                    },
                ]
                try:
                    prompt_text = processor.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                except TypeError:
                    prompt_text = processor.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                texts.append(prompt_text)
                images_nested.append([im_a, im_b])
                valid_chunk.append(r)

            if not texts:
                continue

            inputs = processor(
                text=texts,
                images=images_nested,
                padding=True,
                return_tensors="pt",
            ).to(dev)
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_tokens,
                do_sample=False,
            )
            prompt_len = inputs.input_ids.shape[1]
            decoded = processor.batch_decode(gen_ids[:, prompt_len:], skip_special_tokens=True)

            for r, raw_txt in zip(valid_chunk, decoded):
                parsed = _parse_json(raw_txt)
                orig_sc = _clean_str(r.get("source_caption", ""))
                orig_tc = _clean_str(r.get("target_caption", ""))
                orig_inst = _clean_str(r.get("edit_instruction", ""))

                if parsed:
                    sc = orig_sc or _clean_str(parsed.get("src"))
                    tc = orig_tc or _clean_str(parsed.get("tgt"))
                    short = _clean_str(parsed.get("short"), max_chars=240)
                    cinst = _clean_str(parsed.get("inst"), max_chars=300) or orig_inst
                    style = bool(parsed.get("style", False))
                    ambig = bool(parsed.get("ambig", False))
                    is_ok = bool(tc and short)
                    if is_ok:
                        ok_parse += 1
                else:
                    sc = orig_sc
                    tc = orig_tc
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
                            "source_caption": sc,
                            "target_caption": tc,
                            "short_target_prompt": short,
                            "clean_instruction": cinst,
                            "is_global_style_filter": style,
                            "is_ambiguous": ambig,
                            "raw_vlm": "" if is_ok else raw_txt[:400],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                processed += 1

            fout.flush()
            if processed % 64 == 0 or start + args.batch_size >= len(rows):
                dt = max(1e-3, time.time() - t_gen)
                print(
                    f"[stage2-vlm r{args.rank:02d}] {min(start+args.batch_size, len(rows))}/{len(rows)} "
                    f"({processed/dt:.2f} pairs/s, ok={ok_parse}/{processed}, bad_img={bad_img})",
                    flush=True,
                )

    dt_all = max(1e-3, time.time() - t_gen)
    print(
        f"[stage2-vlm r{args.rank:02d}] COMPLETE processed={processed} ok={ok_parse} bad_img={bad_img} "
        f"wall={dt_all:.1f}s ({processed/dt_all:.2f} pairs/s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
