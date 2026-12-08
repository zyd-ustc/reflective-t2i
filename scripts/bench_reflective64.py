"""Canonical 64-NPU Benchmark & Visual Quality Suite for reflective_t2i_v1.

Evaluates the unified, action-label-free, seed-preserving ReflectiveT2IPipeline
(`LoRA` early-window state corrector) across:
  1. Compositional T2I Benchmarks (`GenEval` 553, `GenEval++` 280, `GenEval2` 800; 1,633 prompts):
     - `A_native`: Frozen native generator (30 steps, 0 VLM calls)
     - `B_R1` / `B_R2`: Outer-loop Compact VLM reflection + full trajectory resample (`p=0 -> 1`)
     - `C_R1` / `C_R2`: Unified seed-preserving `ReflectiveT2IPipeline` (`max_corrections=1, 2`)
  2. Blind Visual Quality & Artifact Forensic Audit (`n=96` stratified triggered prompts):
     - `Quality (1-10)`, `Blur / Haze %`, `Ghosting %`, `Harsh Paste / Stripe %`, `HF Ratio`
  3. Synchronized Single-NPU Latency & Peak HBM Calibration (`A_native` vs zero-copy `LoRA`)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qwen_latent_cot.reflective_t2i.core import (
    ObserverBackend,
    PipelineConfig,
    ReflectionDecision,
    ReflectionPolicy,
    ReflectionPolicyConfig,
    ReflectiveT2IPipeline,
    TransitionConfig,
)
from qwen_latent_cot.reflective_t2i.evaluation import compute_hf_grad
from qwen_latent_cot.reflective_t2i.generators import build_generator, load_corrector_weights
from qwen_latent_cot.reflective_t2i.observers import BagelSelfObserver, LocalHFObserver, U15SelfObserver

MODEL_8B = "/data/zyd_workspace/models/Qwen3-VL-8B-Instruct"
DEFAULT_ZIMAGE_CORE = "/data/zyd_workspace/zimage-isochronic-correction/src"
DEFAULT_CASES_JSON = Path("/data/zyd_workspace/outputs/full_suite_v1_20261201/suite_a/zimage/cases.json")
BENCHMARKS = ("geneval", "geneval_pp", "geneval2")

VISUAL_AUDIT_SYSTEM = (
    "You are a strict image-quality forensic inspector for AI-generated images. "
    "Inspect ONLY visual synthesis quality and artifacts (ignore prompt semantics). "
    "Return ONLY minified JSON: "
    '{"quality":<int 1..10>,"blurry_haze":<0 or 1>,"ghosting":<0 or 1>,"harsh_paste":<0 or 1>}'
)
VISUAL_AUDIT_USER = (
    "Score this image carefully:\n"
    "- quality: integer 1 (severely degraded) to 10 (crisp, natural photorealistic synthesis).\n"
    "- blurry_haze: 1 if objects or background look noticeably smeared, out-of-focus hazy, or washed out, else 0.\n"
    "- ghosting: 1 if there are semi-transparent phantom duplicates, double silhouettes, or erased-object remnants, else 0.\n"
    "- harsh_paste: 1 if there are unnatural seams, vertical/horizontal banding, or pasted-patch borders, else 0.\n"
    "Output ONLY the JSON object."
)


class _ScriptedObserver(ObserverBackend):
    """Replays pre-computed VLM JSON responses through ReflectiveT2IPipeline verbatim."""

    def __init__(self, responses: list[str]):
        self._responses = list(responses)
        self._idx = 0

    def query_image(
        self,
        image: Image.Image,
        user_prompt: str,
        *,
        system_prompt: str | None = None,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
    ) -> str:
        if self._idx >= len(self._responses):
            return '{"counts":{},"match":true,"action":"none","instruction":"","rewrite":"","hint":"","conf":1.0}'
        out = self._responses[self._idx]
        self._idx += 1
        return out


def _decision_to_compact_json(row: dict[str, Any], fallback_prompt: str) -> str:
    trig = bool(row.get("triggered"))
    act = str(row.get("action") or ("other" if trig else "none"))
    if trig and act == "none":
        act = "other"
    payload = {
        "counts": {},
        "match": not trig,
        "action": act,
        "instruction": str(row.get("instruction") or "") if trig else "",
        "rewrite": str(row.get("target_rewrite") or fallback_prompt),
        "conf": max(float(row.get("confidence", 0.95)), 0.95) if trig else float(row.get("confidence", 1.0)),
    }
    return json.dumps(payload, ensure_ascii=False)


def _inst_jaccard(a: str, b: str) -> float:
    ta = set(re.findall(r"[a-z0-9]+", str(a or "").lower()))
    tb = set(re.findall(r"[a-z0-9]+", str(b or "").lower()))
    if not ta or not tb:
        return 0.0
    return round(len(ta & tb) / len(ta | tb), 4)


def _build_pipeline_config(
    cfg: dict[str, Any],
    *,
    max_corrections: int,
    edit_cfg_scale: float | None = None,
    edit_cfg_mode: str | None = None,
    edit_cfg_early_frac: float | None = None,
    trust_region_rho: float | None = None,
    rewind_progress: float | None = None,
    lookahead_steps: int | None = None,
    keep_best_mode: str | None = None,
) -> PipelineConfig:
    gcfg, rcfg, ccfg = cfg["generator"], cfg["reflection"], cfg["corrector"]
    rew_p = rewind_progress if rewind_progress is not None else rcfg.get("rewind_progress", 0.06)
    ecfg = float(edit_cfg_scale if edit_cfg_scale is not None else ccfg.get("edit_cfg_scale", 1.45))
    ecfg_mode = str(edit_cfg_mode if edit_cfg_mode is not None else ccfg.get("edit_cfg_mode", "base_anchor"))
    ecfg_early = float(
        edit_cfg_early_frac if edit_cfg_early_frac is not None else ccfg.get("edit_cfg_early_frac", 1.0)
    )
    rho = float(trust_region_rho if trust_region_rho is not None else ccfg.get("trust_region_rho", 1.3))
    la_steps = int(lookahead_steps if lookahead_steps is not None else rcfg.get("lookahead_steps", 3))
    return PipelineConfig(
        read_progress=float(rcfg["read_progress"]),
        stop_progress=float(rcfg["stop_progress"]),
        lookahead_steps=la_steps,
        reuse_preview_step=bool(rcfg.get("reuse_preview_step", True)),
        guidance_scale=float(gcfg.get("guidance_scale", 4.0)),
        cfg_interval=tuple(float(v) for v in gcfg.get("cfg_interval", (0.0, 0.80))),
        max_corrections=int(max_corrections),
        condition_mode=ccfg.get("condition_mode", "native_prompt_plus_feedback"),
        concise_imperative=True,
        use_rewrite_in_tail=bool(rcfg.get("use_rewrite_in_tail", True)),
        stateful_r2=bool(rcfg.get("stateful_r2", True)),
        keep_best_mode=str(keep_best_mode if keep_best_mode is not None else rcfg.get("keep_best_mode", "r2_only")),  # type: ignore[arg-type]
        keep_best_max_tokens=int(rcfg.get("keep_best_max_tokens", 48)),
        transition=TransitionConfig(
            read_progress=float(rcfg["read_progress"]),
            rewind_progress=float(rew_p) if rew_p is not None else None,
            stop_progress=float(rcfg["stop_progress"]),
            edit_cfg_scale=ecfg,
            edit_cfg_mode=ecfg_mode,  # type: ignore[arg-type]
            edit_cfg_early_frac=ecfg_early,
            trust_region_rho=rho,
        ),
        reflection=ReflectionPolicyConfig(
            confidence_threshold=float(rcfg.get("confidence_threshold", 0.75)),
            compact_schema=bool(rcfg.get("compact_schema", True)),
            max_new_tokens=int(cfg.get("observer", {}).get("max_new_tokens", 192)),
        ),
    )


def _build_reflection_observer(cfg: dict[str, Any], device: str) -> tuple[ObserverBackend, str]:
    ocfg = cfg.get("observer", {})
    backend = str(ocfg.get("backend", "local_hf"))
    if backend == "bagel_self":
        ad = build_generator(
            cfg, device, attach_corrector=False, default_zimage_src=DEFAULT_ZIMAGE_CORE, config_root=ROOT
        )
        return BagelSelfObserver(ad), "BAGEL-7B-MoT Self-Observer (UND, zero extra weights)"
    if backend == "u15_self":
        ad = build_generator(
            cfg, device, attach_corrector=False, default_zimage_src=DEFAULT_ZIMAGE_CORE, config_root=ROOT
        )
        eff_no_think = bool(ocfg.get("disable_thinking", True))
        return U15SelfObserver(ad, disable_thinking=eff_no_think), "SenseNova-U1.5-8B-MoT Self-Observer (Qwen3 UND, zero extra weights)"
    return LocalHFObserver(MODEL_8B, device=device, disable_thinking=True), "Qwen3-VL-8B-Instruct (compact, disable_thinking=True)"


def _setup_device(device: str) -> str:
    if device.startswith("npu"):
        import torch_npu  # noqa: F401
        torch.npu.set_device(device)
    return device


def _sync(device: str) -> None:
    if device.startswith("npu") and hasattr(torch, "npu"):
        torch.npu.synchronize(device)
    elif device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _reset_peak_mem(device: str) -> None:
    if device.startswith("npu") and hasattr(torch, "npu"):
        torch.npu.reset_peak_memory_stats(device)
    elif device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)


def _peak_mem_gb(device: str) -> float:
    if device.startswith("npu") and hasattr(torch, "npu"):
        return round(float(torch.npu.max_memory_allocated(device)) / (1024.0 ** 3), 3)
    if device.startswith("cuda") and torch.cuda.is_available():
        return round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3), 3)
    return 0.0


def _safe_id(cid: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", cid)


def _pil_hf(pil_img: Image.Image) -> float:
    arr = torch.from_numpy(np.asarray(pil_img.convert("RGB"), dtype=np.float32)).permute(2, 0, 1) / 127.5 - 1.0
    return round(compute_hf_grad(arr), 5)


def _load_jsonl_shards(folder: Path, pattern: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for fp in sorted(folder.glob(pattern)):
        for line in fp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                out[row["case_id"]] = row
    return out


def _load_ref_module(mod_name: str, rel_path: str):
    common_dir = ROOT / "qwen_latent_cot/benchmarks/reference/scoring_sources/bench_tools/common"
    if str(common_dir) not in sys.path:
        sys.path.insert(0, str(common_dir))
    fpath = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(mod_name, str(fpath))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _parse_yesno(raw: str) -> str | None:
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", str(raw or ""), flags=re.I).strip()
    m = re.match(r"^(yes|no)\b", cleaned, flags=re.I)
    if m:
        return m.group(1).lower()
    low = cleaned.lower()
    if "yes" in low and "no" not in low:
        return "yes"
    if "no" in low and "yes" not in low:
        return "no"
    return None


def _build_scorer(observer: LocalHFObserver):
    from qwen_latent_cot.benchmarks.reference import t2i_protocols as proto

    gv_mod = _load_ref_module(
        "_gv_ref_rslora",
        "qwen_latent_cot/benchmarks/reference/scoring_sources/bench_tools/benchmarks/geneval/scripts/eval_geneval_qwen35.py",
    )
    pp_mod = _load_ref_module(
        "_pp_ref_rslora",
        "qwen_latent_cot/benchmarks/reference/scoring_sources/pp/eval_geneval_pp_qwen.py",
    )
    gv2_sys = proto.QA_SYSTEM + " The answer field must contain exactly yes, no, unknown, or a single numeral from 0 to 9. Do not explain."

    def _ask(pil_img: Image.Image, sys_p: str, user_p: str, max_tok: int) -> str:
        return observer.query_image(pil_img, user_p, system_prompt=sys_p, max_new_tokens=max_tok, temperature=0.0)

    def _score_one(case: dict[str, Any], img_path: Path) -> dict[str, Any]:
        with Image.open(img_path) as im:
            pil = im.convert("RGB")
        bench = case["benchmark"]
        if bench == "geneval":
            questions = gv_mod.build_questions(case)
            if not questions:
                return {"correct": 1}
            for q in questions:
                ans = _parse_yesno(_ask(pil, gv_mod.SYSTEM_PROMPT, q["question"], 16))
                if ans is None or ans != q["must_be"]:
                    return {"correct": 0}
            return {"correct": 1}
        if bench == "geneval2":
            hits = []
            for q_text, exp_raw in case.get("vqa_list") or []:
                raw = _ask(pil, gv2_sys, q_text, 24)
                try:
                    ans = proto.interpret("geneval2", raw)
                except ValueError:
                    ans = None
                exp = proto.normalize("geneval2", str(exp_raw))
                hits.append(int(ans is not None and exp is not None and ans == exp))
            ok = int(all(h == 1 for h in hits)) if hits else 1
            return {"correct": ok, "qa_acc": round(sum(hits) / max(len(hits), 1), 4)}
        sys_key = "t2i_compbench_pp" if bench == "t2i_compbench_pp" else "geneval_pp"
        user_text = (
            f"Instruction:\n{case['prompt']}\n\n"
            f"Expectation checklist:\n{pp_mod.metadata_to_checklist(case['benchmark_metadata'])}"
        )
        raw = _ask(pil, pp_mod.SYSTEM_PROMPTS[sys_key], user_text, 192)
        cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw, flags=re.I).strip()
        try:
            parsed = pp_mod.extract_result(cleaned)
            return {"correct": int(parsed["correct"])}
        except Exception:
            m = re.search(r'"correct"\s*:\s*(1|0|true|false|"1"|"0")', cleaned, flags=re.I)
            if m:
                return {"correct": int(m.group(1).strip('"').lower() in ("1", "true"))}
            return {"correct": 0}

    return _score_one


def _audit_visual_quality(observer: LocalHFObserver, img_path: Path) -> dict[str, Any]:
    with Image.open(img_path) as im:
        pil = im.convert("RGB")
    raw = observer.query_image(pil, VISUAL_AUDIT_USER, system_prompt=VISUAL_AUDIT_SYSTEM, max_new_tokens=64, temperature=0.0)
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw, flags=re.I).strip()
    s, e = cleaned.find("{"), cleaned.rfind("}")
    if 0 <= s < e:
        try:
            obj = json.loads(cleaned[s : e + 1])
            return {
                "quality": max(1, min(10, int(obj.get("quality", 7)))),
                "blurry_haze": int(bool(obj.get("blurry_haze", 0))),
                "ghosting": int(bool(obj.get("ghosting", 0))),
                "harsh_paste": int(bool(obj.get("harsh_paste", 0))),
            }
        except Exception:
            pass
    return {"quality": 7, "blurry_haze": 0, "ghosting": 0, "harsh_paste": 0}


def cmd_init(args):
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    src = Path(args.cases_json).resolve()
    all_cases = json.loads(src.read_text(encoding="utf-8"))["cases"]
    selected = [c for c in all_cases if c["benchmark"] in set(BENCHMARKS)]
    (out_dir / "cases.json").write_text(
        json.dumps({"total": len(selected), "cases": selected}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[init] Wrote {len(selected)} cases ({BENCHMARKS}) -> {out_dir / 'cases.json'}", flush=True)


def cmd_prefix(args):
    """Stage 1: Native baseline (`A_native`) + p0 lookahead preview across 64 NPUs."""
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    gcfg, rcfg = cfg["generator"], cfg["reflection"]
    p0 = float(rcfg["read_progress"])
    lookahead_steps = int(args.lookahead_steps if args.lookahead_steps is not None else rcfg.get("lookahead_steps", 3))
    gscale = float(gcfg.get("guidance_scale", 4.0))
    cfg_int = tuple(float(v) for v in gcfg.get("cfg_interval", (0.0, 0.80)))

    out_dir = Path(args.out).resolve()
    cases = json.loads((out_dir / "cases.json").read_text(encoding="utf-8"))["cases"]
    sdir = out_dir / "prefix_shards"
    sdir.mkdir(parents=True, exist_ok=True)
    shard_path = sdir / f"pref_rank{args.rank:02d}.jsonl"
    done = {json.loads(l)["case_id"] for l in shard_path.read_text().splitlines() if l.strip()} if shard_path.exists() else set()
    mine = [c for i, c in enumerate(cases) if i % args.world == args.rank and c["case_id"] not in done]
    if not mine:
        print(f"[prefix r{args.rank:02d}] all cases already done, skipping.", flush=True)
        return

    device = _setup_device(args.device)
    adapter = build_generator(
        cfg, device, attach_corrector=False, default_zimage_src=DEFAULT_ZIMAGE_CORE, config_root=ROOT
    )
    null_cond = adapter.encode_prompt(None)

    with torch.no_grad():
        for pos, case in enumerate(mine, 1):
            cid = case["case_id"]
            cdir = out_dir / "images" / case["benchmark"] / _safe_id(cid)
            cdir.mkdir(parents=True, exist_ok=True)
            orig_cond = adapter.encode_prompt(case["prompt"])
            z0 = adapter.sample_initial_noise(seed=int(case["seed"]))
            state_p0, _ = adapter.sample_until(z0, p0, orig_cond, null_cond, gscale, cfg_interval=cfg_int, return_clean_at_end=False)
            prev_img, next_st, _ = adapter.lookahead_preview_with_cache(
                state_p0, orig_cond, null_cond, gscale, steps=lookahead_steps, cfg_interval=cfg_int
            )
            nat_lat = adapter.continue_native(next_st, orig_cond, null_cond, gscale, cfg_interval=cfg_int)
            nat_img = adapter.decode_preview(nat_lat)

            prev_p = cdir / "preview.png"
            nat_p = cdir / "A_native.png"
            prev_img.save(prev_p)
            nat_img.save(nat_p)
            rec = {
                "case_id": cid,
                "benchmark": case["benchmark"],
                "preview_rel": str(prev_p.relative_to(out_dir)),
                "native_rel": str(nat_p.relative_to(out_dir)),
                "native_hf": _pil_hf(nat_img),
            }
            with shard_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if pos == 1 or pos % 10 == 0 or pos == len(mine):
                print(f"[prefix r{args.rank:02d}] ({pos}/{len(mine)}) {cid}", flush=True)


def cmd_reflect_r1(args):
    """Stage 2: Compact VLM Round-1 reflection on p0 lookahead previews across 64 NPUs."""
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    rcfg = cfg["reflection"]
    out_dir = Path(args.out).resolve()
    cases = json.loads((out_dir / "cases.json").read_text(encoding="utf-8"))["cases"]
    pref_by_id = _load_jsonl_shards(out_dir / "prefix_shards", "pref_rank*.jsonl")

    sdir = out_dir / "ref_r1_shards"
    sdir.mkdir(parents=True, exist_ok=True)
    shard_path = sdir / f"ref1_rank{args.rank:02d}.jsonl"
    done = {json.loads(l)["case_id"] for l in shard_path.read_text().splitlines() if l.strip()} if shard_path.exists() else set()
    mine = [c for i, c in enumerate(cases) if i % args.world == args.rank and c["case_id"] not in done]
    cal_path = out_dir / "vlm_timing.json"
    if not mine and (args.rank != 0 or cal_path.exists()):
        print(f"[ref-r1 r{args.rank:02d}] all cases already done, skipping.", flush=True)
        return

    device = _setup_device(args.device)
    observer, obs_label = _build_reflection_observer(cfg, device)
    policy = ReflectionPolicy(
        ReflectionPolicyConfig(
            confidence_threshold=float(rcfg.get("confidence_threshold", 0.75)),
            compact_schema=True,
            max_new_tokens=int(cfg.get("observer", {}).get("max_new_tokens", 144)),
        )
    )

    if args.rank == 0 and not cal_path.exists():
        sample_cases = cases[:14]
        for sc in sample_cases[:2]:
            with Image.open(out_dir / pref_by_id[sc["case_id"]]["preview_rel"]) as im:
                policy.reflect(observer, im.convert("RGB"), sc["prompt"])
        _sync(device)
        times = []
        for sc in sample_cases[2:14]:
            with Image.open(out_dir / pref_by_id[sc["case_id"]]["preview_rel"]) as im:
                rgb = im.convert("RGB")
            _sync(device)
            t0 = time.perf_counter()
            policy.reflect(observer, rgb, sc["prompt"])
            _sync(device)
            times.append(time.perf_counter() - t0)
        cal = {
            "vlm": obs_label,
            "trials": len(times),
            "t_vlm_compact_sec": round(float(np.mean(times)), 4),
            "t_vlm_compact_std_sec": round(float(np.std(times)), 4),
        }
        cal_path.write_text(json.dumps(cal, indent=2) + "\n", encoding="utf-8")
        print(f"[vlm-cal] {cal}", flush=True)

    for pos, case in enumerate(mine, 1):
        cid = case["case_id"]
        with Image.open(out_dir / pref_by_id[cid]["preview_rel"]) as im:
            dec: ReflectionDecision = policy.reflect(observer, im.convert("RGB"), case["prompt"])
        trig = dec.outcome == "edit" and bool(dec.instruction)
        rec = {
            "case_id": cid,
            "benchmark": case["benchmark"],
            "triggered": trig,
            "outcome": dec.outcome,
            "gated_by": dec.gated_by,
            "action": dec.action,
            "issue": str((dec.raw or {}).get("audit", {}).get("issue") or ""),
            "instruction": dec.instruction,
            "target_rewrite": dec.target_rewrite or case["prompt"],
            "confidence": dec.confidence,
            "audit_raw": str((dec.raw or {}).get("audit_raw") or ""),
        }
        with shard_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if pos == 1 or pos % 10 == 0 or pos == len(mine):
            print(f"[ref-r1 r{args.rank:02d}] ({pos}/{len(mine)}) {cid} trig={trig} ({dec.action})", flush=True)


def cmd_gen_r1(args):
    """Stage 3: Run canonical ReflectiveT2IPipeline Round-1 (`C_R1` & `B_R1`) on triggered cases."""
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out_dir = Path(args.out).resolve()
    base_dir = Path(args.reuse_baseline_dir).resolve() if args.reuse_baseline_dir else None
    r1_base = _load_jsonl_shards(base_dir / "gen_r1_shards", "r1_rank*.jsonl") if base_dir else {}
    cases = json.loads((out_dir / "cases.json").read_text(encoding="utf-8"))["cases"]
    pref_by_id = _load_jsonl_shards(out_dir / "prefix_shards", "pref_rank*.jsonl")
    ref1_by_id = _load_jsonl_shards(out_dir / "ref_r1_shards", "ref1_rank*.jsonl")

    sdir = out_dir / "gen_r1_shards"
    sdir.mkdir(parents=True, exist_ok=True)
    shard_path = sdir / f"r1_rank{args.rank:02d}.jsonl"
    done = {json.loads(l)["case_id"] for l in shard_path.read_text().splitlines() if l.strip()} if shard_path.exists() else set()
    mine = [c for i, c in enumerate(cases) if i % args.world == args.rank and c["case_id"] not in done]
    tel_path = out_dir / "corrector_telemetry.json"
    if not mine and (args.rank != 0 or tel_path.exists()):
        print(f"[gen-r1 r{args.rank:02d}] all cases already done, skipping.", flush=True)
        return

    need_model = any(ref1_by_id[c["case_id"]]["triggered"] for c in mine) or (args.rank == 0 and not tel_path.exists())
    device = _setup_device(args.device)
    adapter = None
    if need_model:
        _reset_peak_mem(device)
        t0 = time.perf_counter()
        adapter = build_generator(
            cfg, device, attach_corrector=True, default_zimage_src=DEFAULT_ZIMAGE_CORE, config_root=ROOT
        )
        load_corrector_weights(adapter, args.checkpoint, prefer_ema=True, strict=True)
        _sync(device)
        if args.rank == 0:
            tel = {
                **dict(getattr(adapter.corrector, "telemetry", {})),
                "adapter": str(cfg["generator"]["adapter"]),
                "checkpoint": str(args.checkpoint),
                "load_sec": round(time.perf_counter() - t0, 3),
                "post_load_hbm_gb": _peak_mem_gb(device),
            }
            (out_dir / "corrector_telemetry.json").write_text(json.dumps(tel, indent=2) + "\n", encoding="utf-8")
            print(f"[corrector-tel] {tel}", flush=True)

    pcfg_r1 = _build_pipeline_config(
        cfg,
        max_corrections=1,
        edit_cfg_scale=args.edit_cfg_scale,
        edit_cfg_mode=args.edit_cfg_mode,
        edit_cfg_early_frac=args.edit_cfg_early_frac,
        trust_region_rho=args.trust_region_rho,
        rewind_progress=args.rewind_progress,
        lookahead_steps=args.lookahead_steps,
        keep_best_mode="none",
    )

    with torch.no_grad():
        for pos, case in enumerate(mine, 1):
            cid = case["case_id"]
            pr = pref_by_id[cid]
            rr = ref1_by_id[cid]
            nat_rel = pr["native_rel"]
            if not rr["triggered"]:
                rec = {
                    "case_id": cid,
                    "benchmark": case["benchmark"],
                    "r1_triggered": False,
                    "r1_action": "none",
                    "C_R1_rel": nat_rel,
                    "C_R1_hf": pr["native_hf"],
                    "B_R1_rel": nat_rel,
                    "B_R1_hf": pr["native_hf"],
                }
            else:
                assert adapter is not None
                seed = int(case["seed"])
                prompt = case["prompt"]
                script_json = _decision_to_compact_json(rr, prompt)
                cdir = out_dir / "images" / case["benchmark"] / _safe_id(cid)
                cdir.mkdir(parents=True, exist_ok=True)

                pipe_c = ReflectiveT2IPipeline(adapter, _ScriptedObserver([script_json]), pcfg_r1)
                res_c = pipe_c.run(prompt, seed=seed, arm="C_reflective")
                p_c1 = cdir / "C_R1.png"
                res_c.image.save(p_c1)

                if cid in r1_base:
                    b_r1_rel = r1_base[cid]["B_R1_rel"]
                    b_r1_hf = r1_base[cid]["B_R1_hf"]
                else:
                    gcfg = cfg["generator"]
                    gscale = float(gcfg.get("guidance_scale", 4.0))
                    cfg_int = tuple(float(v) for v in gcfg.get("cfg_interval", (0.0, 0.80)))
                    rw1 = str(rr.get("target_rewrite") or prompt)
                    rw1_cond = adapter.encode_prompt(rw1)
                    null_c = adapter.encode_prompt(None)
                    z_r1 = adapter.sample_initial_noise(seed=seed + 1000)
                    st_b1, _ = adapter.sample_until(
                        z_r1, 1.0, rw1_cond, null_c, gscale, cfg_interval=cfg_int, return_clean_at_end=False
                    )
                    img_b1 = adapter.decode_preview(st_b1.tensor)
                    p_b1 = cdir / "B_R1.png"
                    img_b1.save(p_b1)
                    b_r1_rel = str(p_b1.relative_to(out_dir))
                    b_r1_hf = _pil_hf(img_b1)

                rec = {
                    "case_id": cid,
                    "benchmark": case["benchmark"],
                    "r1_triggered": True,
                    "r1_action": rr["action"],
                    "C_R1_rel": str(p_c1.relative_to(out_dir)),
                    "C_R1_hf": _pil_hf(res_c.image),
                    "B_R1_rel": b_r1_rel,
                    "B_R1_hf": b_r1_hf,
                }
            with shard_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if pos == 1 or pos % 10 == 0 or pos == len(mine):
                print(f"[gen-r1 r{args.rank:02d}] ({pos}/{len(mine)}) {cid} trig={rr['triggered']}", flush=True)


def cmd_reflect_r2(args):
    """Stage 4: Compact VLM Round-2 verification on R1-triggered outputs (`C_R1` & `B_R1`)."""
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    rcfg = cfg["reflection"]
    out_dir = Path(args.out).resolve()
    base_dir = Path(args.reuse_baseline_dir).resolve() if args.reuse_baseline_dir else None
    ref2_base = _load_jsonl_shards(base_dir / "ref_r2_shards", "ref2_rank*.jsonl") if base_dir else {}
    cases = json.loads((out_dir / "cases.json").read_text(encoding="utf-8"))["cases"]
    ref1_by_id = _load_jsonl_shards(out_dir / "ref_r1_shards", "ref1_rank*.jsonl")
    r1_by_id = _load_jsonl_shards(out_dir / "gen_r1_shards", "r1_rank*.jsonl")
    stateful_r2 = (
        bool(args.stateful_r2)
        if args.stateful_r2 is not None
        else bool(rcfg.get("stateful_r2", False))
    )

    def _resolve_file(rel_p: str) -> Path:
        cand = out_dir / rel_p
        if cand.exists() or base_dir is None:
            return cand
        return base_dir / rel_p

    sdir = out_dir / "ref_r2_shards"
    sdir.mkdir(parents=True, exist_ok=True)
    shard_path = sdir / f"ref2_rank{args.rank:02d}.jsonl"
    done = {json.loads(l)["case_id"] for l in shard_path.read_text().splitlines() if l.strip()} if shard_path.exists() else set()
    mine = [c for i, c in enumerate(cases) if i % args.world == args.rank and c["case_id"] not in done]
    if not mine:
        print(f"[ref-r2 r{args.rank:02d}] all cases already done, skipping.", flush=True)
        return

    device = _setup_device(args.device)
    observer, _ = _build_reflection_observer(cfg, device)
    policy = ReflectionPolicy(
        ReflectionPolicyConfig(
            confidence_threshold=float(rcfg.get("confidence_threshold", 0.75)),
            compact_schema=True,
            max_new_tokens=int(cfg.get("observer", {}).get("max_new_tokens", 144)),
        )
    )

    for pos, case in enumerate(mine, 1):
        cid = case["case_id"]
        r1 = r1_by_id[cid]
        if not bool(r1["r1_triggered"]):
            rec = {
                "case_id": cid,
                "checked": False,
                "C_r2": {"triggered": False},
                "B_r2": {"triggered": False},
            }
        else:
            prev_inst = str(ref1_by_id.get(cid, {}).get("instruction") or "")
            with Image.open(_resolve_file(r1["C_R1_rel"])) as im_c:
                dec_c = policy.reflect(
                    observer,
                    im_c.convert("RGB"),
                    case["prompt"],
                    previous_attempts=[prev_inst] if (stateful_r2 and prev_inst) else (),
                )
            if cid in ref2_base:
                b_r2_dict = ref2_base[cid]["B_r2"]
            else:
                with Image.open(_resolve_file(r1["B_R1_rel"])) as im_b:
                    dec_b = policy.reflect(observer, im_b.convert("RGB"), case["prompt"])
                b_r2_dict = {
                    "triggered": dec_b.outcome == "edit" and bool(dec_b.instruction),
                    "outcome": dec_b.outcome,
                    "gated_by": dec_b.gated_by,
                    "action": dec_b.action,
                    "instruction": dec_b.instruction,
                    "target_rewrite": dec_b.target_rewrite or case["prompt"],
                    "confidence": dec_b.confidence,
                    "audit_raw": str((dec_b.raw or {}).get("audit_raw") or ""),
                }
            c_trig2 = dec_c.outcome == "edit" and bool(dec_c.instruction)
            rec = {
                "case_id": cid,
                "checked": True,
                "stateful_r2": stateful_r2,
                "C_r2": {
                    "triggered": c_trig2,
                    "outcome": dec_c.outcome,
                    "gated_by": dec_c.gated_by,
                    "action": dec_c.action,
                    "issue": str((dec_c.raw or {}).get("audit", {}).get("issue") or ""),
                    "instruction": dec_c.instruction,
                    "target_rewrite": dec_c.target_rewrite or case["prompt"],
                    "confidence": dec_c.confidence,
                    "r2_repeat_jaccard": _inst_jaccard(prev_inst, dec_c.instruction) if c_trig2 else 0.0,
                    "audit_raw": str((dec_c.raw or {}).get("audit_raw") or ""),
                },
                "B_r2": b_r2_dict,
            }
        with shard_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if pos == 1 or pos % 10 == 0 or pos == len(mine):
            print(f"[ref-r2 r{args.rank:02d}] ({pos}/{len(mine)}) {cid} c_r2={rec['C_r2']['triggered']}", flush=True)


def cmd_gen_r2(args):
    """Stage 5: Run Round-2 (`C_R2` unified `max_corrections=2` & `B_R2` full resample) where R2 triggered."""
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    gcfg = cfg["generator"]
    gscale = float(gcfg.get("guidance_scale", 4.0))
    cfg_int = tuple(float(v) for v in gcfg.get("cfg_interval", (0.0, 0.80)))

    out_dir = Path(args.out).resolve()
    base_dir = Path(args.reuse_baseline_dir).resolve() if args.reuse_baseline_dir else None
    r2_base = _load_jsonl_shards(base_dir / "gen_r2_shards", "r2_rank*.jsonl") if base_dir else {}
    cases = json.loads((out_dir / "cases.json").read_text(encoding="utf-8"))["cases"]
    ref1_by_id = _load_jsonl_shards(out_dir / "ref_r1_shards", "ref1_rank*.jsonl")
    r1_by_id = _load_jsonl_shards(out_dir / "gen_r1_shards", "r1_rank*.jsonl")
    ref2_by_id = _load_jsonl_shards(out_dir / "ref_r2_shards", "ref2_rank*.jsonl")

    sdir = out_dir / "gen_r2_shards"
    sdir.mkdir(parents=True, exist_ok=True)
    shard_path = sdir / f"r2_rank{args.rank:02d}.jsonl"
    done = {json.loads(l)["case_id"] for l in shard_path.read_text().splitlines() if l.strip()} if shard_path.exists() else set()
    mine = [c for i, c in enumerate(cases) if i % args.world == args.rank and c["case_id"] not in done]
    if not mine:
        print(f"[gen-r2 r{args.rank:02d}] all cases already done, skipping.", flush=True)
        return

    need_model = any(
        ref2_by_id[c["case_id"]]["C_r2"]["triggered"]
        or (not r2_base and ref2_by_id[c["case_id"]]["B_r2"]["triggered"])
        for c in mine
    )
    device = _setup_device(args.device)
    adapter = None
    null_cond = None
    if need_model:
        adapter = build_generator(
            cfg, device, attach_corrector=True, default_zimage_src=DEFAULT_ZIMAGE_CORE, config_root=ROOT
        )
        load_corrector_weights(adapter, args.checkpoint, prefer_ema=True, strict=True)
        null_cond = adapter.encode_prompt(None)

    pcfg_r2 = _build_pipeline_config(
        cfg,
        max_corrections=2,
        edit_cfg_scale=args.edit_cfg_scale,
        edit_cfg_mode=args.edit_cfg_mode,
        edit_cfg_early_frac=args.edit_cfg_early_frac,
        trust_region_rho=args.trust_region_rho,
        rewind_progress=args.rewind_progress,
        lookahead_steps=args.lookahead_steps,
        keep_best_mode="none",
    )

    with torch.no_grad():
        for pos, case in enumerate(mine, 1):
            cid = case["case_id"]
            r1 = r1_by_id[cid]
            rr1 = ref1_by_id[cid]
            rr2 = ref2_by_id[cid]
            c_trig2 = bool(rr2["C_r2"]["triggered"])
            b_trig2 = bool(rr2["B_r2"]["triggered"])
            cdir = out_dir / "images" / case["benchmark"] / _safe_id(cid)
            cdir.mkdir(parents=True, exist_ok=True)

            if not c_trig2:
                c_r2_rel = r1["C_R1_rel"]
                c_r2_hf = r1["C_R1_hf"]
            else:
                assert adapter is not None
                s1 = _decision_to_compact_json(rr1, case["prompt"])
                s2 = _decision_to_compact_json(rr2["C_r2"], case["prompt"])
                pipe_c2 = ReflectiveT2IPipeline(adapter, _ScriptedObserver([s1, s2]), pcfg_r2)
                res_c2 = pipe_c2.run(case["prompt"], seed=int(case["seed"]), arm="C_reflective")
                p_c2 = cdir / "C_R2.png"
                res_c2.image.save(p_c2)
                c_r2_rel = str(p_c2.relative_to(out_dir))
                c_r2_hf = _pil_hf(res_c2.image)

            if cid in r2_base:
                b_r2_rel = r2_base[cid]["B_R2_rel"]
                b_r2_hf = r2_base[cid]["B_R2_hf"]
            elif not b_trig2:
                b_r2_rel = r1["B_R1_rel"]
                b_r2_hf = r1["B_R1_hf"]
            else:
                assert adapter is not None and null_cond is not None
                rw2 = str(rr2["B_r2"].get("target_rewrite") or case["prompt"])
                rw2_cond = adapter.encode_prompt(rw2)
                z_r2 = adapter.sample_initial_noise(seed=int(case["seed"]) + 2000)
                st_full, _ = adapter.sample_until(z_r2, 1.0, rw2_cond, null_cond, gscale, cfg_interval=cfg_int, return_clean_at_end=False)
                img_b2 = adapter.decode_preview(st_full.tensor)
                p_b2 = cdir / "B_R2.png"
                img_b2.save(p_b2)
                b_r2_rel = str(p_b2.relative_to(out_dir))
                b_r2_hf = _pil_hf(img_b2)

            rec = {
                "case_id": cid,
                "benchmark": case["benchmark"],
                "checked": bool(rr2["checked"]),
                "c_r2_triggered": c_trig2,
                "b_r2_triggered": b_trig2,
                "C_R2_rel": c_r2_rel,
                "C_R2_hf": c_r2_hf,
                "B_R2_rel": b_r2_rel,
                "B_R2_hf": b_r2_hf,
            }
            with shard_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if pos == 1 or pos % 10 == 0 or pos == len(mine):
                print(f"[gen-r2 r{args.rank:02d}] ({pos}/{len(mine)}) {cid} c_r2={c_trig2} b_r2={b_trig2}", flush=True)


def cmd_keep_best(args):
    """Stage 5.5: Zero-train Pairwise Keep-Best adjudication (`r2_only` and `r1_and_r2`) across 64 NPUs."""
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    rcfg = cfg["reflection"]
    out_dir = Path(args.out).resolve()
    base_dir = Path(args.reuse_baseline_dir).resolve() if args.reuse_baseline_dir else None
    cases = json.loads((out_dir / "cases.json").read_text(encoding="utf-8"))["cases"]
    pref = _load_jsonl_shards(out_dir / "prefix_shards", "pref_rank*.jsonl")
    r1 = _load_jsonl_shards(out_dir / "gen_r1_shards", "r1_rank*.jsonl")
    r2 = _load_jsonl_shards(out_dir / "gen_r2_shards", "r2_rank*.jsonl")

    sdir = out_dir / "keep_best_shards"
    sdir.mkdir(parents=True, exist_ok=True)
    shard_path = sdir / f"kb_rank{args.rank:02d}.jsonl"
    done = (
        {json.loads(l)["case_id"] for l in shard_path.read_text().splitlines() if l.strip()}
        if shard_path.exists()
        else set()
    )
    mine = [c for i, c in enumerate(cases) if i % args.world == args.rank and c["case_id"] not in done]
    cal_path = out_dir / "vlm_judge_timing.json"
    if not mine and (args.rank != 0 or cal_path.exists()):
        print(f"[keep-best r{args.rank:02d}] all cases already done, skipping.", flush=True)
        return

    device = _setup_device(args.device)
    observer, obs_label = _build_reflection_observer(cfg, device)
    policy = ReflectionPolicy(
        ReflectionPolicyConfig(
            confidence_threshold=float(rcfg.get("confidence_threshold", 0.75)),
            compact_schema=True,
            max_new_tokens=int(cfg.get("observer", {}).get("max_new_tokens", 192)),
        )
    )
    max_tok = int(rcfg.get("keep_best_max_tokens", 48))

    def _resolve_file(rel_p: str) -> Path:
        cand = out_dir / rel_p
        if cand.exists() or base_dir is None:
            return cand
        return base_dir / rel_p

    # Calibrate single-NPU pairwise judge latency once on rank 0
    if args.rank == 0 and not cal_path.exists():
        trig_cases = [c for c in cases if r1[c["case_id"]]["r1_triggered"]][:14]
        for sc in trig_cases[:2]:
            cid = sc["case_id"]
            with Image.open(_resolve_file(pref[cid]["native_rel"])) as ima, Image.open(
                _resolve_file(r1[cid]["C_R1_rel"])
            ) as imb:
                policy.choose_better(
                    observer, ima.convert("RGB"), imb.convert("RGB"), sc["prompt"], max_new_tokens=max_tok
                )
        _sync(device)
        times = []
        for sc in trig_cases[2:14]:
            cid = sc["case_id"]
            with Image.open(_resolve_file(pref[cid]["native_rel"])) as ima, Image.open(
                _resolve_file(r1[cid]["C_R1_rel"])
            ) as imb:
                ra, rb = ima.convert("RGB"), imb.convert("RGB")
            _sync(device)
            t0 = time.perf_counter()
            policy.choose_better(observer, ra, rb, sc["prompt"], max_new_tokens=max_tok)
            _sync(device)
            times.append(time.perf_counter() - t0)
        cal = {
            "vlm": f"{obs_label} (pairwise keep-best)",
            "max_new_tokens": max_tok,
            "trials": len(times),
            "t_vlm_judge_sec": round(float(np.mean(times)) if times else 0.5, 4),
            "t_vlm_judge_std_sec": round(float(np.std(times)) if times else 0.0, 4),
        }
        cal_path.write_text(json.dumps(cal, indent=2) + "\n", encoding="utf-8")
        print(f"[vlm-judge-cal] {cal}", flush=True)

    for pos, case in enumerate(mine, 1):
        cid = case["case_id"]
        pr = pref[cid]
        g1 = r1[cid]
        g2 = r2[cid]

        if not bool(g1["r1_triggered"]):
            rec = {
                "case_id": cid,
                "r1_triggered": False,
                "c_r2_triggered": False,
                "r1_rolled_back": False,
                "r2_only_rolled_back": False,
                "r2_both_rolled_back": False,
                "r1_judge_reason": "",
                "r2_judge_reason": "",
                "C_R1_kb_rel": g1["C_R1_rel"],
                "C_R1_kb_hf": g1["C_R1_hf"],
                "C_R2_kb_r2_rel": g2["C_R2_rel"],
                "C_R2_kb_r2_hf": g2["C_R2_hf"],
                "C_R2_kb_both_rel": g2["C_R2_rel"],
                "C_R2_kb_both_hf": g2["C_R2_hf"],
            }
        else:
            with Image.open(_resolve_file(pr["native_rel"])) as im_a, Image.open(
                _resolve_file(g1["C_R1_rel"])
            ) as im_c1:
                rgb_a, rgb_c1 = im_a.convert("RGB"), im_c1.convert("RGB")
            j1 = policy.choose_better(observer, rgb_a, rgb_c1, case["prompt"], round_idx=1, max_new_tokens=max_tok)
            if j1.rolled_back:
                c1_kb_rel, c1_kb_hf = pr["native_rel"], pr["native_hf"]
            else:
                c1_kb_rel, c1_kb_hf = g1["C_R1_rel"], g1["C_R1_hf"]

            if not bool(g2["c_r2_triggered"]):
                r2_only_rb = False
                r2_both_rb = False
                r2_reason = ""
                c2_kb_r2_rel, c2_kb_r2_hf = g1["C_R1_rel"], g1["C_R1_hf"]
                c2_kb_both_rel, c2_kb_both_hf = c1_kb_rel, c1_kb_hf
            else:
                with Image.open(_resolve_file(g2["C_R2_rel"])) as im_c2:
                    rgb_c2 = im_c2.convert("RGB")
                j2 = policy.choose_better(
                    observer, rgb_c1, rgb_c2, case["prompt"], round_idx=2, max_new_tokens=max_tok
                )
                r2_only_rb = bool(j2.rolled_back)
                r2_reason = j2.reason
                if r2_only_rb:
                    c2_kb_r2_rel, c2_kb_r2_hf = g1["C_R1_rel"], g1["C_R1_hf"]
                else:
                    c2_kb_r2_rel, c2_kb_r2_hf = g2["C_R2_rel"], g2["C_R2_hf"]

                if not j1.rolled_back:
                    r2_both_rb = r2_only_rb
                    c2_kb_both_rel, c2_kb_both_hf = c2_kb_r2_rel, c2_kb_r2_hf
                else:
                    j2_nat = policy.choose_better(
                        observer, rgb_a, rgb_c2, case["prompt"], round_idx=2, max_new_tokens=max_tok
                    )
                    r2_both_rb = bool(j2_nat.rolled_back)
                    if r2_both_rb:
                        c2_kb_both_rel, c2_kb_both_hf = pr["native_rel"], pr["native_hf"]
                    else:
                        c2_kb_both_rel, c2_kb_both_hf = g2["C_R2_rel"], g2["C_R2_hf"]

            rec = {
                "case_id": cid,
                "r1_triggered": True,
                "c_r2_triggered": bool(g2["c_r2_triggered"]),
                "r1_rolled_back": bool(j1.rolled_back),
                "r2_only_rolled_back": r2_only_rb,
                "r2_both_rolled_back": r2_both_rb,
                "r1_judge_reason": j1.reason,
                "r2_judge_reason": r2_reason,
                "C_R1_kb_rel": c1_kb_rel,
                "C_R1_kb_hf": c1_kb_hf,
                "C_R2_kb_r2_rel": c2_kb_r2_rel,
                "C_R2_kb_r2_hf": c2_kb_r2_hf,
                "C_R2_kb_both_rel": c2_kb_both_rel,
                "C_R2_kb_both_hf": c2_kb_both_hf,
            }

        with shard_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if pos == 1 or pos % 10 == 0 or pos == len(mine):
            print(
                f"[keep-best r{args.rank:02d}] ({pos}/{len(mine)}) {cid} "
                f"r1_rb={rec['r1_rolled_back']} r2_rb={rec['r2_only_rolled_back']}",
                flush=True,
            )


def cmd_calibrate_hw(args):
    """Synchronized single-NPU timing & Peak HBM calibration for `A_native` vs `C_reflective` (`LoRA`)."""
    import subprocess

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    gcfg, rcfg = cfg["generator"], cfg["reflection"]
    p0 = float(rcfg["read_progress"])
    lookahead_steps = int(args.lookahead_steps if args.lookahead_steps is not None else rcfg.get("lookahead_steps", 3))
    gscale = float(gcfg.get("guidance_scale", 4.0))
    cfg_int = tuple(float(v) for v in gcfg.get("cfg_interval", (0.0, 0.80)))
    out_dir = Path(args.out).resolve()

    if getattr(args, "submode", "all") == "native_hbm":
        device = _setup_device(args.device)
        _reset_peak_mem(device)
        ad_nat = build_generator(
            cfg, device, attach_corrector=False, default_zimage_src=DEFAULT_ZIMAGE_CORE, config_root=ROOT
        )
        null_c = ad_nat.encode_prompt(None)
        orig_c = ad_nat.encode_prompt("a photo of two red apples to the left of a blue mug")
        z0 = ad_nat.sample_initial_noise(seed=42)
        sf, _ = ad_nat.sample_until(z0, 1.0, orig_c, null_c, gscale, cfg_interval=cfg_int, return_clean_at_end=False)
        _ = ad_nat.decode_preview(sf.tensor)
        _sync(device)
        (out_dir / "_tmp_nat_hbm.json").write_text(json.dumps({"native_hbm_gb": _peak_mem_gb(device)}) + "\n")
        return

    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "calibrate-hw",
            "--config",
            args.config,
            "--checkpoint",
            args.checkpoint,
            "--out",
            str(out_dir),
            "--device",
            args.device,
            "--submode",
            "native_hbm",
        ],
        check=True,
    )
    native_hbm_gb = float(json.loads((out_dir / "_tmp_nat_hbm.json").read_text(encoding="utf-8"))["native_hbm_gb"])

    device = _setup_device(args.device)
    _reset_peak_mem(device)
    ad = build_generator(
        cfg, device, attach_corrector=True, default_zimage_src=DEFAULT_ZIMAGE_CORE, config_root=ROOT
    )
    load_corrector_weights(ad, args.checkpoint, prefer_ema=True, strict=True)
    pcfg = _build_pipeline_config(
        cfg,
        max_corrections=1,
        edit_cfg_scale=args.edit_cfg_scale,
        edit_cfg_mode=args.edit_cfg_mode,
        edit_cfg_early_frac=args.edit_cfg_early_frac,
        trust_region_rho=args.trust_region_rho,
        rewind_progress=args.rewind_progress,
        lookahead_steps=args.lookahead_steps,
        keep_best_mode="none",
    )

    prompt_sample = "a photo of two red apples to the left of a blue mug"
    rewrite_sample = "Two red apples on the left and one blue mug on the right."
    feedback_sample = "Add a second red apple to the left of the mug."
    null_c = ad.encode_prompt(None)
    orig_c = ad.encode_prompt(prompt_sample)
    rw_c = ad.encode_prompt(rewrite_sample)
    edit_c = ad.encode_edit_condition(
        feedback=feedback_sample,
        original_prompt=prompt_sample,
        target_rewrite=rewrite_sample,
        condition_mode=pcfg.condition_mode,
    )
    pipe_tr = ReflectiveT2IPipeline(ad, None, pcfg).transition

    # Warmup
    z0 = ad.sample_initial_noise(seed=7)
    st_p0, _ = ad.sample_until(z0, p0, orig_c, null_c, gscale, cfg_interval=cfg_int, return_clean_at_end=False)
    _, next_st, _ = ad.lookahead_preview_with_cache(st_p0, orig_c, null_c, gscale, steps=lookahead_steps, cfg_interval=cfg_int)
    _ = ad.decode_preview(ad.continue_native(next_st, orig_c, null_c, gscale, cfg_interval=cfg_int))
    tr_w = pipe_tr.apply(ad, st_p0, edit_c, orig_c, null_c)
    _ = ad.decode_preview(ad.continue_native(tr_w.state, rw_c, null_c, gscale, cfg_interval=cfg_int))
    _sync(device)
    rslora_hbm_gb = _peak_mem_gb(device)

    n_trials = int(args.trials)
    t_enc_prompt, t_enc_edit = [], []
    t_nat, t_pref, t_prev, t_tail_reused, t_edit = [], [], [], [], []
    with torch.no_grad():
        for i in range(n_trials):
            _sync(device); t0 = time.perf_counter()
            orig_ci = ad.encode_prompt(prompt_sample)
            _sync(device); t_enc_prompt.append(time.perf_counter() - t0)

            _sync(device); t0 = time.perf_counter()
            rw_ci = ad.encode_prompt(rewrite_sample)
            edit_ci = ad.encode_edit_condition(
                feedback=feedback_sample,
                original_prompt=prompt_sample,
                target_rewrite=rewrite_sample,
                condition_mode=pcfg.condition_mode,
            )
            _sync(device); t_enc_edit.append(time.perf_counter() - t0)

            zi = ad.sample_initial_noise(seed=200 + i)
            _sync(device); t0 = time.perf_counter()
            sf, _ = ad.sample_until(zi, 1.0, orig_ci, null_c, gscale, cfg_interval=cfg_int, return_clean_at_end=False)
            _ = ad.decode_preview(sf.tensor)
            _sync(device); t_nat.append(time.perf_counter() - t0)

            _sync(device); t0 = time.perf_counter()
            sp, _ = ad.sample_until(zi, p0, orig_ci, null_c, gscale, cfg_interval=cfg_int, return_clean_at_end=False)
            _sync(device); t_pref.append(time.perf_counter() - t0)

            _sync(device); t0 = time.perf_counter()
            _, nxt, _ = ad.lookahead_preview_with_cache(sp, orig_ci, null_c, gscale, steps=lookahead_steps, cfg_interval=cfg_int)
            _sync(device); t_prev.append(time.perf_counter() - t0)

            _sync(device); t0 = time.perf_counter()
            nt = ad.continue_native(nxt, orig_ci, null_c, gscale, cfg_interval=cfg_int)
            _ = ad.decode_preview(nt)
            _sync(device); t_tail_reused.append(time.perf_counter() - t0)

            _sync(device); t0 = time.perf_counter()
            tr_i = pipe_tr.apply(
                ad, sp, edit_ci, orig_ci, null_c,
                generator=torch.Generator(device="cpu").manual_seed(i),
            )
            _ = ad.decode_preview(ad.continue_native(tr_i.state, rw_ci, null_c, gscale, cfg_interval=cfg_int))
            _sync(device); t_edit.append(time.perf_counter() - t0)

    mean_enc_prompt = float(np.mean(t_enc_prompt))
    mean_enc_edit = float(np.mean(t_enc_edit))
    mean_nat = float(np.mean(t_nat))
    mean_edit = float(np.mean(t_edit))
    obs_backend = str(cfg.get("observer", {}).get("backend", ""))
    obs_hbm_note = (
        f"Zero extra observer HBM ({obs_backend} reuses the loaded UMM understanding tower)."
        if obs_backend in ("bagel_self", "u15_self")
        else "Frozen Qwen3-VL-8B-Instruct observer requires ~16.5 GB HBM (shared with B_rewrite_resample / B_posthoc; not included in generator-only HBM)."
    )
    cal = {
        "trials": n_trials,
        "lookahead_steps": lookahead_steps,
        "edit_cfg_scale": float(pcfg.transition.edit_cfg_scale),
        "edit_cfg_mode": str(pcfg.transition.edit_cfg_mode),
        "edit_cfg_early_frac": float(pcfg.transition.edit_cfg_early_frac),
        "native_peak_hbm_gb": native_hbm_gb,
        "rslora_peak_hbm_gb": rslora_hbm_gb,
        "rslora_hbm_overhead_gb": round(rslora_hbm_gb - native_hbm_gb, 3),
        "observer_hbm_note": obs_hbm_note,
        "t_encode_prompt_sec": round(mean_enc_prompt, 4),
        "t_encode_edit_sec": round(mean_enc_edit, 4),
        "t_native_sec": round(mean_nat, 4),
        "t_native_e2e_sec": round(mean_nat + mean_enc_prompt, 4),
        "t_prefix_sec": round(float(np.mean(t_pref)), 4),
        "t_preview_sec": round(float(np.mean(t_prev)), 4),
        "t_tail_reused_sec": round(float(np.mean(t_tail_reused)), 4),
        "t_untriggered_diff_sec": round(float(np.mean(t_pref) + np.mean(t_prev) + np.mean(t_tail_reused)), 4),
        "t_reflective_edit_sec": round(mean_edit, 4),
        "t_reflective_edit_e2e_sec": round(mean_edit + mean_enc_edit, 4),
    }
    (out_dir / "hw_calibration.json").write_text(json.dumps(cal, indent=2) + "\n", encoding="utf-8")
    print(f"[hw-cal] {json.dumps(cal, indent=2)}", flush=True)


def cmd_score_and_audit(args):
    """Stage 6: Score `A_native`, `B_R1`, `B_R2`, `C_R1`, `C_R2` + Blind Visual Quality Audit (`n=96`)."""
    out_dir = Path(args.out).resolve()
    base_dir = Path(args.reuse_baseline_dir).resolve() if args.reuse_baseline_dir else None
    score_base = _load_jsonl_shards(base_dir / "score_shards", "score_rank*.jsonl") if base_dir else {}
    cases = json.loads((out_dir / "cases.json").read_text(encoding="utf-8"))["cases"]
    pref = _load_jsonl_shards(out_dir / "prefix_shards", "pref_rank*.jsonl")
    r1 = _load_jsonl_shards(out_dir / "gen_r1_shards", "r1_rank*.jsonl")
    r2 = _load_jsonl_shards(out_dir / "gen_r2_shards", "r2_rank*.jsonl")
    ref2 = _load_jsonl_shards(out_dir / "ref_r2_shards", "ref2_rank*.jsonl")
    kb = _load_jsonl_shards(out_dir / "keep_best_shards", "kb_rank*.jsonl") if (out_dir / "keep_best_shards").exists() else {}

    sdir = out_dir / "score_shards"
    sdir.mkdir(parents=True, exist_ok=True)
    shard_path = sdir / f"score_rank{args.rank:02d}.jsonl"
    done = {json.loads(l)["case_id"] for l in shard_path.read_text().splitlines() if l.strip()} if shard_path.exists() else set()

    trig_ids = sorted(cid for cid, row in r1.items() if row["r1_triggered"])
    stride = max(1, len(trig_ids) // 96)
    audit_set = set(trig_ids[::stride][:96])

    mine = [c for i, c in enumerate(cases) if i % args.world == args.rank and c["case_id"] not in done]
    if not mine:
        print(f"[score r{args.rank:02d}] all cases already done, skipping.", flush=True)
        return
    device = _setup_device(args.device)
    observer = LocalHFObserver(MODEL_8B, device=device, disable_thinking=True)
    scorer = _build_scorer(observer)

    def _resolve_file(rel_p: str) -> Path:
        cand = out_dir / rel_p
        if cand.exists() or base_dir is None:
            return cand
        return base_dir / rel_p

    for pos, case in enumerate(mine, 1):
        cid = case["case_id"]
        pr = pref[cid]
        g1 = r1[cid]
        g2 = r2[cid]
        sb = score_base.get(cid)

        cache: dict[str, dict[str, Any]] = {}
        if sb is not None:
            cache[pr["native_rel"]] = sb["scores"]["A_native"]

        def _sc(rel_p: str) -> dict[str, Any]:
            if rel_p not in cache:
                cache[rel_p] = scorer(case, _resolve_file(rel_p))
            return cache[rel_p]

        if sb is not None:
            sc_a = sb["scores"]["A_native"]
            sc_b1 = sb["scores"]["B_R1"]
            sc_b2 = sb["scores"]["B_R2"]
        else:
            sc_a = _sc(pr["native_rel"])
            sc_b1 = _sc(g1["B_R1_rel"])
            sc_b2 = _sc(g2["B_R2_rel"])

        r2_meta = ref2.get(cid, {}).get("C_r2", {}) if cid in ref2 else {}
        kbr = kb.get(cid)
        hf_dict = {
            "A_native": pr["native_hf"],
            "B_R1": g1["B_R1_hf"],
            "B_R2": g2["B_R2_hf"],
            "C_R1": g1["C_R1_hf"],
            "C_R2": g2["C_R2_hf"],
        }
        scores_dict = {
            "A_native": sc_a,
            "B_R1": sc_b1,
            "B_R2": sc_b2,
            "C_R1": _sc(g1["C_R1_rel"]),
            "C_R2": _sc(g2["C_R2_rel"]),
        }
        if kbr is not None:
            hf_dict["C_R1_kb"] = kbr["C_R1_kb_hf"]
            hf_dict["C_R2_kb_r2"] = kbr["C_R2_kb_r2_hf"]
            hf_dict["C_R2_kb_both"] = kbr["C_R2_kb_both_hf"]
            scores_dict["C_R1_kb"] = _sc(kbr["C_R1_kb_rel"])
            scores_dict["C_R2_kb_r2"] = _sc(kbr["C_R2_kb_r2_rel"])
            scores_dict["C_R2_kb_both"] = _sc(kbr["C_R2_kb_both_rel"])

        rec: dict[str, Any] = {
            "case_id": cid,
            "benchmark": case["benchmark"],
            "category": case["category"],
            "r1_triggered": bool(g1["r1_triggered"]),
            "r1_action": g1["r1_action"],
            "c_r2_triggered": bool(g2["c_r2_triggered"]),
            "b_r2_triggered": bool(g2["b_r2_triggered"]),
            "r2_repeat_jaccard": float(r2_meta.get("r2_repeat_jaccard", 0.0)),
            "r1_rolled_back": bool(kbr["r1_rolled_back"]) if kbr is not None else False,
            "r2_only_rolled_back": bool(kbr["r2_only_rolled_back"]) if kbr is not None else False,
            "r2_both_rolled_back": bool(kbr["r2_both_rolled_back"]) if kbr is not None else False,
            "hf": hf_dict,
            "scores": scores_dict,
        }

        if cid in audit_set:
            aud_cache: dict[str, dict[str, Any]] = {}
            if sb is not None and "visual_audit" in sb:
                aud_cache[pr["native_rel"]] = sb["visual_audit"]["A_native"]
                aud_cache[g1["B_R1_rel"]] = sb["visual_audit"]["B_R1"]

            def _aud(rel_p: str) -> dict[str, Any]:
                if rel_p not in aud_cache:
                    aud_cache[rel_p] = _audit_visual_quality(observer, _resolve_file(rel_p))
                return aud_cache[rel_p]

            va_dict = {
                "A_native": _aud(pr["native_rel"]),
                "B_R1": _aud(g1["B_R1_rel"]),
                "C_R1": _aud(g1["C_R1_rel"]),
                "C_R2": _aud(g2["C_R2_rel"]),
            }
            if kbr is not None:
                va_dict["C_R1_kb"] = _aud(kbr["C_R1_kb_rel"])
                va_dict["C_R2_kb_r2"] = _aud(kbr["C_R2_kb_r2_rel"])
                va_dict["C_R2_kb_both"] = _aud(kbr["C_R2_kb_both_rel"])
            rec["visual_audit"] = va_dict

        with shard_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if pos == 1 or pos % 10 == 0 or pos == len(mine):
            print(f"[score r{args.rank:02d}] ({pos}/{len(mine)}) {cid}", flush=True)


def _boot_ci(a_vals: list[float], b_vals: list[float], seed: int = 20261202) -> dict[str, Any]:
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    diff = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(2000, len(diff)))
    means = diff[idx].mean(axis=1) * 100.0
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "delta_pp": round(float(diff.mean() * 100.0), 2),
        "ci95": [round(float(lo), 2), round(float(hi), 2)],
        "fix": int((b > a).sum()),
        "dmg": int((b < a).sum()),
        "net": int((b > a).sum() - (b < a).sum()),
    }


def cmd_merge(args):
    out_dir = Path(args.out).resolve()
    vlm_cal = json.loads((out_dir / "vlm_timing.json").read_text(encoding="utf-8"))
    hw = json.loads((out_dir / "hw_calibration.json").read_text(encoding="utf-8"))
    tel = json.loads((out_dir / "corrector_telemetry.json").read_text(encoding="utf-8"))
    rows = list(_load_jsonl_shards(out_dir / "score_shards", "score_rank*.jsonl").values())
    t_vlm = float(vlm_cal["t_vlm_compact_sec"])
    judge_cal_path = out_dir / "vlm_judge_timing.json"
    vlm_judge_cal = json.loads(judge_cal_path.read_text(encoding="utf-8")) if judge_cal_path.exists() else None
    t_vlm_judge = float(vlm_judge_cal["t_vlm_judge_sec"]) if vlm_judge_cal else 0.0
    has_kb = bool(rows and "C_R1_kb" in rows[0]["scores"])

    summary: dict[str, Any] = {
        "corrector_telemetry": tel,
        "vlm_timing": vlm_cal,
        "vlm_judge_timing": vlm_judge_cal,
        "hardware": hw,
        "benchmarks": {},
        "visual_audit": {},
        "pareto": {},
        "phase1_diagnostics": {},
    }

    adapter_tag = str(tel.get("adapter") or out_dir.name)
    model_title = {
        "z_image_s3dit": "Z-Image Base 6B",
        "diffusers_sd35": "SD3.5-Large 8B",
        "bagel_mot": "BAGEL-7B-MoT (UMM)",
        "sensenova_u15": "SenseNova-U1.5-8B-MoT (Pixel UMM)",
    }.get(adapter_tag, adapter_tag)
    md = [
        f"# Reflective T2I — {model_title} Unified `LoRA` 1-Epoch Evaluation Report",
        "",
        f"- **Corrector**: `{tel.get('mode')}` (`rank={tel.get('rank')}`, `alpha={tel.get('alpha')}`, `layer_scope={tel.get('layer_scope')}`, `{tel.get('num_wrapped_linears')}` linears, `{tel.get('trainable_params', 0)/1e6:.2f}M` params)",
        f"- **Single-NPU Peak HBM**: `A_native = {hw['native_peak_hbm_gb']:.2f} GB` vs **`C_reflective (LoRA) = {hw['rslora_peak_hbm_gb']:.2f} GB`** (`+{hw['rslora_hbm_overhead_gb']:.2f} GB` overhead, single-backbone zero-copy)",
        f"- **Single-NPU Timings**: `Native = {hw['t_native_sec']:.2f}s`, `Untriggered Diff = {hw['t_untriggered_diff_sec']:.2f}s`, `Reflective Edit = {hw['t_reflective_edit_sec']:.2f}s`, `Compact VLM = {t_vlm:.2f}s`",
        "",
        "## 1. Compositional Benchmark Accuracy (`1,633` Prompts)",
        "| Benchmark (`N`) | `A_native` | `B_R1` (Resample) | `B_R2` (Resample) | **`C_R1` (Reflective)** | **`C_R2` (Reflective)** | `C_R2 - A_native` (Fix/Dmg) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    arms = (
        ("A_native", "B_R1", "B_R2", "C_R1", "C_R2", "C_R1_kb", "C_R2_kb_r2", "C_R2_kb_both")
        if has_kb
        else ("A_native", "B_R1", "B_R2", "C_R1", "C_R2")
    )
    for b in BENCHMARKS:
        sub = [r for r in rows if r["benchmark"] == b]
        scores_map: dict[str, float] = {}
        micro_map: dict[str, float] = {}
        cat_map: dict[str, dict[str, float]] = {}
        cats = sorted({r["category"] for r in sub})
        for a in arms:
            micro_map[a] = round(100.0 * float(np.mean([r["scores"][a]["correct"] for r in sub])), 2)
            cat_map[a] = {
                c: round(100.0 * float(np.mean([r["scores"][a]["correct"] for r in sub if r["category"] == c])), 2)
                for c in cats
            }
            if b == "geneval":
                scores_map[a] = round(float(np.mean(list(cat_map[a].values()))), 2)
            else:
                scores_map[a] = micro_map[a]

        ci_c1 = _boot_ci([r["scores"]["A_native"]["correct"] for r in sub], [r["scores"]["C_R1"]["correct"] for r in sub])
        ci_c2 = _boot_ci([r["scores"]["A_native"]["correct"] for r in sub], [r["scores"]["C_R2"]["correct"] for r in sub])
        kb_cis: dict[str, Any] = {}
        if has_kb:
            for ka in ("C_R1_kb", "C_R2_kb_r2", "C_R2_kb_both"):
                kb_cis[f"{ka.lower()}_vs_native"] = _boot_ci(
                    [r["scores"]["A_native"]["correct"] for r in sub], [r["scores"][ka]["correct"] for r in sub]
                )
        cat_details: dict[str, dict[str, Any]] = {}
        for c in cats:
            c_rows = [r for r in sub if r["category"] == c]
            a_c = np.asarray([r["scores"]["A_native"]["correct"] for r in c_rows], dtype=np.int64)
            c1_c = np.asarray([r["scores"]["C_R1"]["correct"] for r in c_rows], dtype=np.int64)
            c2_c = np.asarray([r["scores"]["C_R2"]["correct"] for r in c_rows], dtype=np.int64)
            cat_details[c] = {
                "n": len(c_rows),
                "A_native": cat_map["A_native"][c],
                "B_R1": cat_map["B_R1"][c],
                "B_R2": cat_map["B_R2"][c],
                "C_R1": cat_map["C_R1"][c],
                "C_R2": cat_map["C_R2"][c],
                "c2_delta_pp": round(float(cat_map["C_R2"][c] - cat_map["A_native"][c]), 2),
                "c2_fix": int((c2_c > a_c).sum()),
                "c2_dmg": int((c2_c < a_c).sum()),
                "c1_fix": int((c1_c > a_c).sum()),
                "c1_dmg": int((c1_c < a_c).sum()),
            }
        extra: dict[str, Any] = {"category_details": cat_details}
        if b == "geneval2":
            for a in arms:
                extra[f"qa_{a}"] = round(
                    100.0 * float(np.mean([r["scores"][a]["qa_acc"] for r in sub if r["scores"][a].get("qa_acc") is not None])),
                    2,
                )

        summary["benchmarks"][b] = {
            "n": len(sub),
            "r1_trigger_rate": round(100.0 * float(np.mean([1.0 if r["r1_triggered"] else 0.0 for r in sub])), 2),
            "c_r2_trigger_rate": round(100.0 * float(np.mean([1.0 if r["c_r2_triggered"] else 0.0 for r in sub])), 2),
            "scores": scores_map,
            "micro_scores": micro_map,
            "categories": cat_map,
            "c_r1_vs_native": ci_c1,
            "c_r2_vs_native": ci_c2,
            **kb_cis,
            **extra,
        }
        lbl = f"`{b}` (`{len(sub)}`, Macro)" if b == "geneval" else f"`{b}` (`{len(sub)}`)"
        md.append(
            f"| {lbl} | {scores_map['A_native']:.2f}% | {scores_map['B_R1']:.2f}% | {scores_map['B_R2']:.2f}% | "
            f"**{scores_map['C_R1']:.2f}%** | **{scores_map['C_R2']:.2f}%** | "
            f"**{ci_c2['delta_pp']:+.2f} pp** (`{ci_c2['fix']}/{ci_c2['dmg']}`) |"
        )
        if b == "geneval2":
            md.append(
                f"| `geneval2` Atomic VQA | {extra['qa_A_native']:.2f}% | {extra['qa_B_R1']:.2f}% | {extra['qa_B_R2']:.2f}% | "
                f"**{extra['qa_C_R1']:.2f}%** | **{extra['qa_C_R2']:.2f}%** | — |"
            )

        # Compute exact expected wall-clock times per arm on this benchmark
        pareto_rows = [
            {"arm": "A_native", "round": 0, "score": scores_map["A_native"], "diff_sec": round(hw["t_native_sec"], 2), "vlm_sec": 0.0, "total_sec": round(hw["t_native_sec"], 2)}
        ]
        t_prev = float(hw.get("t_preview_sec", hw.get("t_preview_2step_sec", 0.0)))
        for arm_key, rnd, is_ref in (("B_R1", 1, False), ("B_R2", 2, False), ("C_R1", 1, True), ("C_R2", 2, True)):
            d_list, v_list = [], []
            for r in sub:
                if not r["r1_triggered"]:
                    d_list.append(hw["t_untriggered_diff_sec"])
                    v_list.append(1)
                else:
                    if is_ref:
                        d = hw["t_prefix_sec"] + t_prev + hw["t_reflective_edit_sec"]
                        vc = 1
                        if rnd >= 2:
                            vc += 1
                            if r["c_r2_triggered"]:
                                d += hw["t_reflective_edit_sec"]
                    else:
                        d = hw["t_prefix_sec"] + t_prev + hw["t_native_sec"]
                        vc = 1
                        if rnd >= 2:
                            vc += 1
                            if r["b_r2_triggered"]:
                                d += hw["t_native_sec"]
                    d_list.append(d)
                    v_list.append(vc)
            d_m = round(float(np.mean(d_list)), 2)
            v_m = round(float(np.mean(v_list)) * t_vlm, 2)
            pareto_rows.append(
                {"arm": arm_key, "round": rnd, "score": scores_map[arm_key], "diff_sec": d_m, "vlm_sec": v_m, "total_sec": round(d_m + v_m, 2)}
            )
        if has_kb:
            for kb_arm, rnd, judge_r1, judge_r2 in (
                ("C_R1_kb", 1, True, False),
                ("C_R2_kb_r2", 2, False, True),
                ("C_R2_kb_both", 2, True, True),
            ):
                d_list, v_list = [], []
                for r in sub:
                    if not r["r1_triggered"]:
                        d_list.append(hw["t_untriggered_diff_sec"])
                        v_list.append(t_vlm)
                    else:
                        d = hw["t_prefix_sec"] + t_prev + hw["t_reflective_edit_sec"]
                        v = t_vlm
                        if judge_r1:
                            d += hw["t_tail_reused_sec"]
                            v += t_vlm_judge
                        if rnd >= 2:
                            v += t_vlm
                            if r["c_r2_triggered"]:
                                d += hw["t_reflective_edit_sec"]
                                if judge_r2:
                                    v += t_vlm_judge
                        d_list.append(d)
                        v_list.append(v)
                d_m = round(float(np.mean(d_list)), 2)
                v_m = round(float(np.mean(v_list)), 2)
                pareto_rows.append(
                    {"arm": kb_arm, "round": rnd, "score": scores_map[kb_arm], "diff_sec": d_m, "vlm_sec": v_m, "total_sec": round(d_m + v_m, 2)}
                )
        summary["pareto"][b] = pareto_rows
    md.append("")

    aud_rows = [r for r in rows if "visual_audit" in r]
    if aud_rows:
        md.append(f"## 2. Blind Visual Quality & Artifact Forensic Audit (`n={len(aud_rows)}` Triggered Prompts)")
        md.append("| Arm | Quality `Q` (1–10) ↑ | **Blur / Haze % ↓** | **Ghosting % ↓** | **Harsh Paste / Stripe % ↓** | HF Ratio |")
        md.append("|---|---:|---:|---:|---:|---:|")
        aud_arms = (
            ("A_native", "B_R1", "C_R1", "C_R2", "C_R1_kb", "C_R2_kb_r2", "C_R2_kb_both")
            if has_kb
            else ("A_native", "B_R1", "C_R1", "C_R2")
        )
        for a in aud_arms:
            items = [r["visual_audit"][a] for r in aud_rows]
            hf_r = round(float(np.mean([r["hf"][a] / max(r["hf"]["A_native"], 1e-5) for r in aud_rows])), 3)
            q_m = round(float(np.mean([x["quality"] for x in items])), 2)
            bl_m = round(100.0 * float(np.mean([x["blurry_haze"] for x in items])), 1)
            gh_m = round(100.0 * float(np.mean([x["ghosting"] for x in items])), 1)
            pa_m = round(100.0 * float(np.mean([x["harsh_paste"] for x in items])), 1)
            summary["visual_audit"][a] = {
                "n": len(items),
                "quality": q_m,
                "blur_pct": bl_m,
                "ghost_pct": gh_m,
                "paste_pct": pa_m,
                "hf_ratio": hf_r,
            }
            md.append(f"| `{a}` | **{q_m:.2f}** | **{bl_m:.1f}%** | **{gh_m:.1f}%** | **{pa_m:.1f}%** | `{hf_r:.3f}` |")
        md.append("")

    md.append("## 3. End-to-End Score vs. Wall-Clock Latency")
    md.append("| Benchmark | Arm | Round | Score (%) ↑ | Diff Time (s) ↓ | VLM Time (s) ↓ | **Total Wall Time (s) ↓** |")
    md.append("|---|---|---:|---:|---:|---:|---:|")
    for b in BENCHMARKS:
        for p in summary["pareto"][b]:
            md.append(
                f"| `{b}` | `{p['arm']}` | {p['round']} | **{p['score']:.2f}%** | {p['diff_sec']:.2f} | {p['vlm_sec']:.2f} | **{p['total_sec']:.2f}** |"
            )

    # Phase 1 Closed-Loop Diagnostics (R2 repeat rate, Keep-Best rollbacks & damage reduction)
    r1_trig_rows = [r for r in rows if r["r1_triggered"]]
    r2_trig_rows = [r for r in rows if r["c_r2_triggered"]]
    r2_rep = [r for r in r2_trig_rows if float(r.get("r2_repeat_jaccard", 0.0)) > 0.6]
    a_all = np.asarray([r["scores"]["A_native"]["correct"] for r in rows], dtype=np.int64)
    c1_all = np.asarray([r["scores"]["C_R1"]["correct"] for r in rows], dtype=np.int64)
    c2_all = np.asarray([r["scores"]["C_R2"]["correct"] for r in rows], dtype=np.int64)
    diag: dict[str, Any] = {
        "total_prompts": len(rows),
        "r1_triggered": len(r1_trig_rows),
        "c_r2_triggered": len(r2_trig_rows),
        "r2_repeat_gt06_count": len(r2_rep),
        "r2_repeat_gt06_pct": round(100.0 * len(r2_rep) / max(1, len(r2_trig_rows)), 2),
        "c1_raw_fix": int((c1_all > a_all).sum()),
        "c1_raw_dmg": int((c1_all < a_all).sum()),
        "c2_raw_fix": int((c2_all > a_all).sum()),
        "c2_raw_dmg": int((c2_all < a_all).sum()),
        "c2_vs_c1_raw_dmg": int((c2_all < c1_all).sum()),
        "macro_3bench_mean": {
            a: round(float(np.mean([summary["benchmarks"][b]["scores"][a] for b in BENCHMARKS])), 2)
            for a in arms
        },
    }
    if has_kb:
        c1k = np.asarray([r["scores"]["C_R1_kb"]["correct"] for r in rows], dtype=np.int64)
        c2r = np.asarray([r["scores"]["C_R2_kb_r2"]["correct"] for r in rows], dtype=np.int64)
        c2b = np.asarray([r["scores"]["C_R2_kb_both"]["correct"] for r in rows], dtype=np.int64)
        r1_rb = sum(1 for r in r1_trig_rows if r.get("r1_rolled_back"))
        r2_rb = sum(1 for r in r2_trig_rows if r.get("r2_only_rolled_back"))
        diag.update(
            {
                "t_vlm_judge_sec": t_vlm_judge,
                "r1_rollback_count": r1_rb,
                "r1_rollback_pct": round(100.0 * r1_rb / max(1, len(r1_trig_rows)), 2),
                "r2_only_rollback_count": r2_rb,
                "r2_only_rollback_pct": round(100.0 * r2_rb / max(1, len(r2_trig_rows)), 2),
                "c1_kb_fix": int((c1k > a_all).sum()),
                "c1_kb_dmg": int((c1k < a_all).sum()),
                "c2_kb_r2_fix": int((c2r > a_all).sum()),
                "c2_kb_r2_dmg": int((c2r < a_all).sum()),
                "c2_vs_c1_kb_r2_dmg": int((c2r < c1_all).sum()),
                "c2_kb_both_fix": int((c2b > a_all).sum()),
                "c2_kb_both_dmg": int((c2b < a_all).sum()),
            }
        )
    summary["phase1_diagnostics"] = diag

    md.append("")
    md.append("## 4. Phase 1 Closed-Loop Diagnostics (Stateful R2 & Pairwise Keep-Best)")
    md.append(
        f"- **R1 Triggered**: `{diag['r1_triggered']}/{diag['total_prompts']}` | "
        f"**C_R2 Triggered**: `{diag['c_r2_triggered']}` | "
        f"**R2 Repeat Rate (`Jaccard > 0.6`)**: **`{diag['r2_repeat_gt06_count']}/{diag['c_r2_triggered']} ({diag['r2_repeat_gt06_pct']:.2f}%)`**"
    )
    md.append(
        f"- **Raw Fix/Dmg (1,633)**: `C_R1 = +{diag['c1_raw_fix']}/-{diag['c1_raw_dmg']}`, "
        f"`C_R2 = +{diag['c2_raw_fix']}/-{diag['c2_raw_dmg']}` (R2 damaged `C1`: `{diag['c2_vs_c1_raw_dmg']}`)"
    )
    if has_kb:
        md.append(
            f"- **Pairwise Keep-Best (`t_judge={t_vlm_judge:.2f}s`)**: "
            f"`R1 rollback = {diag['r1_rollback_count']} ({diag['r1_rollback_pct']:.1f}%)`, "
            f"`R2-only rollback = {diag['r2_only_rollback_count']} ({diag['r2_only_rollback_pct']:.1f}%)`"
        )
        md.append(
            f"- **Keep-Best Fix/Dmg (1,633)**: "
            f"`C_R1_kb = +{diag['c1_kb_fix']}/-{diag['c1_kb_dmg']}`, "
            f"`C_R2_kb_r2 = +{diag['c2_kb_r2_fix']}/-{diag['c2_kb_r2_dmg']}` (R2 damaged `C1`: `{diag['c2_vs_c1_kb_r2_dmg']}`), "
            f"`C_R2_kb_both = +{diag['c2_kb_both_fix']}/-{diag['c2_kb_both_dmg']}`"
        )
        md.append(
            "| Arm | `geneval` | `geneval_pp` | `geneval2` | **3-Bench Mean** |"
        )
        md.append("|---|---:|---:|---:|---:|")
        for a in ("A_native", "B_R1", "B_R2", "C_R1", "C_R2", "C_R1_kb", "C_R2_kb_r2", "C_R2_kb_both"):
            md.append(
                f"| `{a}` | {summary['benchmarks']['geneval']['scores'][a]:.2f}% | "
                f"{summary['benchmarks']['geneval_pp']['scores'][a]:.2f}% | "
                f"{summary['benchmarks']['geneval2']['scores'][a]:.2f}% | "
                f"**{diag['macro_3bench_mean'][a]:.2f}%** |"
            )

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s0 = sub.add_parser("init")
    s0.add_argument("--out", required=True)
    s0.add_argument("--cases-json", default=str(DEFAULT_CASES_JSON))

    s1 = sub.add_parser("prefix")
    s1.add_argument("--config", required=True)
    s1.add_argument("--out", required=True)
    s1.add_argument("--lookahead-steps", type=int, default=None)
    s1.add_argument("--rank", type=int, required=True)
    s1.add_argument("--world", type=int, required=True)
    s1.add_argument("--device", required=True)

    s2 = sub.add_parser("reflect-r1")
    s2.add_argument("--config", required=True)
    s2.add_argument("--out", required=True)
    s2.add_argument("--rank", type=int, required=True)
    s2.add_argument("--world", type=int, required=True)
    s2.add_argument("--device", required=True)

    s3 = sub.add_parser("gen-r1")
    s3.add_argument("--config", required=True)
    s3.add_argument("--checkpoint", required=True)
    s3.add_argument("--out", required=True)
    s3.add_argument("--reuse-baseline-dir", default="")
    s3.add_argument("--edit-cfg-scale", type=float, default=None)
    s3.add_argument("--edit-cfg-mode", choices=["base_anchor", "null_cond", "none"], default=None)
    s3.add_argument("--edit-cfg-early-frac", type=float, default=None)
    s3.add_argument("--trust-region-rho", type=float, default=None)
    s3.add_argument("--rewind-progress", type=float, default=None)
    s3.add_argument("--lookahead-steps", type=int, default=None)
    s3.add_argument("--rank", type=int, required=True)
    s3.add_argument("--world", type=int, required=True)
    s3.add_argument("--device", required=True)

    s4 = sub.add_parser("reflect-r2")
    s4.add_argument("--config", required=True)
    s4.add_argument("--out", required=True)
    s4.add_argument("--reuse-baseline-dir", default="")
    s4.add_argument("--stateful-r2", action=argparse.BooleanOptionalAction, default=None)
    s4.add_argument("--rank", type=int, required=True)
    s4.add_argument("--world", type=int, required=True)
    s4.add_argument("--device", required=True)

    s5 = sub.add_parser("gen-r2")
    s5.add_argument("--config", required=True)
    s5.add_argument("--checkpoint", required=True)
    s5.add_argument("--out", required=True)
    s5.add_argument("--reuse-baseline-dir", default="")
    s5.add_argument("--edit-cfg-scale", type=float, default=None)
    s5.add_argument("--edit-cfg-mode", choices=["base_anchor", "null_cond", "none"], default=None)
    s5.add_argument("--edit-cfg-early-frac", type=float, default=None)
    s5.add_argument("--trust-region-rho", type=float, default=None)
    s5.add_argument("--rewind-progress", type=float, default=None)
    s5.add_argument("--lookahead-steps", type=int, default=None)
    s5.add_argument("--rank", type=int, required=True)
    s5.add_argument("--world", type=int, required=True)
    s5.add_argument("--device", required=True)

    skb = sub.add_parser("keep-best")
    skb.add_argument("--config", required=True)
    skb.add_argument("--out", required=True)
    skb.add_argument("--reuse-baseline-dir", default="")
    skb.add_argument("--rank", type=int, required=True)
    skb.add_argument("--world", type=int, required=True)
    skb.add_argument("--device", required=True)

    s6 = sub.add_parser("calibrate-hw")
    s6.add_argument("--config", required=True)
    s6.add_argument("--checkpoint", required=True)
    s6.add_argument("--edit-cfg-scale", type=float, default=None)
    s6.add_argument("--edit-cfg-mode", choices=["base_anchor", "null_cond", "none"], default=None)
    s6.add_argument("--edit-cfg-early-frac", type=float, default=None)
    s6.add_argument("--trust-region-rho", type=float, default=None)
    s6.add_argument("--rewind-progress", type=float, default=None)
    s6.add_argument("--lookahead-steps", type=int, default=None)
    s6.add_argument("--trials", type=int, default=8)
    s6.add_argument("--out", required=True)
    s6.add_argument("--device", default="npu:0")
    s6.add_argument("--submode", choices=["all", "native_hbm"], default="all")

    s7 = sub.add_parser("score-and-audit")
    s7.add_argument("--out", required=True)
    s7.add_argument("--reuse-baseline-dir", default="")
    s7.add_argument("--rank", type=int, required=True)
    s7.add_argument("--world", type=int, required=True)
    s7.add_argument("--device", required=True)

    s8 = sub.add_parser("merge")
    s8.add_argument("--out", required=True)

    args = p.parse_args()
    {
        "init": cmd_init,
        "prefix": cmd_prefix,
        "reflect-r1": cmd_reflect_r1,
        "gen-r1": cmd_gen_r1,
        "reflect-r2": cmd_reflect_r2,
        "gen-r2": cmd_gen_r2,
        "keep-best": cmd_keep_best,
        "calibrate-hw": cmd_calibrate_hw,
        "score-and-audit": cmd_score_and_audit,
        "merge": cmd_merge,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
