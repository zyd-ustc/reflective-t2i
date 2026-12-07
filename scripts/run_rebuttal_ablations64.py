#!/usr/bin/env python3
"""64-NPU Causal Ablation & Composition Preservation Suite.

Runs in a single model-load pass per NPU across 64 NPUs, reusing deterministic Step-20
`A_native` / `ref_r1_shards` from a completed benchmark run:
  1. `C_noLoRA_rew06`     : Zero-train SDEdit/Rewind baseline (NO LoRA; rewind z_0.24 -> 0.06,
                            frozen native Z-Image continues 0.06 -> 1.0 with VLM `target_rewrite`).
  2. `C_v4_noRewriteTail` : Pure LoRA net contribution (LoRA [0.06, 0.16] 1.45 ba,
                            `use_rewrite_in_tail=False`: frozen tail uses ONLY original prompt).
  3. `E_shuffled_edit`    : Causal instruction control (LoRA [0.06, 0.16] 1.45 ba,
                            `use_rewrite_in_tail=False`, mismatched edit_instruction from another case).

Also supports:
  - `score-8b`: Score the 3 ablation arms (+ visual quality audit on n=96) with Qwen3-VL-8B across 64 NPUs.
  - `preserve`: Compute quantitative composition/background preservation (DINOv3 cosine, SSIM, Pixel L1,
                16x16 Layout Corr) relative to `A_native` across all triggered cases for every arm.
"""

from __future__ import annotations

import argparse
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
    IsochronicTransitionV2,
    PipelineConfig,
    ReflectionDecision,
    ReflectiveT2IPipeline,
    TransitionConfig,
)
from qwen_latent_cot.reflective_t2i.generators import build_generator, load_corrector_weights
from qwen_latent_cot.reflective_t2i.observers import LocalHFObserver
from scripts.bench_reflective64 import (
    BENCHMARKS,
    DEFAULT_ZIMAGE_CORE,
    MODEL_8B,
    VISUAL_AUDIT_SYSTEM,
    VISUAL_AUDIT_USER,
    _ScriptedObserver,
    _build_scorer,
    _decision_to_compact_json,
    _load_jsonl_shards,
    _pil_hf,
    _safe_id,
    _setup_device,
)


def _load_cases(base_dir: Path) -> list[dict[str, Any]]:
    return json.loads((base_dir / "cases.json").read_text(encoding="utf-8"))["cases"]


def _build_shuffled_map(cases: list[dict[str, Any]], ref1: dict[str, dict[str, Any]], shift: int = 137) -> dict[str, str]:
    trig_ids = [c["case_id"] for c in cases if ref1[c["case_id"]].get("triggered") and ref1[c["case_id"]].get("instruction")]
    n = len(trig_ids)
    out: dict[str, str] = {}
    for idx, cid in enumerate(trig_ids):
        donor = trig_ids[(idx + shift) % n]
        out[cid] = str(ref1[donor]["instruction"])
    return out


def cmd_gen_ablations(args) -> None:
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    base_dir = Path(args.reuse_baseline_dir).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = _load_cases(base_dir)
    pref_by_id = _load_jsonl_shards(base_dir / "prefix_shards", "pref_rank*.jsonl")
    ref1_by_id = _load_jsonl_shards(base_dir / "ref_r1_shards", "ref1_rank*.jsonl")
    shuf_inst = _build_shuffled_map(cases, ref1_by_id, shift=137)

    sdir = out_dir / "ablation_shards"
    sdir.mkdir(parents=True, exist_ok=True)
    shard_path = sdir / f"abl_rank{args.rank:02d}.jsonl"
    done = {json.loads(l)["case_id"] for l in shard_path.read_text().splitlines() if l.strip()} if shard_path.exists() else set()
    mine = [c for i, c in enumerate(cases) if i % args.world == args.rank and c["case_id"] not in done]

    device = _setup_device(args.device)
    need_model = any(ref1_by_id[c["case_id"]].get("triggered") for c in mine)
    adapter = None
    if need_model:
        adapter = build_generator(
            cfg, device, attach_corrector=True, default_zimage_src=DEFAULT_ZIMAGE_CORE, config_root=ROOT
        )
        load_corrector_weights(adapter, args.checkpoint, prefer_ema=True, strict=True)

    gcfg, rcfg, ccfg = cfg["generator"], cfg["reflection"], cfg["corrector"]
    p0 = float(args.read_progress)
    p_rew = float(args.rewind_progress)
    p_stop = float(args.stop_progress)
    gscale = float(gcfg.get("guidance_scale", 4.0))
    cfg_int = tuple(float(v) for v in gcfg.get("cfg_interval", (0.0, 0.80)))
    ecfg_scale = float(args.edit_cfg_scale)
    ecfg_mode = str(args.edit_cfg_mode)
    ecfg_ef = float(args.edit_cfg_early_frac)
    rho = float(ccfg.get("trust_region_rho", 1.3))

    transition = IsochronicTransitionV2(
        TransitionConfig(
            read_progress=p0,
            rewind_progress=p_rew,
            stop_progress=p_stop,
            edit_cfg_scale=ecfg_scale,
            edit_cfg_mode=ecfg_mode,
            edit_cfg_early_frac=ecfg_ef,
            trust_region_rho=rho,
        )
    )
    cond_mode = str(ccfg.get("condition_mode", "native_prompt_plus_feedback"))
    null_cond = adapter.encode_prompt(None) if adapter is not None else None

    with torch.no_grad():
        for pos, case in enumerate(mine, 1):
            cid = case["case_id"]
            pr = pref_by_id[cid]
            rr = ref1_by_id[cid]
            nat_abs = str((base_dir / pr["native_rel"]).resolve())
            if not rr.get("triggered"):
                rec = {
                    "case_id": cid,
                    "benchmark": case["benchmark"],
                    "r1_triggered": False,
                    "C_noLoRA_rew06_abs": nat_abs,
                    "C_v4_noRewriteTail_abs": nat_abs,
                    "E_shuffled_edit_abs": nat_abs,
                    "C_noLoRA_rew06_hf": pr["native_hf"],
                    "C_v4_noRewriteTail_hf": pr["native_hf"],
                    "E_shuffled_edit_hf": pr["native_hf"],
                }
                with shard_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                continue

            assert adapter is not None and null_cond is not None
            seed = int(case["seed"])
            prompt = case["prompt"]
            inst = str(rr.get("instruction") or "")
            rewrite = str(rr.get("target_rewrite") or prompt)
            bad_inst = shuf_inst.get(cid, inst)

            orig_cond = adapter.encode_prompt(prompt)
            rewrite_cond = adapter.encode_prompt(rewrite)
            z_init = adapter.sample_initial_noise(seed=seed)
            # Compute shared Step-20 state_p0 ONCE for all 3 arms!
            state_p0, _ = adapter.sample_until(
                z_init, p0, orig_cond, null_cond, gscale, cfg_interval=cfg_int, return_clean_at_end=False
            )

            cdir = out_dir / "images" / case["benchmark"] / _safe_id(cid)
            cdir.mkdir(parents=True, exist_ok=True)

            # 1) C_noLoRA_rew06: Zero-train SDEdit/Rewind -> 0.06 + frozen Z-Image with target_rewrite
            gen_rew = torch.Generator(device="cpu").manual_seed(seed * 97)
            z_rew = adapter.geometry.manifold_preserving_rewind(state_p0.tensor.detach().float(), p0, p_rew, generator=gen_rew)
            from qwen_latent_cot.reflective_t2i.core.contracts import LatentState
            st_rew = LatentState(tensor=z_rew, progress=p_rew)
            if adapter.corrector is not None:
                adapter.corrector.set_active(False)
            lat_nolora = adapter.continue_native(st_rew, rewrite_cond, null_cond, gscale, cfg_interval=cfg_int)
            img_nolora = adapter.decode_preview(lat_nolora)
            p_nolora = cdir / "C_noLoRA_rew06.png"
            img_nolora.save(p_nolora)

            # 2) C_v4_noRewriteTail: v4 LoRA [0.06, 0.16] + frozen tail with ORIGINAL prompt only
            edit_cond_true = adapter.encode_edit_condition(
                feedback=inst,
                original_prompt=prompt,
                target_rewrite=rewrite,
                condition_mode=cond_mode,
            )
            tr_norew = transition.apply(
                adapter,
                state_p0,
                edit_cond_true,
                orig_cond,
                null_cond,
                generator=torch.Generator(device="cpu").manual_seed(seed * 97),
            )
            lat_norew = adapter.continue_native(tr_norew.state, orig_cond, null_cond, gscale, cfg_interval=cfg_int)
            img_norew = adapter.decode_preview(lat_norew)
            p_norew = cdir / "C_v4_noRewriteTail.png"
            img_norew.save(p_norew)

            # 3) E_shuffled_edit: LoRA [0.06, 0.16] with mismatched edit_instruction + ORIGINAL prompt tail
            edit_cond_shuf = adapter.encode_edit_condition(
                feedback=bad_inst,
                original_prompt=prompt,
                target_rewrite=prompt,
                condition_mode=cond_mode,
            )
            tr_shuf = transition.apply(
                adapter,
                state_p0,
                edit_cond_shuf,
                orig_cond,
                null_cond,
                generator=torch.Generator(device="cpu").manual_seed(seed * 97),
            )
            lat_shuf = adapter.continue_native(tr_shuf.state, orig_cond, null_cond, gscale, cfg_interval=cfg_int)
            img_shuf = adapter.decode_preview(lat_shuf)
            p_shuf = cdir / "E_shuffled_edit.png"
            img_shuf.save(p_shuf)

            rec = {
                "case_id": cid,
                "benchmark": case["benchmark"],
                "r1_triggered": True,
                "true_instruction": inst,
                "shuffled_instruction": bad_inst,
                "C_noLoRA_rew06_abs": str(p_nolora.resolve()),
                "C_v4_noRewriteTail_abs": str(p_norew.resolve()),
                "E_shuffled_edit_abs": str(p_shuf.resolve()),
                "C_noLoRA_rew06_hf": _pil_hf(img_nolora),
                "C_v4_noRewriteTail_hf": _pil_hf(img_norew),
                "E_shuffled_edit_hf": _pil_hf(img_shuf),
            }
            with shard_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if pos == 1 or pos % 10 == 0 or pos == len(mine):
                print(f"[abl-gen r{args.rank:02d}] ({pos}/{len(mine)}) {cid}", flush=True)


def _parse_visual_json(raw: str) -> dict[str, int] | None:
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", str(raw or ""), flags=re.I).strip()
    s, e = cleaned.find("{"), cleaned.rfind("}")
    if 0 <= s < e:
        try:
            obj = json.loads(cleaned[s : e + 1])
            return {
                "quality": max(1, min(10, int(round(float(obj.get("quality", 5)))))),
                "blurry_haze": int(bool(obj.get("blurry_haze", 0))),
                "ghosting": int(bool(obj.get("ghosting", 0))),
                "harsh_paste": int(bool(obj.get("harsh_paste", 0))),
            }
        except Exception:
            return None
    return None


def cmd_score_ablations_8b(args) -> None:
    base_dir = Path(args.reuse_baseline_dir).resolve()
    out_dir = Path(args.out).resolve()
    cases = _load_cases(base_dir)
    abl_by_id = _load_jsonl_shards(out_dir / "ablation_shards", "abl_rank*.jsonl")
    base_scores = _load_jsonl_shards(base_dir / "score_shards", "score_rank*.jsonl")

    # Match exact n=96 visual audit cases used in base_dir
    audit_ids = {cid for cid, r in base_scores.items() if r.get("visual_audit")}

    sdir = out_dir / "score_8b_shards"
    sdir.mkdir(parents=True, exist_ok=True)
    shard_path = sdir / f"score_rank{args.rank:02d}.jsonl"
    done = {json.loads(l)["case_id"] for l in shard_path.read_text().splitlines() if l.strip()} if shard_path.exists() else set()
    mine = [c for i, c in enumerate(cases) if i % args.world == args.rank and c["case_id"] not in done]

    device = _setup_device(args.device)
    observer = LocalHFObserver(MODEL_8B, device=device, disable_thinking=True)
    score_one = _build_scorer(observer)
    arms = ("C_noLoRA_rew06", "C_v4_noRewriteTail", "E_shuffled_edit")

    for pos, case in enumerate(mine, 1):
        cid = case["case_id"]
        ar = abl_by_id[cid]
        nat_score = base_scores[cid]["scores"]["A_native"]
        scores = {"A_native": nat_score}
        vaudit = {}
        if not ar.get("r1_triggered"):
            for a in arms:
                scores[a] = nat_score
        else:
            for a in arms:
                ip = Path(ar[f"{a}_abs"])
                scores[a] = score_one(case, ip)
                if cid in audit_ids:
                    with Image.open(ip) as im:
                        raw_v = observer.query_image(
                            im.convert("RGB"),
                            VISUAL_AUDIT_USER,
                            system_prompt=VISUAL_AUDIT_SYSTEM,
                            max_new_tokens=64,
                            temperature=0.0,
                        )
                    va = _parse_visual_json(raw_v)
                    if va:
                        vaudit[a] = va
        row = {
            "case_id": cid,
            "benchmark": case["benchmark"],
            "category": case.get("category", ""),
            "r1_triggered": bool(ar.get("r1_triggered")),
            "scores": scores,
            "visual_audit": vaudit,
        }
        with shard_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        if pos == 1 or pos % 10 == 0 or pos == len(mine):
            print(f"[abl-score8b r{args.rank:02d}] ({pos}/{len(mine)}) {cid}", flush=True)


def cmd_merge_ablations_8b(args) -> None:
    out_dir = Path(args.out).resolve()
    rows = _load_jsonl_shards(out_dir / "score_8b_shards", "score_rank*.jsonl")
    arms = ("A_native", "C_noLoRA_rew06", "C_v4_noRewriteTail", "E_shuffled_edit")
    summary: dict[str, Any] = {"benchmarks": {}, "visual_audit": {}, "fix_dmg": {}}
    for b in BENCHMARKS:
        brows = [r for r in rows.values() if r["benchmark"] == b]
        summary["benchmarks"][b] = {"scores": {}, "categories": {}}
        for a in arms:
            if b == "geneval":
                by_cat: dict[str, list[int]] = {}
                for r in brows:
                    by_cat.setdefault(r["category"], []).append(int(r["scores"][a]["correct"]))
                cat_means = {k: round(100.0 * sum(v) / len(v), 2) for k, v in sorted(by_cat.items())}
                summary["benchmarks"][b]["categories"][a] = cat_means
                summary["benchmarks"][b]["scores"][a] = round(sum(cat_means.values()) / len(cat_means), 2)
            else:
                vals = [int(r["scores"][a]["correct"]) for r in brows]
                summary["benchmarks"][b]["scores"][a] = round(100.0 * sum(vals) / max(1, len(vals)), 2)

    for a in arms[1:]:
        fix = sum(1 for r in rows.values() if int(r["scores"]["A_native"]["correct"]) == 0 and int(r["scores"][a]["correct"]) == 1)
        dmg = sum(1 for r in rows.values() if int(r["scores"]["A_native"]["correct"]) == 1 and int(r["scores"][a]["correct"]) == 0)
        summary["fix_dmg"][a] = {"fix": fix, "dmg": dmg, "net": fix - dmg}
        vlist = [r["visual_audit"][a] for r in rows.values() if a in (r.get("visual_audit") or {})]
        if vlist:
            n = len(vlist)
            summary["visual_audit"][a] = {
                "n": n,
                "quality": round(sum(v["quality"] for v in vlist) / n, 2),
                "blur_pct": round(100.0 * sum(v["blurry_haze"] for v in vlist) / n, 1),
                "ghost_pct": round(100.0 * sum(v["ghosting"] for v in vlist) / n, 1),
                "paste_pct": round(100.0 * sum(v["harsh_paste"] for v in vlist) / n, 1),
            }

    (out_dir / "summary_8b.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== PART 1 CAUSAL ABLATIONS SUMMARY (Qwen3-VL-8B, 1,633 prompts) ===")
    for a in arms:
        ge = summary["benchmarks"]["geneval"]["scores"][a]
        gp = summary["benchmarks"]["geneval_pp"]["scores"][a]
        g2 = summary["benchmarks"]["geneval2"]["scores"][a]
        cats = summary["benchmarks"]["geneval"]["categories"][a]
        fd = summary["fix_dmg"].get(a, {})
        va = summary["visual_audit"].get(a, {})
        print(
            f"  {a:20s} | Mean={(ge+gp+g2)/3:5.2f}% | GE={ge:5.2f}% "
            f"(pos={cats['position']:4.1f} cnt={cats['counting']:4.1f} attr={cats['color_attr']:4.1f}) "
            f"| GE++={gp:5.2f}% | GE2={g2:5.2f}% | Fix/Dmg={fd.get('fix','-')}/{fd.get('dmg','-')} "
            f"| Q={va.get('quality','-')} Blur={va.get('blur_pct','-')}% Paste={va.get('paste_pct','-')}%"
        )


def cmd_preserve(args) -> None:
    """Compute DINOv3 Cosine + SSIM + Pixel L1 + 16x16 Layout Corr relative to A_native on all triggered cases."""
    from skimage.metrics import structural_similarity as ssim

    device = _setup_device(args.device)
    base_dir = Path(args.reuse_baseline_dir).resolve()
    cases = _load_cases(base_dir)
    pref = _load_jsonl_shards(base_dir / "prefix_shards", "pref_rank*.jsonl")
    ref1 = _load_jsonl_shards(base_dir / "ref_r1_shards", "ref1_rank*.jsonl")
    trig_ids = [c["case_id"] for c in cases if ref1[c["case_id"]].get("triggered")]

    # Load DINOv3 ViT-S/16+ from local checkpoint
    dino = None
    try:
        import types
        boxer_root = "/data/zyd_workspace/third_party/boxer"
        if boxer_root not in sys.path:
            sys.path.insert(0, boxer_root)
        if "utils.demo_utils" not in sys.modules:
            u_mod = types.ModuleType("utils")
            du_mod = types.ModuleType("utils.demo_utils")
            du_mod.CKPT_PATH = "/data/zyd_workspace/models/boxer"  # type: ignore[attr-defined]
            u_mod.demo_utils = du_mod  # type: ignore[attr-defined]
            sys.modules.setdefault("utils", u_mod)
            sys.modules["utils.demo_utils"] = du_mod
        from boxernet.dinov3_wrapper import DinoV3Wrapper  # type: ignore
        dino = DinoV3Wrapper("dinov3_vits16plus").to(device).eval()
        print("[preserve] Loaded DINOv3 ViT-S/16+ cleanly!", flush=True)
    except Exception as exc:
        print(f"[preserve] WARN: DinoV3Wrapper load failed ({exc}), skipping DINOv3", flush=True)
        dino = None

    @torch.no_grad()
    def _dino_feat(pil_img: Image.Image) -> tuple[torch.Tensor, torch.Tensor] | None:
        if dino is None:
            return None
        arr = np.asarray(pil_img.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
        t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
        # DinoV3Wrapper expects [0, 1] RGB (B,3,224,224) and returns (B, D, 14, 14)
        feat_map = dino(t).float()
        glob_f = torch.nn.functional.normalize(feat_map.mean(dim=(2, 3)), dim=-1)
        patch_f = torch.nn.functional.normalize(feat_map, dim=1)
        return glob_f, patch_f

    def _pair_metrics(im_a: Image.Image, im_b: Image.Image, fa: tuple[torch.Tensor, torch.Tensor] | None) -> dict[str, float]:
        a = np.asarray(im_a.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        b = np.asarray(im_b.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        l1 = float(np.abs(a - b).mean())
        s_val = float(ssim(a, b, data_range=1.0, channel_axis=2))
        la = a.reshape(16, 16, 16, 16, 3).mean(axis=(1, 3)).reshape(-1)
        lb = b.reshape(16, 16, 16, 16, 3).mean(axis=(1, 3)).reshape(-1)
        la -= la.mean()
        lb -= lb.mean()
        lcorr = float((la * lb).sum() / (np.linalg.norm(la) * np.linalg.norm(lb) + 1e-8))
        out = {"l1": l1, "ssim": s_val, "layout16": lcorr}
        if fa is not None:
            fb = _dino_feat(im_b)
            if fb is not None:
                out["dino"] = float((fa[0] * fb[0]).sum().item())
                out["dino_spatial"] = float((fa[1] * fb[1]).sum(dim=1).mean().item())
        return out

    # Collect arm path resolvers from --arm-spec NAME=DIR:KIND
    arm_paths: dict[str, dict[str, Path]] = {}
    for spec in args.arm_spec:
        name, rest = spec.split("=", 1)
        d_str, key = rest.rsplit(":", 1)
        d = Path(d_str).resolve()
        mp: dict[str, Path] = {}
        if key in ("C_noLoRA_rew06", "C_v4_noRewriteTail", "E_shuffled_edit"):
            sh = _load_jsonl_shards(d / "ablation_shards", "abl_rank*.jsonl")
            for cid in trig_ids:
                if cid in sh:
                    mp[cid] = Path(sh[cid][f"{key}_abs"])
        elif key in ("B_R1", "C_R1"):
            sh = _load_jsonl_shards(d / "gen_r1_shards", "r1_rank*.jsonl")
            for cid in trig_ids:
                rel = sh.get(cid, {}).get(f"{key}_rel")
                if rel:
                    p = d / rel
                    if not p.exists():
                        p = base_dir / rel
                    mp[cid] = p
        elif key in ("B_R2", "C_R2"):
            sh = _load_jsonl_shards(d / "gen_r2_shards", "r2_rank*.jsonl")
            for cid in trig_ids:
                rel = sh.get(cid, {}).get(f"{key}_rel")
                if rel:
                    p = d / rel
                    if not p.exists():
                        p = base_dir / rel
                    mp[cid] = p
        elif key in ("C_R1_kb", "C_R2_kb_r2", "C_R2_kb_both"):
            kb = _load_jsonl_shards(d / "keep_best_shards", "kb_rank*.jsonl")
            rel_key = f"{key}_rel"
            for cid in trig_ids:
                rel = kb.get(cid, {}).get(rel_key)
                if rel:
                    p = d / rel
                    if not p.exists():
                        p = base_dir / rel
                    mp[cid] = p
        arm_paths[name] = mp

    results: dict[str, dict[str, float]] = {}
    agg: dict[str, list[dict[str, float]]] = {k: [] for k in arm_paths}
    for idx, cid in enumerate(trig_ids, 1):
        nat_p = base_dir / pref[cid]["native_rel"]
        if not nat_p.exists():
            continue
        with Image.open(nat_p) as im_nat:
            nat_rgb = im_nat.convert("RGB")
            fa = _dino_feat(nat_rgb)
            for name, mp in arm_paths.items():
                cand_p = mp.get(cid)
                if cand_p and cand_p.exists():
                    with Image.open(cand_p) as im_c:
                        agg[name].append(_pair_metrics(nat_rgb, im_c.convert("RGB"), fa))
        if idx % 200 == 0 or idx == len(trig_ids):
            print(f"[preserve] {idx}/{len(trig_ids)} triggered cases processed", flush=True)

    print("\n=== QUANTITATIVE COMPOSITION & BACKGROUND PRESERVATION vs A_native (ALL 812 Triggered Cases) ===")
    for name, lst in agg.items():
        if not lst:
            continue
        n = len(lst)
        res = {
            "n": n,
            "ssim": round(sum(x["ssim"] for x in lst) / n, 4),
            "layout16": round(sum(x["layout16"] for x in lst) / n, 4),
            "l1": round(sum(x["l1"] for x in lst) / n, 4),
        }
        if "dino" in lst[0]:
            res["dino"] = round(sum(x["dino"] for x in lst) / n, 4)
            res["dino_spatial"] = round(sum(x["dino_spatial"] for x in lst) / n, 4)
        results[name] = res
        print(
            f"  {name:24s} (n={n:3d}) | DINOv3={res.get('dino', 'N/A')} | DINO_Spat={res.get('dino_spatial', 'N/A')} "
            f"| SSIM={res['ssim']:.4f} | Layout16={res['layout16']:.4f} | PixelL1={res['l1']:.4f}"
        )
    Path(args.out).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("gen-ablations")
    p1.add_argument("--config", required=True)
    p1.add_argument("--checkpoint", required=True)
    p1.add_argument("--reuse-baseline-dir", required=True)
    p1.add_argument("--out", required=True)
    p1.add_argument("--read-progress", type=float, default=0.24)
    p1.add_argument("--rewind-progress", type=float, default=0.06)
    p1.add_argument("--stop-progress", type=float, default=0.16)
    p1.add_argument("--edit-cfg-scale", type=float, default=1.45)
    p1.add_argument("--edit-cfg-mode", default="base_anchor")
    p1.add_argument("--edit-cfg-early-frac", type=float, default=1.0)
    p1.add_argument("--rank", type=int, default=0)
    p1.add_argument("--world", type=int, default=64)
    p1.add_argument("--device", default="npu:0")

    p2 = sub.add_parser("score-8b")
    p2.add_argument("--reuse-baseline-dir", required=True)
    p2.add_argument("--out", required=True)
    p2.add_argument("--rank", type=int, default=0)
    p2.add_argument("--world", type=int, default=64)
    p2.add_argument("--device", default="npu:0")

    p3 = sub.add_parser("merge-8b")
    p3.add_argument("--out", required=True)

    p4 = sub.add_parser("preserve")
    p4.add_argument("--reuse-baseline-dir", required=True)
    p4.add_argument("--arm-spec", action="append", required=True)
    p4.add_argument("--out", required=True)
    p4.add_argument("--device", default="npu:0")

    args = ap.parse_args()
    if args.cmd == "gen-ablations":
        cmd_gen_ablations(args)
    elif args.cmd == "score-8b":
        cmd_score_ablations_8b(args)
    elif args.cmd == "merge-8b":
        cmd_merge_ablations_8b(args)
    elif args.cmd == "preserve":
        cmd_preserve(args)


if __name__ == "__main__":
    main()
