#!/usr/bin/env python3
"""Official multi-core / multi-node GenEval (mmdet 2.x Mask2Former + OpenAI ViT-L-14) scorer.

Executes the exact upstream `djghosh13/geneval` (`evaluate_images.py` + `summary_scores.py`)
scoring logic in parallel across CPU workers (optimal for multi-hundred-core Ascend NPU hosts
without CUDA), supporting both single-arm directories and full multi-model / multi-round suites.

Run with `/data/zyd_workspace/bagel-LatentCoT/envs/geneval-mmdet/bin/python` and
`OPENBLAS_NUM_THREADS=1`.
"""

from __future__ import annotations

import argparse
import atexit
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any

DEFAULT_GENEVAL_DIR = "/data/zyd_workspace/bagel-LatentCoT/code/geneval"
DEFAULT_MODEL_PATH = "/data/zyd_workspace/models/geneval_mmdet"
DEFAULT_MODEL_CONFIG = (
    "/data/zyd_workspace/bagel-LatentCoT/code/mmdetection/configs/mask2former/"
    "mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.py"
)
DEFAULT_CLIP_PT = "/data/zyd_workspace/models/geneval_mmdet/ViT-L-14.pt"

_WORKER_MOD = None
_YAPF_PREWARMED = False


def _prewarm_yapf_cache() -> None:
    """Pre-warm yapf's grammar cache once in the parent process under a private XDG_CACHE_HOME.

    Prevents two failure modes when fanning out 64 workers/node across 4 nodes:
      1. 64 workers concurrently writing `~/.cache/YAPF/*.pickle` -> `EOFError: Ran out of input`.
      2. Stale 0-byte corrupted pickle left in `~/.cache/YAPF/` from an earlier interrupted run.
    Does not import `torch`, keeping subsequent `fork()` OpenMP-safe.
    """
    global _YAPF_PREWARMED
    if _YAPF_PREWARMED:
        return
    cache_dir = tempfile.mkdtemp(prefix=f"mmdet_xdg_cache_{os.getpid()}_")
    os.environ["XDG_CACHE_HOME"] = cache_dir
    atexit.register(shutil.rmtree, cache_dir, True)
    try:
        import yapf  # noqa: F401
    except Exception:
        pass
    _YAPF_PREWARMED = True


def _init_worker(
    geneval_eval_dir: str,
    model_path: str,
    model_config: str,
    clip_pretrained: str,
    threads_per_worker: int,
) -> None:
    """Load official Mask2Former + OpenAI ViT-L-14 once per worker process."""
    global _WORKER_MOD
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = str(max(1, int(threads_per_worker)))
    os.environ["OMP_NUM_THREADS"] = str(max(1, int(threads_per_worker)))
    import torch

    torch.set_num_threads(max(1, int(threads_per_worker)))
    if geneval_eval_dir not in sys.path:
        sys.path.insert(0, geneval_eval_dir)

    import importlib

    mod = importlib.import_module("evaluate_images_cpu")
    from types import SimpleNamespace

    args = SimpleNamespace(
        model_config=model_config,
        model_path=model_path,
        options={
            "clip_pretrained": clip_pretrained,
        },
    )
    det, clip_bundle, classnames = mod.load_models(args)
    mod.args = args
    mod.object_detector = det
    mod.clip_model, mod.transform, mod.tokenizer = clip_bundle
    mod.classnames = classnames
    mod.THRESHOLD = float(args.options.get("threshold", 0.3))
    mod.COUNTING_THRESHOLD = float(args.options.get("counting_threshold", 0.9))
    mod.MAX_OBJECTS = int(args.options.get("max_objects", 16))
    mod.NMS_THRESHOLD = float(args.options.get("max_overlap", 1.0))
    mod.POSITION_THRESHOLD = float(args.options.get("position_threshold", 0.1))

    # Avoid spawning nested DataLoader(num_workers=4) child processes inside each
    # ProcessPoolExecutor worker (OpenMP fork hazard + unnecessary fork overhead for 1-3 crops).
    # Logic and tensors are bit-exact identical to upstream `evaluate_images.py`.
    def _color_classification_inproc(image, bboxes, classname):
        if classname not in mod.COLOR_CLASSIFIERS:
            mod.COLOR_CLASSIFIERS[classname] = mod.zsc.zero_shot_classifier(
                mod.clip_model,
                mod.tokenizer,
                mod.COLORS,
                [
                    f"a photo of a {{c}} {classname}",
                    f"a photo of a {{c}}-colored {classname}",
                    f"a photo of a {{c}} object",
                ],
                mod.DEVICE,
                amp=(mod.DEVICE == "cuda"),
            )
        clf = mod.COLOR_CLASSIFIERS[classname]
        dataloader = torch.utils.data.DataLoader(
            mod.ImageCrops(image, bboxes),
            batch_size=16,
            num_workers=0,
        )
        with torch.no_grad():
            pred, _ = mod.zsc.run_classification(
                mod.clip_model, clf, dataloader, mod.DEVICE, amp=(mod.DEVICE == "cuda")
            )
            return [mod.COLORS[index.item()] for index in pred.argmax(1)]

    mod.color_classification = _color_classification_inproc
    _WORKER_MOD = mod


def _score_prompt_chunk(folder_paths: list[str]) -> list[dict[str, Any]]:
    """Score all sample images under a chunk of official GenEval prompt folders."""
    assert _WORKER_MOD is not None
    mod = _WORKER_MOD
    rows: list[dict[str, Any]] = []
    for folder_str in folder_paths:
        folder = Path(folder_str)
        meta_path = folder / "metadata.jsonl"
        samples_dir = folder / "samples"
        if not meta_path.is_file() or not samples_dir.is_dir():
            continue
        with meta_path.open("r", encoding="utf-8") as fp:
            metadata = json.load(fp)
        for img_path in sorted(samples_dir.iterdir()):
            if not img_path.is_file():
                continue
            if img_path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
                continue
            if not img_path.stem.isdigit():
                continue
            res = mod.evaluate_image(str(img_path), metadata)
            rows.append(res)
    return rows


def summarize_results(results_path: Path) -> dict[str, Any]:
    """Compute exact official GenEval `summary_scores.py` metrics from `results.jsonl`."""
    rows: list[dict[str, Any]] = []
    with results_path.open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        return {
            "total_images": 0,
            "total_prompts": 0,
            "correct_images_pct": 0.0,
            "correct_prompts_pct": 0.0,
            "overall": 0.0,
            "overall_raw": 0.0,
            "tasks": {},
        }

    total_images = len(rows)
    correct_images = sum(1 for r in rows if bool(r.get("correct")))
    by_meta: dict[str, bool] = {}
    by_tag: dict[str, list[bool]] = {}
    for r in rows:
        ok = bool(r.get("correct"))
        mkey = str(r.get("metadata", ""))
        by_meta[mkey] = by_meta.get(mkey, False) or ok
        tag = str(r.get("tag", ""))
        by_tag.setdefault(tag, []).append(ok)

    total_prompts = len(by_meta)
    correct_images_pct = (correct_images / total_images) * 100.0
    correct_prompts_pct = (sum(1 for v in by_meta.values() if v) / max(1, total_prompts)) * 100.0

    tasks: dict[str, dict[str, Any]] = {}
    task_scores: list[float] = []
    for tag, flags in by_tag.items():
        n_tag = len(flags)
        c_tag = sum(1 for v in flags if v)
        mean_val = c_tag / max(1, n_tag)
        task_scores.append(mean_val)
        tasks[tag] = {
            "accuracy_pct": round(mean_val * 100.0, 2),
            "correct": c_tag,
            "total": n_tag,
        }
    overall = (sum(task_scores) / len(task_scores)) if task_scores else 0.0
    return {
        "total_images": total_images,
        "total_prompts": total_prompts,
        "correct_images_pct": round(correct_images_pct, 2),
        "correct_prompts_pct": round(correct_prompts_pct, 2),
        "overall": round(overall * 100.0, 2),
        "overall_raw": round(overall, 5),
        "tasks": tasks,
    }


def score_single_arm(
    image_dir: Path,
    outfile: Path,
    *,
    geneval_eval_dir: str,
    model_path: str,
    model_config: str,
    clip_pretrained: str,
    workers: int,
    threads_per_worker: int,
    node_rank: int = 0,
    num_nodes: int = 1,
    merge_only: bool = False,
    overwrite: bool = False,
    executor: ProcessPoolExecutor | None = None,
) -> dict[str, Any] | None:
    """Score one official GenEval directory (`00000..00552/samples/*.png`)."""
    outfile.parent.mkdir(parents=True, exist_ok=True)
    summary_path = outfile.with_suffix(".summary.json")

    if not overwrite and num_nodes == 1 and outfile.is_file() and summary_path.is_file():
        return json.loads(summary_path.read_text(encoding="utf-8"))

    if num_nodes > 1 and merge_only:
        shard_files = [
            outfile.with_name(f"{outfile.stem}.node{r:02d}{outfile.suffix}")
            for r in range(num_nodes)
        ]
        missing = [str(p) for p in shard_files if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing node shard files for merge: {missing}")
        rows: list[str] = []
        for sf in shard_files:
            with sf.open("r", encoding="utf-8") as fp:
                for line in fp:
                    if line.strip():
                        rows.append(line.rstrip("\n"))
        tmp = outfile.with_suffix(".jsonl.tmp")
        tmp.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
        os.replace(tmp, outfile)
        summary = summarize_results(outfile)
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary

    folders = sorted(
        [str(p) for p in image_dir.iterdir() if p.is_dir() and (p / "metadata.jsonl").is_file()]
    )
    if not folders:
        raise RuntimeError(f"No valid GenEval prompt directories found under {image_dir}")

    if num_nodes > 1:
        my_folders = [f for i, f in enumerate(folders) if i % num_nodes == node_rank]
        target_out = outfile.with_name(f"{outfile.stem}.node{node_rank:02d}{outfile.suffix}")
        if not overwrite and target_out.is_file():
            print(f"[skip] shard exists: {target_out}", flush=True)
            return None
    else:
        my_folders = folders
        target_out = outfile

    eff_workers = max(1, min(int(workers), len(my_folders)))
    chunks: list[list[str]] = [[] for _ in range(eff_workers)]
    for i, folder in enumerate(my_folders):
        chunks[i % eff_workers].append(folder)

    t0 = time.perf_counter()
    print(
        f"[mmdet] scoring {image_dir.name}: {len(my_folders)} prompts "
        f"(node {node_rank}/{num_nodes}, workers={eff_workers}, threads={threads_per_worker})",
        flush=True,
    )
    all_rows: list[dict[str, Any]] = []
    if executor is not None:
        futs = [executor.submit(_score_prompt_chunk, ch) for ch in chunks if ch]
        done = 0
        for fut in as_completed(futs):
            all_rows.extend(fut.result())
            done += 1
            if done % max(1, len(futs) // 4) == 0 or done == len(futs):
                print(
                    f"  [{image_dir.name}] {done}/{len(futs)} worker chunks done "
                    f"({len(all_rows)} imgs, {time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )
    elif eff_workers == 1:
        _prewarm_yapf_cache()
        _init_worker(geneval_eval_dir, model_path, model_config, clip_pretrained, threads_per_worker)
        all_rows = _score_prompt_chunk(chunks[0])
    else:
        _prewarm_yapf_cache()
        with ProcessPoolExecutor(
            max_workers=eff_workers,
            initializer=_init_worker,
            initargs=(geneval_eval_dir, model_path, model_config, clip_pretrained, threads_per_worker),
        ) as ex:
            futs = [ex.submit(_score_prompt_chunk, ch) for ch in chunks if ch]
            done = 0
            for fut in as_completed(futs):
                all_rows.extend(fut.result())
                done += 1
                if done % max(1, len(futs) // 4) == 0 or done == len(futs):
                    print(
                        f"  [{image_dir.name}] {done}/{len(futs)} worker chunks done "
                        f"({len(all_rows)} imgs, {time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )

    all_rows.sort(key=lambda r: str(r.get("filename", "")))
    tmp = target_out.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as fp:
        for row in all_rows:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, target_out)
    elapsed = time.perf_counter() - t0
    print(
        f"[mmdet] finished {image_dir.name} ({len(all_rows)} imgs) in {elapsed:.1f}s -> {target_out}",
        flush=True,
    )

    if num_nodes == 1:
        summary = summarize_results(target_out)
        summary["score_wall_sec"] = round(elapsed, 2)
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary
    return None


def _format_suite_markdown(suite_results: dict[str, dict[str, Any]], timing_map: dict[str, Any]) -> str:
    task_cols = ["single_object", "two_object", "counting", "colors", "position", "color_attr"]
    lines = [
        "# Official GenEval (`mmdet` Mask2Former + OpenAI ViT-L-14) Leaderboard",
        "",
        "| Arm | Images | **Overall ↑** | 1-Obj | 2-Obj | Count | Colors | Position | ColorAttr | Avg Wall (s) ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, summ in sorted(suite_results.items()):
        tasks = summ.get("tasks", {})
        vals = [f"`{tasks.get(t, {}).get('accuracy_pct', 0.0):.2f}%`" for t in task_cols]
        wall = timing_map.get(arm, {}).get("mean_wall_sec")
        wall_str = f"`{wall:.2f} s`" if isinstance(wall, (int, float)) else "—"
        lines.append(
            f"| `{arm}` | {summ.get('total_images', 0)} | **`{summ.get('overall', 0.0):.2f}%`** | "
            + " | ".join(vals)
            + f" | {wall_str} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image-dir", default=None, help="Single official GenEval arm directory")
    p.add_argument("--outfile", default=None, help="Output results.jsonl path for --image-dir")
    p.add_argument(
        "--suite-root",
        default=None,
        help="Suite root directory containing multiple arm subdirs (`arms/<arm_name>/00000/...`)",
    )
    p.add_argument("--geneval-dir", default=DEFAULT_GENEVAL_DIR)
    p.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    p.add_argument("--model-config", default=DEFAULT_MODEL_CONFIG)
    p.add_argument("--clip-pretrained", default=DEFAULT_CLIP_PT)
    p.add_argument("--workers", type=int, default=48, help="Parallel CPU workers per node")
    p.add_argument("--threads-per-worker", type=int, default=4, help="OMP threads per CPU worker")
    p.add_argument("--node-rank", type=int, default=0)
    p.add_argument("--num-nodes", type=int, default=1)
    p.add_argument("--merge-only", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    geneval_eval_dir = str(Path(args.geneval_dir) / "evaluation")
    if args.image_dir:
        img_dir = Path(args.image_dir).resolve()
        out_path = Path(args.outfile).resolve() if args.outfile else (img_dir.parent / f"{img_dir.name}_mmdet.jsonl")
        summary = score_single_arm(
            img_dir,
            out_path,
            geneval_eval_dir=geneval_eval_dir,
            model_path=args.model_path,
            model_config=args.model_config,
            clip_pretrained=args.clip_pretrained,
            workers=args.workers,
            threads_per_worker=args.threads_per_worker,
            node_rank=args.node_rank,
            num_nodes=args.num_nodes,
            merge_only=args.merge_only,
            overwrite=args.overwrite,
        )
        if summary is not None:
            print(json.dumps(summary, indent=2), flush=True)
        return

    if not args.suite_root:
        raise SystemExit("Pass either --image-dir or --suite-root")

    suite_root = Path(args.suite_root).resolve()
    arms_dir = suite_root / "arms" if (suite_root / "arms").is_dir() else suite_root
    score_dir = suite_root / "mmdet_scores"
    score_dir.mkdir(parents=True, exist_ok=True)

    arm_dirs = sorted(
        [
            d
            for d in arms_dir.iterdir()
            if d.is_dir() and any((sub / "metadata.jsonl").is_file() for sub in d.iterdir() if sub.is_dir())
        ]
    )
    if not arm_dirs:
        raise SystemExit(f"No valid GenEval arm subdirectories found under {arms_dir}")

    suite_summaries: dict[str, dict[str, Any]] = {}
    need_pool = (not args.merge_only) and int(args.workers) > 1
    if need_pool:
        # Reuse a single worker pool across all arms so Mask2Former + ViT-L-14 load ONCE per node.
        max_arm_prompts = max(
            1,
            max(
                sum(1 for sub in adir.iterdir() if sub.is_dir() and (sub / "metadata.jsonl").is_file())
                for adir in arm_dirs
            ),
        )
        per_node_est = max(1, (max_arm_prompts + int(args.num_nodes) - 1) // int(args.num_nodes))
        pool_workers = max(1, min(int(args.workers), per_node_est))
    else:
        pool_workers = 1

    if need_pool and pool_workers > 1:
        _prewarm_yapf_cache()
        with ProcessPoolExecutor(
            max_workers=pool_workers,
            initializer=_init_worker,
            initargs=(
                geneval_eval_dir,
                args.model_path,
                args.model_config,
                args.clip_pretrained,
                args.threads_per_worker,
            ),
        ) as ex:
            for adir in arm_dirs:
                out_jsonl = score_dir / f"{adir.name}.jsonl"
                summ = score_single_arm(
                    adir,
                    out_jsonl,
                    geneval_eval_dir=geneval_eval_dir,
                    model_path=args.model_path,
                    model_config=args.model_config,
                    clip_pretrained=args.clip_pretrained,
                    workers=pool_workers,
                    threads_per_worker=args.threads_per_worker,
                    node_rank=args.node_rank,
                    num_nodes=args.num_nodes,
                    merge_only=args.merge_only,
                    overwrite=args.overwrite,
                    executor=ex,
                )
                if summ is not None:
                    suite_summaries[adir.name] = summ
    else:
        for adir in arm_dirs:
            out_jsonl = score_dir / f"{adir.name}.jsonl"
            summ = score_single_arm(
                adir,
                out_jsonl,
                geneval_eval_dir=geneval_eval_dir,
                model_path=args.model_path,
                model_config=args.model_config,
                clip_pretrained=args.clip_pretrained,
                workers=args.workers,
                threads_per_worker=args.threads_per_worker,
                node_rank=args.node_rank,
                num_nodes=args.num_nodes,
                merge_only=args.merge_only,
                overwrite=args.overwrite,
            )
            if summ is not None:
                suite_summaries[adir.name] = summ

    if suite_summaries:
        timing_map: dict[str, Any] = {}
        tpath = suite_root / "timing_summary.json"
        if tpath.is_file():
            try:
                timing_map = json.loads(tpath.read_text(encoding="utf-8")).get("arms", {})
            except Exception:
                timing_map = {}
        (suite_root / "summary_mmdet.json").write_text(
            json.dumps(suite_summaries, indent=2) + "\n", encoding="utf-8"
        )
        md = _format_suite_markdown(suite_summaries, timing_map)
        (suite_root / "summary_mmdet.md").write_text(md, encoding="utf-8")
        print(md, flush=True)


if __name__ == "__main__":
    main()
