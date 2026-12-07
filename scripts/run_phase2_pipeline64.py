#!/usr/bin/env python3
"""End-to-end 64-NPU orchestrator for Phase 2 Data & Condition Purity pipeline.

Runs sequentially across all 4 ModelArts nodes (64 Ascend 910C NPUs):
  1. Stage 1: L_edit_final.jsonl zero-cost caption join (skipped if stage1_summary.json exists unless --force-stage1)
  2. Stage 2: 64-NPU Qwen3-VL-8B-Instruct 2-image captioning for residual rows missing captions (~8-10 min)
  3. Stage 3: 64-NPU Qwen3-8B vLLM-Ascend text cleaning & short_target_prompt distillation (~8-10 min)
  4. Stage 4: Merge into final_manifests/manifest_000..063.jsonl + invariant verification + PHASE2_COMPLETE.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
import shlex
import subprocess
import time


CODE = Path(__file__).resolve().parent.parent
DEFAULT_ROOT = "/data/zyd_workspace/isochronic_data_20261107/planA_clean1m_phase2_20261206"
DEFAULT_VLM_MODEL = "/data/zyd_workspace/models/Qwen3-VL-8B-Instruct"
DEFAULT_TEXT_MODEL = "/data/ltj/modelscope/Qwen3-8B"


def _hosts() -> list[str]:
    hosts = [h.strip() for h in os.environ.get("VC_WORKER_HOSTS", "").split(",") if h.strip()]
    if len(hosts) != 4:
        raise ValueError(f"Expected 4 hosts in VC_WORKER_HOSTS, got {len(hosts)}")
    return hosts


def _remote(host: str, index: int, command: str) -> list[str]:
    if index == 0:
        return ["bash", "-lc", command]
    return [
        "ssh",
        "-p",
        "2222",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=15",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "root@" + host,
        "bash",
        "-lc",
        shlex.quote(command),
    ]


def _count_alive(hosts: list[str], log_dir: Path) -> int:
    alive_total = 0
    for idx, host in enumerate(hosts):
        pid_file = log_dir / f"node{idx}.pids"
        if not pid_file.exists():
            continue
        pids = [p.strip() for p in pid_file.read_text(encoding="utf-8").splitlines() if p.strip().isdigit()]
        if not pids:
            continue
        check_cmd = "c=0; for p in " + " ".join(pids) + "; do kill -0 $p 2>/dev/null && c=$((c+1)); done; echo $c"
        res = subprocess.run(_remote(host, idx, check_cmd), capture_output=True, text=True, timeout=60)
        if res.returncode == 0 and res.stdout.strip():
            alive_total += int(res.stdout.strip().splitlines()[-1])
    return alive_total


def _wait_all_idle(hosts: list[str], timeout_s: int = 180) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        all_ok = True
        for idx, host in enumerate(hosts):
            res = subprocess.run(
                _remote(host, idx, "npu-smi info | grep -c 'No running processes found in NPU '"),
                capture_output=True,
                text=True,
                timeout=60,
            )
            idle = res.stdout.strip().splitlines()[-1] if (res.returncode == 0 and res.stdout.strip()) else "0"
            if idle != "8":
                all_ok = False
                break
        if all_ok:
            return
        time.sleep(10)


def _count_lines(pattern: str) -> int:
    total = 0
    for fn in glob.glob(pattern):
        with open(fn, "rb") as f:
            total += sum(1 for _ in f)
    return total


def _wait_stage(hosts: list[str], stage: str, root: Path, target_rows: int, poll_s: int = 20) -> None:
    log_dir = root / f"logs_{stage}"
    out_pat = str(root / "stage2_vlm" / "vlm_shard_*.jsonl") if stage == "vlm" else str(root / "stage3_text" / "text_shard_*.jsonl")
    t0 = time.time()
    while True:
        alive = _count_alive(hosts, log_dir)
        done = _count_lines(out_pat)
        elapsed = time.time() - t0
        rate = done / max(elapsed, 1.0)
        pct = 100.0 * done / max(1, target_rows)
        print(
            f"[phase2-orch stage={stage}] alive={alive}/64 done={done:,}/{target_rows:,} ({pct:.1f}%) "
            f"rate={rate:.1f} rows/s elapsed={elapsed/60:.1f}m",
            flush=True,
        )
        if alive == 0:
            break
        time.sleep(poll_s)

    # Check worker logs for COMPLETE markers
    expected_logs = sorted(glob.glob(str(log_dir / ("rank_*.log" if stage == "vlm" else "shard_*.log"))))
    incomplete = []
    for lf in expected_logs:
        txt = Path(lf).read_text(encoding="utf-8", errors="ignore")
        if "COMPLETE " not in txt and "DONE (nothing left)" not in txt:
            incomplete.append(Path(lf).name)
    if incomplete:
        raise RuntimeError(f"Stage {stage} finished with {len(incomplete)} incomplete workers: {incomplete[:10]}")
    _wait_all_idle(hosts, timeout_s=180)
    print(f"[phase2-orch stage={stage}] ALL 64 workers COMPLETE and NPUs idle!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--vlm-model", default=DEFAULT_VLM_MODEL)
    ap.add_argument("--text-model", default=DEFAULT_TEXT_MODEL)
    ap.add_argument("--vlm-batch-size", type=int, default=8)
    ap.add_argument("--text-batch-size", type=int, default=256)
    ap.add_argument("--force-stage1", action="store_true")
    ap.add_argument("--skip-vlm", action="store_true")
    ap.add_argument("--skip-text", action="store_true")
    args = ap.parse_args()

    t_start = time.time()
    root = Path(args.root)
    hosts = _hosts()

    # 1. Stage 1: L_edit_final caption recovery
    s1_summary_path = root / "stage1_summary.json"
    if args.force_stage1 or not s1_summary_path.exists():
        print("[phase2-orch] Running Stage 1 (L_edit_final caption recovery)...", flush=True)
        subprocess.run(
            ["python3", "-u", str(CODE / "scripts/phase2_stage1_join_captions.py"), "--out-dir", str(root)],
            check=True,
        )
    s1 = json.loads(s1_summary_path.read_text(encoding="utf-8"))
    vlm_target = int(s1["needs_vlm_rows"])
    text_target = int(s1["total_rows"]) - int(s1["still_miss_tgt"])
    print(f"[phase2-orch] Stage 1 ready: total={s1['total_rows']:,} vlm_target={vlm_target:,} text_target={text_target:,}", flush=True)

    # 2. Stage 2: 64-NPU Qwen3-VL-8B-Instruct
    if not args.skip_vlm and vlm_target > 0:
        print(f"[phase2-orch] Launching Stage 2 (64-NPU VLM captioning for {vlm_target:,} rows)...", flush=True)
        subprocess.run(
            [
                "python3",
                "-u",
                str(CODE / "scripts/launch_phase2_clean64.py"),
                "--stage",
                "vlm",
                "--root",
                str(root),
                "--model",
                args.vlm_model,
                "--batch-size",
                str(args.vlm_batch_size),
            ],
            check=True,
        )
        _wait_stage(hosts, "vlm", root, vlm_target, poll_s=20)

    # 3. Stage 3: 64-NPU Qwen3-8B vLLM text cleaning
    if not args.skip_text:
        print(f"[phase2-orch] Launching Stage 3 (64-NPU Qwen3-8B text cleaning for {text_target:,} rows)...", flush=True)
        subprocess.run(
            [
                "python3",
                "-u",
                str(CODE / "scripts/launch_phase2_clean64.py"),
                "--stage",
                "text",
                "--root",
                str(root),
                "--model",
                args.text_model,
                "--batch-size",
                str(args.text_batch_size),
            ],
            check=True,
        )
        _wait_stage(hosts, "text", root, text_target, poll_s=20)

    # 4. Stage 4: Merge + verify
    print("[phase2-orch] Running Stage 4 (merge + invariant audit)...", flush=True)
    subprocess.run(
        ["python3", "-u", str(CODE / "scripts/phase2_stage4_merge.py"), "--root", str(root)],
        check=True,
    )
    final_summary = json.loads((root / "SUMMARY.json").read_text(encoding="utf-8"))
    marker = {
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_elapsed_seconds": round(time.time() - t_start, 2),
        "root": str(root),
        "manifest_glob": final_summary["manifest_glob"],
        "summary": final_summary,
    }
    (root / "PHASE2_COMPLETE.json").write_text(json.dumps(marker, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[phase2-orch] ALL STAGES COMPLETE in {(time.time()-t_start)/60:.1f}m! Marker: {root / 'PHASE2_COMPLETE.json'}", flush=True)


if __name__ == "__main__":
    main()
