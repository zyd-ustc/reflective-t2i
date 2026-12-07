#!/usr/bin/env python3
"""Launch Phase 2 64-NPU local vLLM-Ascend cleaning stages across all 4 ModelArts nodes."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import time


CODE = Path(__file__).resolve().parent.parent
QWEN_PE_ENV = "/data/zyd_workspace/qwen_pe/code/unimoe-benchmark-supplement/scripts/qwen_pe_env_shared.sh"
U15_PY = "/data/zyd_workspace/bagel-LatentCoT/venvs/u15-NPU/bin/python"
DEFAULT_ROOT = "/data/zyd_workspace/isochronic_data_20261107/planA_clean1m_phase2_20261206"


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


def _check_all_idle(hosts: list[str]) -> None:
    for idx, host in enumerate(hosts):
        res = subprocess.run(
            _remote(host, idx, "npu-smi info | grep -c 'No running processes found in NPU '"),
            capture_output=True,
            text=True,
            timeout=60,
        )
        idle = res.stdout.strip().splitlines()[-1] if (res.returncode == 0 and res.stdout.strip()) else "0"
        if idle != "8":
            raise RuntimeError(f"Host node{idx} ({host}) not idle ({idle}/8 NPU packages)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["vlm", "text"], required=True)
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--model", required=True)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--gpu-util", type=float, default=0.82)
    ap.add_argument("--skip-preflight", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    hosts = _hosts() if not args.dry_run else ["node0", "node1", "node2", "node3"]
    root = Path(args.root)
    log_dir = root / f"logs_{args.stage}"
    log_dir.mkdir(parents=True, exist_ok=True)

    if not args.dry_run and not args.skip_preflight:
        _check_all_idle(hosts)

    for node_idx, host in enumerate(hosts):
        lines = [
            "set -eo pipefail",
            f"mkdir -p {shlex.quote(str(log_dir))}",
            "PIDS=()",
        ]
        if args.stage == "text":
            lines.insert(1, f"source {shlex.quote(QWEN_PE_ENV)} 2>/dev/null")
        else:
            lines.insert(1, "export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True")
        for dev in range(16):
            rank = node_idx * 16 + dev
            if args.stage == "vlm":
                bsz = args.batch_size or 8
                cmd = (
                    f"ASCEND_RT_VISIBLE_DEVICES={dev} nohup {shlex.quote(U15_PY)} -u "
                    f"{shlex.quote(str(CODE / 'scripts/phase2_stage2_vlm_caption64.py'))} "
                    f"--input {shlex.quote(str(root / 'stage1_needs_vlm.jsonl'))} "
                    f"--out-dir {shlex.quote(str(root / 'stage2_vlm'))} "
                    f"--model {shlex.quote(args.model)} "
                    f"--device npu:0 --rank {rank} --world 64 --batch-size {bsz} "
                    f"> {shlex.quote(str(log_dir / f'rank_{rank:02d}.log'))} 2>&1 < /dev/null &"
                )
            else:
                bsz = args.batch_size or 256
                cmd = (
                    f"ASCEND_RT_VISIBLE_DEVICES={dev} nohup python3 -u "
                    f"{shlex.quote(str(CODE / 'scripts/phase2_stage3_text_clean64.py'))} "
                    f"--stage1-dir {shlex.quote(str(root / 'stage1_joined'))} "
                    f"--out-dir {shlex.quote(str(root / 'stage3_text'))} "
                    f"--model {shlex.quote(args.model)} "
                    f"--shard-idx {rank} --batch-size {bsz} --gpu-util {args.gpu_util} "
                    f"> {shlex.quote(str(log_dir / f'shard_{rank:03d}.log'))} 2>&1 < /dev/null &"
                )
            lines.append(cmd)
            lines.append("PIDS+=($!)")
            lines.append("sleep 1")
        lines.append(f"printf '%s\\n' \"${{PIDS[@]}}\" > {shlex.quote(str(log_dir / f'node{node_idx}.pids'))}")
        lines.append(f"echo launched node{node_idx} with ${{#PIDS[@]}} workers")
        node_script = log_dir / f"launch_node{node_idx}.sh"
        node_script.write_text("#!/usr/bin/env bash\n" + "\n".join(lines) + "\n", encoding="utf-8")
        node_script.chmod(0o755)

        if args.dry_run:
            print(f"[dry-run] node{node_idx} ({host}) -> bash {node_script}")
        else:
            res = subprocess.run(_remote(host, node_idx, f"bash {shlex.quote(str(node_script))}"), capture_output=True, text=True, timeout=180)
            if res.returncode != 0:
                raise RuntimeError(f"Failed launching node{node_idx} ({host}):\n{res.stdout}\n{res.stderr}")
            print(f"[launch] node{node_idx} ({host}): {res.stdout.strip()}", flush=True)

    print(f"[launch] All 4 nodes (64 NPUs) started for stage={args.stage}. Logs: {log_dir}", flush=True)


if __name__ == "__main__":
    main()
