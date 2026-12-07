#!/usr/bin/env python3
"""Launch 64-NPU offline VAE latent pre-encoding across all 4 ModelArts nodes and write preencode_index.json."""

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
U15_PY = "/data/zyd_workspace/bagel-LatentCoT/venvs/u15-NPU/bin/python"
PYPATH = f"{CODE}:/data/zyd_workspace/zimage-isochronic-correction/src:/data/zyd_workspace/bagel-LatentCoT/venvs/sd35-deps"


def _hosts() -> list[str]:
    hosts = [h.strip() for h in os.environ.get("VC_WORKER_HOSTS", "").split(",") if h.strip()]
    if len(hosts) != 4:
        raise ValueError(f"Expected 4 hosts in VC_WORKER_HOSTS, got {len(hosts)}")
    return hosts


def _remote(host: str, index: int, command: str) -> list[str]:
    if index == 0:
        return ["bash", "-c", command]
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
        "-c",
        shlex.quote(command),
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--manifest-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    hosts = _hosts() if not args.dry_run else ["node0", "node1", "node2", "node3"]
    out_dir = Path(args.out_dir)
    log_dir = out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    procs = []
    for nidx, host in enumerate(hosts):
        cmd_lines = [
            "set -eo pipefail",
            "source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true",
            f"export PYTHONPATH={shlex.quote(PYPATH)}:${{PYTHONPATH:-}} TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2",
            "pids=()",
        ]
        for dev in range(16):
            shard = nidx * 16 + dev
            cmd_lines.append(
                f"ASCEND_RT_VISIBLE_DEVICES={dev} {shlex.quote(U15_PY)} -u "
                f"{shlex.quote(str(CODE / 'scripts/preencode_latents64.py'))} "
                f"--config {shlex.quote(args.config)} "
                f"--manifest-dir {shlex.quote(args.manifest_dir)} "
                f"--out-dir {shlex.quote(str(out_dir))} "
                f"--shard-idx {shard} --split {shlex.quote(args.split)} "
                f"--batch-size {int(args.batch_size)} --num-workers {int(args.num_workers)} --device npu:0 "
                f"> {shlex.quote(str(log_dir / f'shard_{shard:03d}.log'))} 2>&1 & pids+=($!)"
            )
        cmd_lines.append('ec=0; for p in "${pids[@]}"; do wait "$p" || ec=1; done; exit $ec')
        script_path = log_dir / f"node{nidx}.sh"
        script_path.write_text("#!/usr/bin/env bash\n" + "\n".join(cmd_lines) + "\n", encoding="utf-8")
        script_path.chmod(0o755)
        if args.dry_run:
            print(f"[dry-run] node{nidx} ({host}) -> bash {script_path}")
        else:
            procs.append((nidx, host, subprocess.Popen(_remote(host, nidx, f"bash {shlex.quote(str(script_path))}"))))

    if args.dry_run:
        return

    failed = []
    for nidx, host, proc in procs:
        rc = proc.wait()
        if rc != 0:
            failed.append((nidx, host, rc))
    if failed:
        raise RuntimeError(f"Pre-encoding failed on nodes: {failed}. Check {log_dir}")

    done_files = sorted(glob.glob(str(out_dir / "shard_*.done.json")))
    if len(done_files) != 64:
        raise RuntimeError(f"Expected 64 done shards, found {len(done_files)}")

    shards_meta = [json.loads(Path(fp).read_text(encoding="utf-8")) for fp in done_files]
    index = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_seconds": round(time.time() - t0, 2),
        "adapter": shards_meta[0]["adapter"],
        "width": shards_meta[0]["width"],
        "height": shards_meta[0]["height"],
        "latent_shape": shards_meta[0]["latent_shape"],
        "storage_dtype": shards_meta[0]["storage_dtype"],
        "num_shards": len(shards_meta),
        "total_encoded": sum(int(s["count"]) for s in shards_meta),
        "total_skipped_ar": sum(int(s["skipped_ar"]) for s in shards_meta),
        "total_skipped_io": sum(int(s["skipped_io"]) for s in shards_meta),
        "shards": shards_meta,
    }
    (out_dir / "preencode_index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    print("[preencode64] ALL 64 SHARDS COMPLETE:\n" + json.dumps({k: v for k, v in index.items() if k != "shards"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
