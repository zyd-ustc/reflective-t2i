"""Launch reflective_t2i_v1 64-NPU DDP training on four 16-chip workers."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

CODE = Path(__file__).resolve().parent.parent
WORKSPACE = Path(os.environ.get("REFLECTIVE_WORKSPACE", CODE.parents[1]))
DEFAULT_PY = os.environ.get("REFLECTIVE_PY", str(WORKSPACE / "venvs/u15-NPU/bin/python"))
DEFAULT_ZIMAGE_CORE = os.environ.get("ZIMAGE_CORE_SRC", "/data/zyd_workspace/zimage-isochronic-correction/src")
DEFAULT_SD35_DEPS = os.environ.get("SD35_DEPS_PATH", str(WORKSPACE / "venvs/sd35-deps"))


def _remote(host: str, index: int, command: str) -> list[str]:
    if index == 0:
        return ["bash", "-lc", command]
    return [
        "ssh", "-p", "2222", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
        "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
        "root@" + host, "bash", "-lc", shlex.quote(command),
    ]


def _preflight(hosts: list[str], output: Path, *, resuming: bool) -> None:
    if output.exists() and not resuming:
        raise ValueError(f"Output directory already exists (pass --resume or pick a fresh --output): {output}")
    for idx, host in enumerate(hosts):
        res = subprocess.run(
            _remote(host, idx, "npu-smi info | grep -c 'No running processes found in NPU '"),
            capture_output=True,
            text=True,
            timeout=120,
        )
        if res.returncode != 0:
            raise RuntimeError(f"NPU preflight failed on {host}: {res.stderr}")
        idle = res.stdout.strip().splitlines()[-1] if res.stdout.strip() else "0"
        if idle != "8":
            raise RuntimeError(f"Host {host} not fully idle ({idle}/8 NPU packages)")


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


def _wait_for_run(hosts: list[str], output: Path, log_dir: Path, poll_s: int = 30) -> None:
    pid_file = log_dir / "node0.pid"
    complete_file = output / "complete.json"
    for _ in range(30):
        if pid_file.exists():
            break
        time.sleep(1)
    if not pid_file.exists():
        raise RuntimeError(f"Missing node0 pid file after launch: {pid_file}")
    pid = int(pid_file.read_text(encoding="utf-8").strip())
    while True:
        try:
            os.kill(pid, 0)
            alive = True
        except ProcessLookupError:
            alive = False
        except PermissionError:
            alive = True
        if not alive:
            break
        time.sleep(poll_s)
    if not complete_file.exists():
        raise RuntimeError(f"64-NPU training exited without complete.json (check {log_dir / 'node0.log'})")
    _wait_all_idle(hosts, timeout_s=180)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, help="Path to reflective_t2i_v1 64-NPU JSON config")
    p.add_argument("--output", required=True, help="Output directory for checkpoints and logs")
    p.add_argument("--manifest", default=None, help="Optional manifest glob override")
    p.add_argument("--preencoded-dir", default=None, help="Optional pre-encoded bf16 latent directory")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--save-every", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--micro-batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--lr-final", type=float, default=None)
    p.add_argument("--warmup-steps", type=int, default=None)
    p.add_argument("--rollout-warmup-steps", type=int, default=None)
    p.add_argument("--move-oversample", type=int, default=None)
    p.add_argument("--count-remove-oversample", type=int, default=None)
    p.add_argument("--count-add-oversample", type=int, default=None)
    p.add_argument("--short-target-prompt-prob", type=float, default=None)
    p.add_argument("--filter-style", action="store_true")
    p.add_argument("--filter-ambiguous", action="store_true")
    p.add_argument("--require-target-caption", action="store_true")
    p.add_argument("--require-scene-in-cond", action="store_true")
    p.add_argument("--fixed-start-progress", type=float, default=None)
    p.add_argument("--init-weights", default=None, help="Warm-start corrector EMA weights (.pt)")
    p.add_argument("--resume", default=None)
    p.add_argument("--master-port", type=int, default=30051)
    p.add_argument("--code", default=str(CODE))
    p.add_argument("--python", default=DEFAULT_PY)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--skip-preflight", action="store_true")
    p.add_argument("--wait", action="store_true", help="Block until training finishes and verify complete.json")
    args = p.parse_args()

    cfg_path = Path(args.config).resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("protocol") != "reflective_t2i_v1":
        raise ValueError(f"Expected reflective_t2i_v1 config, got {cfg.get('protocol')}")

    tcfg = dict(cfg["training"])

    vc_hosts = [item.strip() for item in os.environ.get("VC_WORKER_HOSTS", "").split(",") if item.strip()]
    hosts = vc_hosts if (not args.dry_run or len(vc_hosts) == 4) else ["node0", "node1", "node2", "node3"]
    if len(hosts) != 4:
        raise ValueError(f"Expected 4 hosts in VC_WORKER_HOSTS, got {len(hosts)}")
    output = Path(args.output).resolve()
    log_dir = output.with_name(output.name + "_logs")
    code = Path(args.code).resolve()
    helper = code / "scripts/start_train_node.py"

    manifest = args.manifest or tcfg.get("manifest_glob")
    preencoded_dir = args.preencoded_dir if args.preencoded_dir is not None else (
        None if args.manifest is not None else tcfg.get("preencoded_dir")
    )
    max_steps = args.max_steps if args.max_steps is not None else int(tcfg.get("max_steps", 5000))
    save_every = args.save_every if args.save_every is not None else int(tcfg.get("save_every", 1000))
    grad_accum = args.grad_accum if args.grad_accum is not None else int(tcfg.get("grad_accum", 2))
    micro_batch_size = args.micro_batch_size if args.micro_batch_size is not None else tcfg.get("micro_batch_size", 2)
    lr = args.lr if args.lr is not None else tcfg.get("lr")
    lr_final = args.lr_final if args.lr_final is not None else tcfg.get("lr_final")
    warmup_steps = args.warmup_steps if args.warmup_steps is not None else tcfg.get("warmup_steps")
    rollout_warmup_steps = args.rollout_warmup_steps if args.rollout_warmup_steps is not None else tcfg.get("rollout_warmup_steps")
    move_oversample = args.move_oversample if args.move_oversample is not None else tcfg.get("move_oversample")
    count_remove_oversample = (
        args.count_remove_oversample if args.count_remove_oversample is not None else tcfg.get("count_remove_oversample")
    )
    count_add_oversample = (
        args.count_add_oversample if args.count_add_oversample is not None else tcfg.get("count_add_oversample")
    )
    short_target_prompt_prob = (
        args.short_target_prompt_prob
        if args.short_target_prompt_prob is not None
        else tcfg.get("short_target_prompt_prob")
    )
    filter_style = bool(args.filter_style or tcfg.get("filter_style", True))
    filter_ambiguous = bool(args.filter_ambiguous or tcfg.get("filter_ambiguous", True))
    require_target_caption = bool(args.require_target_caption or tcfg.get("require_target_caption", True))
    require_scene_in_cond = bool(args.require_scene_in_cond or tcfg.get("require_scene_in_cond", True))
    fixed_start = args.fixed_start_progress if args.fixed_start_progress is not None else tcfg.get("fixed_start_progress")

    py_path = f"{code}:{cfg['generator'].get('zimage_core_src') or DEFAULT_ZIMAGE_CORE}:{DEFAULT_SD35_DEPS}"
    launch_env = {
        "PYTHONPATH": py_path,
        "PYTHONUNBUFFERED": "1",
        "ASCEND_RT_VISIBLE_DEVICES": ",".join(str(i) for i in range(16)),
        "HCCL_NPU_SOCKET_PORT_RANGE": "auto",
        "HCCL_IF_BASE_PORT": "64720",
        "HCCL_CONNECT_TIMEOUT": "3600",
        "HCCL_EXEC_TIMEOUT": "600",
        "OMP_NUM_THREADS": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    }
    env_text = " ".join(f"{k}={shlex.quote(v)}" for k, v in launch_env.items())

    launches = []
    for idx, host in enumerate(hosts):
        cmd = [
            args.python, "-m", "torch.distributed.run",
            "--nnodes=4", "--nproc_per_node=16",
            f"--node_rank={idx}", f"--master_addr={hosts[0]}",
            f"--master_port={args.master_port}",
            str(code / "scripts/run_reflective_t2i.py"), "train",
            "--config", str(cfg_path),
            "--out", str(output),
            "--max-steps", str(max_steps),
            "--save-every", str(save_every),
            "--grad-accum", str(grad_accum),
            "--device", "npu:0",
        ]
        if preencoded_dir:
            cmd += ["--preencoded-dir", str(preencoded_dir)]
        elif manifest:
            cmd += ["--manifest", str(manifest)]
        if micro_batch_size is not None:
            cmd += ["--micro-batch-size", str(micro_batch_size)]
        if lr is not None:
            cmd += ["--lr", str(lr)]
        if lr_final is not None:
            cmd += ["--lr-final", str(lr_final)]
        if warmup_steps is not None:
            cmd += ["--warmup-steps", str(warmup_steps)]
        if rollout_warmup_steps is not None:
            cmd += ["--rollout-warmup-steps", str(rollout_warmup_steps)]
        if move_oversample is not None:
            cmd += ["--move-oversample", str(move_oversample)]
        if count_remove_oversample is not None:
            cmd += ["--count-remove-oversample", str(count_remove_oversample)]
        if count_add_oversample is not None:
            cmd += ["--count-add-oversample", str(count_add_oversample)]
        if short_target_prompt_prob is not None:
            cmd += ["--short-target-prompt-prob", str(short_target_prompt_prob)]
        if filter_style:
            cmd += ["--filter-style"]
        if filter_ambiguous:
            cmd += ["--filter-ambiguous"]
        if require_target_caption:
            cmd += ["--require-target-caption"]
        if require_scene_in_cond:
            cmd += ["--require-scene-in-cond"]
        if fixed_start is not None:
            cmd += ["--fixed-start-progress", str(fixed_start)]
        if args.init_weights:
            cmd += ["--init-weights", str(Path(args.init_weights).resolve())]
        if args.resume:
            cmd += ["--resume", str(Path(args.resume).resolve())]

        log_file = log_dir / f"node{idx}.log"
        pid_file = log_dir / f"node{idx}.pid"
        helper_cmd = [args.python, str(helper), "--log", str(log_file), "--pid-file", str(pid_file), "--", *cmd]
        shell = f"cd {shlex.quote(str(code))}; env {env_text} {shlex.join(helper_cmd)}"
        launches.append({"node": idx, "host": host, "log": str(log_file), "pid_file": str(pid_file), "shell": shell})

    print(json.dumps({"output": str(output), "log_dir": str(log_dir), "launches": launches}, indent=2), flush=True)
    if args.dry_run:
        return
    if not args.skip_preflight:
        _preflight(hosts, output, resuming=bool(args.resume))

    log_dir.mkdir(parents=True, exist_ok=True)
    for item in launches:
        res = subprocess.run(_remote(item["host"], item["node"], item["shell"]), capture_output=True, text=True, timeout=60)
        if res.returncode != 0:
            raise RuntimeError(f"Failed to launch node {item['node']} ({item['host']}): {res.stderr}")
        time.sleep(0.5)
    print(f"Launched 64-NPU reflective_t2i_v1 training -> {output} (logs: {log_dir})", flush=True)
    if args.wait:
        _wait_for_run(hosts, output, log_dir)
        print(f"Completed 64-NPU training -> {output}", flush=True)


if __name__ == "__main__":
    main()
