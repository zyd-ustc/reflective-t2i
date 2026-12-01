"""Generator-agnostic State Corrector training step & production DDP loop for reflective_t2i_v1."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
from typing import Any

import torch
import torch.distributed as dist

from ..core.contracts import ConditionMode
from .losses import LossConfig, ReflectiveCorrectionLoss
from .rollout import RolloutConfig, build_training_batch_step


@dataclass
class TrainConfig:
    lr: float = 3e-5
    lr_final: float = 5e-6
    warmup_steps: int = 200
    weight_decay: float = 0.0
    betas: tuple[float, float] = (0.9, 0.95)
    ema_decay: float = 0.0
    gradient_clip: float = 1.0
    grad_accum: int = 1
    condition_mode: ConditionMode = "native_prompt_plus_feedback"
    save_every: int = 500
    keep_checkpoints: int = 4
    log_every: int = 10
    seed: int = 31
    rollout: RolloutConfig = field(default_factory=RolloutConfig)
    loss: LossConfig = field(default_factory=LossConfig)


def init_distributed(device_arg: str = "npu:0") -> tuple[str, int, int, int]:
    """Initialize HCCL (NPU) or NCCL (CUDA) DDP when launched under ``torchrun``."""
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if device_arg.startswith("npu"):
        import torch_npu  # noqa: F401
        dev = f"npu:{local_rank}" if world > 1 else device_arg
        torch.npu.set_device(dev)
        backend = "hccl"
    elif device_arg.startswith("cuda"):
        dev = f"cuda:{local_rank}" if world > 1 else device_arg
        torch.cuda.set_device(dev)
        backend = "nccl"
    else:
        dev = device_arg
        backend = "gloo"

    if world > 1 and not dist.is_initialized():
        dist.init_process_group(backend=backend, rank=rank, world_size=world)
    return dev, rank, local_rank, world


def cleanup_distributed() -> None:
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def _get_fsdp_module(generator_adapter):
    mod = getattr(getattr(generator_adapter, "corrector", None), "module", None)
    if mod is None:
        return None
    try:
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

        return mod if isinstance(mod, FSDP) else None
    except Exception:
        return None


def _broadcast_trainable(params: list[torch.nn.Parameter]) -> None:
    if dist.is_initialized() and dist.get_world_size() > 1:
        for p in params:
            dist.broadcast(p.data, src=0)


def _sync_gradients(params: list[torch.nn.Parameter]) -> None:
    if not (dist.is_initialized() and dist.get_world_size() > 1):
        return
    world = float(dist.get_world_size())
    for p in params:
        if p.grad is None:
            p.grad = torch.zeros_like(p.data)
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        p.grad.div_(world)


def _partition_params_by_numel(params: list[torch.nn.Parameter], world_size: int) -> list[int]:
    """Assign each parameter to an owner rank to balance ZeRO-1 optimizer memory."""
    loads = [0] * max(1, int(world_size))
    owners = [0] * len(params)
    for idx, p in sorted(enumerate(params), key=lambda kv: -kv[1].numel()):
        owner = min(range(len(loads)), key=lambda r: loads[r])
        owners[idx] = owner
        loads[owner] += p.numel()
    return owners


def _zero1_reduce_and_clip(
    params: list[torch.nn.Parameter],
    owners: list[int],
    my_params: list[torch.nn.Parameter],
    *,
    rank: int,
    world_size: int,
    max_norm: float,
    device,
) -> float:
    """Reduce each grad to its owner rank, free non-owner grads, and clip globally."""
    w_f = float(world_size)
    for p, owner in zip(params, owners):
        if p.grad is None:
            p.grad = torch.zeros_like(p.data)
        dist.reduce(p.grad, dst=owner, op=dist.ReduceOp.SUM)
        if rank == owner:
            p.grad.div_(w_f)
        else:
            p.grad = None

    local_sq = torch.zeros(1, device=device, dtype=torch.float32)
    for p in my_params:
        if p.grad is not None:
            local_sq.add_(p.grad.detach().float().square().sum())
    dist.all_reduce(local_sq, op=dist.ReduceOp.SUM)
    grad_norm = float(local_sq.sqrt().item())
    if math.isfinite(grad_norm) and max_norm > 0.0 and grad_norm > max_norm:
        scale = float(max_norm) / (grad_norm + 1e-6)
        for p in my_params:
            if p.grad is not None:
                p.grad.mul_(scale)
    return grad_norm


def _zero1_broadcast_weights(params: list[torch.nn.Parameter], owners: list[int]) -> None:
    for p, owner in zip(params, owners):
        dist.broadcast(p.data, src=owner)


def cosine_lr(step: int, total_steps: int, cfg: TrainConfig) -> float:
    lo, hi = float(cfg.lr_final), float(cfg.lr)
    warmup = int(cfg.warmup_steps)
    if warmup > 0 and step <= warmup:
        return lo + (hi - lo) * step / warmup
    if total_steps <= warmup:
        return lo
    prog = min(1.0, max(0.0, (step - warmup) / max(1, total_steps - warmup)))
    return lo + (hi - lo) * 0.5 * (1.0 + math.cos(math.pi * prog))


def training_step(
    generator_adapter,
    sample: dict[str, Any],
    loss_fn: ReflectiveCorrectionLoss,
    train_cfg: TrainConfig,
    *,
    step: int = 1,
    null_cond=None,
    rng: random.Random | None = None,
    torch_generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Run one generator-agnostic forward + loss step for any GeneratorAdapter."""
    dev = generator_adapter.device
    src_rgb = sample["source_rgb"]
    tar_rgb = sample["target_rgb"]
    valid = sample.get("valid")
    if src_rgb.ndim == 3:
        src_rgb = src_rgb.unsqueeze(0)
        tar_rgb = tar_rgb.unsqueeze(0)
        if valid is not None and valid.ndim == 3:
            valid = valid.unsqueeze(0)

    with torch.no_grad():
        source_clean = generator_adapter.encode_clean(src_rgb.to(dev))
        target_clean = generator_adapter.encode_clean(tar_rgb.to(dev))
        edit_cond = generator_adapter.encode_edit_condition(
            feedback=sample["edit_instruction"],
            original_prompt=sample.get("original_prompt") or None,
            target_rewrite=sample.get("target_caption") or None,
            condition_mode=train_cfg.condition_mode,
        )
        if null_cond is None:
            null_cond = generator_adapter.encode_prompt(None)

    batch = build_training_batch_step(
        generator_adapter,
        source_clean,
        target_clean,
        edit_cond,
        null_cond,
        train_cfg.rollout,
        step=step,
        rng=rng,
        torch_generator=torch_generator,
        semantic_task=sample.get("semantic_task", ""),
    )

    predicted_v = generator_adapter.predict_v_clean(batch.state, batch.progress, batch.active_cond, use_corrector=True)
    loss, l_stats = loss_fn(
        predicted_v,
        batch.v_target,
        state=batch.state,
        progress=batch.progress,
        stop_progress=batch.stop_progress,
        eps=batch.eps,
        target_clean=batch.clean_target,
        source_clean=source_clean,
        valid=valid,
        vel_loss_scale=batch.vel_loss_scale,
    )

    metrics = {
        "loss": float(loss.detach().item()),
        **batch.stats,
        **l_stats,
        "uid": sample.get("uid", ""),
        "semantic_task": sample.get("semantic_task", ""),
    }
    return loss, metrics


def save_corrector_checkpoint(
    out_dir: str | Path,
    generator_adapter,
    step: int,
    config_payload: dict[str, Any],
    *,
    optimizer: torch.optim.Optimizer | None = None,
    ema_state: dict[str, torch.Tensor] | None = None,
    trainer_state: dict[str, Any] | None = None,
    keep_checkpoints: int = 0,
) -> Path:
    out_path = Path(out_dir)
    ckpt_dir = out_path / f"step_{step:06d}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if generator_adapter.corrector is None:
        raise RuntimeError("GeneratorAdapter has no attached corrector to save")
    torch.save(generator_adapter.corrector.state_dict_trainable(), ckpt_dir / "corrector.pt")
    if ema_state is not None:
        torch.save({k: v.detach().cpu().clone() for k, v in ema_state.items()}, ckpt_dir / "corrector_ema.pt")
    if optimizer is not None:
        torch.save(optimizer.state_dict(), ckpt_dir / "optimizer.pt")
    if trainer_state is not None:
        (ckpt_dir / "trainer_state.json").write_text(
            json.dumps(trainer_state, indent=2) + "\n", encoding="utf-8"
        )
    (ckpt_dir / "manifest.json").write_text(
        json.dumps({"protocol": "reflective_t2i_v1", "step": int(step), "config": config_payload}, indent=2) + "\n",
        encoding="utf-8",
    )
    if int(keep_checkpoints) > 0:
        existing = sorted(
            [d for d in out_path.iterdir() if d.is_dir() and d.name.startswith("step_")],
            key=lambda p: p.name,
        )
        for old in existing[: max(0, len(existing) - int(keep_checkpoints))]:
            shutil.rmtree(old, ignore_errors=True)
    return ckpt_dir


def load_corrector_checkpoint(
    ckpt_dir: str | Path,
    generator_adapter,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    ema_state: dict[str, torch.Tensor] | None = None,
) -> tuple[int, dict[str, Any]]:
    cpath = Path(ckpt_dir)
    sd = torch.load(cpath / "corrector.pt", map_location="cpu", weights_only=True)
    generator_adapter.corrector.load_state_dict_trainable(sd, strict=True)
    if ema_state is not None and (cpath / "corrector_ema.pt").exists():
        ema_sd = torch.load(cpath / "corrector_ema.pt", map_location="cpu", weights_only=True)
        for k, v in ema_sd.items():
            if k in ema_state:
                ema_state[k].copy_(v.to(device=ema_state[k].device, dtype=ema_state[k].dtype))
    if optimizer is not None and (cpath / "optimizer.pt").exists():
        opt_sd = torch.load(cpath / "optimizer.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(opt_sd)
    manifest = json.loads((cpath / "manifest.json").read_text(encoding="utf-8"))
    tstate_path = cpath / "trainer_state.json"
    tstate = json.loads(tstate_path.read_text(encoding="utf-8")) if tstate_path.exists() else {}
    return int(manifest["step"]), tstate


def train_corrector(
    generator_adapter,
    dataset,
    train_cfg: TrainConfig,
    *,
    output_dir: str | Path,
    max_steps: int,
    rank: int = 0,
    world_size: int = 1,
    resume_from: str | Path | None = None,
    config_payload: dict[str, Any] | None = None,
    step_fn=training_step,
) -> dict[str, Any]:
    """Production single- or multi-node DDP training loop for any GeneratorAdapter."""
    if generator_adapter.corrector is None:
        raise RuntimeError("Attach a StateCorrector to generator_adapter before training")
    out = Path(output_dir).resolve()
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    if dist.is_initialized():
        dist.barrier()

    fsdp_mod = _get_fsdp_module(generator_adapter)
    named_params = generator_adapter.corrector.trainable_parameters()
    params = list(named_params.values())
    ema_decay = float(train_cfg.ema_decay)
    total_trainable_numel = sum(p.numel() for p in params)
    large_non_fsdp = fsdp_mod is None and total_trainable_numel > 500_000_000
    use_zero1 = large_non_fsdp and dist.is_initialized() and int(world_size) > 1
    if use_zero1:
        param_owners = _partition_params_by_numel(params, int(world_size))
        my_params = [p for p, owner in zip(params, param_owners) if owner == rank]
    else:
        param_owners = []
        my_params = params
    optimizer = (
        torch.optim.AdamW(
            my_params,
            lr=float(train_cfg.lr),
            betas=tuple(float(b) for b in train_cfg.betas),
            weight_decay=float(train_cfg.weight_decay),
            foreach=False,
        )
        if my_params
        else None
    )
    ema_state = (
        {
            k: (p.detach().to(device="cpu", dtype=torch.float32).clone() if large_non_fsdp else p.detach().float().clone())
            for k, p in named_params.items()
        }
        if (ema_decay > 0.0 and (fsdp_mod is not None or rank == 0))
        else None
    )

    start_step = 0
    cursor = 0
    epoch = 0
    if resume_from:
        start_step, tstate = load_corrector_checkpoint(
            resume_from,
            generator_adapter,
            optimizer=None if use_zero1 else optimizer,
            ema_state=ema_state,
        )
        cursor = int(tstate.get("cursor", 0))
        epoch = int(tstate.get("epoch", 0))
    if fsdp_mod is None:
        _broadcast_trainable(params)

    loss_fn = ReflectiveCorrectionLoss(train_cfg.loss)
    null_cond = generator_adapter.encode_prompt(None)
    # Under FSDP, all ranks must share branch/SOAR forward counts to prevent HCCL all-gather deadlock.
    py_rng = (
        random.Random(int(train_cfg.seed) + start_step * 997)
        if fsdp_mod is not None
        else random.Random(int(train_cfg.seed) + 100003 * (rank + 1) + start_step * 997)
    )
    t_gen = torch.Generator(device=generator_adapter.device).manual_seed(int(train_cfg.seed) + rank + start_step)

    n_rows = len(dataset)
    order = list(range(rank, n_rows, max(1, world_size)))
    epoch_rng = random.Random(int(train_cfg.seed) * 7 + epoch + rank * 13)
    epoch_rng.shuffle(order)

    grad_accum = max(1, int(train_cfg.grad_accum))
    global_batch = max(1, int(world_size)) * grad_accum
    log_path = out / "train.jsonl"
    last_loss = None

    for step in range(start_step + 1, int(max_steps) + 1):
        t0 = time.perf_counter()
        lr = cosine_lr(step, int(max_steps), train_cfg)
        if optimizer is not None:
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
        if use_zero1:
            for p in params:
                p.grad = None
        accum_loss = 0.0
        accum_vel = 0.0
        accum_grad = 0.0
        accum_gratio = 0.0
        accum_soar = 0
        accum_drop = 0
        last_metrics: dict[str, Any] = {}

        for micro_idx in range(grad_accum):
            if cursor >= len(order):
                epoch += 1
                epoch_rng = random.Random(int(train_cfg.seed) * 7 + epoch + rank * 13)
                epoch_rng.shuffle(order)
                cursor = 0
            sample = dataset[order[cursor]]
            cursor += 1

            sync_ctx = (
                fsdp_mod.no_sync()
                if (fsdp_mod is not None and micro_idx + 1 < grad_accum)
                else contextlib.nullcontext()
            )
            with sync_ctx:
                loss, metrics = step_fn(
                    generator_adapter,
                    sample,
                    loss_fn,
                    train_cfg,
                    step=step,
                    null_cond=null_cond,
                    rng=py_rng,
                    torch_generator=t_gen,
                )
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss at rank={rank} step={step}: {metrics}")
                (loss / float(grad_accum)).backward()
            accum_loss += float(loss.detach().item()) / float(grad_accum)
            accum_vel += float(metrics.get("loss_vel", 0.0)) / float(grad_accum)
            accum_grad += float(metrics.get("loss_grad", 0.0)) / float(grad_accum)
            accum_gratio += float(metrics.get("pred_grad_ratio", 1.0)) / float(grad_accum)
            accum_soar += int(metrics.get("soar_used", 0))
            accum_drop += int(metrics.get("prompt_dropped", 0))
            last_metrics = metrics

        if fsdp_mod is not None:
            grad_norm = float(fsdp_mod.clip_grad_norm_(float(train_cfg.gradient_clip)))
        elif use_zero1:
            grad_norm = _zero1_reduce_and_clip(
                params,
                param_owners,
                my_params,
                rank=rank,
                world_size=int(world_size),
                max_norm=float(train_cfg.gradient_clip),
                device=generator_adapter.device,
            )
        else:
            _sync_gradients(params)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, float(train_cfg.gradient_clip)))
        if not math.isfinite(grad_norm):
            raise RuntimeError(f"Non-finite grad_norm at rank={rank} step={step}")
        if optimizer is not None:
            optimizer.step()
        if use_zero1:
            _zero1_broadcast_weights(params, param_owners)
        if ema_state is not None:
            decay = min(ema_decay, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for k, p in named_params.items():
                    ema_buf = ema_state[k]
                    src = p.detach().to(device=ema_buf.device, dtype=torch.float32)
                    ema_buf.mul_(decay).add_(src, alpha=1.0 - decay)

        # Average scalar loss across ranks for accurate rank-0 logging
        loss_tensor = torch.tensor([accum_loss], device=generator_adapter.device, dtype=torch.float32)
        if dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
            loss_tensor.div_(float(dist.get_world_size()))
        mean_loss = float(loss_tensor.item())
        last_loss = mean_loss
        sec = time.perf_counter() - t0

        if rank == 0:
            row = {
                "step": step,
                "epoch": epoch,
                "lr": lr,
                "loss": round(mean_loss, 6),
                "loss_vel": round(accum_vel, 6),
                "loss_grad": round(accum_grad, 6),
                "pred_grad_ratio": round(accum_gratio, 4),
                "edit_weight_ratio": round(float(last_metrics.get("edit_weight_ratio", 1.0)), 3),
                "soar_frac": round(accum_soar / float(grad_accum), 3),
                "drop_frac": round(accum_drop / float(grad_accum), 3),
                "grad_norm": round(grad_norm, 5),
                "global_batch": global_batch,
                "seconds": round(sec, 4),
                "samples_per_sec": round(global_batch / max(sec, 1e-4), 2),
            }
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            if step == 1 or step % max(1, int(train_cfg.log_every)) == 0 or step == int(max_steps):
                print(
                    f"[step {step:05d}/{int(max_steps):05d}] loss={mean_loss:.5f} "
                    f"(vel={accum_vel:.5f} grad={accum_grad:.5f} gRatio={accum_gratio:.3f}) "
                    f"gnorm={grad_norm:.3f} lr={lr:.2e} {row['samples_per_sec']:.1f} smp/s",
                    flush=True,
                )

        if step % int(train_cfg.save_every) == 0 or step == int(max_steps):
            if fsdp_mod is not None:
                raw_sd = generator_adapter.corrector.state_dict_trainable()
                ema_sd = None
                if ema_state is not None:
                    with torch.no_grad():
                        orig = {k: p.detach().clone() for k, p in named_params.items()}
                        for k, p in named_params.items():
                            p.data.copy_(ema_state[k].to(device=p.device, dtype=p.dtype))
                    ema_sd = generator_adapter.corrector.state_dict_trainable()
                    with torch.no_grad():
                        for k, p in named_params.items():
                            p.data.copy_(orig[k])
                    del orig
                if rank == 0:
                    ckpt_dir = out / f"step_{step:06d}"
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    torch.save(raw_sd, ckpt_dir / "corrector.pt")
                    if ema_sd is not None:
                        torch.save(ema_sd, ckpt_dir / "corrector_ema.pt")
                    (ckpt_dir / "trainer_state.json").write_text(
                        json.dumps({"cursor": cursor, "epoch": epoch}, indent=2) + "\n", encoding="utf-8"
                    )
                    (ckpt_dir / "manifest.json").write_text(
                        json.dumps({"protocol": "reflective_t2i_v1", "step": int(step), "config": config_payload or {}}, indent=2) + "\n",
                        encoding="utf-8",
                    )
                    if int(train_cfg.keep_checkpoints) > 0:
                        existing = sorted(
                            [d for d in out.iterdir() if d.is_dir() and d.name.startswith("step_")],
                            key=lambda p: p.name,
                        )
                        for old in existing[: max(0, len(existing) - int(train_cfg.keep_checkpoints))]:
                            shutil.rmtree(old, ignore_errors=True)
                del raw_sd, ema_sd
                dist.barrier()
            elif rank == 0:
                save_corrector_checkpoint(
                    out,
                    generator_adapter,
                    step,
                    config_payload or {},
                    optimizer=None if large_non_fsdp else optimizer,
                    ema_state=(
                        {k: v.to(dtype=torch.bfloat16) for k, v in ema_state.items()}
                        if (ema_state is not None and large_non_fsdp)
                        else ema_state
                    ),
                    trainer_state={"cursor": cursor, "epoch": epoch},
                    keep_checkpoints=train_cfg.keep_checkpoints,
                )

    if dist.is_initialized():
        dist.barrier()
    summary = {
        "protocol": "reflective_t2i_v1",
        "steps": int(max_steps),
        "world_size": int(world_size),
        "grad_accum": grad_accum,
        "global_batch": global_batch,
        "final_loss": last_loss,
        "dataset_size": n_rows,
    }
    if rank == 0:
        (out / "complete.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
