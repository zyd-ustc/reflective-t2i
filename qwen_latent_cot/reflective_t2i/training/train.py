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
    lr: float = 1.5e-4
    lr_final: float = 1.5e-5
    warmup_steps: int = 200
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.95)
    ema_decay: float = 0.999
    gradient_clip: float = 1.0
    grad_accum: int = 2
    micro_batch_size: int = 2
    offload_vae_when_preencoded: bool = True
    condition_mode: ConditionMode = "native_prompt_plus_feedback"
    short_target_prompt_prob: float = 0.5
    require_scene_in_cond: bool = True
    save_every: int = 1000
    keep_checkpoints: int = 5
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


def _broadcast_trainable(params: list[torch.nn.Parameter]) -> None:
    if not (dist.is_initialized() and dist.get_world_size() > 1 and params):
        return
    flat = torch.cat([p.data.reshape(-1) for p in params])
    dist.broadcast(flat, src=0)
    offset = 0
    for p in params:
        n = p.numel()
        p.data.copy_(flat[offset : offset + n].view_as(p))
        offset += n


def _sync_gradients(params: list[torch.nn.Parameter]) -> None:
    if not (dist.is_initialized() and dist.get_world_size() > 1 and params):
        return
    world = float(dist.get_world_size())
    for p in params:
        if p.grad is None:
            p.grad = torch.zeros_like(p.data)
    flat = torch.cat([p.grad.reshape(-1) for p in params])
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    flat.div_(world)
    offset = 0
    for p in params:
        n = p.numel()
        p.grad.copy_(flat[offset : offset + n].view_as(p))
        offset += n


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


def _collate_samples(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate `micro_batch_size` dataset items while preserving exact single-dict format for B=1."""
    if len(items) == 1:
        return items[0]
    first = items[0]
    out: dict[str, Any] = {}
    for key in ("source_latent", "target_latent", "source_rgb", "target_rgb", "valid"):
        if key in first and first[key] is not None:
            out[key] = torch.stack([it[key] for it in items], dim=0)
    for key in ("uid", "edit_instruction", "original_prompt", "target_caption", "short_target_prompt", "semantic_task"):
        out[key] = [str(it.get(key) or "") for it in items]
    return out


def training_step(
    generator_adapter,
    sample: dict[str, Any],
    loss_fn: ReflectiveCorrectionLoss,
    train_cfg: TrainConfig,
    *,
    step: int = 1,
    null_cond=None,
    rng: random.Random | None = None,
    branch_rng: random.Random | None = None,
    force_rollout: bool | None = None,
    rollout_steps_override: int | None = None,
    torch_generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Run one generator-agnostic forward + loss step for any GeneratorAdapter (B >= 1, online or pre-encoded)."""
    dev = generator_adapter.device
    valid = sample.get("valid")
    has_preencoded = ("source_latent" in sample) and ("target_latent" in sample)

    with torch.no_grad():
        if has_preencoded:
            src_lat = sample["source_latent"]
            tar_lat = sample["target_latent"]
            if src_lat.ndim == 3:
                src_lat = src_lat.unsqueeze(0)
                tar_lat = tar_lat.unsqueeze(0)
                if valid is not None and valid.ndim == 3:
                    valid = valid.unsqueeze(0)
            source_clean = src_lat.to(device=dev, dtype=torch.float32)
            target_clean = tar_lat.to(device=dev, dtype=torch.float32)
        else:
            src_rgb = sample["source_rgb"]
            tar_rgb = sample["target_rgb"]
            if src_rgb.ndim == 3:
                src_rgb = src_rgb.unsqueeze(0)
                tar_rgb = tar_rgb.unsqueeze(0)
                if valid is not None and valid.ndim == 3:
                    valid = valid.unsqueeze(0)
            source_clean = generator_adapter.encode_clean(src_rgb.to(dev))
            target_clean = generator_adapter.encode_clean(tar_rgb.to(dev))

        bsz = int(source_clean.shape[0])
        is_batched_text = isinstance(sample["edit_instruction"], (list, tuple))
        mix_prob = float(train_cfg.short_target_prompt_prob)

        if null_cond is None:
            null_cond = generator_adapter.encode_prompt(None)

        if not is_batched_text:
            orig_text = sample.get("original_prompt") or None
            full_target_text = sample.get("target_caption") or None
            short_target_text = sample.get("short_target_prompt") or None
            use_short = (
                bool(short_target_text)
                and mix_prob > 0.0
                and ((rng.random() if rng is not None else random.random()) < mix_prob)
            )
            target_text = short_target_text if use_short else (full_target_text or short_target_text)
            if train_cfg.require_scene_in_cond and train_cfg.condition_mode == "native_prompt_plus_feedback":
                if not (target_text or orig_text):
                    raise ValueError(
                        f"Missing scene prompt (target_caption/short_target_prompt/original_prompt) for uid={sample.get('uid', '')}"
                    )
            edit_cond = generator_adapter.encode_edit_condition(
                feedback=sample["edit_instruction"],
                original_prompt=orig_text,
                target_rewrite=target_text,
                condition_mode=train_cfg.condition_mode,
            )
            used_short_cnt = int(use_short)
        else:
            feedbacks = [str(x) for x in sample["edit_instruction"]]
            orig_raw = list(sample.get("original_prompt") or [""] * bsz)
            full_raw = list(sample.get("target_caption") or [""] * bsz)
            short_raw = list(sample.get("short_target_prompt") or [""] * bsz)
            uids_raw = list(sample.get("uid") or [""] * bsz)
            orig_list: list[str | None] = []
            target_list: list[str | None] = []
            used_short_cnt = 0
            for i in range(bsz):
                orig_i = orig_raw[i] or None
                full_i = full_raw[i] or None
                short_i = short_raw[i] or None
                use_s = (
                    bool(short_i)
                    and mix_prob > 0.0
                    and ((rng.random() if rng is not None else random.random()) < mix_prob)
                )
                tar_i = short_i if use_s else (full_i or short_i)
                if train_cfg.require_scene_in_cond and train_cfg.condition_mode == "native_prompt_plus_feedback":
                    if not (tar_i or orig_i):
                        raise ValueError(
                            f"Missing scene prompt (target_caption/short_target_prompt/original_prompt) for uid={uids_raw[i]}"
                        )
                orig_list.append(orig_i)
                target_list.append(tar_i)
                used_short_cnt += int(use_s)
            edit_cond = generator_adapter.encode_edit_conditions_batch(
                feedbacks=feedbacks,
                original_prompts=orig_list,
                target_rewrites=target_list,
                condition_mode=train_cfg.condition_mode,
            )

    batch = build_training_batch_step(
        generator_adapter,
        source_clean,
        target_clean,
        edit_cond,
        null_cond,
        train_cfg.rollout,
        step=step,
        rng=rng,
        branch_rng=branch_rng,
        force_rollout=force_rollout,
        rollout_steps_override=rollout_steps_override,
        torch_generator=torch_generator,
    )

    predicted_v = generator_adapter.predict_v_clean(
        batch.state,
        batch.progress,
        batch.active_cond,
        use_corrector=True,
    )
    loss, l_stats = loss_fn(
        predicted_v,
        batch.v_target,
        target_clean=batch.clean_target,
        source_clean=source_clean,
        valid=valid,
        vel_loss_scale=batch.vel_loss_scale,
    )

    metrics = {
        "loss": float(loss.detach().item()),
        **batch.stats,
        **l_stats,
        "used_short_prompt": used_short_cnt,
        "batch_size": bsz,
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

    named_params = generator_adapter.corrector.trainable_parameters()
    params = list(named_params.values())
    ema_decay = float(train_cfg.ema_decay)
    total_trainable_numel = sum(p.numel() for p in params)
    large_trainable = total_trainable_numel > 500_000_000
    use_zero1 = large_trainable and dist.is_initialized() and int(world_size) > 1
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
            k: (p.detach().to(device="cpu", dtype=torch.float32).clone() if large_trainable else p.detach().float().clone())
            for k, p in named_params.items()
        }
        if (ema_decay > 0.0 and rank == 0)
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
    _broadcast_trainable(params)

    loss_fn = ReflectiveCorrectionLoss(train_cfg.loss)
    null_cond = generator_adapter.encode_prompt(None)
    if hasattr(generator_adapter, "offload_unused_for_training"):
        generator_adapter.offload_unused_for_training()
    if bool(train_cfg.offload_vae_when_preencoded) and bool(getattr(dataset, "stats", {}).get("preencoded", False)):
        if hasattr(generator_adapter, "offload_unused_for_preencoded"):
            generator_adapter.offload_unused_for_preencoded()
        elif hasattr(generator_adapter, "vae") and getattr(generator_adapter, "vae", None) is not None:
            generator_adapter.vae.to("cpu")
            dev_str = str(generator_adapter.device)
            if dev_str.startswith("npu") and hasattr(torch, "npu"):
                torch.npu.empty_cache()
            elif dev_str.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()

    py_rng = random.Random(int(train_cfg.seed) + 100003 * (rank + 1) + start_step * 997)
    t_gen = torch.Generator(device=generator_adapter.device).manual_seed(int(train_cfg.seed) + rank + start_step)

    n_rows = len(dataset)
    order = list(range(rank, n_rows, max(1, world_size)))
    epoch_rng = random.Random(int(train_cfg.seed) * 7 + epoch + rank * 13)
    epoch_rng.shuffle(order)

    grad_accum = max(1, int(train_cfg.grad_accum))
    micro_bsz = max(1, int(train_cfg.micro_batch_size))
    local_batch_samples = float(grad_accum * micro_bsz)
    global_batch = max(1, int(world_size)) * grad_accum * micro_bsz
    log_path = out / "train.jsonl"
    last_loss = None

    from collections import deque
    from concurrent.futures import Future, ThreadPoolExecutor

    use_prefetch = len(order) >= 8
    pool = ThreadPoolExecutor(max_workers=2) if use_prefetch else None
    prefetch_q: deque[Future] = deque()

    def _next_index() -> tuple[int, int, int]:
        nonlocal cursor, epoch, epoch_rng
        if cursor >= len(order):
            epoch += 1
            epoch_rng = random.Random(int(train_cfg.seed) * 7 + epoch + rank * 13)
            epoch_rng.shuffle(order)
            cursor = 0
        idx = order[cursor]
        cursor += 1
        return idx, cursor, epoch

    def _fetch_one(idx: int, c_after: int, e_after: int):
        # Retry locally on rejected aspect-ratio or corrupt image so 1 bad pair never skips a 64-NPU step.
        # Use a large prime stride instead of c_after + retry to avoid duplicating immediately upcoming samples.
        n_ord = len(order)
        stride = 7919 if (n_ord % 7919) != 0 else 104729
        last_exc: Exception | None = None
        for retry in range(16):
            cand = idx if retry == 0 else order[(c_after + stride * retry) % n_ord]
            try:
                return dataset[cand], c_after, e_after, retry
            except (ValueError, OSError) as exc:
                last_exc = exc
        assert last_exc is not None
        raise last_exc

    def _enqueue_next() -> None:
        idx, c_after, e_after = _next_index()
        assert pool is not None
        prefetch_q.append(pool.submit(_fetch_one, idx, c_after, e_after))

    consumed_cursor = cursor
    consumed_epoch = epoch

    try:
        if pool is not None:
            init_prefetch = min(max(4, micro_bsz * 2), max(1, int(max_steps) - start_step) * grad_accum * micro_bsz)
            for _ in range(init_prefetch):
                _enqueue_next()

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
            accum_edit_w = 0.0
            accum_rollout = 0
            accum_drop = 0
            accum_short = 0
            bridge_vel_sum = 0.0
            bridge_cnt = 0.0
            rollout_vel_sum = 0.0
            rollout_cnt = 0.0
            drop_vel_sum = 0.0
            drop_cnt = 0.0
            bad_pair_retries = 0.0
            local_ok = 1
            step_err = ""

            # Step-level balanced rollout scheduler: keeps exact marginal rollout_prob while guaranteeing
            # at most ceil(rollout_prob * grad_accum) rollout micro-batches per step (never 100%-rollout
            # shock steps when rollout_prob * grad_accum < 1.0) and identical rollout forward counts across ranks.
            step_rng = random.Random(int(train_cfg.seed) * 1009 + step * 37)
            roll_prob = max(0.0, min(1.0, float(train_cfg.rollout.rollout_prob)))
            exp_roll = roll_prob * float(grad_accum)
            k_base = int(math.floor(exp_roll))
            k_roll = min(grad_accum, k_base + (1 if step_rng.random() < (exp_roll - k_base) else 0))
            rollout_slots = set(step_rng.sample(range(grad_accum), k_roll)) if k_roll > 0 else set()
            rollout_step_counts = {
                slot: step_rng.randint(1, max(1, int(train_cfg.rollout.rollout_max_steps)))
                for slot in rollout_slots
            }

            for micro_idx in range(grad_accum):
                branch_rng = random.Random(int(train_cfg.seed) * 1009 + step * 37 + micro_idx)
                micro_force_rollout = micro_idx in rollout_slots
                micro_rollout_steps = rollout_step_counts.get(micro_idx)
                try:
                    micro_items: list[dict[str, Any]] = []
                    for item_idx in range(micro_bsz):
                        if pool is not None:
                            item, consumed_cursor, consumed_epoch, retries = prefetch_q.popleft().result()
                            rem_items = (
                                (int(max_steps) - step) * grad_accum * micro_bsz
                                + (grad_accum - 1 - micro_idx) * micro_bsz
                                + (micro_bsz - 1 - item_idx)
                            )
                            if rem_items > len(prefetch_q):
                                _enqueue_next()
                        else:
                            idx, c_after, e_after = _next_index()
                            item, consumed_cursor, consumed_epoch, retries = _fetch_one(idx, c_after, e_after)
                        bad_pair_retries += float(retries)
                        micro_items.append(item)
                    sample = _collate_samples(micro_items)

                    if step_fn is training_step:
                        loss, metrics = step_fn(
                            generator_adapter,
                            sample,
                            loss_fn,
                            train_cfg,
                            step=step,
                            null_cond=null_cond,
                            rng=py_rng,
                            branch_rng=branch_rng,
                            force_rollout=micro_force_rollout,
                            rollout_steps_override=micro_rollout_steps,
                            torch_generator=t_gen,
                        )
                    else:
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
                        local_ok = 0
                        step_err = f"Non-finite loss at rank={rank} step={step}"
                    elif local_ok:
                        (loss / float(grad_accum)).backward()
                        vel_val = float(metrics.get("loss_vel", 0.0))
                        r_used = int(metrics.get("rollout_used", 0))
                        p_drop = int(metrics.get("prompt_dropped", 0))
                        accum_loss += float(loss.detach().item()) / float(grad_accum)
                        accum_vel += vel_val / float(grad_accum)
                        accum_edit_w += float(metrics.get("edit_weight_ratio", 1.0)) / float(grad_accum)
                        accum_rollout += r_used
                        accum_drop += p_drop
                        accum_short += int(metrics.get("used_short_prompt", 0))
                        per_sample_vels = metrics.get("per_sample_vel_loss")
                        b_tags = metrics.get("branch_tags")
                        if (
                            isinstance(per_sample_vels, list)
                            and isinstance(b_tags, list)
                            and len(per_sample_vels) == len(b_tags)
                        ):
                            for tag, sv in zip(b_tags, per_sample_vels):
                                if tag == "dropout_identity":
                                    drop_vel_sum += float(sv)
                                    drop_cnt += 1.0
                                elif tag == "rollout_reanchor":
                                    rollout_vel_sum += float(sv)
                                    rollout_cnt += 1.0
                                else:
                                    bridge_vel_sum += float(sv)
                                    bridge_cnt += 1.0
                        elif p_drop:
                            drop_vel_sum += vel_val
                            drop_cnt += 1.0
                        elif r_used:
                            rollout_vel_sum += vel_val
                            rollout_cnt += 1.0
                        else:
                            bridge_vel_sum += vel_val
                            bridge_cnt += 1.0
                except Exception as exc:
                    local_ok = 0
                    step_err = f"rank={rank} step={step} micro={micro_idx}: {exc}"

            # Cross-rank health check so a corrupt image or NaN on 1 rank skips cleanly across all ranks (no HCCL hang).
            ok_tensor = torch.tensor([local_ok], device=generator_adapter.device, dtype=torch.int32)
            if dist.is_initialized() and dist.get_world_size() > 1:
                dist.all_reduce(ok_tensor, op=dist.ReduceOp.MIN)
            if int(ok_tensor.item()) == 0:
                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
                for p in params:
                    p.grad = None
                if step_err or rank == 0:
                    print(f"[WARN] Skipping step {step} across all ranks ({step_err or 'peer rank failure'})", flush=True)
                continue

            if use_zero1:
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

            gn_ok = torch.tensor([1 if math.isfinite(grad_norm) else 0], device=generator_adapter.device, dtype=torch.int32)
            if dist.is_initialized() and dist.get_world_size() > 1:
                dist.all_reduce(gn_ok, op=dist.ReduceOp.MIN)
            if int(gn_ok.item()) == 0:
                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
                for p in params:
                    p.grad = None
                if rank == 0:
                    print(f"[WARN] Skipping step {step} across all ranks (non-finite grad_norm={grad_norm})", flush=True)
                continue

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

            # Aggregate scalar & per-branch metrics across all ranks for exact global rank-0 logging
            metrics_vec = torch.tensor(
                [
                    accum_loss,
                    accum_vel,
                    accum_edit_w,
                    accum_rollout / local_batch_samples,
                    accum_drop / local_batch_samples,
                    accum_short / local_batch_samples,
                    bridge_vel_sum,
                    bridge_cnt,
                    rollout_vel_sum,
                    rollout_cnt,
                    drop_vel_sum,
                    drop_cnt,
                    bad_pair_retries,
                ],
                device=generator_adapter.device,
                dtype=torch.float32,
            )
            world_f = float(dist.get_world_size()) if (dist.is_initialized() and dist.get_world_size() > 1) else 1.0
            if world_f > 1.0:
                dist.all_reduce(metrics_vec, op=dist.ReduceOp.SUM)
            vals = metrics_vec.tolist()
            mean_loss, mean_vel, mean_edit_w, mean_rollout, mean_drop, mean_short = (
                float(v) / world_f for v in vals[:6]
            )
            g_bridge_sum, g_bridge_cnt, g_roll_sum, g_roll_cnt, g_drop_sum, g_drop_cnt, g_bad_pairs = (
                float(v) for v in vals[6:]
            )
            loss_bridge_vel = round(g_bridge_sum / g_bridge_cnt, 6) if g_bridge_cnt > 0.0 else None
            loss_rollout_vel = round(g_roll_sum / g_roll_cnt, 6) if g_roll_cnt > 0.0 else None
            loss_drop_vel = round(g_drop_sum / g_drop_cnt, 6) if g_drop_cnt > 0.0 else None
            last_loss = mean_loss
            sec = time.perf_counter() - t0

            if rank == 0:
                row = {
                    "step": step,
                    "epoch": consumed_epoch,
                    "lr": lr,
                    "loss": round(mean_loss, 6),
                    "loss_vel": round(mean_vel, 6),
                    "loss_bridge_vel": loss_bridge_vel,
                    "loss_rollout_vel": loss_rollout_vel,
                    "loss_drop_vel": loss_drop_vel,
                    "edit_weight_ratio": round(mean_edit_w, 3),
                    "rollout_frac": round(mean_rollout, 3),
                    "drop_frac": round(mean_drop, 3),
                    "short_prompt_frac": round(mean_short, 3),
                    "bad_pairs": int(round(g_bad_pairs)),
                    "grad_norm": round(grad_norm, 5),
                    "global_batch": global_batch,
                    "seconds": round(sec, 4),
                    "samples_per_sec": round(global_batch / max(sec, 1e-4), 2),
                }
                with log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                if step == 1 or step % max(1, int(train_cfg.log_every)) == 0 or step == int(max_steps):
                    br_s = f"{loss_bridge_vel:.4f}" if loss_bridge_vel is not None else "-"
                    rl_s = f"{loss_rollout_vel:.4f}" if loss_rollout_vel is not None else "-"
                    dr_s = f"{loss_drop_vel:.4f}" if loss_drop_vel is not None else "-"
                    print(
                        f"[step {step:05d}/{int(max_steps):05d}] loss={mean_loss:.5f} "
                        f"(vel={mean_vel:.5f} br={br_s} rl={rl_s} dr={dr_s} "
                        f"roll={mean_rollout:.2f} drop={mean_drop:.2f}) "
                        f"gnorm={grad_norm:.3f} lr={lr:.2e} {row['samples_per_sec']:.1f} smp/s",
                        flush=True,
                    )

            if (step % int(train_cfg.save_every) == 0 or step == int(max_steps)) and rank == 0:
                save_corrector_checkpoint(
                    out,
                    generator_adapter,
                    step,
                    config_payload or {},
                    optimizer=None if use_zero1 else optimizer,
                    ema_state=ema_state,
                    trainer_state={"cursor": consumed_cursor, "epoch": consumed_epoch},
                    keep_checkpoints=train_cfg.keep_checkpoints,
                )
    finally:
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)

    if dist.is_initialized():
        dist.barrier()
    summary = {
        "protocol": "reflective_t2i_v1",
        "steps": int(max_steps),
        "world_size": int(world_size),
        "micro_batch_size": micro_bsz,
        "grad_accum": grad_accum,
        "global_batch": global_batch,
        "final_loss": last_loss,
        "dataset_size": n_rows,
    }
    if rank == 0:
        (out / "complete.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
