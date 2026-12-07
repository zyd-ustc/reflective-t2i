#!/usr/bin/env python3
"""Phase 3.2: 64-NPU offline VAE latent pre-encoder for finalized Phase 2 manifests.

Encodes one manifest shard (`manifest_{shard_idx:03d}.jsonl`) per NPU into compact,
memory-mappable flat binary files with zero small-file metadata overhead:
  - `shard_{idx:03d}.src.bin`  : float16/bfloat16 raw array (N, C, lh, lw)
  - `shard_{idx:03d}.tar.bin`  : float16/bfloat16 raw array (N, C, lh, lw)
  - `shard_{idx:03d}.mask.bin` : uint8 raw array (N, 1, lh, lw) in [0, 255]
  - `shard_{idx:03d}.meta.jsonl` : 1-to-1 metadata rows matching binary row index
  - `shard_{idx:03d}.done.json`  : atomic shard summary + shape/dtype metadata

Loads ONLY the frozen VAE (never loads the 6B/8B DiT or text encoder), uses multi-threaded
PIL prefetch + batched VAE encoding (`batch_size=16`) to encode 1.2M pairs across 64 Ascend
910C NPUs in ~4-6 minutes (~319 GB at 512x512 bf16).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qwen_latent_cot.reflective_t2i.training.dataset import (
    DEFAULT_PATH_REMAPS,
    _active_path_remaps,
    _resolve_path,
    load_shared_fov_pair,
)

DEFAULT_ZIMAGE_CORE = "/data/zyd_workspace/zimage-isochronic-correction/src"


def _load_vae_encoder(cfg: dict[str, Any], device: str):
    """Load ONLY the frozen VAE for the configured adapter, returning encode_fn(rgb_bchw) -> latent_bf16."""
    g = cfg["generator"]
    adapter_name = str(g["adapter"])
    dev = torch.device(device)
    dtype = torch.bfloat16 if str(g.get("dtype", "bfloat16")) == "bfloat16" and dev.type != "cpu" else torch.float32

    if adapter_name == "z_image_s3dit":
        core_src = g.get("zimage_core_src") or DEFAULT_ZIMAGE_CORE
        if core_src and Path(core_src).exists() and str(core_src) not in sys.path:
            sys.path.insert(0, str(core_src))
        from zcorr.zimage_core.autoencoder import AutoencoderKL as ZImageAutoencoderKL, encode_latents  # type: ignore[import-not-found]
        from zcorr.zimage_core.loader import load_sharded_safetensors  # type: ignore[import-not-found]

        vae_dir = Path(g["model_path"]) / "vae"
        v_cfg = json.loads((vae_dir / "config.json").read_text(encoding="utf-8"))
        vae = ZImageAutoencoderKL(
            in_channels=v_cfg.get("in_channels", 3),
            out_channels=v_cfg.get("out_channels", 3),
            down_block_types=tuple(v_cfg.get("down_block_types", ("DownEncoderBlock2D",))),
            up_block_types=tuple(v_cfg.get("up_block_types", ("UpDecoderBlock2D",))),
            block_out_channels=tuple(v_cfg.get("block_out_channels", (64,))),
            layers_per_block=v_cfg.get("layers_per_block", 1),
            latent_channels=v_cfg.get("latent_channels", 16),
            norm_num_groups=v_cfg.get("norm_num_groups", 32),
            scaling_factor=v_cfg.get("scaling_factor", 0.3611),
            shift_factor=v_cfg.get("shift_factor", None),
            use_quant_conv=v_cfg.get("use_quant_conv", True),
            use_post_quant_conv=v_cfg.get("use_post_quant_conv", True),
            mid_block_add_attention=v_cfg.get("mid_block_add_attention", True),
        )
        vae_state = load_sharded_safetensors(vae_dir, device="cpu")
        vae.load_state_dict(vae_state, strict=False, assign=True)
        vae = vae.to(device=dev, dtype=dtype).eval().requires_grad_(False)

        @torch.no_grad()
        def _encode(rgb_bchw: torch.Tensor) -> torch.Tensor:
            return encode_latents(vae, rgb_bchw.to(device=dev)).to(dtype=torch.bfloat16)

        return _encode, "bfloat16"

    if adapter_name == "diffusers_sd35":
        from diffusers import AutoencoderKL  # type: ignore[import-not-found]

        vae = AutoencoderKL.from_pretrained(g["model_id"], subfolder="vae", torch_dtype=dtype).to(dev).eval()
        vae.requires_grad_(False)
        shift = float(getattr(vae.config, "shift_factor", 0.0) or 0.0)
        scale = float(getattr(vae.config, "scaling_factor", 1.0))

        @torch.no_grad()
        def _encode(rgb_bchw: torch.Tensor) -> torch.Tensor:
            lat = vae.encode(rgb_bchw.to(device=dev, dtype=vae.dtype)).latent_dist.mode()
            return ((lat.float() - shift) * scale).to(dtype=torch.bfloat16)

        return _encode, "bfloat16"

    if adapter_name == "bagel_mot":
        from qwen_latent_cot.reflective_t2i.generators.bagel import import_bagel_modules

        mods = import_bagel_modules(g.get("source_path"))
        ae_path = Path(g["model_path"]) / "ae.safetensors"
        vae, _ = mods["load_ae"](local_path=str(ae_path))
        if hasattr(vae, "reg") and hasattr(vae.reg, "sample"):
            vae.reg.sample = False
        vae = vae.to(device=dev, dtype=dtype).eval().requires_grad_(False)

        @torch.no_grad()
        def _encode(rgb_bchw: torch.Tensor) -> torch.Tensor:
            lat = vae.encode(rgb_bchw.to(device=dev, dtype=dtype))
            return lat.to(dtype=torch.bfloat16)

        return _encode, "bfloat16"

    raise ValueError(f"Unsupported adapter for VAE latent pre-encoding: {adapter_name}")


def _bf16_to_u16_bytes(tensor: torch.Tensor) -> bytes:
    return tensor.detach().to(device="cpu", dtype=torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--manifest-dir", required=True, help="Directory with manifest_000..063.jsonl")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--shard-idx", type=int, required=True)
    ap.add_argument("--split", default="train", help="Split to encode ('train', 'val', 'test', or 'all')")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--max-aspect-ratio-rel-diff", type=float, default=0.02)
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    done_path = out_dir / f"shard_{args.shard_idx:03d}.done.json"
    if done_path.exists() and not args.overwrite:
        print(f"[preencode s{args.shard_idx:03d}] already done ({done_path}), skipping.", flush=True)
        return

    in_path = Path(args.manifest_dir) / f"manifest_{args.shard_idx:03d}.jsonl"
    if not in_path.exists():
        raise FileNotFoundError(f"Missing manifest shard: {in_path}")

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    width = int(cfg["generator"].get("width", 512))
    height = int(cfg["generator"].get("height", 512))
    active_remaps = _active_path_remaps(DEFAULT_PATH_REMAPS)

    if args.device.startswith("npu"):
        import torch_npu  # noqa: F401
        torch.npu.set_device(args.device)

    t0 = time.time()
    encode_fn, storage_dtype = _load_vae_encoder(cfg, args.device)
    print(f"[preencode s{args.shard_idx:03d}] VAE loaded in {time.time()-t0:.1f}s (size={width}x{height})", flush=True)

    raw_rows: list[dict[str, Any]] = []
    with in_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if args.split != "all" and str(r.get("split", "train")) != args.split:
                continue
            raw_rows.append(r)
            if args.limit > 0 and len(raw_rows) >= args.limit:
                break

    src_tmp = out_dir / f".shard_{args.shard_idx:03d}.src.bin.tmp"
    tar_tmp = out_dir / f".shard_{args.shard_idx:03d}.tar.bin.tmp"
    msk_tmp = out_dir / f".shard_{args.shard_idx:03d}.mask.bin.tmp"
    meta_tmp = out_dir / f".shard_{args.shard_idx:03d}.meta.jsonl.tmp"

    root = in_path.parent
    max_ar = float(args.max_aspect_ratio_rel_diff)

    def _load_one(raw: dict[str, Any]):
        src = raw.get("source_image")
        tar = raw.get("target_image")
        if not src or not tar:
            return None, "missing_path"
        sp = _resolve_path(root, src, active_remaps)
        tp = _resolve_path(root, tar, active_remaps)
        try:
            s_t, t_t, v_t = load_shared_fov_pair(
                sp,
                tp,
                width,
                height,
                geometry=raw.get("geometry"),
                max_aspect_ratio_rel_diff=max_ar,
            )
            return (raw, s_t, t_t, v_t), None
        except ValueError:
            return None, "bad_ar"
        except OSError:
            return None, "bad_io"

    encoded_count = 0
    skipped_ar = 0
    skipped_io = 0
    latent_shape: list[int] | None = None
    t_enc = time.time()

    with (
        src_tmp.open("wb") as f_src,
        tar_tmp.open("wb") as f_tar,
        msk_tmp.open("wb") as f_msk,
        meta_tmp.open("w", encoding="utf-8") as f_meta,
        ThreadPoolExecutor(max_workers=max(1, int(args.num_workers))) as pool,
    ):
        for start in range(0, len(raw_rows), int(args.batch_size)):
            chunk = raw_rows[start : start + int(args.batch_size)]
            loaded = list(pool.map(_load_one, chunk))
            good = []
            for item, err in loaded:
                if item is None:
                    if err == "bad_ar":
                        skipped_ar += 1
                    else:
                        skipped_io += 1
                else:
                    good.append(item)
            if not good:
                continue

            src_batch = torch.stack([x[1] for x in good], dim=0)
            tar_batch = torch.stack([x[2] for x in good], dim=0)
            val_batch = torch.stack([x[3] for x in good], dim=0)

            src_lat = encode_fn(src_batch)
            tar_lat = encode_fn(tar_batch)
            lh, lw = int(src_lat.shape[-2]), int(src_lat.shape[-1])
            if latent_shape is None:
                latent_shape = [int(src_lat.shape[1]), lh, lw]

            mask_lat = F.adaptive_avg_pool2d(val_batch.float(), (lh, lw)).clamp(0.0, 1.0)
            mask_u8 = (mask_lat * 255.0).round().to(torch.uint8).cpu().contiguous().numpy()

            f_src.write(_bf16_to_u16_bytes(src_lat))
            f_tar.write(_bf16_to_u16_bytes(tar_lat))
            f_msk.write(mask_u8.tobytes())

            for idx_in_b, (raw, _, _, _) in enumerate(good):
                action_tag = (
                    raw.get("edit_semantics", {}).get("edit_action")
                    if isinstance(raw.get("edit_semantics"), dict)
                    else None
                ) or raw.get("verified_task_type") or raw.get("semantic_task") or raw.get("task") or "other"
                meta = {
                    "row_idx": encoded_count + idx_in_b,
                    "uid": str(raw.get("uid") or f"s{args.shard_idx:03d}_{encoded_count + idx_in_b}"),
                    "split": str(raw.get("split", "train")),
                    "edit_instruction": " ".join(
                        str(raw.get("edit_instruction") or raw.get("edit_condition") or raw.get("instruction") or "").split()
                    ),
                    "source_caption": str(raw.get("source_caption") or raw.get("original_prompt") or "").strip(),
                    "target_caption": str(raw.get("target_caption") or raw.get("tail_condition") or "").strip(),
                    "short_target_prompt": str(raw.get("short_target_prompt") or "").strip(),
                    "semantic_task": str(action_tag),
                    "semantic_approved": bool(raw.get("semantic_approved", raw.get("approved", True))),
                    "is_global_style_filter": bool(raw.get("is_global_style_filter", False)),
                    "is_ambiguous": bool(raw.get("is_ambiguous", False)),
                    "source_family": str(raw.get("source_family") or ""),
                    "prompt_family": str(raw.get("prompt_family") or ""),
                }
                f_meta.write(json.dumps(meta, ensure_ascii=False) + "\n")

            encoded_count += len(good)
            if encoded_count % 1024 < len(good) or start + int(args.batch_size) >= len(raw_rows):
                dt = max(1e-3, time.time() - t_enc)
                print(
                    f"[preencode s{args.shard_idx:03d}] {min(start+args.batch_size, len(raw_rows))}/{len(raw_rows)} "
                    f"encoded={encoded_count} skip_ar={skipped_ar} skip_io={skipped_io} ({encoded_count/dt:.1f} pairs/s)",
                    flush=True,
                )

    # Atomic rename on completion
    os.replace(src_tmp, out_dir / f"shard_{args.shard_idx:03d}.src.bin")
    os.replace(tar_tmp, out_dir / f"shard_{args.shard_idx:03d}.tar.bin")
    os.replace(msk_tmp, out_dir / f"shard_{args.shard_idx:03d}.mask.bin")
    os.replace(meta_tmp, out_dir / f"shard_{args.shard_idx:03d}.meta.jsonl")

    summary = {
        "shard_idx": int(args.shard_idx),
        "adapter": str(cfg["generator"]["adapter"]),
        "width": width,
        "height": height,
        "latent_shape": latent_shape or [16, height // 8, width // 8],
        "storage_dtype": storage_dtype,
        "count": encoded_count,
        "skipped_ar": skipped_ar,
        "skipped_io": skipped_io,
        "elapsed_seconds": round(time.time() - t_enc, 2),
    }
    done_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[preencode s{args.shard_idx:03d}] COMPLETE: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
