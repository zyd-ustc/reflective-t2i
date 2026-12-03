"""Unified GeneratorAdapter factory & checkpoint loader across Z-Image, SD3.5, and SenseNova-U1.5."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .base import GeneratorAdapter
from .diffusers.sd35 import SD35_NATIVE_LATENT_STD, SD35Adapter, SD35Config
from .diffusers.z_image import Z_IMAGE_NATIVE_LATENT_STD, ZImageAdapter, ZImageConfig
from .u15 import U15_NATIVE_PIXEL_STD, U15Adapter, U15Config

DEFAULT_NATIVE_STD_BY_ADAPTER: dict[str, tuple[float, ...]] = {
    "z_image_s3dit": Z_IMAGE_NATIVE_LATENT_STD,
    "diffusers_sd35": SD35_NATIVE_LATENT_STD,
    "sensenova_u15": U15_NATIVE_PIXEL_STD,
}


def build_generator(
    cfg: dict[str, Any],
    device: str,
    *,
    attach_corrector: bool = True,
    default_rank: int = 96,
    default_scope: str = "no_tail2",
    default_sd_size: int = 512,
    default_zimage_src: str | None = None,
    config_root: str | Path | None = None,
) -> SD35Adapter | ZImageAdapter | U15Adapter:
    """Instantiate any supported GeneratorAdapter (`z_image_s3dit`, `diffusers_sd35`, `sensenova_u15`)."""
    g = cfg["generator"]
    c = cfg.get("corrector", {})
    adapter_name = str(g["adapter"])
    mode = str(c.get("mode", "lora"))
    if mode != "lora":
        raise ValueError(f"Only corrector mode='lora' is supported, got {mode!r}")
    common = dict(
        dtype=str(g.get("dtype", "bfloat16")),
        init_weights_path=c.get("init_weights_path"),
    )

    if adapter_name == "z_image_s3dit":
        config = ZImageConfig(
            model_path=g["model_path"],
            zimage_core_src=g.get("zimage_core_src", default_zimage_src),
            width=int(g.get("width", 512)),
            height=int(g.get("height", 512)),
            num_inference_steps=int(g.get("num_inference_steps", 30)),
            lora_rank=int(c.get("rank", default_rank)),
            lora_alpha=float(c["alpha"]) if c.get("alpha") is not None else ZImageConfig.lora_alpha,
            use_rslora=bool(c.get("use_rslora", ZImageConfig.use_rslora)),
            layer_scope=c.get("layer_scope", default_scope),
            adapt_noise_refiner=bool(c.get("adapt_noise_refiner", ZImageConfig.adapt_noise_refiner)),
            target_suffixes=tuple(c.get("target_suffixes", ZImageConfig.target_suffixes)),
            **common,
        )
        return ZImageAdapter.from_pretrained(config, device=device, attach_corrector=attach_corrector)

    if adapter_name == "diffusers_sd35":
        config = SD35Config(
            model_id=g["model_id"],
            width=int(g.get("width", default_sd_size)),
            height=int(g.get("height", default_sd_size)),
            num_inference_steps=int(g.get("num_inference_steps", 40)),
            lora_rank=int(c.get("rank", default_rank)),
            lora_alpha=float(c["alpha"]) if c.get("alpha") is not None else SD35Config.lora_alpha,
            use_rslora=bool(c.get("use_rslora", SD35Config.use_rslora)),
            layer_scope=c.get("layer_scope", default_scope),
            include_ff=bool(c.get("include_ff", SD35Config.include_ff)),
            include_text_kv=bool(c.get("include_text_kv", SD35Config.include_text_kv)),
            include_adaln=bool(c.get("include_adaln", SD35Config.include_adaln)),
            **common,
        )
        return SD35Adapter.from_pretrained(config, device=device, attach_corrector=attach_corrector)

    if adapter_name == "sensenova_u15":
        src_path = Path(str(g.get("source_path", "../sensenova-u15-c35c83b")))
        if not src_path.is_absolute() and config_root is not None:
            src_path = (Path(config_root) / src_path).resolve()
        config = U15Config(
            model_path=g["model_path"],
            source_path=str(src_path),
            width=int(g.get("width", 512)),
            height=int(g.get("height", 512)),
            num_inference_steps=int(g.get("num_inference_steps", 50)),
            timestep_shift=float(g.get("timestep_shift", 3.0)),
            lora_rank=int(c.get("rank", default_rank)),
            activation_checkpointing=bool(c.get("activation_checkpointing", True)),
            **common,
        )
        return U15Adapter.from_pretrained(config, device=device, attach_corrector=attach_corrector)

    raise ValueError(f"Unsupported generator adapter: {adapter_name}")


def load_corrector_weights(
    adapter: GeneratorAdapter,
    checkpoint: str | Path,
    *,
    prefer_ema: bool = True,
    strict: bool = True,
) -> Path:
    """Load LoRA corrector weights from a step directory (preferring EMA) or a direct `.pt` file."""
    if adapter.corrector is None:
        raise RuntimeError("GeneratorAdapter has no attached corrector to load weights into")
    path = Path(checkpoint)
    if path.is_dir():
        candidates = (
            [path / "corrector_ema.pt", path / "corrector.pt", path / "rank_00000.pt"]
            if prefer_ema
            else [path / "corrector.pt", path / "corrector_ema.pt", path / "rank_00000.pt"]
        )
        chosen = next((cand for cand in candidates if cand.exists()), None)
        if chosen is None:
            raise FileNotFoundError(f"No corrector checkpoint found in {path}")
        path = chosen
    weights_only = path.name != "rank_00000.pt"
    sd = torch.load(path, map_location="cpu", weights_only=weights_only)
    adapter.corrector.load_state_dict_trainable(sd, strict=strict)
    del sd
    return path
