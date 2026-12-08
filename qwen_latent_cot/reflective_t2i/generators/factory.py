"""Unified GeneratorAdapter factory & checkpoint loader for Z-Image, SD3.5, BAGEL-7B-MoT, and SenseNova-U1.5."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .bagel import BagelAdapter, BagelConfig
from .base import GeneratorAdapter
from .diffusers.sd35 import SD35Adapter, SD35Config
from .diffusers.z_image import ZImageAdapter, ZImageConfig
from .u15 import U15Adapter, U15Config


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
) -> BagelAdapter | SD35Adapter | U15Adapter | ZImageAdapter:
    """Instantiate a supported GeneratorAdapter (`z_image_s3dit`, `diffusers_sd35`, `bagel_mot`, `sensenova_u15`)."""
    del config_root  # retained in signature for caller compatibility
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

    if adapter_name == "bagel_mot":
        config = BagelConfig(
            model_path=g["model_path"],
            source_path=g.get("source_path"),
            width=int(g.get("width", 512)),
            height=int(g.get("height", 512)),
            num_inference_steps=int(g.get("num_inference_steps", 50)),
            timestep_shift=float(g.get("timestep_shift", BagelConfig.timestep_shift)),
            cfg_renorm_type=str(g.get("cfg_renorm_type", BagelConfig.cfg_renorm_type)),
            cfg_renorm_min=float(g.get("cfg_renorm_min", BagelConfig.cfg_renorm_min)),
            lora_rank=int(c.get("rank", default_rank)),
            lora_alpha=float(c["alpha"]) if c.get("alpha") is not None else BagelConfig.lora_alpha,
            use_rslora=bool(c.get("use_rslora", BagelConfig.use_rslora)),
            layer_scope=c.get("layer_scope", default_scope),
            include_ff=bool(c.get("include_ff", BagelConfig.include_ff)),
            enable_text_kv_adapter=bool(c.get("enable_text_kv_adapter", BagelConfig.enable_text_kv_adapter)),
            text_kv_rank=int(c.get("text_kv_rank", BagelConfig.text_kv_rank)),
            text_kv_alpha=(
                float(c["text_kv_alpha"])
                if c.get("text_kv_alpha") is not None
                else BagelConfig.text_kv_alpha
            ),
            activation_checkpointing=bool(c.get("activation_checkpointing", BagelConfig.activation_checkpointing)),
            **common,
        )
        return BagelAdapter.from_pretrained(config, device=device, attach_corrector=attach_corrector)

    if adapter_name == "sensenova_u15":
        cfg_int = g.get("cfg_interval", U15Config.cfg_interval)
        config = U15Config(
            model_path=g["model_path"],
            source_path=g.get("source_path"),
            width=int(g.get("width", 512)),
            height=int(g.get("height", 512)),
            num_inference_steps=int(g.get("num_inference_steps", 50)),
            timestep_shift=float(g.get("timestep_shift", U15Config.timestep_shift)),
            guidance_scale=float(g.get("guidance_scale", U15Config.guidance_scale)),
            cfg_interval=(float(cfg_int[0]), float(cfg_int[1])),
            cfg_norm=str(g.get("cfg_norm", U15Config.cfg_norm)),
            t_eps=float(g.get("t_eps", U15Config.t_eps)),
            lora_rank=int(c.get("rank", default_rank)),
            lora_alpha=float(c["alpha"]) if c.get("alpha") is not None else U15Config.lora_alpha,
            use_rslora=bool(c.get("use_rslora", U15Config.use_rslora)),
            layer_scope=c.get("layer_scope", default_scope),
            include_ff=bool(c.get("include_ff", U15Config.include_ff)),
            enable_text_kv_adapter=bool(c.get("enable_text_kv_adapter", U15Config.enable_text_kv_adapter)),
            text_kv_rank=int(c.get("text_kv_rank", U15Config.text_kv_rank)),
            text_kv_alpha=(
                float(c["text_kv_alpha"])
                if c.get("text_kv_alpha") is not None
                else U15Config.text_kv_alpha
            ),
            activation_checkpointing=bool(c.get("activation_checkpointing", U15Config.activation_checkpointing)),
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
            [path / "corrector_ema.pt", path / "corrector.pt"]
            if prefer_ema
            else [path / "corrector.pt", path / "corrector_ema.pt"]
        )
        chosen = next((cand for cand in candidates if cand.exists()), None)
        if chosen is None:
            raise FileNotFoundError(f"No corrector checkpoint found in {path}")
        path = chosen
    sd = torch.load(path, map_location="cpu", weights_only=True)
    adapter.corrector.load_state_dict_trainable(sd, strict=strict)
    del sd
    return path
