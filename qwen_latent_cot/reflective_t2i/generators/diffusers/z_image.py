"""Z-Image Base (6B single-stream S3-DiT) GeneratorAdapter with strict ImageTokenMaskedLoRA.

Reuses the battle-tested NPU-native ``zcorr.zimage_core`` implementation when available
(e.g., ``/data/zyd_workspace/zimage-isochronic-correction/src``), and enforces strict
single-stream token isolation so LoRA updates apply ONLY to image latent tokens while
text caption tokens and ``context_refiner`` remain 100% frozen.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import functools
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Sequence

from PIL import Image
import torch
import torch.distributed as dist
from torch import nn

from ...core.contracts import ConditionBundle
from ...core.noise_geometry import LinearFlowGeometry
from ...editors.full_dit import FullDiTCorrector
from ...editors.latent_lora import LatentLoRAConfig, LatentLoRACorrector, TokenMaskContext
from ..base import GeneratorAdapter


DEFAULT_ZIMAGE_CORE_SRC = "/data/zyd_workspace/zimage-isochronic-correction/src"

# Calibrated offline from 64 held-out training images encoded through the frozen Z-Image VAE (CV = 0.144).
Z_IMAGE_NATIVE_LATENT_STD: tuple[float, ...] = (
    0.5783, 0.9971, 0.5632, 0.4563,
    0.4686, 0.4690, 0.8349, 0.6841,
    0.5198, 0.7717, 0.5321, 0.6105,
    0.7935, 0.7504, 0.6647, 0.7888,
)


def _import_zimage_core(core_src: str | None = None):
    candidates = [core_src, os.environ.get("ZIMAGE_CORE_SRC"), DEFAULT_ZIMAGE_CORE_SRC]
    for path_str in candidates:
        if path_str and Path(path_str).exists() and str(path_str) not in sys.path:
            sys.path.insert(0, str(path_str))
    from zcorr.zimage_core import (  # type: ignore[import-not-found]
        decode_latents,
        encode_latents,
        load_zimage_components,
    )
    from zcorr.zimage_core.constants import (  # type: ignore[import-not-found]
        BASE_IMAGE_SEQ_LEN,
        BASE_SHIFT,
        MAX_IMAGE_SEQ_LEN,
        MAX_SHIFT,
        SEQ_MULTI_OF,
    )
    return {
        "BASE_IMAGE_SEQ_LEN": BASE_IMAGE_SEQ_LEN,
        "BASE_SHIFT": BASE_SHIFT,
        "MAX_IMAGE_SEQ_LEN": MAX_IMAGE_SEQ_LEN,
        "MAX_SHIFT": MAX_SHIFT,
        "SEQ_MULTI_OF": SEQ_MULTI_OF,
        "decode_latents": decode_latents,
        "encode_latents": encode_latents,
        "load_zimage_components": load_zimage_components,
    }


@dataclass
class ZImageConfig:
    model_path: str = "/data/zyd_workspace/models/Z-Image"
    zimage_core_src: str | None = None
    width: int = 1024
    height: int = 1024
    num_inference_steps: int = 50
    max_sequence_length: int = 512
    dtype: str = "bfloat16"
    t_eps: float = 0.05
    corrector_mode: str = "lora"  # "lora" | "full_dit"
    keep_base_copy: bool = False
    init_weights_path: str | None = None
    lora_rank: int = 16
    lora_alpha: float | None = None
    layer_scope: str | Sequence[int] = "middle_third"
    adapt_noise_refiner: bool = False
    target_suffixes: tuple[str, ...] = ("to_q", "to_k", "to_v", "to_out.0")


class ZImageAdapter(GeneratorAdapter):
    """Frozen Z-Image Base S3-DiT with token-masked image-only LoRA or full-DiT corrector."""

    def __init__(
        self,
        transformer: nn.Module,
        vae: nn.Module,
        text_encoder: nn.Module,
        tokenizer: Any,
        scheduler: Any,
        config: ZImageConfig,
        *,
        core_helpers: dict[str, Any] | None = None,
        attach_corrector: bool = True,
    ) -> None:
        self.transformer = transformer
        if not (attach_corrector and config.corrector_mode == "full_dit" and not config.keep_base_copy):
            self.transformer.eval().requires_grad_(False)
        self.vae = vae.eval().requires_grad_(False)
        self.text_encoder = text_encoder.eval().requires_grad_(False)
        self.tokenizer = tokenizer
        self.scheduler = scheduler
        self.config = config
        self._core = core_helpers or _import_zimage_core(config.zimage_core_src)
        self._device = next(transformer.parameters()).device
        self._model_dtype = (
            torch.bfloat16
            if config.dtype == "bfloat16" and self._device.type != "cpu"
            else torch.float32
        )
        self._geometry = LinearFlowGeometry(
            prediction_type="v_to_clean",
            noise_scale=1.0,
            t_eps=float(config.t_eps),
        )
        self._token_mask_ctx = TokenMaskContext()
        self._active_image_token_len: int | None = None
        self._hook_handle = None

        self.corrector: LatentLoRACorrector | FullDiTCorrector | None = None
        if attach_corrector:
            if config.corrector_mode == "full_dit":
                if config.keep_base_copy:
                    corr_mod = copy.deepcopy(self.transformer).eval().requires_grad_(False)
                    self.corrector = FullDiTCorrector(corr_mod, base_module=self.transformer)
                else:
                    self.transformer.train().requires_grad_(True)
                    self.corrector = FullDiTCorrector(self.transformer, base_module=None)
            else:
                # Pre-hook on layers[0] reads exact unified sequence length (B, L_unified, D)
                # and masks LoRA strictly to indices [0 : x_len) (image tokens only).
                if hasattr(self.transformer, "layers") and len(self.transformer.layers) > 0:
                    self._hook_handle = self.transformer.layers[0].register_forward_pre_hook(
                        self._set_single_stream_image_mask
                    )
                include_prefixes = ("layers.", "noise_refiner.") if config.adapt_noise_refiner else ("layers.",)
                lora_cfg = LatentLoRAConfig(
                    adapter_name="corrector",
                    rank=int(config.lora_rank),
                    alpha=config.lora_alpha,
                    layer_scope=config.layer_scope,
                    block_prefix="layers",
                    include_prefixes=include_prefixes,
                    exclude_substrings=("context_refiner",),
                    target_suffixes=config.target_suffixes,
                    masked_prefixes=("layers.",),
                )
                self.corrector = LatentLoRACorrector(
                    self.transformer,
                    lora_cfg,
                    num_blocks=len(self.transformer.layers),
                    token_mask_ctx=self._token_mask_ctx,
                )

    @classmethod
    def from_pretrained(cls, config: ZImageConfig, *, device: str | torch.device = "npu:0", attach_corrector: bool = True) -> "ZImageAdapter":
        core = _import_zimage_core(config.zimage_core_src)
        dev = torch.device(device)
        dtype = torch.bfloat16 if config.dtype == "bfloat16" and dev.type != "cpu" else torch.float32
        if attach_corrector and config.corrector_mode == "full_dit" and not config.keep_base_copy:
            from transformers import AutoModel, AutoTokenizer  # type: ignore[import-not-found]
            from zcorr.zimage_core.attention import set_attention_backend  # type: ignore[import-not-found]
            from zcorr.zimage_core.autoencoder import AutoencoderKL  # type: ignore[import-not-found]
            from zcorr.zimage_core.constants import (  # type: ignore[import-not-found]
                DEFAULT_SCHEDULER_NUM_TRAIN_TIMESTEPS,
                DEFAULT_SCHEDULER_SHIFT,
                DEFAULT_SCHEDULER_USE_DYNAMIC_SHIFTING,
                DEFAULT_TRANSFORMER_CAP_FEAT_DIM,
                DEFAULT_TRANSFORMER_DIM,
                DEFAULT_TRANSFORMER_F_PATCH_SIZE,
                DEFAULT_TRANSFORMER_IN_CHANNELS,
                DEFAULT_TRANSFORMER_N_HEADS,
                DEFAULT_TRANSFORMER_N_KV_HEADS,
                DEFAULT_TRANSFORMER_N_LAYERS,
                DEFAULT_TRANSFORMER_N_REFINER_LAYERS,
                DEFAULT_TRANSFORMER_NORM_EPS,
                DEFAULT_TRANSFORMER_PATCH_SIZE,
                DEFAULT_TRANSFORMER_QK_NORM,
                DEFAULT_TRANSFORMER_T_SCALE,
                DEFAULT_VAE_IN_CHANNELS,
                DEFAULT_VAE_LATENT_CHANNELS,
                DEFAULT_VAE_NORM_NUM_GROUPS,
                DEFAULT_VAE_OUT_CHANNELS,
                DEFAULT_VAE_SCALING_FACTOR,
                ROPE_AXES_DIMS,
                ROPE_AXES_LENS,
                ROPE_THETA,
            )
            from zcorr.zimage_core.loader import load_sharded_safetensors  # type: ignore[import-not-found]
            from zcorr.zimage_core.scheduler import FlowMatchEulerDiscreteScheduler  # type: ignore[import-not-found]
            from zcorr.zimage_core.transformer import (  # type: ignore[import-not-found]
                ZImageTransformer2DModel,
                ZImageTransformerBlock,
            )

            set_attention_backend("_native_flash" if dev.type == "cuda" else "native")
            model_dir = Path(config.model_path)

            vae_dir = model_dir / "vae"
            v_cfg = json.loads((vae_dir / "config.json").read_text(encoding="utf-8"))
            vae = AutoencoderKL(
                in_channels=v_cfg.get("in_channels", DEFAULT_VAE_IN_CHANNELS),
                out_channels=v_cfg.get("out_channels", DEFAULT_VAE_OUT_CHANNELS),
                down_block_types=tuple(v_cfg.get("down_block_types", ("DownEncoderBlock2D",))),
                up_block_types=tuple(v_cfg.get("up_block_types", ("UpDecoderBlock2D",))),
                block_out_channels=tuple(v_cfg.get("block_out_channels", (64,))),
                layers_per_block=v_cfg.get("layers_per_block", 1),
                latent_channels=v_cfg.get("latent_channels", DEFAULT_VAE_LATENT_CHANNELS),
                norm_num_groups=v_cfg.get("norm_num_groups", DEFAULT_VAE_NORM_NUM_GROUPS),
                scaling_factor=v_cfg.get("scaling_factor", DEFAULT_VAE_SCALING_FACTOR),
                shift_factor=v_cfg.get("shift_factor", None),
                use_quant_conv=v_cfg.get("use_quant_conv", True),
                use_post_quant_conv=v_cfg.get("use_post_quant_conv", True),
                mid_block_add_attention=v_cfg.get("mid_block_add_attention", True),
            )
            vae.load_state_dict(load_sharded_safetensors(vae_dir, device="cpu"), strict=False)
            vae = vae.to(device=dev, dtype=torch.float32).eval().requires_grad_(False)

            os.environ["TOKENIZERS_PARALLELISM"] = "false"
            text_encoder_dir = model_dir / "text_encoder"
            text_encoder = AutoModel.from_pretrained(str(text_encoder_dir), torch_dtype=dtype, trust_remote_code=True)
            text_encoder = text_encoder.to(dev).eval().requires_grad_(False)
            tokenizer_dir = model_dir / "tokenizer"
            tokenizer = AutoTokenizer.from_pretrained(
                str(tokenizer_dir) if tokenizer_dir.exists() else str(text_encoder_dir),
                trust_remote_code=True,
            )

            s_cfg = json.loads((model_dir / "scheduler" / "scheduler_config.json").read_text(encoding="utf-8"))
            scheduler = FlowMatchEulerDiscreteScheduler(
                num_train_timesteps=s_cfg.get("num_train_timesteps", DEFAULT_SCHEDULER_NUM_TRAIN_TIMESTEPS),
                shift=s_cfg.get("shift", DEFAULT_SCHEDULER_SHIFT),
                use_dynamic_shifting=s_cfg.get("use_dynamic_shifting", DEFAULT_SCHEDULER_USE_DYNAMIC_SHIFTING),
            )

            use_fsdp = dist.is_initialized() and dist.get_world_size() > 1
            rank = dist.get_rank() if use_fsdp else 0
            tr_dir = model_dir / "transformer"
            t_cfg = json.loads((tr_dir / "config.json").read_text(encoding="utf-8"))
            with torch.device("meta"):
                tr = ZImageTransformer2DModel(
                    all_patch_size=tuple(t_cfg.get("all_patch_size", DEFAULT_TRANSFORMER_PATCH_SIZE)),
                    all_f_patch_size=tuple(t_cfg.get("all_f_patch_size", DEFAULT_TRANSFORMER_F_PATCH_SIZE)),
                    in_channels=t_cfg.get("in_channels", DEFAULT_TRANSFORMER_IN_CHANNELS),
                    dim=t_cfg.get("dim", DEFAULT_TRANSFORMER_DIM),
                    n_layers=t_cfg.get("n_layers", DEFAULT_TRANSFORMER_N_LAYERS),
                    n_refiner_layers=t_cfg.get("n_refiner_layers", DEFAULT_TRANSFORMER_N_REFINER_LAYERS),
                    n_heads=t_cfg.get("n_heads", DEFAULT_TRANSFORMER_N_HEADS),
                    n_kv_heads=t_cfg.get("n_kv_heads", DEFAULT_TRANSFORMER_N_KV_HEADS),
                    norm_eps=t_cfg.get("norm_eps", DEFAULT_TRANSFORMER_NORM_EPS),
                    qk_norm=t_cfg.get("qk_norm", DEFAULT_TRANSFORMER_QK_NORM),
                    cap_feat_dim=t_cfg.get("cap_feat_dim", DEFAULT_TRANSFORMER_CAP_FEAT_DIM),
                    rope_theta=t_cfg.get("rope_theta", ROPE_THETA),
                    t_scale=t_cfg.get("t_scale", DEFAULT_TRANSFORMER_T_SCALE),
                    axes_dims=t_cfg.get("axes_dims", ROPE_AXES_DIMS),
                    axes_lens=t_cfg.get("axes_lens", ROPE_AXES_LENS),
                )
            if rank == 0:
                if config.init_weights_path:
                    tr_sd = torch.load(config.init_weights_path, map_location="cpu", weights_only=True)
                    tr_sd = {
                        k.replace("_fsdp_wrapped_module.", "").replace("_checkpoint_wrapped_module.", ""): v.float()
                        for k, v in tr_sd.items()
                    }
                else:
                    tr_sd = load_sharded_safetensors(tr_dir, device="cpu", dtype=torch.float32)
                tr.load_state_dict(tr_sd, strict=bool(config.init_weights_path), assign=True)
                del tr_sd
            tr.train().requires_grad_(True)
            if use_fsdp:
                from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
                    CheckpointImpl,
                    apply_activation_checkpointing,
                    checkpoint_wrapper,
                )
                from torch.distributed.fsdp import (
                    FullyShardedDataParallel as FSDP,
                    MixedPrecision,
                    ShardingStrategy,
                )
                from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

                auto_wrap = functools.partial(
                    transformer_auto_wrap_policy, transformer_layer_cls={ZImageTransformerBlock}
                )
                mp = MixedPrecision(
                    param_dtype=dtype, reduce_dtype=torch.float32, buffer_dtype=dtype
                )
                tr = FSDP(
                    tr,
                    auto_wrap_policy=auto_wrap,
                    mixed_precision=mp,
                    sharding_strategy=ShardingStrategy.FULL_SHARD,
                    device_id=dev,
                    sync_module_states=True,
                    param_init_fn=(lambda m: m.to_empty(device=dev, recurse=False)) if rank != 0 else None,
                    use_orig_params=True,
                )
                apply_activation_checkpointing(
                    tr,
                    checkpoint_wrapper_fn=functools.partial(
                        checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT
                    ),
                    check_fn=lambda m: isinstance(m, ZImageTransformerBlock),
                )
            else:
                tr = tr.to(dev)
            return cls(
                transformer=tr,
                vae=vae,
                text_encoder=text_encoder,
                tokenizer=tokenizer,
                scheduler=scheduler,
                config=config,
                core_helpers=core,
                attach_corrector=True,
            )

        components = core["load_zimage_components"](config.model_path, device=dev, dtype=dtype)
        return cls(
            transformer=components["transformer"],
            vae=components["vae"],
            text_encoder=components["text_encoder"],
            tokenizer=components["tokenizer"],
            scheduler=components["scheduler"],
            config=config,
            core_helpers=core,
            attach_corrector=attach_corrector,
        )

    def _set_single_stream_image_mask(self, _module, args):
        if not args or self._active_image_token_len is None:
            return
        unified = args[0]
        if not isinstance(unified, torch.Tensor) or unified.ndim != 3:
            return
        bsz, seq_len, _ = unified.shape
        img_len = min(int(self._active_image_token_len), seq_len)
        mask = torch.zeros((bsz, seq_len, 1), device=unified.device, dtype=torch.bool)
        mask[:, :img_len, 0] = True
        self._token_mask_ctx._mask = mask

    @property
    def geometry(self) -> LinearFlowGeometry:
        return self._geometry

    @property
    def device(self) -> torch.device:
        return self._device

    def _latent_hw(self) -> tuple[int, int]:
        scale_factor = getattr(self.vae, "vae_scale_factor", 8)
        return self.config.height // scale_factor, self.config.width // scale_factor

    def _image_seq_len(self, h: int, w: int) -> int:
        p = int(getattr(self.transformer, "all_patch_size", (2,))[0])
        seq_mult = int(self._core["SEQ_MULTI_OF"])
        raw = (h // p) * (w // p)
        pad = (-raw) % seq_mult
        return raw + pad

    def progress_grid(self) -> list[float]:
        lh, lw = self._latent_hw()
        p = int(getattr(self.transformer, "all_patch_size", (2,))[0])
        img_seq = (lh // p) * (lw // p)
        base_seq = self._core["BASE_IMAGE_SEQ_LEN"]
        max_seq = self._core["MAX_IMAGE_SEQ_LEN"]
        base_shift = self._core["BASE_SHIFT"]
        max_shift = self._core["MAX_SHIFT"]
        m = (max_shift - base_shift) / (max_seq - base_seq)
        mu = float(img_seq * m + (base_shift - m * base_seq))

        steps = int(self.config.num_inference_steps)
        sigmas = [1.0 - i / steps for i in range(steps + 1)]
        use_dyn = bool(getattr(self.scheduler.config, "use_dynamic_shifting", False))
        shift = float(getattr(self.scheduler.config, "shift", 3.0))
        shifted = []
        for s in sigmas:
            if s <= 0.0:
                shifted.append(0.0)
            elif s >= 1.0:
                shifted.append(1.0)
            elif use_dyn:
                shifted.append(math.exp(mu) / (math.exp(mu) + (1.0 / s - 1.0)))
            else:
                shifted.append(shift * s / (1.0 + (shift - 1.0) * s))
        return [round(1.0 - s, 7) for s in shifted]

    def sample_initial_noise(self, *, seed: int, batch_size: int = 1) -> torch.Tensor:
        lh, lw = self._latent_hw()
        channels = int(getattr(self.transformer, "in_channels", 16))
        gen = torch.Generator(device=self._device).manual_seed(int(seed))
        return self._geometry.sample_noise(
            (batch_size, channels, lh, lw),
            device=self._device,
            dtype=torch.float32,
            generator=gen,
        )

    @torch.no_grad()
    def encode_prompt(self, text: str | None) -> ConditionBundle:
        prompt_str = "" if text is None else str(text)
        messages = [{"role": "user", "content": prompt_str}]
        formatted = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        encoded = self.tokenizer(
            [formatted],
            padding="max_length",
            max_length=int(self.config.max_sequence_length),
            truncation=True,
            return_tensors="pt",
        )
        input_ids = encoded.input_ids.to(self._device)
        attn_mask = encoded.attention_mask.to(self._device).bool()
        out = self.text_encoder(input_ids=input_ids, attention_mask=attn_mask, output_hidden_states=True)
        feat = out.hidden_states[-2][0][attn_mask[0]].to(dtype=self._model_dtype)
        return ConditionBundle(raw_text=text, payload=[feat], mode="z_image")

    @torch.no_grad()
    def encode_clean(self, rgb_minus1_1: torch.Tensor) -> torch.Tensor:
        return self._core["encode_latents"](self.vae, rgb_minus1_1.to(self._device)).float()

    @torch.no_grad()
    def decode_preview(self, clean_tensor: torch.Tensor) -> Image.Image:
        rgb = self._core["decode_latents"](self.vae, clean_tensor.to(self._device))
        arr = ((rgb[0].float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
        return Image.fromarray(arr.permute(1, 2, 0).cpu().numpy())

    def _predict_v_zimage(
        self,
        z: torch.Tensor,
        p: float | torch.Tensor,
        cond: ConditionBundle,
        *,
        use_corrector: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.corrector is not None:
            self.corrector.set_active(bool(use_corrector))
        bsz, _, lh, lw = z.shape
        t_clean = torch.as_tensor(p, device=self._device, dtype=torch.float32)
        if t_clean.ndim == 0:
            t_clean = t_clean.expand(bsz)
        x_list = [z[i].to(device=self._device, dtype=self._model_dtype).unsqueeze(1) for i in range(bsz)]
        cap_list = cond.payload if len(cond.payload) == bsz else [cond.payload[0]] * bsz
        cap_list = [c.to(device=self._device, dtype=self._model_dtype) for c in cap_list]

        self._active_image_token_len = self._image_seq_len(lh, lw)
        self._token_mask_ctx._mask = None
        try:
            net = self.corrector.active_module if isinstance(self.corrector, FullDiTCorrector) else self.transformer
            pred_list = net(x_list, t_clean, cap_list)[0]
        finally:
            self._active_image_token_len = None
            self._token_mask_ctx._mask = None
            if self.corrector is not None:
                self.corrector.set_active(False)

        v_pred = torch.stack([item.squeeze(1) for item in pred_list], dim=0).float()
        return v_pred, t_clean

    def predict_v_clean(
        self,
        z: torch.Tensor,
        p: float | torch.Tensor,
        cond: ConditionBundle,
        *,
        use_corrector: bool = False,
    ) -> torch.Tensor:
        v_pred, _ = self._predict_v_zimage(z, p, cond, use_corrector=use_corrector)
        return v_pred

    def predict_clean(
        self,
        z: torch.Tensor,
        p: float | torch.Tensor,
        cond: ConditionBundle,
        *,
        use_corrector: bool = False,
    ) -> torch.Tensor:
        v_pred, t_clean = self._predict_v_zimage(z, p, cond, use_corrector=use_corrector)
        return self._geometry.to_clean(z.float(), t_clean, v_pred)
