"""SenseNova-U1.5-8B-MoT (Pixel-Space Unified MoT) GeneratorAdapter for canonical `v4.1`.

Completely refactored from scratch for `reflective_t2i_v1` (v4.1):
  - Pure pixel-space flow geometry: `x_p = p * x_clean + (1 - p) * (sigma * eps)` with
    resolution-dependent `sigma = noise_scale * sqrt(tokens / base_seq_len)` (`sigma = 2.0`
    at `512x512` = 256 tokens, NO VAE!), clean-x prediction via `ConvDecoder`, and
    `v_clean = (x_pred - z) / clamp_min(1 - p, t_eps)` (`LinearFlowGeometry("clean_x", 2.0, 0.05)`).
  - Official shifted time schedule: 50 steps (`51` nodes), `timestep_shift=3.0`
    (`p = 1 - shift*(1-u)/(1 + (shift-1)*(1-u))`), aligning `[0.06, 0.16]` (10 native intervals)
    and `p0 = 0.24` (step 24/50) directly with the canonical `v4.1` window.
  - Physical MoT isolation: attaches canonical switchable `LatentLoRACorrector` (`r=96, alpha=32,
    rsLoRA, no_tail2`) strictly to `layers.0..39` `*_mot_gen` attention + MLP projections
    (280 linears), keeping the entire Qwen3-8B UND expert (`vision_model`, `lm_head`, UND attn/MLP,
    and tail 2 layers `40..41`) 100% physically frozen for single-model self-reflection.
  - True batched training & autograd safety: supports `B >= 1`, true per-sample timesteps `tau_i`
    (never averaged), mixed-length / mixed-dropout prefixes (`ConditionBundle` list payload),
    non-inplace functional KV-cache concatenation, 3D `(t, h, w)` RoPE, and checkpoint-safe
    per-layer `use_corrector` toggling (`torch.utils.checkpoint(..., use_reentrant=False)`).
  - Zero-patch Ascend 910C NPU runtime: automatically patches `create_block_causal_mask` for
    device placement, sets `attn_backend="sdpa"`, and streams sharded safetensors via 4-wave
    OS mmap without multi-GB HCCL weight broadcasts.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
import importlib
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
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..core.contracts import ConditionBundle
from ..core.noise_geometry import LinearFlowGeometry
from ..editors.latent_lora import LatentLoRAConfig, LatentLoRACorrector
from .base import GeneratorAdapter


DEFAULT_U15_SRC = os.environ.get(
    "SENSENOVA_U1_SRC_PATH",
    "/data/zyd_workspace/bagel-LatentCoT/code/SenseNova-U1",
)


def _autocast(device: torch.device, dtype: torch.dtype):
    if device.type == "cpu" or dtype == torch.float32:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


def _npu_safe_create_block_causal_mask(index: torch.Tensor) -> torch.Tensor:
    """Device-safe replacement for `sensenova_u1`'s `create_block_causal_mask` (avoids CPU scalars on NPU)."""
    seq_len = int(index.size(0))
    idx_i = index.unsqueeze(1).expand(seq_len, seq_len)
    idx_j = index.unsqueeze(0).expand(seq_len, seq_len)
    arange = torch.arange(seq_len, device=index.device)
    mask = (idx_j == idx_i) | (arange.unsqueeze(0) <= arange.unsqueeze(1))
    return torch.zeros((1, 1, seq_len, seq_len), device=index.device, dtype=torch.float32).masked_fill(
        ~mask[None, None], float("-inf")
    )


def import_sensenova_u1(source_path: str | Path | None = None) -> dict[str, Any]:
    """Import official `sensenova_u1` package with NPU-safe SDPA & block-causal mask patching."""
    candidates = [
        source_path,
        os.environ.get("SENSENOVA_U1_SRC_PATH"),
        DEFAULT_U15_SRC,
        "/data/zyd_workspace/bagel-LatentCoT/code/sensenova-u15-c35c83b",
    ]
    resolved: Path | None = None
    for cand in candidates:
        if cand and Path(cand).exists():
            resolved = Path(cand).resolve()
            break
    if resolved is None:
        raise FileNotFoundError(
            f"SenseNova-U1 source directory not found (tried {candidates}). "
            "Set generator.source_path or SENSENOVA_U1_SRC_PATH."
        )
    src_dir = resolved / "src" if (resolved / "src").is_dir() else resolved
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    pkg = importlib.import_module("sensenova_u1")
    if hasattr(pkg, "set_attn_backend"):
        pkg.set_attn_backend("sdpa")

    mod_qwen3 = importlib.import_module("sensenova_u1.models.neo_unify.modeling_qwen3")
    mod_chat = importlib.import_module("sensenova_u1.models.neo_unify.modeling_neo_chat")
    mod_utils = importlib.import_module("sensenova_u1.models.neo_unify.utils")
    mod_conv = importlib.import_module("sensenova_u1.models.neo_unify.conversation")

    # Patch device-unsafe torch.where(..., torch.tensor(0.0), torch.tensor(-inf)) on NPU
    mod_qwen3.create_block_causal_mask = _npu_safe_create_block_causal_mask
    mod_chat.create_block_causal_mask = _npu_safe_create_block_causal_mask

    return {
        "pkg": pkg,
        "NEOChatConfig": pkg.NEOChatConfig,
        "NEOChatModel": pkg.NEOChatModel,
        "SYSTEM_MESSAGE_FOR_GEN": mod_utils.SYSTEM_MESSAGE_FOR_GEN,
        "load_image_native": mod_utils.load_image_native,
        "get_conv_template": mod_conv.get_conv_template,
        "apply_rotary_pos_emb": mod_qwen3.apply_rotary_pos_emb,
        "create_block_causal_mask": _npu_safe_create_block_causal_mask,
        "optimized_scale": getattr(mod_chat, "optimized_scale", None),
    }


@dataclass
class _U15Prefix:
    """Independent per-sample read-only text prefix KV cache for SenseNova-U1.5 GEN attention."""

    key_cache: list[torch.Tensor]    # len=num_layers, each (H_kv, S_prefix, D)
    value_cache: list[torch.Tensor]  # len=num_layers, each (H_kv, S_prefix, D)
    kv_len: int
    indexes: torch.Tensor            # (3, N_img_tokens) image (t, h, w) RoPE indices


@dataclass
class U15Config:
    model_path: str = "/data/zyd_workspace/models/SenseNova-U1.5-8B-MoT"
    source_path: str | None = DEFAULT_U15_SRC
    width: int = 512
    height: int = 512
    num_inference_steps: int = 50
    timestep_shift: float = 3.0
    guidance_scale: float = 4.0
    cfg_interval: tuple[float, float] = (0.0, 0.80)
    cfg_norm: str = "none"
    dtype: str = "bfloat16"
    t_eps: float = 0.05
    init_weights_path: str | None = None
    lora_rank: int = 96
    lora_alpha: float | None = 32.0
    use_rslora: bool = True
    layer_scope: str | Sequence[int] = "no_tail2"
    include_ff: bool = True
    enable_text_kv_adapter: bool = False
    text_kv_rank: int = 64
    text_kv_alpha: float | None = 16.0
    activation_checkpointing: bool = True


def _load_sharded_safetensors_mmap(
    model: nn.Module,
    model_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
) -> nn.Module:
    """Stream sharded safetensors directly to `device` via OS-mmap `safe_open` (zero 16x RAM blowup)."""
    from accelerate.utils import set_module_tensor_to_device  # type: ignore[import-not-found]
    from safetensors.torch import safe_open  # type: ignore[import-not-found]

    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        shard_to_keys: dict[str, list[str]] = {}
        for key, shard in weight_map.items():
            shard_to_keys.setdefault(shard, []).append(key)
    else:
        single = model_dir / "model.safetensors"
        if not single.exists():
            raise FileNotFoundError(f"Missing model.safetensors[.index.json] in {model_dir}")
        shard_to_keys = {"model.safetensors": []}

    expected_all = {n for n, _ in model.named_parameters()} | {n for n, _ in model.named_buffers()}
    loaded_keys: set[str] = set()
    unexpected: list[str] = []

    for shard_name in sorted(shard_to_keys.keys()):
        shard_path = model_dir / shard_name
        with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
            keys = shard_to_keys[shard_name] or list(sf.keys())
            for key in keys:
                if key not in expected_all:
                    unexpected.append(key)
                    continue
                tensor = sf.get_tensor(key)
                tgt_dtype = dtype if tensor.is_floating_point() else tensor.dtype
                set_module_tensor_to_device(
                    model,
                    key,
                    device,
                    value=tensor.to(device=device, dtype=tgt_dtype),
                    dtype=tgt_dtype,
                )
                loaded_keys.add(key)

    if unexpected:
        raise ValueError(f"Unexpected keys loading SenseNova-U1.5 checkpoint: {unexpected[:10]}")
    missing = sorted(expected_all - loaded_keys)
    non_buf_missing = [
        k for k in missing
        if not any(tag in k for tag in ("inv_freq", "cos_cached_", "sin_cached_"))
    ]
    if non_buf_missing:
        raise ValueError(f"Missing keys loading SenseNova-U1.5 checkpoint: {non_buf_missing[:10]}")

    for mod in model.modules():
        for bname, buf in list(mod._buffers.items()):
            if buf is not None and buf.device != device:
                tgt_dtype = dtype if buf.is_floating_point() else buf.dtype
                mod._buffers[bname] = buf.to(device=device, dtype=tgt_dtype)
    return model


class U15Adapter(GeneratorAdapter):
    """Frozen SenseNova-U1.5-8B-MoT pixel-space generator with physically isolated GEN-MoT LoRA."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        config: U15Config,
        *,
        u15_mods: dict[str, Any] | None = None,
        attach_corrector: bool = True,
    ) -> None:
        self.model = model.eval().requires_grad_(False)
        self.tokenizer = tokenizer
        self.config = config
        self._mods = u15_mods or {}
        self.decoder = self.model.language_model.model
        self._device = next(self.model.parameters()).device
        self._model_dtype = (
            torch.bfloat16
            if config.dtype == "bfloat16" and self._device.type != "cpu"
            else torch.float32
        )

        self.patch_size = int(getattr(self.model, "patch_size", 16))
        self.downsample_ratio = float(getattr(self.model, "downsample_ratio", 0.5))
        self.merge_size = int(round(1.0 / self.downsample_ratio))
        self.super_patch = self.patch_size * self.merge_size
        self.width = int(config.width)
        self.height = int(config.height)
        if self.width % self.super_patch != 0 or self.height % self.super_patch != 0:
            raise ValueError(
                f"Resolution ({self.width}x{self.height}) must be divisible by native super-patch {self.super_patch}"
            )
        self.token_h = self.height // self.super_patch
        self.token_w = self.width // self.super_patch
        self.tokens = self.token_h * self.token_w
        self.grid_h = self.height // self.patch_size
        self.grid_w = self.width // self.patch_size
        self.model.config.t_eps = float(config.t_eps)

        self._noise_scale = self._compute_noise_scale()
        # Pixel-space linear flow: x_p = p * x_1 + (1 - p) * (sigma * eps), predicts clean x_1
        self._geometry = LinearFlowGeometry(
            prediction_type="clean_x",
            noise_scale=self._noise_scale,
            t_eps=float(config.t_eps),
        )

        self.corrector: LatentLoRACorrector | None = None
        if attach_corrector:
            targets = [
                "self_attn.q_proj_mot_gen",
                "self_attn.k_proj_mot_gen",
                "self_attn.v_proj_mot_gen",
                "self_attn.o_proj_mot_gen",
            ]
            if config.include_ff:
                targets.extend(
                    [
                        "mlp_mot_gen.gate_proj",
                        "mlp_mot_gen.up_proj",
                        "mlp_mot_gen.down_proj",
                    ]
                )
            lora_cfg = LatentLoRAConfig(
                adapter_name="corrector",
                rank=int(config.lora_rank),
                alpha=config.lora_alpha,
                use_rslora=bool(config.use_rslora),
                layer_scope=config.layer_scope,
                block_prefix="layers",
                include_prefixes=("layers.",),
                exclude_substrings=(
                    "input_layernorm",
                    "post_attention_layernorm",
                    "q_norm",
                    "k_norm",
                    "embed_tokens",
                    "lm_head",
                    "vision_model",
                    "fm_modules",
                ),
                target_suffixes=tuple(targets),
                masked_prefixes=(),
            )
            num_blocks = len(getattr(self.decoder, "layers", ()))
            self.corrector = LatentLoRACorrector(
                self.decoder,
                lora_cfg,
                num_blocks=num_blocks,
            )
            if config.enable_text_kv_adapter and int(config.text_kv_rank) > 0:
                layer_kv_dims: dict[int, int] = {}
                for idx, layer in enumerate(getattr(self.decoder, "layers", ())):
                    k_mod = getattr(layer.self_attn, "k_proj", None)
                    if k_mod is not None and hasattr(k_mod, "out_features"):
                        layer_kv_dims[idx] = int(k_mod.out_features)
                    else:
                        n_kv = int(getattr(layer.self_attn, "num_key_value_heads", 0))
                        h_d = int(getattr(layer.self_attn, "head_dim", 0))
                        if n_kv > 0 and h_d > 0:
                            layer_kv_dims[idx] = n_kv * h_d
                self.corrector.attach_text_kv_adapters(
                    layer_kv_dims,
                    rank=int(config.text_kv_rank),
                    alpha=config.text_kv_alpha,
                    use_rslora=bool(config.use_rslora),
                    device=self._device,
                )
            if config.init_weights_path:
                distributed = dist.is_initialized() and dist.get_world_size() > 1
                if not distributed or dist.get_rank() == 0:
                    init_sd = torch.load(config.init_weights_path, map_location="cpu", weights_only=True)
                    self.corrector.load_state_dict_trainable(init_sd, strict=True)
                    del init_sd
                if distributed:
                    for p in self.corrector.trainable_parameters().values():
                        dist.broadcast(p.data, src=0)

    def _compute_noise_scale(self) -> float:
        m = self.model
        sigma = float(getattr(m, "noise_scale", 1.0))
        mode = str(getattr(m, "noise_scale_mode", "resolution"))
        if mode in ("resolution", "dynamic", "dynamic_sqrt"):
            base = float(getattr(m, "noise_scale_base_image_seq_len", 64))
            sigma *= math.sqrt(float(self.tokens) / base)
            if mode == "dynamic_sqrt":
                sigma = math.sqrt(sigma)
        max_val = float(getattr(m, "noise_scale_max_value", 16.0))
        return min(sigma, max_val)

    @classmethod
    def from_pretrained(
        cls,
        config: U15Config,
        *,
        device: str | torch.device = "npu:0",
        attach_corrector: bool = True,
    ) -> "U15Adapter":
        from transformers import AutoTokenizer  # type: ignore[import-not-found]

        mods = import_sensenova_u1(config.source_path)
        dev = torch.device(device)
        dtype = torch.bfloat16 if config.dtype == "bfloat16" and dev.type != "cpu" else torch.float32
        model_dir = Path(config.model_path).resolve()
        if not model_dir.exists():
            raise FileNotFoundError(f"Missing SenseNova-U1.5 weights directory: {model_dir}")

        def _load_once() -> nn.Module:
            try:
                from accelerate import init_empty_weights  # type: ignore[import-not-found]

                mcfg = mods["NEOChatConfig"].from_pretrained(str(model_dir), local_files_only=True)
                if getattr(mcfg, "is_moe_llm", False):
                    raise ValueError("U15Adapter targets dense SenseNova-U1.5-8B-MoT")
                with init_empty_weights(include_buffers=False):
                    mdl = mods["NEOChatModel"](mcfg)
                return _load_sharded_safetensors_mmap(mdl, model_dir, dev, dtype)
            except ImportError:
                mdl, info = mods["NEOChatModel"].from_pretrained(
                    str(model_dir),
                    torch_dtype=dtype,
                    output_loading_info=True,
                    low_cpu_mem_usage=True,
                    local_files_only=True,
                )
                if info["missing_keys"] or info["unexpected_keys"] or info.get("mismatched_keys"):
                    raise ValueError(f"SenseNova-U1.5 checkpoint mismatch: {info}")
                return mdl.to(device=dev, dtype=dtype)

        distributed = dist.is_initialized() and dist.get_world_size() > 1
        if distributed:
            # Stagger per-node mmap streaming in 4 waves: wave 0 warms shared OS page cache
            # while avoiding 16x concurrent cold reads or multi-GB HCCL broadcasts.
            local_rank = int(os.environ.get("LOCAL_RANK", str(dist.get_rank() % 16)))
            model = None
            dist.barrier()
            for wave in range(4):
                if local_rank % 4 == wave:
                    model = _load_once()
                dist.barrier()
            assert model is not None
        else:
            model = _load_once()

        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        model.eval().requires_grad_(False)
        return cls(
            model=model,
            tokenizer=tokenizer,
            config=config,
            u15_mods=mods,
            attach_corrector=attach_corrector,
        )

    def offload_unused_for_training(self) -> None:
        """Offload frozen UND-only `lm_head` (~1.24 GiB) to CPU during training.

        Keeps the tiny (~10 MB) UND `vision_model` on `self._device` so HF's
        `self.model.device` (which inspects the first parameter) stays on `self._device`.
        """
        if hasattr(self.model, "language_model") and hasattr(self.model.language_model, "lm_head"):
            self.model.language_model.lm_head.to("cpu")
        if self._device.type == "npu" and hasattr(torch, "npu"):
            torch.npu.empty_cache()
        elif self._device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def offload_unused_for_preencoded(self) -> None:
        self.offload_unused_for_training()

    def ensure_und_on_device(self) -> None:
        """Ensure frozen UND `vision_model` and `lm_head` reside on `self._device` for Self-Observer."""
        if hasattr(self.model, "vision_model") and self.model.vision_model is not None:
            p = next(self.model.vision_model.parameters(), None)
            if p is not None and p.device != self._device:
                self.model.vision_model.to(device=self._device, dtype=self._model_dtype)
        if hasattr(self.model, "language_model") and hasattr(self.model.language_model, "lm_head"):
            p = next(self.model.language_model.lm_head.parameters(), None)
            if p is not None and p.device != self._device:
                self.model.language_model.lm_head.to(device=self._device, dtype=self._model_dtype)

    @property
    def geometry(self) -> LinearFlowGeometry:
        return self._geometry

    @property
    def device(self) -> torch.device:
        return self._device

    def progress_grid(self) -> list[float]:
        """Official SenseNova-U1.5 shifted schedule (`num_steps=50`, `timestep_shift=3.0`)."""
        n = int(self.config.num_inference_steps)
        t = torch.linspace(0.0, 1.0, n + 1, device=self._device, dtype=torch.float32)
        shifted = self.model._apply_time_schedule(t, self.tokens, float(self.config.timestep_shift))
        return [round(float(v), 7) for v in shifted.detach().cpu().tolist()]

    def sample_initial_noise(self, *, seed: int, batch_size: int = 1) -> torch.Tensor:
        gen = torch.Generator(device=self._device).manual_seed(int(seed))
        return self._geometry.sample_noise(
            (batch_size, 3, self.height, self.width),
            device=self._device,
            dtype=torch.float32,
            generator=gen,
        )

    @torch.no_grad()
    def _encode_single_prefix(self, text: str | None) -> _U15Prefix:
        sys_msg = self._mods.get("SYSTEM_MESSAGE_FOR_GEN")
        if text is None:
            query = self.model._build_t2i_query("", append_text="<img>")
        else:
            kwargs = {"system_message": sys_msg} if sys_msg is not None else {}
            query = self.model._build_t2i_query(str(text), append_text="<think>\n\n</think>\n\n<img>", **kwargs)
        ids, positions, mask = self.model._build_t2i_text_inputs(self.tokenizer, query)
        ids = ids.to(self._device)
        positions = positions.to(self._device)
        if isinstance(mask, dict):
            mask = {k: (v.to(self._device) if isinstance(v, torch.Tensor) else v) for k, v in mask.items()}
        with _autocast(self._device, self._model_dtype):
            cache, _ = self.model._t2i_prefix_forward(ids, positions, mask)
        indexes = self.model._build_t2i_image_indexes(
            self.token_h, self.token_w, int(positions.shape[1]), device=self._device
        )
        key_list = [layer.keys[0].detach().contiguous() for layer in cache.layers]
        val_list = [layer.values[0].detach().contiguous() for layer in cache.layers]
        kv_len = int(key_list[0].shape[1]) if key_list else 0
        return _U15Prefix(key_cache=key_list, value_cache=val_list, kv_len=kv_len, indexes=indexes)

    @torch.no_grad()
    def encode_prompt(self, text: str | None) -> ConditionBundle:
        if self.corrector is not None:
            self.corrector.set_active(False)
        pref = self._encode_single_prefix(text)
        return ConditionBundle(raw_text=text, payload=[pref], mode="u15")

    @torch.no_grad()
    def encode_prompts_batch(self, texts: Sequence[str | None]) -> ConditionBundle:
        items = list(texts)
        if not items:
            raise ValueError("encode_prompts_batch requires at least one prompt")
        if self.corrector is not None:
            self.corrector.set_active(False)
        prefixes = [self._encode_single_prefix(t) for t in items]
        raw = items[0] if len(items) == 1 else " | ".join("" if t is None else str(t) for t in items)
        return ConditionBundle(raw_text=raw, payload=prefixes, mode="u15")

    @torch.no_grad()
    def encode_clean(self, rgb_minus1_1: torch.Tensor) -> torch.Tensor:
        """Identity clean representation in pixel space `[-1, 1]` (no VAE)."""
        return rgb_minus1_1.to(device=self._device, dtype=torch.float32)

    @torch.no_grad()
    def decode_preview(self, clean_tensor: torch.Tensor) -> Image.Image:
        """Convert clean pixel tensor `[B, 3, H, W]` in `[-1, 1]` to a PIL RGB image."""
        arr = ((clean_tensor[0].detach().float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
        return Image.fromarray(arr.permute(1, 2, 0).cpu().numpy())

    def _resolve_prefixes(self, cond: ConditionBundle, bsz: int) -> list[_U15Prefix]:
        pay = cond.payload
        if isinstance(pay, _U15Prefix):
            return [pay] * bsz
        if isinstance(pay, list):
            if len(pay) == bsz:
                return pay
            if len(pay) == 1:
                return [pay[0]] * bsz
        raise ValueError(f"Incompatible U15 ConditionBundle payload for batch_size={bsz}: {type(pay)}")

    def _gen_inputs(self, z: torch.Tensor, p_vec: torch.Tensor) -> torch.Tensor:
        """Patchify noisy pixels and inject per-sample `p_i` + `noise_scale` embeddings (`B >= 1`)."""
        m = self.model
        fm = m.fm_modules
        bsz = int(z.shape[0])
        grid_hw = torch.tensor([[self.grid_h, self.grid_w]] * bsz, device=self._device, dtype=torch.long)
        pixels = m.patchify(z.to(device=self._device), self.patch_size, channel_first=True)
        in_dtype = fm["vision_model_mot_gen"].embeddings.patch_embedding.weight.dtype
        flat_pixels = pixels.to(dtype=in_dtype).reshape(bsz * self.grid_h * self.grid_w, -1)
        hidden = m.extract_feature(flat_pixels, gen_model=True, grid_hw=grid_hw).reshape(bsz, self.tokens, -1)

        # True per-sample timestep embedding: p_vec has shape (B,) -> (B * tokens,)
        t_expanded = p_vec.to(device=self._device, dtype=torch.float32).repeat_interleave(self.tokens)
        t_emb = fm["timestep_embedder"](t_expanded).reshape(bsz, self.tokens, -1)
        if getattr(m, "add_noise_scale_embedding", False):
            max_val = float(getattr(m, "noise_scale_max_value", 16.0))
            sigma_norm = torch.full_like(t_expanded, self._noise_scale / max_val)
            t_emb = t_emb + fm["noise_scale_embedder"](sigma_norm).reshape(bsz, self.tokens, -1)
        return hidden + t_emb.to(hidden.dtype)

    def _decode_head(self, hidden: torch.Tensor, p_vec: torch.Tensor) -> torch.Tensor:
        m = self.model
        fm_head = m.fm_modules["fm_head"]
        bsz = int(hidden.shape[0])
        head_dtype = next(fm_head.parameters()).dtype
        if getattr(m, "use_pixel_head", True):
            img_2d = hidden.reshape(bsz, self.token_h, self.token_w, -1).permute(0, 3, 1, 2).contiguous()
            return fm_head(img_2d.to(head_dtype))
        if getattr(m, "use_deep_fm_head", False):
            t_exp = p_vec.to(device=hidden.device, dtype=torch.float32).repeat_interleave(self.tokens)
            clean = fm_head(hidden.reshape(bsz * self.tokens, -1).to(head_dtype), t_exp).reshape(bsz, self.tokens, -1)
        else:
            clean = fm_head(hidden.to(head_dtype))
        return m.unpatchify(clean, self.super_patch, self.height, self.width)

    def _mot_gen_layer(
        self,
        layer: nn.Module,
        layer_idx: int,
        hidden: torch.Tensor,
        cos_t: torch.Tensor,
        sin_t: torch.Tensor,
        cos_h: torch.Tensor,
        sin_h: torch.Tensor,
        cos_w: torch.Tensor,
        sin_w: torch.Tensor,
        prefixes: list[_U15Prefix],
        apply_rotary_fn,
        use_corrector: bool = False,
    ) -> torch.Tensor:
        """Differentiable, non-inplace Qwen3 MoT GEN layer with checkpoint-safe LoRA toggling."""
        corrector = self.corrector
        prev_active: bool | None = None
        if corrector is not None:
            any_mod = next(iter(corrector.wrapped.values()), None)
            prev_active = (any_mod.active_adapter is not None) if any_mod is not None else False
            corrector.set_active(bool(use_corrector))
        try:
            return self._mot_gen_layer_body(
                layer=layer,
                layer_idx=layer_idx,
                hidden=hidden,
                cos_t=cos_t,
                sin_t=sin_t,
                cos_h=cos_h,
                sin_h=sin_h,
                cos_w=cos_w,
                sin_w=sin_w,
                prefixes=prefixes,
                apply_rotary_fn=apply_rotary_fn,
            )
        finally:
            if corrector is not None and prev_active is not None:
                corrector.set_active(prev_active)

    def _mot_gen_layer_body(
        self,
        layer: nn.Module,
        layer_idx: int,
        hidden: torch.Tensor,
        cos_t: torch.Tensor,
        sin_t: torch.Tensor,
        cos_h: torch.Tensor,
        sin_h: torch.Tensor,
        cos_w: torch.Tensor,
        sin_w: torch.Tensor,
        prefixes: list[_U15Prefix],
        apply_rotary_fn,
    ) -> torch.Tensor:
        bsz, seq_len, hidden_dim = hidden.shape
        attn = layer.self_attn
        head_dim = int(attn.head_dim)
        gqa_rep = int(attn.num_key_value_groups)
        scaling = float(attn.scaling)

        residual = hidden
        h_norm = layer.input_layernorm_mot_gen(hidden)

        # 1. Q / K / V projections strictly through *_mot_gen (with switchable LoRA)
        q_raw = attn.q_proj_mot_gen(h_norm).view(bsz, seq_len, -1, head_dim)
        q_t, q_hw = q_raw.chunk(2, dim=-1)
        q_t = attn.q_norm_mot_gen(q_t).transpose(1, 2)
        q_hw = attn.q_norm_hw_mot_gen(q_hw).transpose(1, 2)
        q_h, q_w = q_hw.chunk(2, dim=-1)

        k_raw = attn.k_proj_mot_gen(h_norm).view(bsz, seq_len, -1, head_dim)
        k_t, k_hw = k_raw.chunk(2, dim=-1)
        k_t = attn.k_norm_mot_gen(k_t).transpose(1, 2)
        k_hw = attn.k_norm_hw_mot_gen(k_hw).transpose(1, 2)
        k_h, k_w = k_hw.chunk(2, dim=-1)

        v_cur = attn.v_proj_mot_gen(h_norm).view(bsz, seq_len, -1, head_dim).transpose(1, 2)

        # 2. 3D (t, h, w) RoPE (per-sample t_idx supported via batched cos_t/sin_t)
        q_t, k_t = apply_rotary_fn(q_t, k_t, cos_t, sin_t)
        q_h, k_h = apply_rotary_fn(q_h, k_h, cos_h, sin_h)
        q_w, k_w = apply_rotary_fn(q_w, k_w, cos_w, sin_w)
        q_all = torch.cat([q_t, q_h, q_w], dim=-1)  # (B, H_q, S, D)
        k_cur = torch.cat([k_t, k_h, k_w], dim=-1)  # (B, H_kv, S, D)

        # 3. Functional bidirectional SDPA attending to [past_kv_i, current_image_tokens_i]
        kv_lens = [p.kv_len for p in prefixes]
        if len(set(kv_lens)) == 1:
            if kv_lens[0] > 0:
                pk = torch.stack([p.key_cache[layer_idx] for p in prefixes], dim=0).to(k_cur.dtype)
                pv = torch.stack([p.value_cache[layer_idx] for p in prefixes], dim=0).to(v_cur.dtype)
                if self.corrector is not None:
                    pk, pv = self.corrector.adapt_text_kv(layer_idx, pk, pv, layout="bhld")
                k_cat = torch.cat([pk, k_cur], dim=2)
                v_cat = torch.cat([pv, v_cur], dim=2)
            else:
                k_cat, v_cat = k_cur, v_cur
            if gqa_rep > 1:
                k_cat = k_cat.repeat_interleave(gqa_rep, dim=1)
                v_cat = v_cat.repeat_interleave(gqa_rep, dim=1)
            attn_out = F.scaled_dot_product_attention(q_all, k_cat, v_cat, is_causal=False, scale=scaling)
            attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, hidden_dim)
        else:
            per_sample: list[torch.Tensor] = []
            for i, pref in enumerate(prefixes):
                qi = q_all[i : i + 1]
                ki = k_cur[i : i + 1]
                vi = v_cur[i : i + 1]
                if pref.kv_len > 0:
                    pk = pref.key_cache[layer_idx].unsqueeze(0).to(ki.dtype)
                    pv = pref.value_cache[layer_idx].unsqueeze(0).to(vi.dtype)
                    if self.corrector is not None:
                        pk, pv = self.corrector.adapt_text_kv(layer_idx, pk, pv, layout="bhld")
                    ki = torch.cat([pk, ki], dim=2)
                    vi = torch.cat([pv, vi], dim=2)
                if gqa_rep > 1:
                    ki = ki.repeat_interleave(gqa_rep, dim=1)
                    vi = vi.repeat_interleave(gqa_rep, dim=1)
                oi = F.scaled_dot_product_attention(qi, ki, vi, is_causal=False, scale=scaling)
                per_sample.append(oi.transpose(1, 2).contiguous().view(1, seq_len, hidden_dim))
            attn_out = torch.cat(per_sample, dim=0)

        # 4. Output projection + residual + GEN MLP + residual
        hidden = residual + attn.o_proj_mot_gen(attn_out)
        hidden = hidden + layer.mlp_mot_gen(layer.post_attention_layernorm_mot_gen(hidden))
        return hidden

    def predict_clean(
        self,
        z: torch.Tensor,
        p: float | torch.Tensor,
        cond: ConditionBundle,
        *,
        use_corrector: bool = False,
    ) -> torch.Tensor:
        """Predict clean pixel image `x_1` in `[-1, 1]` with true per-sample `p_i` and `B >= 1`."""
        bsz = int(z.shape[0])
        prefixes = self._resolve_prefixes(cond, bsz)

        p_t = torch.as_tensor(p, device=self._device, dtype=torch.float32)
        if p_t.ndim == 0:
            p_t = p_t.expand(bsz)
        elif p_t.ndim > 1:
            p_t = p_t.reshape(bsz)
        p_t = p_t.clamp(0.0, 1.0)

        apply_rotary_fn = self._mods.get("apply_rotary_pos_emb")
        if apply_rotary_fn is None:
            raise RuntimeError("apply_rotary_pos_emb unavailable; initialize via from_pretrained or pass u15_mods")

        if self.corrector is not None:
            self.corrector.set_active(bool(use_corrector))
        try:
            with _autocast(self._device, self._model_dtype):
                hidden = self._gen_inputs(z, p_t)
                # Build batched 3D (t, h, w) RoPE shared across all layers (identical rope_type="default")
                idx_t = torch.stack([pref.indexes[0] for pref in prefixes], dim=0).to(self._device)
                idx_h = torch.stack([pref.indexes[1] for pref in prefixes], dim=0).to(self._device)
                idx_w = torch.stack([pref.indexes[2] for pref in prefixes], dim=0).to(self._device)
                first_attn = self.decoder.layers[0].self_attn
                cos_t, sin_t = first_attn.rotary_emb(hidden, idx_t)
                cos_h, sin_h = first_attn.rotary_emb_hw(hidden, idx_h)
                cos_w, sin_w = first_attn.rotary_emb_hw(hidden, idx_w)

                use_ckpt = bool(self.config.activation_checkpointing) and torch.is_grad_enabled()
                if use_ckpt and not hidden.requires_grad:
                    hidden = hidden.detach().requires_grad_(True)

                for idx, layer in enumerate(self.decoder.layers):
                    if use_ckpt:
                        fn = partial(
                            self._mot_gen_layer,
                            layer,
                            idx,
                            cos_t=cos_t,
                            sin_t=sin_t,
                            cos_h=cos_h,
                            sin_h=sin_h,
                            cos_w=cos_w,
                            sin_w=sin_w,
                            prefixes=prefixes,
                            apply_rotary_fn=apply_rotary_fn,
                            use_corrector=bool(use_corrector),
                        )
                        hidden = checkpoint(fn, hidden, use_reentrant=False)
                    else:
                        hidden = self._mot_gen_layer(
                            layer,
                            idx,
                            hidden,
                            cos_t=cos_t,
                            sin_t=sin_t,
                            cos_h=cos_h,
                            sin_h=sin_h,
                            cos_w=cos_w,
                            sin_w=sin_w,
                            prefixes=prefixes,
                            apply_rotary_fn=apply_rotary_fn,
                            use_corrector=bool(use_corrector),
                        )

                hidden = self.decoder.norm_mot_gen(hidden)
                clean = self._decode_head(hidden, p_t)
        finally:
            if self.corrector is not None:
                self.corrector.set_active(False)

        return clean.float()

    @torch.no_grad()
    def _native_guided_clean_and_v(
        self,
        z: torch.Tensor,
        p: float,
        cond: ConditionBundle,
        uncond: ConditionBundle | None,
        cfg_scale: float,
        cfg_interval: tuple[float, float] = (0.0, 0.80),
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Native SenseNova-U1.5 CFG supporting `none`, `global`, `channel`, and `cfg_zero_star`."""
        zf = z.float()
        v_pos = self.predict_v_clean(z, p, cond, use_corrector=False).float()
        lo, hi = float(cfg_interval[0]), float(cfg_interval[1])
        if uncond is None or float(cfg_scale) <= 1.0 + 1e-6 or not (lo <= p <= hi):
            x_pos = zf + (1.0 - float(p)) * v_pos
            return x_pos, v_pos

        v_neg = self.predict_v_clean(z, p, uncond, use_corrector=False).float()
        cfg_norm = str(self.config.cfg_norm or "none").lower()
        if cfg_norm == "cfg_zero_star":
            pos_flat = v_pos.flatten(1)
            neg_flat = v_neg.flatten(1)
            dot = (pos_flat * neg_flat).sum(dim=1, keepdim=True)
            sq = (neg_flat.square()).sum(dim=1, keepdim=True) + 1e-8
            alpha = (dot / sq).view(-1, 1, 1, 1)
            if p <= 1e-6:
                v_cfg = torch.zeros_like(v_pos)
            else:
                v_cfg = v_neg * alpha + float(cfg_scale) * (v_pos - v_neg * alpha)
        else:
            v_cfg = v_neg + float(cfg_scale) * (v_pos - v_neg)
            if cfg_norm == "global":
                norm_pos = v_pos.flatten(1).norm(dim=1).view(-1, 1, 1, 1)
                norm_cfg = v_cfg.flatten(1).norm(dim=1).view(-1, 1, 1, 1)
                scale = (norm_pos / (norm_cfg + 1e-8)).clamp(min=0.0, max=1.0)
                v_cfg = v_cfg * scale
            elif cfg_norm == "channel":
                norm_pos = v_pos.norm(dim=1, keepdim=True)
                norm_cfg = v_cfg.norm(dim=1, keepdim=True)
                scale = (norm_pos / (norm_cfg + 1e-8)).clamp(min=0.0, max=1.0)
                v_cfg = v_cfg * scale

        x_guided = zf + (1.0 - float(p)) * v_cfg
        return x_guided, v_cfg
