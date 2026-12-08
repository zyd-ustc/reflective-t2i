"""BAGEL-7B-MoT (Unified Multimodal MoT) GeneratorAdapter with physical GEN-branch LoRA isolation.

Adapts official ByteDance-Seed BAGEL-7B-MoT to the canonical `reflective_t2i_v1` (v4.1) protocol:
  - Flow geometry: `x_t = (1 - t) x_0 + t eps`, `v_t = eps - x_0` (`prediction_type="v_to_noise"`,
    unified progress `p = 1 - t`), with shifted time schedule (`num_timesteps=50`, `timestep_shift=3.0`).
  - Native CFG-Renorm: overrides `_native_guided_clean_and_v` to preserve BAGEL's native `global`
    norm clamping (`cfg_renorm_type="global"`, `cfg_renorm_min=0.0`) and 0-length unconditional cache.
  - MoT isolation: attaches switchable `LatentLoRACorrector` strictly to `*_moe_gen` attention and
    MLP projections (`no_tail2` layers 0..25), keeping the entire UND expert (LLM + SigLIP ViT)
    100% physically frozen and uncontaminated for single-model self-reflection.
  - Ascend 910C NPU & autograd compatibility: provides a bottom-right-causal varlen SDPA shim
    replacing `flash_attn_varlen_func`, plus a non-inplace, checkpointable, batched (`B >= 1`)
    GEN forward path supporting per-sample timesteps `tau_i` and mixed prompt-dropout micro-batches.
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import partial
import importlib
import importlib.machinery
import math
import os
from pathlib import Path
import sys
import types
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


DEFAULT_BAGEL_SRC = os.environ.get(
    "BAGEL_SRC_PATH",
    "/data/zyd_workspace/bagel-LatentCoT/code/BAGEL",
)


def _autocast(device: torch.device, dtype: torch.dtype):
    if device.type == "cpu" or dtype == torch.float32:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


def sdpa_varlen_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    **_kwargs: Any,
) -> torch.Tensor:
    """Exact PyTorch/NPU SDPA drop-in for `flash_attn_varlen_func` with bottom-right causal alignment.

    Inputs follow flash_attn varlen layout:
      - `q`: `(total_q, H_q, D)`
      - `k`, `v`: `(total_k, H_kv, D)`
      - `cu_seqlens_q`, `cu_seqlens_k`: `(B + 1,)` cumulative sequence offsets
    When `causal=True` and `L_q < L_k` (KV-cache prefill/decode), aligns the causal triangle to
    the bottom-right corner (`j <= (L_k - L_q) + i`), matching FlashAttention semantics rather
    than PyTorch SDPA's top-left `is_causal=True` convention.
    """
    del max_seqlen_q, max_seqlen_k
    q_offs = cu_seqlens_q.detach().cpu().tolist()
    k_offs = cu_seqlens_k.detach().cpu().tolist()
    bsz = len(q_offs) - 1
    if bsz <= 0:
        return q.new_empty(q.shape)

    num_heads = int(q.shape[1])
    num_kv_heads = int(k.shape[1])
    head_dim = int(q.shape[2])
    gqa_rep = num_heads // num_kv_heads if num_kv_heads != num_heads else 1

    q_lens = [int(q_offs[i + 1] - q_offs[i]) for i in range(bsz)]
    k_lens = [int(k_offs[i + 1] - k_offs[i]) for i in range(bsz)]

    def _run_sdpa_4d(q4: torch.Tensor, k4: torch.Tensor, v4: torch.Tensor) -> torch.Tensor:
        if gqa_rep > 1:
            k4 = k4.repeat_interleave(gqa_rep, dim=1)
            v4 = v4.repeat_interleave(gqa_rep, dim=1)
        lq = int(q4.shape[2])
        lk = int(k4.shape[2])
        if not causal or lq == 1:
            return F.scaled_dot_product_attention(
                q4, k4, v4, dropout_p=float(dropout_p), is_causal=False, scale=softmax_scale
            )
        if lq == lk:
            return F.scaled_dot_product_attention(
                q4, k4, v4, dropout_p=float(dropout_p), is_causal=True, scale=softmax_scale
            )
        # Bottom-right aligned causal mask for lq < lk (e.g., text tokens appended after cached image KV)
        mask = torch.ones((lq, lk), device=q4.device, dtype=torch.bool).tril(diagonal=lk - lq)
        return F.scaled_dot_product_attention(
            q4, k4, v4, attn_mask=mask, dropout_p=float(dropout_p), is_causal=False, scale=softmax_scale
        )

    # Fast batched path when all sequences in the packed batch share identical (L_q, L_k)
    if len(set(q_lens)) == 1 and len(set(k_lens)) == 1 and q_lens[0] > 0 and k_lens[0] > 0:
        lq, lk = q_lens[0], k_lens[0]
        q4 = q.view(bsz, lq, num_heads, head_dim).transpose(1, 2)
        k4 = k.view(bsz, lk, num_kv_heads, head_dim).transpose(1, 2)
        v4 = v.view(bsz, lk, num_kv_heads, head_dim).transpose(1, 2)
        out4 = _run_sdpa_4d(q4, k4, v4)
        return out4.transpose(1, 2).contiguous().view(bsz * lq, num_heads, head_dim)

    outs: list[torch.Tensor] = []
    for i in range(bsz):
        qs, qe = int(q_offs[i]), int(q_offs[i + 1])
        ks, ke = int(k_offs[i]), int(k_offs[i + 1])
        if qe <= qs:
            continue
        q4 = q[qs:qe].unsqueeze(0).transpose(1, 2)
        k4 = k[ks:ke].unsqueeze(0).transpose(1, 2)
        v4 = v[ks:ke].unsqueeze(0).transpose(1, 2)
        out4 = _run_sdpa_4d(q4, k4, v4)
        outs.append(out4.squeeze(0).transpose(0, 1).contiguous())
    return torch.cat(outs, dim=0) if outs else q.new_empty(q.shape)


@contextmanager
def _temporary_flash_attn_shim():
    """Temporarily provide a `flash_attn` shim while importing BAGEL modules when CUDA flash_attn is absent.

    Sets a valid `ModuleSpec` so `transformers.utils.is_flash_attn_2_available()` never raises
    `ValueError: flash_attn.__spec__ is None`, and removes the synthetic module afterward so
    downstream libraries see a clean `sys.modules`.
    """
    if "flash_attn" in sys.modules:
        yield
        return
    try:
        importlib.import_module("flash_attn")
        yield
        return
    except ImportError:
        pass

    # Pre-import transformers.modeling_utils while flash_attn is absent so its
    # cached flash-attn probe evaluates cleanly before the shim is inserted.
    try:
        importlib.import_module("transformers.modeling_utils")
    except Exception:
        pass

    shim = types.ModuleType("flash_attn")
    shim.__spec__ = importlib.machinery.ModuleSpec("flash_attn", loader=None)
    shim.flash_attn_varlen_func = sdpa_varlen_func  # type: ignore[attr-defined]
    sys.modules["flash_attn"] = shim
    try:
        yield
    finally:
        if sys.modules.get("flash_attn") is shim:
            sys.modules.pop("flash_attn", None)


def import_bagel_modules(source_path: str | Path | None = None) -> dict[str, Any]:
    """Import official BAGEL modules with NPU/CPU-safe varlen SDPA fallback."""
    candidates = [source_path, os.environ.get("BAGEL_SRC_PATH"), DEFAULT_BAGEL_SRC]
    resolved: Path | None = None
    for cand in candidates:
        if cand and Path(cand).exists():
            resolved = Path(cand).resolve()
            break
    if resolved is None:
        raise FileNotFoundError(
            f"BAGEL source directory not found (tried {candidates}). "
            "Set generator.source_path or BAGEL_SRC_PATH."
        )
    if str(resolved) not in sys.path:
        sys.path.insert(0, str(resolved))

    with _temporary_flash_attn_shim():
        from data.data_utils import add_special_tokens, pil_img2rgb  # type: ignore[import-not-found]
        from data.transforms import ImageTransform  # type: ignore[import-not-found]
        from modeling.autoencoder import load_ae  # type: ignore[import-not-found]
        from modeling.bagel import (  # type: ignore[import-not-found]
            Bagel,
            BagelConfig,
            Qwen2Config,
            Qwen2ForCausalLM,
            SiglipVisionConfig,
            SiglipVisionModel,
        )
        from modeling.bagel import qwen2_navit, siglip_navit  # type: ignore[import-not-found]
        from modeling.bagel.qwen2_navit import NaiveCache  # type: ignore[import-not-found]
        from modeling.qwen2 import Qwen2Tokenizer  # type: ignore[import-not-found]
        from modeling.qwen2.modeling_qwen2 import apply_rotary_pos_emb  # type: ignore[import-not-found]

    # Route non-CUDA calls through sdpa_varlen_func even if a CUDA flash_attn wheel exists
    orig_qwen_fa = getattr(qwen2_navit, "flash_attn_varlen_func", sdpa_varlen_func)
    orig_siglip_fa = getattr(siglip_navit, "flash_attn_varlen_func", sdpa_varlen_func)

    def _dispatch_fa(orig_fn):
        if orig_fn is sdpa_varlen_func:
            return sdpa_varlen_func

        def _wrapped(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, **kw):
            if q.device.type != "cuda":
                return sdpa_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, **kw)
            return orig_fn(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, **kw)

        return _wrapped

    qwen2_navit.flash_attn_varlen_func = _dispatch_fa(orig_qwen_fa)
    siglip_navit.flash_attn_varlen_func = _dispatch_fa(orig_siglip_fa)

    return {
        "Bagel": Bagel,
        "BagelConfig": BagelConfig,
        "ImageTransform": ImageTransform,
        "NaiveCache": NaiveCache,
        "Qwen2Config": Qwen2Config,
        "Qwen2ForCausalLM": Qwen2ForCausalLM,
        "Qwen2Tokenizer": Qwen2Tokenizer,
        "SiglipVisionConfig": SiglipVisionConfig,
        "SiglipVisionModel": SiglipVisionModel,
        "add_special_tokens": add_special_tokens,
        "apply_rotary_pos_emb": apply_rotary_pos_emb,
        "load_ae": load_ae,
        "pil_img2rgb": pil_img2rgb,
    }


def _infer_pos_grid_sizes(ckpt_path: Path) -> tuple[int, int]:
    """Read `latent_pos_embed` and `vit_pos_embed` grid sizes from `ema.safetensors` header."""
    from safetensors import safe_open  # type: ignore[import-not-found]

    max_latent = 64
    max_vit = 70
    with safe_open(str(ckpt_path), framework="pt", device="cpu") as sf:
        keys = set(sf.keys())
        if "latent_pos_embed.pos_embed" in keys:
            n_lat = int(sf.get_slice("latent_pos_embed.pos_embed").get_shape()[0])
            side = int(math.isqrt(n_lat))
            if side * side == n_lat:
                max_latent = side
        if "vit_pos_embed.pos_embed" in keys:
            n_vit = int(sf.get_slice("vit_pos_embed.pos_embed").get_shape()[0])
            side = int(math.isqrt(n_vit))
            if side * side == n_vit:
                max_vit = side
    return max_latent, max_vit


@dataclass
class _BagelPrefix:
    """Immutable per-sample UND KV-cache prefix (kv_len=0 represents unconditional CFG dropout)."""

    key_cache: list[torch.Tensor | None]
    value_cache: list[torch.Tensor | None]
    kv_len: int
    rope_pos: int


@dataclass
class BagelConfig:
    model_path: str = "/data/zyd_workspace/models/BAGEL-7B-MoT"
    source_path: str | None = None
    width: int = 512
    height: int = 512
    num_inference_steps: int = 50
    timestep_shift: float = 3.0
    cfg_renorm_type: str = "global"
    cfg_renorm_min: float = 0.0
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
    vit_max_image_size: int = 980
    vit_min_image_size: int = 224


class BagelAdapter(GeneratorAdapter):
    """Frozen BAGEL-7B-MoT generator with physically isolated GEN-branch LoRA corrector."""

    def __init__(
        self,
        model: nn.Module,
        vae: nn.Module,
        tokenizer: Any,
        new_token_ids: dict[str, int],
        config: BagelConfig,
        *,
        bagel_mods: dict[str, Any] | None = None,
        attach_corrector: bool = True,
    ) -> None:
        self.model = model.eval().requires_grad_(False)
        self.vae = vae.eval().requires_grad_(False)
        if hasattr(self.vae, "reg") and hasattr(self.vae.reg, "sample"):
            self.vae.reg.sample = False
        self.tokenizer = tokenizer
        self.new_token_ids = {k: int(v) for k, v in new_token_ids.items()}
        self.config = config
        self._mods = bagel_mods or {}
        self._device = next(self.model.parameters()).device
        self._model_dtype = (
            torch.bfloat16
            if config.dtype == "bfloat16" and self._device.type != "cpu"
            else torch.float32
        )
        # BAGEL predicts v_t = eps - x_0 (data -> noise) along x_t = (1 - t) x_0 + t eps
        self._geometry = LinearFlowGeometry(
            prediction_type="v_to_noise",
            noise_scale=1.0,
            t_eps=float(config.t_eps),
        )
        self._pos_id_cache: dict[tuple[int, int], torch.Tensor] = {}

        if "ImageTransform" in self._mods:
            self.vit_transform = self._mods["ImageTransform"](
                int(config.vit_max_image_size), int(config.vit_min_image_size), 14
            )
            self.vae_transform = self._mods["ImageTransform"](1024, 512, 16)
        else:
            self.vit_transform = None
            self.vae_transform = None

        self.corrector: LatentLoRACorrector | None = None
        if attach_corrector:
            targets = [
                "self_attn.q_proj_moe_gen",
                "self_attn.k_proj_moe_gen",
                "self_attn.v_proj_moe_gen",
                "self_attn.o_proj_moe_gen",
            ]
            if config.include_ff:
                targets.extend(
                    [
                        "mlp_moe_gen.gate_proj",
                        "mlp_moe_gen.up_proj",
                        "mlp_moe_gen.down_proj",
                    ]
                )
            llm_backbone = self.model.language_model.model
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
                ),
                target_suffixes=tuple(targets),
                masked_prefixes=(),
            )
            num_blocks = len(getattr(llm_backbone, "layers", ()))
            self.corrector = LatentLoRACorrector(
                llm_backbone,
                lora_cfg,
                num_blocks=num_blocks,
            )
            if config.enable_text_kv_adapter and int(config.text_kv_rank) > 0:
                layer_kv_dims = {
                    idx: int(layer.self_attn.num_key_value_heads) * int(layer.self_attn.head_dim)
                    for idx, layer in enumerate(getattr(llm_backbone, "layers", ()))
                }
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

    @classmethod
    def from_pretrained(
        cls,
        config: BagelConfig,
        *,
        device: str | torch.device = "npu:0",
        attach_corrector: bool = True,
    ) -> "BagelAdapter":
        mods = import_bagel_modules(config.source_path)
        dev = torch.device(device)
        dtype = torch.bfloat16 if config.dtype == "bfloat16" and dev.type != "cpu" else torch.float32
        model_dir = Path(config.model_path).resolve()
        ema_path = model_dir / "ema.safetensors"
        ae_path = model_dir / "ae.safetensors"
        if not ema_path.exists():
            raise FileNotFoundError(f"Missing BAGEL weights: {ema_path}")
        if not ae_path.exists():
            raise FileNotFoundError(f"Missing BAGEL VAE weights: {ae_path}")

        llm_config = mods["Qwen2Config"].from_json_file(str(model_dir / "llm_config.json"))
        llm_config.qk_norm = True
        llm_config.tie_word_embeddings = False
        llm_config.layer_module = "Qwen2MoTDecoderLayer"

        vit_config = mods["SiglipVisionConfig"].from_json_file(str(model_dir / "vit_config.json"))
        vit_config.rope = False
        vit_config.num_hidden_layers = int(vit_config.num_hidden_layers) - 1

        vae_model, vae_config = mods["load_ae"](local_path=str(ae_path))
        if hasattr(vae_model, "reg") and hasattr(vae_model.reg, "sample"):
            vae_model.reg.sample = False
        vae_model = vae_model.to(device=dev, dtype=dtype).eval().requires_grad_(False)

        max_latent_size, max_vit_patches = _infer_pos_grid_sizes(ema_path)
        bagel_cfg = mods["BagelConfig"](
            visual_gen=True,
            visual_und=True,
            llm_config=llm_config,
            vit_config=vit_config,
            vae_config=vae_config,
            vit_max_num_patch_per_side=max_vit_patches,
            connector_act="gelu_pytorch_tanh",
            latent_patch_size=2,
            max_latent_size=max_latent_size,
        )

        tokenizer = mods["Qwen2Tokenizer"].from_pretrained(str(model_dir))
        tokenizer, new_token_ids, _ = mods["add_special_tokens"](tokenizer)

        def _load_bagel_model_once() -> nn.Module:
            from safetensors.torch import safe_open  # type: ignore[import-not-found]

            try:
                from accelerate import init_empty_weights  # type: ignore[import-not-found]
                from accelerate.utils import set_module_tensor_to_device  # type: ignore[import-not-found]

                with init_empty_weights(include_buffers=False):
                    language_model = mods["Qwen2ForCausalLM"](llm_config)
                    vit_model = mods["SiglipVisionModel"](vit_config)
                    mdl = mods["Bagel"](language_model, vit_model, bagel_cfg)
                    mdl.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config, meta=True)

                expected_all = {n for n, _ in mdl.named_parameters()} | {n for n, _ in mdl.named_buffers()}
                loaded_keys: set[str] = set()
                unexpected: list[str] = []
                with safe_open(str(ema_path), framework="pt", device="cpu") as sf:
                    for key in sf.keys():
                        if key not in expected_all:
                            unexpected.append(key)
                            continue
                        tensor = sf.get_tensor(key)
                        tgt_dtype = dtype if tensor.is_floating_point() else tensor.dtype
                        set_module_tensor_to_device(
                            mdl,
                            key,
                            dev,
                            value=tensor.to(device=dev, dtype=tgt_dtype),
                            dtype=tgt_dtype,
                        )
                        loaded_keys.add(key)
                if unexpected:
                    raise ValueError(f"Unexpected keys loading BAGEL ema.safetensors: {unexpected[:10]}")
                missing = sorted(expected_all - loaded_keys)
                non_buf_missing = [k for k in missing if "inv_freq" not in k]
                if non_buf_missing:
                    raise ValueError(f"Missing keys loading BAGEL ema.safetensors: {non_buf_missing[:10]}")
                for mod in mdl.modules():
                    for bname, buf in list(mod._buffers.items()):
                        if buf is not None and buf.device != dev:
                            tgt_dtype = dtype if buf.is_floating_point() else buf.dtype
                            mod._buffers[bname] = buf.to(device=dev, dtype=tgt_dtype)
                return mdl
            except ImportError:
                from safetensors.torch import load_file  # type: ignore[import-not-found]

                language_model = mods["Qwen2ForCausalLM"](llm_config)
                vit_model = mods["SiglipVisionModel"](vit_config)
                mdl = mods["Bagel"](language_model, vit_model, bagel_cfg)
                mdl.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config, meta=False)
                state_dict = load_file(str(ema_path), device="cpu")
                missing, unexpected = mdl.load_state_dict(state_dict, strict=False, assign=True)
                del state_dict
                if unexpected:
                    raise ValueError(f"Unexpected keys loading BAGEL ema.safetensors: {unexpected[:10]}")
                non_buf_missing = [k for k in missing if "inv_freq" not in k]
                if non_buf_missing:
                    raise ValueError(f"Missing keys loading BAGEL ema.safetensors: {non_buf_missing[:10]}")
                return mdl.to(device=dev, dtype=dtype)

        distributed = dist.is_initialized() and dist.get_world_size() > 1
        if distributed:
            # Stagger per-node mmap streaming in 4 waves: wave 0 warms the shared OS page
            # cache while avoiding 16x concurrent cold reads or multi-GB HCCL broadcasts.
            local_rank = int(os.environ.get("LOCAL_RANK", str(dist.get_rank() % 16)))
            model = None
            dist.barrier()
            for wave in range(4):
                if local_rank % 4 == wave:
                    model = _load_bagel_model_once()
                dist.barrier()
            assert model is not None
        else:
            model = _load_bagel_model_once()

        model.eval().requires_grad_(False)
        return cls(
            model=model,
            vae=vae_model,
            tokenizer=tokenizer,
            new_token_ids=new_token_ids,
            config=config,
            bagel_mods=mods,
            attach_corrector=attach_corrector,
        )

    def offload_unused_for_preencoded(self) -> None:
        """Offload VAE and SigLIP ViT to CPU during Mode A pre-encoded GEN-LoRA training."""
        if self.vae is not None:
            self.vae.to("cpu")
        if hasattr(self.model, "vit_model") and self.model.vit_model is not None:
            self.model.vit_model.to("cpu")
        if self._device.type == "npu" and hasattr(torch, "npu"):
            torch.npu.empty_cache()
        elif self._device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def ensure_vit_on_device(self) -> None:
        """Ensure SigLIP ViT is resident on the primary execution device (needed for Self-Observer)."""
        if hasattr(self.model, "vit_model") and self.model.vit_model is not None:
            p0 = next(self.model.vit_model.parameters(), None)
            if p0 is not None and p0.device != self._device:
                self.model.vit_model.to(device=self._device, dtype=self._model_dtype)

    @property
    def geometry(self) -> LinearFlowGeometry:
        return self._geometry

    @property
    def device(self) -> torch.device:
        return self._device

    def progress_grid(self) -> list[float]:
        """Official BAGEL shifted flow grid mapped to normalized progress p = 1 - t in [0, 1]."""
        n = max(2, int(self.config.num_inference_steps))
        shift = float(self.config.timestep_shift)
        raw = [1.0 - i / float(n - 1) for i in range(n)]
        out: list[float] = []
        for s in raw:
            if s <= 0.0:
                t = 0.0
            elif s >= 1.0:
                t = 1.0
            else:
                t = shift * s / (1.0 + (shift - 1.0) * s)
            out.append(round(1.0 - t, 7))
        return out

    def _latent_hw(self) -> tuple[int, int]:
        ds = int(getattr(self.model.config.vae_config, "downsample", 8))
        return int(self.config.height) // ds, int(self.config.width) // ds

    def sample_initial_noise(self, *, seed: int, batch_size: int = 1) -> torch.Tensor:
        lh, lw = self._latent_hw()
        ch = int(getattr(self.model, "latent_channel", 16))
        gen = torch.Generator(device=self._device).manual_seed(int(seed))
        return self._geometry.sample_noise(
            (batch_size, ch, lh, lw),
            device=self._device,
            dtype=torch.float32,
            generator=gen,
        )

    def _empty_prefix(self) -> _BagelPrefix:
        num_layers = int(self.model.config.llm_config.num_hidden_layers)
        return _BagelPrefix(
            key_cache=[None] * num_layers,
            value_cache=[None] * num_layers,
            kv_len=0,
            rope_pos=0,
        )

    @torch.no_grad()
    def encode_prompt(self, text: str | None) -> ConditionBundle:
        if text is None:
            return ConditionBundle(raw_text=None, payload=[self._empty_prefix()], mode="bagel")
        return self.encode_prompts_batch([text])

    @torch.no_grad()
    def encode_prompts_batch(self, texts: Sequence[str | None]) -> ConditionBundle:
        """Pack non-None prompts into one UND forward and slice into per-sample `_BagelPrefix` caches."""
        items = list(texts)
        if not items:
            raise ValueError("encode_prompts_batch requires at least one prompt")
        num_layers = int(self.model.config.llm_config.num_hidden_layers)
        result: list[_BagelPrefix | None] = [None] * len(items)
        non_empty_indices: list[int] = []
        non_empty_texts: list[str] = []
        for idx, t in enumerate(items):
            if t is None:
                result[idx] = self._empty_prefix()
            else:
                non_empty_indices.append(idx)
                non_empty_texts.append(str(t))

        if non_empty_texts:
            naive_cache_cls = self._mods.get("NaiveCache")
            if naive_cache_cls is None:
                raise RuntimeError("NaiveCache class unavailable; initialize via from_pretrained or pass bagel_mods")
            k = len(non_empty_texts)
            gen_in, newlens, new_rope = self.model.prepare_prompts(
                curr_kvlens=[0] * k,
                curr_rope=[0] * k,
                prompts=non_empty_texts,
                tokenizer=self.tokenizer,
                new_token_ids=self.new_token_ids,
            )
            gen_in = {
                key: (val.to(self._device) if isinstance(val, torch.Tensor) else val)
                for key, val in gen_in.items()
            }
            cache = naive_cache_cls(num_layers)
            with _autocast(self._device, self._model_dtype):
                cache = self.model.forward_cache_update_text(cache, **gen_in)

            # Slice packed (sum(newlens), H_kv, D) KV cache into independent per-sample caches
            offsets = [0]
            for ln in newlens:
                offsets.append(offsets[-1] + int(ln))
            for local_i, orig_i in enumerate(non_empty_indices):
                s_off, e_off = offsets[local_i], offsets[local_i + 1]
                k_list = [cache.key_cache[l][s_off:e_off].detach().contiguous() for l in range(num_layers)]
                v_list = [cache.value_cache[l][s_off:e_off].detach().contiguous() for l in range(num_layers)]
                result[orig_i] = _BagelPrefix(
                    key_cache=k_list,
                    value_cache=v_list,
                    kv_len=int(newlens[local_i]),
                    rope_pos=int(new_rope[local_i]),
                )

        prefixes = [p for p in result if p is not None]
        raw = items[0] if len(items) == 1 else " | ".join("" if t is None else str(t) for t in items)
        return ConditionBundle(raw_text=raw, payload=prefixes, mode="bagel")

    @torch.no_grad()
    def encode_clean(self, rgb_minus1_1: torch.Tensor) -> torch.Tensor:
        """Deterministically encode [-1, 1] RGB tensor into BAGEL FLUX-VAE latent space."""
        vae_dev = next(self.vae.parameters()).device
        vae_dtype = next(self.vae.parameters()).dtype
        lat = self.vae.encode(rgb_minus1_1.to(device=vae_dev, dtype=vae_dtype))
        return lat.to(device=self._device, dtype=torch.float32)

    @torch.no_grad()
    def decode_preview(self, clean_tensor: torch.Tensor) -> Image.Image:
        """Decode clean BAGEL latent `[B, 16, H/8, W/8]` to a PIL RGB image."""
        vae_dev = next(self.vae.parameters()).device
        vae_dtype = next(self.vae.parameters()).dtype
        lat = clean_tensor[:1].detach().to(device=vae_dev, dtype=vae_dtype)
        img = self.vae.decode(lat).float()
        arr = ((img[0].clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
        return Image.fromarray(arr.permute(1, 2, 0).cpu().numpy())

    def _get_latent_pos_ids(self, h_lat: int, w_lat: int) -> torch.Tensor:
        key = (int(h_lat), int(w_lat))
        cached = self._pos_id_cache.get(key)
        if cached is not None and cached.device == self._device:
            return cached
        ds_vae = int(getattr(self.model.config.vae_config, "downsample", 8))
        pos_ids = self.model.get_flattened_position_ids(
            h_lat * ds_vae,
            w_lat * ds_vae,
            int(self.model.latent_downsample),
            max_num_patches_per_side=int(self.model.max_latent_size),
        ).to(device=self._device)
        self._pos_id_cache[key] = pos_ids
        return pos_ids

    def _resolve_prefixes(self, cond: ConditionBundle, bsz: int) -> list[_BagelPrefix]:
        pay = cond.payload
        if isinstance(pay, _BagelPrefix):
            return [pay] * bsz
        if isinstance(pay, list):
            if len(pay) == bsz:
                return pay
            if len(pay) == 1:
                return [pay[0]] * bsz
        raise ValueError(f"Incompatible BAGEL ConditionBundle payload for batch_size={bsz}: {type(pay)}")

    def _mot_gen_layer(
        self,
        layer: nn.Module,
        layer_idx: int,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        prefixes: list[_BagelPrefix],
        apply_rotary_fn,
        use_corrector: bool = False,
    ) -> torch.Tensor:
        """Differentiable, non-inplace Qwen2MoTDecoderLayer GEN-block forward.

        Input `hidden` has layout `(B, N + 2, D)` where index `0` is `<|vision_start|>`,
        indices `1 .. N` are VAE latent tokens (routed through `*_moe_gen`), and index `-1`
        is `<|vision_end|>` (tokens `0` and `-1` routed through frozen UND weights).

        Re-applies `use_corrector` inside the layer scope so `torch.utils.checkpoint`
        recomputation during backward executes the exact same LoRA graph as forward.
        """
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
                cos=cos,
                sin=sin,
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
        cos: torch.Tensor,
        sin: torch.Tensor,
        prefixes: list[_BagelPrefix],
        apply_rotary_fn,
    ) -> torch.Tensor:
        bsz, seq_len, hidden_dim = hidden.shape
        dtype = hidden.dtype
        attn = layer.self_attn
        num_heads = int(attn.num_heads)
        num_kv_heads = int(attn.num_key_value_heads)
        head_dim = int(attn.head_dim)
        gqa_rep = num_heads // num_kv_heads if num_kv_heads != num_heads else 1

        # 1. Pre-attention RMSNorm (UND for boundary tokens, GEN for VAE tokens)
        txt_in = layer.input_layernorm(torch.cat([hidden[:, :1, :], hidden[:, -1:, :]], dim=1))
        vae_in = layer.input_layernorm_moe_gen(hidden[:, 1:-1, :])

        # 2. Q / K / V projections (physically separated UND vs GEN)
        q_txt = attn.q_proj(txt_in).view(bsz, 2, num_heads, head_dim)
        k_txt = attn.k_proj(txt_in).view(bsz, 2, num_kv_heads, head_dim)
        v_txt = attn.v_proj(txt_in).view(bsz, 2, num_kv_heads, head_dim)

        q_vae = attn.q_proj_moe_gen(vae_in).view(bsz, seq_len - 2, num_heads, head_dim)
        k_vae = attn.k_proj_moe_gen(vae_in).view(bsz, seq_len - 2, num_kv_heads, head_dim)
        v_vae = attn.v_proj_moe_gen(vae_in).view(bsz, seq_len - 2, num_kv_heads, head_dim)

        # 3. QK-Norm in fp32 (matching upstream qwen2_navit.py:542-557) + RoPE
        q_txt = attn.q_norm(q_txt.float())
        k_txt = attn.k_norm(k_txt.float())
        q_vae = attn.q_norm_moe_gen(q_vae.float())
        k_vae = attn.k_norm_moe_gen(k_vae.float())

        q_all = torch.cat([q_txt[:, :1], q_vae, q_txt[:, 1:]], dim=1)
        k_all = torch.cat([k_txt[:, :1], k_vae, k_txt[:, 1:]], dim=1)
        v_all = torch.cat([v_txt[:, :1], v_vae, v_txt[:, 1:]], dim=1)

        q_all, k_all = apply_rotary_fn(q_all, k_all, cos, sin, unsqueeze_dim=2)
        q_all = q_all.to(dtype)
        k_all = k_all.to(dtype)
        v_all = v_all.to(dtype)

        # 4. Bidirectional SDPA attending to [past_kv_i, current_image_block_i]
        kv_lens = [p.kv_len for p in prefixes]
        if len(set(kv_lens)) == 1:
            if kv_lens[0] > 0:
                pk = torch.stack([p.key_cache[layer_idx] for p in prefixes], dim=0).to(dtype)
                pv = torch.stack([p.value_cache[layer_idx] for p in prefixes], dim=0).to(dtype)
                if self.corrector is not None:
                    pk, pv = self.corrector.adapt_text_kv(layer_idx, pk, pv, layout="blhd")
                k_cat = torch.cat([pk, k_all], dim=1)
                v_cat = torch.cat([pv, v_all], dim=1)
            else:
                k_cat, v_cat = k_all, v_all
            q4 = q_all.transpose(1, 2)
            k4 = k_cat.transpose(1, 2)
            v4 = v_cat.transpose(1, 2)
            if gqa_rep > 1:
                k4 = k4.repeat_interleave(gqa_rep, dim=1)
                v4 = v4.repeat_interleave(gqa_rep, dim=1)
            attn_out = F.scaled_dot_product_attention(q4, k4, v4, is_causal=False)
            attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, hidden_dim)
        else:
            per_sample: list[torch.Tensor] = []
            for i, pref in enumerate(prefixes):
                qi = q_all[i : i + 1].transpose(1, 2)
                if pref.kv_len > 0:
                    pk = pref.key_cache[layer_idx].unsqueeze(0).to(dtype)
                    pv = pref.value_cache[layer_idx].unsqueeze(0).to(dtype)
                    if self.corrector is not None:
                        pk, pv = self.corrector.adapt_text_kv(layer_idx, pk, pv, layout="blhd")
                    ki = torch.cat([pk, k_all[i : i + 1]], dim=1).transpose(1, 2)
                    vi = torch.cat([pv, v_all[i : i + 1]], dim=1).transpose(1, 2)
                else:
                    ki = k_all[i : i + 1].transpose(1, 2)
                    vi = v_all[i : i + 1].transpose(1, 2)
                if gqa_rep > 1:
                    ki = ki.repeat_interleave(gqa_rep, dim=1)
                    vi = vi.repeat_interleave(gqa_rep, dim=1)
                oi = F.scaled_dot_product_attention(qi, ki, vi, is_causal=False)
                per_sample.append(oi.transpose(1, 2).contiguous().view(1, seq_len, hidden_dim))
            attn_out = torch.cat(per_sample, dim=0)

        # 5. Out-of-place output projection + residual
        o_txt = attn.o_proj(torch.cat([attn_out[:, :1, :], attn_out[:, -1:, :]], dim=1))
        o_vae = attn.o_proj_moe_gen(attn_out[:, 1:-1, :])
        hidden = hidden + torch.cat([o_txt[:, :1, :], o_vae, o_txt[:, 1:, :]], dim=1)

        # 6. Post-attention RMSNorm + MLP (UND vs GEN) + residual
        m_txt = layer.mlp(
            layer.post_attention_layernorm(torch.cat([hidden[:, :1, :], hidden[:, -1:, :]], dim=1))
        )
        m_vae = layer.mlp_moe_gen(layer.post_attention_layernorm_moe_gen(hidden[:, 1:-1, :]))
        hidden = hidden + torch.cat([m_txt[:, :1, :], m_vae, m_txt[:, 1:, :]], dim=1)
        return hidden

    def _forward_v_native(
        self,
        z: torch.Tensor,
        p: float | torch.Tensor,
        cond: ConditionBundle,
        *,
        use_corrector: bool = False,
    ) -> torch.Tensor:
        """Predict native BAGEL velocity `v_t = eps - x_0` with shape matching `z` (`B, C, H/8, W/8`)."""
        bsz, ch, h_lat, w_lat = z.shape
        ps = int(self.model.latent_patch_size)
        h_p, w_p = h_lat // ps, w_lat // ps
        num_img_tokens = h_p * w_p
        prefixes = self._resolve_prefixes(cond, bsz)

        # Per-sample normalized progress p -> BAGEL noise level t = 1 - p (kept float32 for sinusoidal embedding)
        p_t = torch.as_tensor(p, device=self._device, dtype=torch.float32)
        if p_t.ndim == 0:
            p_t = p_t.expand(bsz)
        elif p_t.ndim > 1:
            p_t = p_t.reshape(bsz)
        t_vec = (1.0 - p_t).clamp(0.0, 1.0)

        # Patchify: (B, C, h_p*ps, w_p*ps) -> (B, h_p*w_p, ps*ps*C)
        z_patch = (
            z.to(device=self._device)
            .reshape(bsz, ch, h_p, ps, w_p, ps)
            .permute(0, 2, 4, 3, 5, 1)
            .contiguous()
            .reshape(bsz, num_img_tokens, ps * ps * ch)
        )

        llm_model = self.model.language_model.model
        apply_rotary_fn = self._mods.get("apply_rotary_pos_emb")
        if apply_rotary_fn is None:
            raise RuntimeError("apply_rotary_pos_emb unavailable; initialize via from_pretrained or pass bagel_mods")

        if self.corrector is not None:
            self.corrector.set_active(bool(use_corrector))
        try:
            with _autocast(self._device, self._model_dtype):
                t_emb = self.model.time_embedder(t_vec).unsqueeze(1).to(self._model_dtype)
                pos_ids = self._get_latent_pos_ids(h_lat, w_lat)
                pos_emb = self.model.latent_pos_embed(pos_ids).unsqueeze(0).to(self._model_dtype)
                x_vae = self.model.vae2llm(z_patch.to(self._model_dtype)) + t_emb + pos_emb

                boundary_ids = torch.tensor(
                    [self.new_token_ids["start_of_image"], self.new_token_ids["end_of_image"]],
                    device=self._device,
                    dtype=torch.long,
                )
                boundary_emb = llm_model.embed_tokens(boundary_ids).to(self._model_dtype)
                soi = boundary_emb[0:1].unsqueeze(0).expand(bsz, 1, -1)
                eoi = boundary_emb[1:2].unsqueeze(0).expand(bsz, 1, -1)
                hidden = torch.cat([soi, x_vae, eoi], dim=1)

                # Every token in sample i's image block shares RoPE position `prefixes[i].rope_pos`
                rope_pos = torch.tensor(
                    [[pref.rope_pos] for pref in prefixes],
                    device=self._device,
                    dtype=torch.long,
                )
                cos, sin = llm_model.rotary_emb(hidden.float(), rope_pos)

                use_ckpt = bool(self.config.activation_checkpointing) and torch.is_grad_enabled()
                if use_ckpt and not hidden.requires_grad:
                    hidden = hidden.detach().requires_grad_(True)
                for idx, layer in enumerate(llm_model.layers):
                    if use_ckpt:
                        fn = partial(
                            self._mot_gen_layer,
                            layer,
                            idx,
                            cos=cos,
                            sin=sin,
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
                            cos=cos,
                            sin=sin,
                            prefixes=prefixes,
                            apply_rotary_fn=apply_rotary_fn,
                            use_corrector=bool(use_corrector),
                        )

                vae_out = llm_model.norm_moe_gen(hidden[:, 1:-1, :])
                v_patch = self.model.llm2vae(vae_out)
        finally:
            if self.corrector is not None:
                self.corrector.set_active(False)

        # Unpatchify: (B, h_p*w_p, ps*ps*C) -> (B, C, h_lat, w_lat)
        v_native = (
            v_patch.float()
            .reshape(bsz, h_p, w_p, ps, ps, ch)
            .permute(0, 5, 1, 3, 2, 4)
            .contiguous()
            .reshape(bsz, ch, h_lat, w_lat)
        )
        return v_native

    def predict_v_clean(
        self,
        z: torch.Tensor,
        p: float | torch.Tensor,
        cond: ConditionBundle,
        *,
        use_corrector: bool = False,
    ) -> torch.Tensor:
        v_native = self._forward_v_native(z, p, cond, use_corrector=use_corrector)
        return self._geometry.to_v_clean(z, p, v_native)

    def predict_clean(
        self,
        z: torch.Tensor,
        p: float | torch.Tensor,
        cond: ConditionBundle,
        *,
        use_corrector: bool = False,
    ) -> torch.Tensor:
        v_native = self._forward_v_native(z, p, cond, use_corrector=use_corrector)
        return self._geometry.to_clean(z, p, v_native)

    @torch.no_grad()
    def _native_guided_clean_and_v(
        self,
        z: torch.Tensor,
        p: float,
        cond: ConditionBundle,
        uncond: ConditionBundle | None,
        cfg_scale: float,
        cfg_interval: tuple[float, float] = (0.0, 0.60),
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """BAGEL native CFG with exact global/channel CFG-renorm (matching `bagel.py:885-902`)."""
        zf = z.float()
        v_pos = self.predict_v_clean(z, p, cond, use_corrector=False).float()
        lo, hi = float(cfg_interval[0]), float(cfg_interval[1])
        if uncond is None or float(cfg_scale) <= 1.0 + 1e-6 or not (lo <= p <= hi):
            x_pos = zf + (1.0 - float(p)) * v_pos
            return x_pos, v_pos
        v_neg = self.predict_v_clean(z, p, uncond, use_corrector=False).float()
        v_cfg = v_neg + float(cfg_scale) * (v_pos - v_neg)
        renorm_type = str(self.config.cfg_renorm_type or "none").lower()
        if renorm_type == "global":
            norm_pos = v_pos.flatten(1).norm(dim=1).view(-1, 1, 1, 1)
            norm_cfg = v_cfg.flatten(1).norm(dim=1).view(-1, 1, 1, 1)
            scale = (norm_pos / (norm_cfg + 1e-8)).clamp(min=float(self.config.cfg_renorm_min), max=1.0)
            v_cfg = v_cfg * scale
        elif renorm_type == "channel":
            norm_pos = v_pos.norm(dim=1, keepdim=True)
            norm_cfg = v_cfg.norm(dim=1, keepdim=True)
            scale = (norm_pos / (norm_cfg + 1e-8)).clamp(min=float(self.config.cfg_renorm_min), max=1.0)
            v_cfg = v_cfg * scale
        x_guided = zf + (1.0 - float(p)) * v_cfg
        return x_guided, v_cfg
