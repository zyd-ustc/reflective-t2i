"""Self-contained SenseNova-U1.5-8B-MoT GeneratorAdapter (pixel-space MoT, full-GEN & GEN-LoRA)."""

from __future__ import annotations

from contextlib import nullcontext
import copy
from dataclasses import dataclass
from functools import partial
import importlib
import math
from pathlib import Path
import sys
from typing import Any

from PIL import Image
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..core.contracts import ConditionBundle, StateCorrector
from ..core.noise_geometry import LinearFlowGeometry
from .base import GeneratorAdapter


# Calibrated offline from 64 held-out validation images in [-1, 1] RGB pixel space (CV = 0.3068).
U15_NATIVE_PIXEL_STD: tuple[float, ...] = (0.4822, 0.4553, 0.4631)

GEN_ATTN_LINEARS = ("q_proj_mot_gen", "k_proj_mot_gen", "v_proj_mot_gen", "o_proj_mot_gen")
GEN_MLP_LINEARS = ("gate_proj", "up_proj", "down_proj")


def _autocast(device: torch.device):
    return torch.autocast(device.type, dtype=torch.bfloat16) if device.type != "cpu" else nullcontext()


def _import_sensenova_u1(source: str | Path):
    source_path = Path(source).resolve()
    src_dir = str(source_path / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    module = importlib.import_module("sensenova_u1")
    if not Path(module.__file__).resolve().is_relative_to(source_path):
        raise ValueError(f"A different sensenova_u1 package is already imported: {module.__file__}")
    module.set_attn_backend("sdpa")
    return module


@dataclass
class U15Config:
    model_path: str = "/data/zyd_workspace/models/SenseNova-U1.5-8B-MoT"
    source_path: str = "../sensenova-u15-c35c83b"
    width: int = 512
    height: int = 512
    num_inference_steps: int = 50
    timestep_shift: float = 3.0
    dtype: str = "bfloat16"
    t_eps: float = 0.05
    corrector_mode: str = "full_dit"  # "full_dit" | "lora"
    keep_base_copy: bool = False
    init_weights_path: str | None = None
    lora_rank: int = 64
    activation_checkpointing: bool = True


@dataclass
class _U15Prefix:
    cache: Any
    indexes: torch.Tensor


class U15Runtime:
    """Minimal upstream SenseNova-U1.5 runtime wrapper (SDPA on NPU/CUDA/CPU)."""

    def __init__(self, model: nn.Module, tokenizer: Any, config: U15Config) -> None:
        self.model = model.eval().requires_grad_(False)
        self.tokenizer = tokenizer
        self.config = config
        self.device = next(model.parameters()).device
        self.decoder = model.language_model.model
        self.patch = int(model.patch_size / model.downsample_ratio)
        self.width = int(config.width)
        self.height = int(config.height)
        if self.width % self.patch or self.height % self.patch:
            raise ValueError(f"Resolution ({self.width}x{self.height}) must divide native patch {self.patch}")
        self.grid = (self.height // self.patch, self.width // self.patch)
        self.tokens = math.prod(self.grid)
        self.model.config.t_eps = float(config.t_eps)

    @classmethod
    def load(cls, config: U15Config, *, device: str | torch.device = "npu:0") -> "U15Runtime":
        from transformers import AutoTokenizer  # type: ignore[import-not-found]

        dev = torch.device(device)
        dtype = torch.float32 if dev.type == "cpu" or config.dtype == "float32" else torch.bfloat16
        native = _import_sensenova_u1(config.source_path)

        distributed = dist.is_initialized() and dist.get_world_size() > 1
        rank = dist.get_rank() if distributed else 0
        if distributed:
            dist.barrier()

        if not distributed or rank == 0:
            model, info = native.NEOChatModel.from_pretrained(
                config.model_path,
                torch_dtype=dtype,
                output_loading_info=True,
                low_cpu_mem_usage=True,
                local_files_only=True,
            )
            if info["missing_keys"] or info["unexpected_keys"] or info.get("mismatched_keys"):
                raise ValueError(f"Native SenseNova-U1.5 checkpoint mismatch: {info}")
            if getattr(model.config, "is_moe_llm", False):
                raise ValueError("U15Adapter targets dense SenseNova-U1.5-8B-MoT")
            model = model.to(device=dev, dtype=dtype)
        else:
            from accelerate import init_empty_weights  # type: ignore[import-not-found]
            from accelerate.utils import set_module_tensor_to_device  # type: ignore[import-not-found]

            mcfg = native.NEOChatConfig.from_pretrained(config.model_path, local_files_only=True)
            with init_empty_weights(include_buffers=False):
                model = native.NEOChatModel(mcfg)
            for name, p in list(model.named_parameters()):
                set_module_tensor_to_device(
                    model, name, dev, value=torch.empty(p.shape, device=dev, dtype=dtype), dtype=dtype
                )
            for mod in model.modules():
                for bname, buf in mod._buffers.items():
                    if buf is not None:
                        mod._buffers[bname] = buf.to(device=dev, dtype=dtype if buf.is_floating_point() else buf.dtype)

        if distributed:
            for p in model.parameters():
                dist.broadcast(p.data, src=0)
            for b in model.buffers():
                dist.broadcast(b, src=0)

        tokenizer = AutoTokenizer.from_pretrained(config.model_path, local_files_only=True)
        model.eval().requires_grad_(False)
        return cls(model, tokenizer, config)

    @torch.no_grad()
    def prefix(self, prompt: str | None) -> _U15Prefix:
        from sensenova_u1.models.neo_unify.utils import SYSTEM_MESSAGE_FOR_GEN  # type: ignore[import-not-found]

        suffix = "<think>\n\n</think>\n\n<img>" if prompt is not None else "<img>"
        kwargs = dict(system_message=SYSTEM_MESSAGE_FOR_GEN) if prompt is not None else {}
        query = self.model._build_t2i_query(prompt or "", append_text=suffix, **kwargs)
        ids, positions, mask = self.model._build_t2i_text_inputs(self.tokenizer, query)
        with _autocast(self.device):
            cache, _ = self.model._t2i_prefix_forward(ids, positions, mask)
        indexes = self.model._build_t2i_image_indexes(*self.grid, positions.shape[1], device=self.device)
        return _U15Prefix(cache=cache, indexes=indexes)

    def noise_scale(self) -> float:
        m = self.model
        sigma = float(m.noise_scale)
        if m.noise_scale_mode in ("resolution", "dynamic", "dynamic_sqrt"):
            sigma *= math.sqrt(self.tokens / float(m.noise_scale_base_image_seq_len))
            if m.noise_scale_mode == "dynamic_sqrt":
                sigma = math.sqrt(sigma)
        return min(sigma, float(m.noise_scale_max_value))

    def times(self) -> list[float]:
        t = torch.linspace(0.0, 1.0, int(self.config.num_inference_steps) + 1, device=self.device)
        shifted = self.model._apply_time_schedule(t, self.tokens, float(self.config.timestep_shift))
        return [float(v) for v in shifted]


class _GENLoRA(nn.Module):
    """Zero-initialized LoRA adapter wrapping a frozen GEN linear layer."""

    def __init__(self, base: nn.Linear, rank: int) -> None:
        super().__init__()
        object.__setattr__(self, "base", base)
        self.a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.a, a=5**0.5)

    @property
    def weight(self):
        return self.base.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + F.linear(F.linear(x, self.a.to(x.dtype)), self.b.to(x.dtype))


def _module_view(module: nn.Module) -> nn.Module:
    view = copy.copy(module)
    view._modules = module._modules.copy()
    return view


def _layer_view(original: nn.Module) -> nn.Module:
    view = _module_view(original)
    view.self_attn = _module_view(original.self_attn)
    view.mlp_mot_gen = _module_view(original.mlp_mot_gen)
    return view


class U15GenCorrector(StateCorrector):
    """GEN-branch state corrector for SenseNova-U1.5-8B-MoT (UND stays 100% frozen).

    - ``mode="full_dit"``: fine-tunes all GEN attention/MLP/norm/fm_modules projections
      (with isolated frozen GEN copy when ``keep_base_copy=True`` for inference).
    - ``mode="lora"``: zero-initialized ``_GENLoRA`` on GEN attention + GEN MLP projections.
    """

    def __init__(
        self,
        rt: U15Runtime,
        *,
        mode: str = "full_dit",
        keep_base_copy: bool = False,
        lora_rank: int = 64,
        save_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        if mode not in ("full_dit", "lora"):
            raise ValueError(f"Unsupported U15 corrector_mode: {mode}")
        self.rt = rt
        self.mode = mode
        self.keep_base_copy = bool(keep_base_copy)
        self.save_dtype = save_dtype
        self._active = False

        rt.model.eval().requires_grad_(False)
        rt.decoder.eval().requires_grad_(False)
        self.native_layers: tuple[nn.Module, ...] = tuple(_layer_view(orig) for orig in rt.decoder.layers)
        self.native_norm: nn.Module = rt.decoder.norm_mot_gen
        self.native_fm: nn.ModuleDict = rt.model.fm_modules

        self._trainable: dict[str, nn.Parameter] = {}
        self.adapters = nn.ModuleDict()

        if mode == "lora":
            views = []
            for idx, orig in enumerate(rt.decoder.layers):
                layer = _layer_view(orig)
                for group, names in (("self_attn", GEN_ATTN_LINEARS), ("mlp_mot_gen", GEN_MLP_LINEARS)):
                    owner = getattr(layer, group)
                    for name in names:
                        adapter = _GENLoRA(getattr(owner, name), int(lora_rank))
                        key = f"layer_{idx}_{name}"
                        self.adapters[key] = adapter
                        setattr(owner, name, adapter)
                        self._trainable[f"adapters.{key}.a"] = adapter.a
                        self._trainable[f"adapters.{key}.b"] = adapter.b
                views.append(layer)
            self.adapted_layers = tuple(views)
            self.adapted_norm = self.native_norm
            self.adapted_fm = self.native_fm
        else:
            views = []
            for idx, orig in enumerate(rt.decoder.layers):
                layer = _layer_view(orig)
                for group, names in (("self_attn", GEN_ATTN_LINEARS), ("mlp_mot_gen", GEN_MLP_LINEARS)):
                    owner = getattr(layer, group)
                    for name in names:
                        proj = getattr(owner, name)
                        target = copy.deepcopy(proj) if keep_base_copy else proj
                        if keep_base_copy:
                            target.eval().requires_grad_(False)
                        else:
                            target.train().requires_grad_(True)
                        setattr(owner, name, target)
                        for pn, p in target.named_parameters():
                            self._trainable[f"layers.{idx}.{group}.{name}.{pn}"] = p
                views.append(layer)
            self.adapted_layers = tuple(views)

            self.adapted_norm = copy.deepcopy(self.native_norm) if keep_base_copy else self.native_norm
            self.adapted_fm = copy.deepcopy(self.native_fm) if keep_base_copy else self.native_fm
            if keep_base_copy:
                self.adapted_norm.eval().requires_grad_(False)
                self.adapted_fm.eval().requires_grad_(False)
            else:
                self.adapted_norm.train().requires_grad_(True)
                self.adapted_fm.train().requires_grad_(True)
            for pn, p in self.adapted_norm.named_parameters():
                self._trainable[f"norm_mot_gen.{pn}"] = p
            for pn, p in self.adapted_fm.named_parameters():
                self._trainable[f"fm_modules.{pn}"] = p

    def set_active(self, active: bool) -> None:
        self._active = bool(active)

    @property
    def active(self) -> bool:
        return self._active

    def trainable_parameters(self) -> dict[str, nn.Parameter]:
        return dict(self._trainable)

    def state_dict_trainable(self) -> dict[str, torch.Tensor]:
        dtype = torch.float32 if self.mode == "lora" else self.save_dtype
        return {k: p.detach().to(device="cpu", dtype=dtype).clone() for k, p in self._trainable.items()}

    def load_state_dict_trainable(self, state_dict: dict[str, torch.Tensor], *, strict: bool = True) -> None:
        # Support legacy u15_target_correction rank_00000.pt bundles {"weights": {...}}
        sd = state_dict["weights"] if isinstance(state_dict, dict) and "weights" in state_dict and isinstance(state_dict["weights"], dict) else state_dict
        cleaned = {
            k.replace("_fsdp_wrapped_module.", "").replace("_checkpoint_wrapped_module.", ""): v
            for k, v in sd.items()
        }
        missing = sorted(set(self._trainable.keys()) - set(cleaned.keys()))
        unexpected = sorted(set(cleaned.keys()) - set(self._trainable.keys()))
        if strict and (missing or unexpected):
            raise KeyError(f"U15 corrector mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")
        with torch.no_grad():
            for k, p in self._trainable.items():
                if k in cleaned:
                    p.copy_(cleaned[k].to(device=p.device, dtype=p.dtype))


class U15Adapter(GeneratorAdapter):
    """Frozen SenseNova-U1.5-8B-MoT pixel-space generator with full-GEN or GEN-LoRA corrector."""

    def __init__(
        self,
        rt: U15Runtime,
        config: U15Config,
        *,
        attach_corrector: bool = True,
    ) -> None:
        self.rt = rt
        self.config = config
        self._geometry = LinearFlowGeometry(
            prediction_type="clean_x",
            noise_scale=float(rt.noise_scale()),
            t_eps=float(config.t_eps),
        )
        self.corrector: U15GenCorrector | None = None
        if attach_corrector:
            self.corrector = U15GenCorrector(
                rt,
                mode=str(config.corrector_mode),
                keep_base_copy=bool(config.keep_base_copy),
                lora_rank=int(config.lora_rank),
            )
            if config.init_weights_path:
                distributed = dist.is_initialized() and dist.get_world_size() > 1
                if not distributed or dist.get_rank() == 0:
                    sd = torch.load(config.init_weights_path, map_location="cpu", weights_only=False)
                    self.corrector.load_state_dict_trainable(sd, strict=True)
                    del sd
                if distributed:
                    for p in self.corrector.trainable_parameters().values():
                        dist.broadcast(p.data, src=0)

    @classmethod
    def from_pretrained(
        cls,
        config: U15Config,
        *,
        device: str | torch.device = "npu:0",
        attach_corrector: bool = True,
    ) -> "U15Adapter":
        rt = U15Runtime.load(config, device=device)
        return cls(rt=rt, config=config, attach_corrector=attach_corrector)

    @property
    def geometry(self) -> LinearFlowGeometry:
        return self._geometry

    @property
    def device(self) -> torch.device:
        return self.rt.device

    def progress_grid(self) -> list[float]:
        return self.rt.times()

    def sample_initial_noise(self, *, seed: int, batch_size: int = 1) -> torch.Tensor:
        gen = torch.Generator(device=self.rt.device).manual_seed(int(seed))
        return self._geometry.sample_noise(
            (batch_size, 3, int(self.rt.height), int(self.rt.width)),
            device=self.rt.device,
            dtype=torch.float32,
            generator=gen,
        )

    @torch.no_grad()
    def encode_prompt(self, text: str | None) -> ConditionBundle:
        pref = self.rt.prefix(text)
        return ConditionBundle(raw_text=text, payload=(pref.cache, pref.indexes, None), mode="u15")

    @torch.no_grad()
    def encode_clean(self, rgb_minus1_1: torch.Tensor) -> torch.Tensor:
        return rgb_minus1_1.to(device=self.rt.device, dtype=torch.float32)

    @torch.no_grad()
    def decode_preview(self, clean_tensor: torch.Tensor) -> Image.Image:
        arr = ((clean_tensor[0].detach().float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
        return Image.fromarray(arr.permute(1, 2, 0).cpu().numpy())

    def _gen_inputs(self, z: torch.Tensor, tau: float, fm: nn.ModuleDict) -> torch.Tensor:
        rt, m = self.rt, self.rt.model
        batch = z.shape[0]
        gh, gw = rt.height // m.patch_size, rt.width // m.patch_size
        grid = torch.tensor([[gh, gw]] * batch, device=z.device)
        pixels = m.patchify(z, m.patch_size, channel_first=True)
        dtype = fm["vision_model_mot_gen"].embeddings.patch_embedding.weight.dtype
        flat_pixels = pixels.to(dtype).reshape(batch * gh * gw, -1)
        hidden = m.extract_feature(flat_pixels, gen_model=True, grid_hw=grid).reshape(batch, rt.tokens, -1)
        expanded = torch.as_tensor(tau, device=z.device).reshape(()).expand(batch * rt.tokens)
        cond = fm["timestep_embedder"](expanded).reshape_as(hidden)
        if m.add_noise_scale_embedding:
            sigma = torch.full_like(expanded, rt.noise_scale() / m.noise_scale_max_value)
            cond = cond + fm["noise_scale_embedder"](sigma).reshape_as(hidden)
        return hidden + cond

    def _head(self, hidden: torch.Tensor, tau: float, fm: nn.ModuleDict) -> torch.Tensor:
        rt, m = self.rt, self.rt.model
        fm_head = fm["fm_head"]
        batch = hidden.shape[0]
        if m.use_pixel_head:
            image = hidden.reshape(batch, *rt.grid, -1).permute(0, 3, 1, 2).contiguous()
            return fm_head(image.to(next(fm_head.parameters()).dtype))
        if m.use_deep_fm_head:
            moment = torch.as_tensor(tau, device=hidden.device).reshape(()).expand(batch * rt.tokens)
            clean = fm_head(hidden.reshape(batch * rt.tokens, -1), moment).reshape(batch, rt.tokens, -1)
        else:
            clean = fm_head(hidden.to(next(fm_head.parameters()).dtype))
        return m.unpatchify(clean, rt.patch, rt.height, rt.width)

    @staticmethod
    def _block(layers: tuple[nn.Module, ...], index: int, hidden: torch.Tensor, prefix: tuple[Any, Any, Any]):
        cache, indexes, mask = prefix
        return layers[index](
            hidden,
            indexes=indexes,
            image_gen_indicators=torch.ones(hidden.shape[:2], device=hidden.device, dtype=torch.bool),
            exist_non_image_gen_tokens=False,
            exist_image_gen_tokens=True,
            attention_mask=mask,
            past_key_values=cache,
            use_cache=True,
            update_cache=False,
        )

    def predict_clean(
        self,
        z: torch.Tensor,
        p: float | torch.Tensor,
        cond: ConditionBundle,
        *,
        use_corrector: bool = False,
    ) -> torch.Tensor:
        tau = float(p.mean().item()) if isinstance(p, torch.Tensor) else float(p)
        use_adapted = bool(use_corrector and self.corrector is not None)
        if self.corrector is not None:
            self.corrector.set_active(use_adapted)
            layers = self.corrector.adapted_layers if use_adapted else self.corrector.native_layers
            norm = self.corrector.adapted_norm if use_adapted else self.corrector.native_norm
            fm = self.corrector.adapted_fm if use_adapted else self.corrector.native_fm
        else:
            layers = tuple(self.rt.decoder.layers)
            norm = self.rt.decoder.norm_mot_gen
            fm = self.rt.model.fm_modules

        try:
            with _autocast(self.rt.device):
                hidden = self._gen_inputs(z, tau, fm)
                for idx in range(len(layers)):
                    block = partial(self._block, layers, idx, prefix=cond.payload)
                    if self.config.activation_checkpointing and torch.is_grad_enabled():
                        hidden = checkpoint(block, hidden, use_reentrant=False)
                    else:
                        hidden = block(hidden)
                clean = self._head(norm(hidden), tau, fm)
        finally:
            if self.corrector is not None:
                self.corrector.set_active(False)
        return clean.float()
