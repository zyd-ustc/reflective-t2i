"""Switchable zero-init LoRA with optional per-token masking for single-stream S3-DiT isolation."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import math
import re
from typing import Callable, Iterable, Literal, Sequence

import torch
from torch import nn
import torch.nn.functional as F

from ..core.contracts import StateCorrector


class TokenMaskContext:
    """Mutable carrier holding the active boolean/float image-token mask `(B, L, 1)` during a forward pass."""

    def __init__(self) -> None:
        self._mask: torch.Tensor | None = None

    @property
    def mask(self) -> torch.Tensor | None:
        return self._mask

    @contextmanager
    def apply(self, mask: torch.Tensor | None):
        prev = self._mask
        if mask is not None and mask.ndim == 2:
            mask = mask.unsqueeze(-1)
        self._mask = mask
        try:
            yield
        finally:
            self._mask = prev


class SwitchableLoRALinear(nn.Module):
    """Zero-init B LoRA wrapper over a frozen ``nn.Linear`` with optional token-level masking.

    When ``active_adapter is None``, forward reduces strictly to ``self.base(x)``.
    When ``token_mask_ctx`` carries a `(B, L, 1)` mask matching a 3-D token tensor `x`,
    LoRA updates (and their gradients) are strictly zeroed on non-image tokens (e.g. text
    tokens in single-stream S3-DiT blocks).
    """

    def __init__(
        self,
        base: nn.Linear,
        *,
        token_mask_ctx: TokenMaskContext | None = None,
    ) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.lora_a = nn.ParameterDict()
        self.lora_b = nn.ParameterDict()
        self.scalings: dict[str, float] = {}
        self.active_adapter: str | None = None
        self._token_mask_ctx = token_mask_ctx

    def add_adapter(
        self,
        name: str,
        rank: int,
        alpha: float | None = None,
        *,
        use_rslora: bool = False,
    ) -> None:
        r_req = int(rank)
        if r_req < 1:
            raise ValueError(f"LoRA rank must be positive, got {rank}")
        r = min(r_req, int(self.base.in_features), int(self.base.out_features))
        device = self.base.weight.device
        a = nn.Parameter(torch.empty((r, self.base.in_features), device=device, dtype=torch.float32))
        b = nn.Parameter(torch.zeros((self.base.out_features, r), device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(a, a=math.sqrt(5))
        self.lora_a[name] = a
        self.lora_b[name] = b
        eff_alpha = float(r_req if alpha is None else alpha)
        denom = math.sqrt(float(r)) if use_rslora else float(r)
        self.scalings[name] = eff_alpha / denom

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        name = self.active_adapter
        if name is None or name not in self.lora_a:
            return out
        a = self.lora_a[name].to(dtype=x.dtype)
        b = self.lora_b[name].to(dtype=x.dtype)
        update = F.linear(F.linear(x, a), b) * self.scalings[name]
        if self._token_mask_ctx is not None:
            mask = self._token_mask_ctx.mask
            if mask is not None:
                if update.ndim != 3 or tuple(mask.shape[:2]) != tuple(update.shape[:2]):
                    raise RuntimeError(
                        f"TokenMaskContext active mask shape {tuple(mask.shape)} is incompatible with "
                        f"LoRA output shape {tuple(update.shape)}; refusing silent unmasked bypass."
                    )
                update = update * mask.to(device=update.device, dtype=update.dtype)
        return out + update


class SwitchableKVResidual(nn.Module):
    """Zero-init low-rank residual adapter for cached text KV tensors (`use_corrector=True` only).

    Applied immediately before concatenating frozen UND text-prefix KV caches with visual tokens
    in MoT generation layers so UND prefix encoding stays 100% frozen under `@torch.no_grad()`
    while `use_corrector=False` (native sampling & Self-Observer) remains bit-exact untouched.
    """

    def __init__(self, dim: int, device: torch.device | None = None) -> None:
        super().__init__()
        self.dim = int(dim)
        self._init_device = device
        self.lora_a = nn.ParameterDict()
        self.lora_b = nn.ParameterDict()
        self.scalings: dict[str, float] = {}
        self.active_adapter: str | None = None

    def add_adapter(
        self,
        name: str,
        rank: int,
        alpha: float | None = None,
        *,
        use_rslora: bool = False,
    ) -> None:
        r_req = int(rank)
        if r_req < 1:
            raise ValueError(f"Text-KV adapter rank must be positive, got {rank}")
        r = min(r_req, self.dim)
        a = nn.Parameter(torch.empty((r, self.dim), device=self._init_device, dtype=torch.float32))
        b = nn.Parameter(torch.zeros((self.dim, r), device=self._init_device, dtype=torch.float32))
        nn.init.kaiming_uniform_(a, a=math.sqrt(5))
        self.lora_a[name] = a
        self.lora_b[name] = b
        eff_alpha = float(r_req if alpha is None else alpha)
        denom = math.sqrt(float(r)) if use_rslora else float(r)
        self.scalings[name] = eff_alpha / denom

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        name = self.active_adapter
        if name is None or name not in self.lora_a:
            return x
        a = self.lora_a[name].to(dtype=x.dtype)
        b = self.lora_b[name].to(dtype=x.dtype)
        return x + F.linear(F.linear(x, a), b) * self.scalings[name]


def resolve_layer_indices(num_layers: int, scope: str | Sequence[int]) -> set[int]:
    """Resolve ``'all'``, ``'no_tail2'``, ``'no_tail4'`` (any ``'no_tail<K>'``), ``'interior'``, ``'middle_third'``, ``'upper_half'``, or explicit index list."""
    if num_layers <= 0:
        return set()
    if not isinstance(scope, str):
        return {int(i) for i in scope if 0 <= int(i) < num_layers}
    key = scope.strip().lower()
    if key == "all":
        return set(range(num_layers))
    m_tail = re.fullmatch(r"no_tail(\d+)", key)
    if m_tail:
        k = int(m_tail.group(1))
        tail_freeze = k if num_layers >= (k + 2) else 0
        return set(range(max(1, num_layers - tail_freeze)))
    if key == "interior":
        margin = max(1, num_layers // 10) if num_layers >= 4 else 0
        return set(range(margin, max(margin + 1, num_layers - margin)))
    if key == "middle_third":
        lo = num_layers // 3
        hi = max(lo + 1, (2 * num_layers + 2) // 3)
        return set(range(lo, min(hi, num_layers)))
    if key == "upper_half":
        return set(range(num_layers // 2, num_layers))
    raise ValueError(f"Unsupported layer_scope: {scope}")


def _set_submodule(root: nn.Module, path: str, module: nn.Module) -> None:
    parts = path.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], module)


def _extract_block_index(name: str, block_prefix: str) -> int | None:
    m = re.match(rf"^{re.escape(block_prefix)}\.(\d+)\.", name)
    return int(m.group(1)) if m else None


@dataclass
class LatentLoRAConfig:
    adapter_name: str = "corrector"
    rank: int = 16
    alpha: float | None = None
    use_rslora: bool = False
    layer_scope: str | Sequence[int] = "middle_third"
    block_prefix: str = "layers"
    include_prefixes: tuple[str, ...] = ("layers.",)
    exclude_substrings: tuple[str, ...] = ()
    target_suffixes: tuple[str, ...] = ("to_q", "to_k", "to_v", "to_out.0")
    masked_prefixes: tuple[str, ...] = ()


class LatentLoRACorrector(StateCorrector):
    """Attaches switchable (optionally token-masked) LoRA adapters to a frozen DiT."""

    def __init__(
        self,
        backbone: nn.Module,
        config: LatentLoRAConfig,
        *,
        num_blocks: int | None = None,
        token_mask_ctx: TokenMaskContext | None = None,
    ) -> None:
        self.backbone = backbone
        self.config = config
        self.token_mask_ctx = token_mask_ctx or TokenMaskContext()
        self.wrapped: dict[str, SwitchableLoRALinear] = {}
        self.kv_adapters: dict[str, SwitchableKVResidual] = {}
        self._kv_by_layer: dict[int, tuple[SwitchableKVResidual, SwitchableKVResidual]] = {}

        # Freeze entire backbone before attaching adapters
        self.backbone.eval().requires_grad_(False)

        if num_blocks is None:
            found = [
                idx
                for name, _ in backbone.named_modules()
                if (idx := _extract_block_index(name, config.block_prefix)) is not None
            ]
            num_blocks = (max(found) + 1) if found else 0
        allowed_blocks = resolve_layer_indices(num_blocks, config.layer_scope)
        self.allowed_blocks: set[int] = set(allowed_blocks)

        for name, mod in list(backbone.named_modules()):
            if not isinstance(mod, (nn.Linear, SwitchableLoRALinear)):
                continue
            if config.include_prefixes and not name.startswith(config.include_prefixes):
                continue
            if any(bad in name for bad in config.exclude_substrings):
                continue
            if not any(name.endswith(suf) for suf in config.target_suffixes):
                continue
            blk_idx = _extract_block_index(name, config.block_prefix)
            if blk_idx is not None and allowed_blocks and blk_idx not in allowed_blocks:
                continue

            use_mask = bool(config.masked_prefixes) and name.startswith(config.masked_prefixes)
            if isinstance(mod, SwitchableLoRALinear):
                lora_mod = mod
            else:
                lora_mod = SwitchableLoRALinear(
                    mod,
                    token_mask_ctx=self.token_mask_ctx if use_mask else None,
                )
                _set_submodule(backbone, name, lora_mod)
            lora_mod.add_adapter(
                config.adapter_name,
                config.rank,
                config.alpha,
                use_rslora=bool(config.use_rslora),
            )
            self.wrapped[name] = lora_mod

        if not self.wrapped:
            raise ValueError(
                f"LatentLoRACorrector matched 0 modules (prefix={config.include_prefixes}, "
                f"targets={config.target_suffixes}, scope={config.layer_scope})"
            )
        self.telemetry = {
            "mode": "lora",
            "rank": int(config.rank),
            "alpha": float(config.rank if config.alpha is None else config.alpha),
            "use_rslora": bool(config.use_rslora),
            "layer_scope": str(config.layer_scope),
            "num_wrapped_linears": len(self.wrapped),
            "num_text_kv_adapters": 0,
            "text_kv_rank": 0,
            "text_kv_params": 0,
            "trainable_params": sum(p.numel() for p in self.trainable_parameters().values()),
        }
        self.set_active(False)

    def attach_text_kv_adapters(
        self,
        layer_kv_dims: dict[int, int],
        *,
        rank: int = 64,
        alpha: float | None = 16.0,
        use_rslora: bool | None = None,
        device: torch.device | None = None,
    ) -> None:
        """Attach per-layer zero-init text-KV residual adapters respecting `self.allowed_blocks`."""
        eff_rslora = bool(self.config.use_rslora if use_rslora is None else use_rslora)
        dev = device
        if dev is None:
            first_p = next(self.backbone.parameters(), None)
            dev = first_p.device if first_p is not None else torch.device("cpu")
        name = self.config.adapter_name
        prefix = self.config.block_prefix

        for idx in sorted(layer_kv_dims.keys()):
            if self.allowed_blocks and idx not in self.allowed_blocks:
                continue
            kv_dim = int(layer_kv_dims[idx])
            if kv_dim <= 0:
                continue
            k_ad = SwitchableKVResidual(kv_dim, device=dev)
            v_ad = SwitchableKVResidual(kv_dim, device=dev)
            k_ad.add_adapter(name, rank=int(rank), alpha=alpha, use_rslora=eff_rslora)
            v_ad.add_adapter(name, rank=int(rank), alpha=alpha, use_rslora=eff_rslora)
            self.kv_adapters[f"{prefix}.{idx}.text_k_adapter"] = k_ad
            self.kv_adapters[f"{prefix}.{idx}.text_v_adapter"] = v_ad
            self._kv_by_layer[int(idx)] = (k_ad, v_ad)

        if not self._kv_by_layer:
            raise ValueError(
                f"attach_text_kv_adapters matched 0 layers (allowed_blocks={sorted(self.allowed_blocks)})"
            )
        kv_params = sum(
            ad.lora_a[name].numel() + ad.lora_b[name].numel() for ad in self.kv_adapters.values()
        )
        self.telemetry.update(
            {
                "num_text_kv_adapters": len(self.kv_adapters),
                "text_kv_rank": int(rank),
                "text_kv_alpha": float(rank if alpha is None else alpha),
                "text_kv_params": int(kv_params),
                "trainable_params": sum(p.numel() for p in self.trainable_parameters().values()),
            }
        )
        self.set_active(False)

    def adapt_text_kv(
        self,
        layer_idx: int,
        pk: torch.Tensor,
        pv: torch.Tensor,
        *,
        layout: Literal["blhd", "bhld"] = "blhd",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply zero-init residual adaptation to cached text KV tensors when active (`use_corrector=True`)."""
        pair = self._kv_by_layer.get(int(layer_idx))
        if pair is None:
            return pk, pv
        k_ad, v_ad = pair
        if k_ad.active_adapter is None and v_ad.active_adapter is None:
            return pk, pv
        if layout == "blhd":
            b, l, h, d = pk.shape
            pk_out = k_ad(pk.reshape(b, l, h * d)).view(b, l, h, d)
            pv_out = v_ad(pv.reshape(b, l, h * d)).view(b, l, h, d)
            return pk_out, pv_out
        if layout == "bhld":
            b, h, l, d = pk.shape
            pk_flat = pk.transpose(1, 2).contiguous().view(b, l, h * d)
            pv_flat = pv.transpose(1, 2).contiguous().view(b, l, h * d)
            pk_out = k_ad(pk_flat).view(b, l, h, d).transpose(1, 2).contiguous()
            pv_out = v_ad(pv_flat).view(b, l, h, d).transpose(1, 2).contiguous()
            return pk_out, pv_out
        raise ValueError(f"Unsupported text-KV layout: {layout!r}")

    def set_active(self, active: bool) -> None:
        name = self.config.adapter_name if active else None
        for mod in self.wrapped.values():
            mod.active_adapter = name
        for ad in self.kv_adapters.values():
            ad.active_adapter = name

    def trainable_parameters(self) -> dict[str, nn.Parameter]:
        name = self.config.adapter_name
        params: dict[str, nn.Parameter] = {}
        for mod_name in sorted(self.wrapped.keys()):
            mod = self.wrapped[mod_name]
            params[f"{mod_name}.lora_a.{name}"] = mod.lora_a[name]
            params[f"{mod_name}.lora_b.{name}"] = mod.lora_b[name]
        for kv_name in sorted(self.kv_adapters.keys()):
            ad = self.kv_adapters[kv_name]
            params[f"{kv_name}.lora_a.{name}"] = ad.lora_a[name]
            params[f"{kv_name}.lora_b.{name}"] = ad.lora_b[name]
        return params

    def state_dict_trainable(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.trainable_parameters().items()}

    def load_state_dict_trainable(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        strict: bool = True,
    ) -> None:
        params = self.trainable_parameters()
        missing = sorted(set(params.keys()) - set(state_dict.keys()))
        unexpected = sorted(set(state_dict.keys()) - set(params.keys()))
        if strict and (missing or unexpected):
            raise KeyError(f"Corrector state mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")
        with torch.no_grad():
            for key, param in params.items():
                if key in state_dict:
                    param.copy_(state_dict[key].to(device=param.device, dtype=param.dtype))
