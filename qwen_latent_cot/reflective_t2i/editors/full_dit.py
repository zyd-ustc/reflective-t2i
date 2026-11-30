"""Full-DiT StateCorrector (frozen native base + full-parameter fine-tuned corrector)."""

from __future__ import annotations

import torch
from torch import nn

from ..core.contracts import StateCorrector


def _is_fsdp(module: nn.Module) -> bool:
    try:
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

        return isinstance(module, FSDP)
    except Exception:
        return False


class FullDiTCorrector(StateCorrector):
    """Full-parameter DiT corrector following correction-training's frozen-base + corr_net split.

    - Training (``base_module=None``): directly trains ``module`` (raw or FSDP-sharded) with
      zero duplicate base-weight memory overhead.
    - Inference (``base_module=<frozen native DiT>``): switches cleanly between ``base_module``
      (``active=False``) and fine-tuned ``module`` (``active=True``) for bit-identical native
      prefix/tail sampling and full-rank mid-window correction.
    """

    def __init__(
        self,
        module: nn.Module,
        *,
        base_module: nn.Module | None = None,
        save_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.module = module
        self.base_module = base_module
        self.save_dtype = save_dtype
        self._active = False
        if self.base_module is not None:
            self.base_module.eval().requires_grad_(False)

    @property
    def active_module(self) -> nn.Module:
        if self._active or self.base_module is None:
            return self.module
        return self.base_module

    def set_active(self, active: bool) -> None:
        self._active = bool(active)

    def trainable_parameters(self) -> dict[str, nn.Parameter]:
        return {n: p for n, p in self.module.named_parameters() if p.requires_grad}

    def state_dict_trainable(self) -> dict[str, torch.Tensor]:
        if _is_fsdp(self.module):
            from torch.distributed.fsdp import (
                FullStateDictConfig,
                FullyShardedDataParallel as FSDP,
                StateDictType,
            )

            cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
            with FSDP.state_dict_type(self.module, StateDictType.FULL_STATE_DICT, cfg):
                sd = self.module.state_dict()
            return {
                k.replace("_fsdp_wrapped_module.", "").replace("_checkpoint_wrapped_module.", ""): v.detach().to(
                    device="cpu", dtype=self.save_dtype
                )
                for k, v in sd.items()
            }
        return {
            k.replace("_fsdp_wrapped_module.", "").replace("_checkpoint_wrapped_module.", ""): v.detach().to(
                device="cpu", dtype=self.save_dtype
            ).clone()
            for k, v in self.module.state_dict().items()
        }

    def load_state_dict_trainable(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        strict: bool = True,
    ) -> None:
        cleaned = {
            k.replace("_fsdp_wrapped_module.", "").replace("_checkpoint_wrapped_module.", ""): v
            for k, v in state_dict.items()
        }
        missing, unexpected = self.module.load_state_dict(cleaned, strict=strict)
        if strict and (missing or unexpected):
            raise KeyError(f"FullDiT state mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")
