"""Core protocols, dataclasses, and abstract interfaces for reflective_t2i_v1."""

from __future__ import annotations

from abc import ABC, abstractmethod
import contextlib
from dataclasses import dataclass, field
from typing import Any, Iterator, Literal, Sequence

from PIL import Image
import torch


PredictionType = Literal["clean_x", "v_to_clean", "v_to_noise"]
ReflectionOutcome = Literal["satisfied", "edit", "gated_noop"]
EditAction = Literal["none", "add", "remove", "attr", "move", "other"]
AnchorMode = Literal["conditional_native", "empty_native"]
ConditionMode = Literal["feedback_only", "native_prompt_plus_feedback"]
KeepBestMode = Literal["none", "r2_only", "r1_and_r2"]


@dataclass
class LatentState:
    """Generator-agnostic intermediate state along normalized progress p in [0, 1]."""

    tensor: torch.Tensor
    progress: float
    valid_mask: torch.Tensor | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def detach_clone(self) -> "LatentState":
        return LatentState(
            tensor=self.tensor.detach().clone(),
            progress=float(self.progress),
            valid_mask=None if self.valid_mask is None else self.valid_mask.detach().clone(),
            meta=dict(self.meta),
        )


@dataclass
class ConditionBundle:
    """Opaque generator-specific text/multimodal conditioning handle."""

    raw_text: str | None
    payload: Any
    mode: str = "native"
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class ReflectionDecision:
    """Structured output of the decoupled Observer + ReflectionPolicy."""

    outcome: ReflectionOutcome
    action: EditAction = "none"
    instruction: str = ""
    target_rewrite: str = ""
    confidence: float = 1.0
    gated_by: str | None = None
    gated_instruction: str | None = None
    observed_summary: str = ""
    recheck_response: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class PairwiseJudgeDecision:
    """Zero-train pairwise comparison outcome between previous (A) and candidate (B) images."""

    winner: Literal["A", "B"]
    reason: str = ""
    rolled_back: bool = False
    round_idx: int = 1
    raw: str = ""


@dataclass
class TransitionResult:
    """Output of Window-Bounded Flow Bridge state correction."""

    state: LatentState
    clean_target_est: torch.Tensor | None = None
    clean_source_est: torch.Tensor | None = None
    eps_anchor: torch.Tensor | None = None
    telemetry: dict[str, Any] = field(default_factory=dict)


@dataclass
class PipelineResult:
    """Full end-to-end reflective T2I inference trace."""

    image: Image.Image
    final_tensor: torch.Tensor
    preview_images: list[Image.Image] = field(default_factory=list)
    decisions: list[ReflectionDecision] = field(default_factory=list)
    transitions: list[TransitionResult] = field(default_factory=list)
    arm: str = "C_reflective"
    telemetry: dict[str, Any] = field(default_factory=dict)


class ObserverBackend(ABC):
    """Decoupled external VLM backend for image observation and structured reflection."""

    @abstractmethod
    def query_image(
        self,
        image: Image.Image,
        prompt: str,
        *,
        system_prompt: str | None = None,
        max_new_tokens: int = 384,
        temperature: float = 0.0,
    ) -> str:
        """Run deterministic VLM inference on a single image + prompt."""

    def query_images(
        self,
        images: Sequence[Image.Image],
        prompt: str,
        *,
        system_prompt: str | None = None,
        max_new_tokens: int = 384,
        temperature: float = 0.0,
    ) -> str:
        """Optional multi-image VLM query (required for zero-train pairwise Keep-Best)."""
        if len(images) == 1:
            return self.query_image(
                images[0],
                prompt,
                system_prompt=system_prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )
        raise NotImplementedError("Multi-image query is not implemented for this ObserverBackend")

    def query_text(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        max_new_tokens: int = 384,
        temperature: float = 0.0,
    ) -> str:
        """Optional text-only query (defaults to NotImplementedError if unused)."""
        raise NotImplementedError("Text-only query is not implemented for this ObserverBackend")


class StateCorrector(ABC):
    """Lightweight model-specific state corrector attached to a frozen GeneratorAdapter."""

    @abstractmethod
    def set_active(self, active: bool) -> None:
        """Toggle corrector weights on/off without mutating frozen base weights."""

    @abstractmethod
    def trainable_parameters(self) -> dict[str, torch.nn.Parameter]:
        """Canonical name -> Parameter mapping for optimizer and checkpointing."""

    @abstractmethod
    def state_dict_trainable(self) -> dict[str, torch.Tensor]:
        """Minimal serializable checkpoint containing only corrector parameters."""

    @abstractmethod
    def load_state_dict_trainable(self, state_dict: dict[str, torch.Tensor], *, strict: bool = True) -> None:
        """Restore corrector parameters into an already-attached generator."""


@contextlib.contextmanager
def track_adapter_nfe(adapter: Any) -> Iterator[dict[str, int]]:
    """Context manager capturing exact backbone forward counts (`total`, `base`, `corrector`)."""
    if hasattr(adapter, "track_nfe"):
        with adapter.track_nfe() as counts:
            yield counts
        return
    counts = {"total": 0, "base": 0, "corrector": 0}
    yield counts
