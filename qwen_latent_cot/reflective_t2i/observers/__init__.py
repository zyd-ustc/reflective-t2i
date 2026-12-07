"""Observer backends (vLLM OpenAI HTTP, local HF Transformers, and BAGEL single-model Self-Observer)."""

from .bagel_self import BagelSelfObserver
from .hf_vlm import LocalHFObserver
from .vllm_client import OpenAIVLMObserver

__all__ = ["BagelSelfObserver", "LocalHFObserver", "OpenAIVLMObserver"]
