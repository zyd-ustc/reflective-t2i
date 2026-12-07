"""Observer backends (vLLM OpenAI HTTP, local HF Transformers, BAGEL & SenseNova-U1.5 Self-Observers)."""

from .bagel_self import BagelSelfObserver
from .hf_vlm import LocalHFObserver
from .u15_self import U15SelfObserver
from .vllm_client import OpenAIVLMObserver

__all__ = ["BagelSelfObserver", "LocalHFObserver", "OpenAIVLMObserver", "U15SelfObserver"]
