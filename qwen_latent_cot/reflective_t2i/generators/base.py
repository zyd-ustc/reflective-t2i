"""Abstract GeneratorAdapter with shared Euler flow sampling, lookahead preview, and forward-hook NFE tracking."""

from __future__ import annotations

from abc import ABC, abstractmethod
import contextlib
import functools
from typing import Any, Iterator, Sequence

from PIL import Image
import torch

from ..core.contracts import (
    ConditionBundle,
    ConditionMode,
    LatentState,
    StateCorrector,
    track_adapter_nfe,
)
from ..core.noise_geometry import LinearFlowGeometry


def segment_progress_grid(grid: Sequence[float], start: float, end: float) -> list[float]:
    s, e = float(start), float(end)
    if e < s:
        raise ValueError(f"Expected start ({s}) <= end ({e})")
    return [s] + [float(p) for p in grid if s + 1e-6 < float(p) < e - 1e-6] + [e]


def preview_progress_subgrid(grid: Sequence[float], start: float, steps: int = 4) -> list[float]:
    k = max(1, int(steps))
    tail = segment_progress_grid(grid, start, 1.0)
    if len(tail) < 3:
        return [float(start) + (1.0 - float(start)) * i / k for i in range(k + 1)]
    eff_k = min(k, len(tail) - 1)
    indices = sorted({round(i * (len(tail) - 1) / eff_k) for i in range(eff_k + 1)})
    return [float(tail[i]) for i in indices]


def _wrap_forward_counter(fn):
    if getattr(fn, "_nfe_wrapped", False):
        return fn

    @functools.wraps(fn)
    def _wrapped(self, *args, **kwargs):
        depth = int(getattr(self, "_nfe_call_depth", 0))
        if depth == 0:
            use_corr = bool(kwargs.get("use_corrector", False))
            self._record_backbone_forward(use_corrector=use_corr)
        self._nfe_call_depth = depth + 1
        try:
            return fn(self, *args, **kwargs)
        finally:
            self._nfe_call_depth = depth

    _wrapped._nfe_wrapped = True  # type: ignore[attr-defined]
    return _wrapped


class GeneratorAdapter(ABC):
    """Unified adapter contract for any frozen flow-matching T2I generator."""

    corrector: StateCorrector | None = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        for method_name in ("predict_clean", "predict_v_clean"):
            if method_name in cls.__dict__:
                raw_fn = cls.__dict__[method_name]
                if callable(raw_fn) and not getattr(raw_fn, "__isabstractmethod__", False):
                    setattr(cls, method_name, _wrap_forward_counter(raw_fn))

    def _record_backbone_forward(self, *, use_corrector: bool, count: int = 1) -> None:
        stack: list[dict[str, int]] | None = getattr(self, "_nfe_stack", None)
        if not stack:
            return
        n = int(count)
        bucket = "corrector" if use_corrector else "base"
        for tracker in stack:
            tracker["total"] += n
            tracker[bucket] += n

    @contextlib.contextmanager
    def track_nfe(self) -> Iterator[dict[str, int]]:
        """Track exact backbone forwards (counting conditional and unconditional CFG calls separately)."""
        stack: list[dict[str, int]] | None = getattr(self, "_nfe_stack", None)
        if stack is None:
            stack = []
            self._nfe_stack = stack
        tracker = {"total": 0, "base": 0, "corrector": 0}
        stack.append(tracker)
        try:
            yield tracker
        finally:
            stack.pop()

    @property
    @abstractmethod
    def geometry(self) -> LinearFlowGeometry:
        """Exact linear flow path & parameterization for this generator."""

    @property
    @abstractmethod
    def device(self) -> torch.device:
        """Primary execution device."""

    @abstractmethod
    def progress_grid(self) -> list[float]:
        """Monotonically increasing native sampling progress nodes in [0.0, 1.0]."""

    @abstractmethod
    def sample_initial_noise(self, *, seed: int, batch_size: int = 1) -> torch.Tensor:
        """Sample initial noise tensor z_0 at p=0 matching this generator's native shape/scale."""

    @abstractmethod
    def encode_prompt(self, text: str | None) -> ConditionBundle:
        """Encode native T2I text prompt (or unconditional empty prompt when text is None)."""

    @staticmethod
    def _collate_condition_bundles(
        bundles: Sequence[ConditionBundle],
        *,
        mode: str | None = None,
    ) -> ConditionBundle:
        if not bundles:
            raise ValueError("Expected at least one ConditionBundle to collate")
        if len(bundles) == 1:
            b0 = bundles[0]
            return ConditionBundle(raw_text=b0.raw_text, payload=b0.payload, mode=mode or b0.mode)
        first = bundles[0].payload
        if isinstance(first, list):
            payload: Any = [item for b in bundles for item in b.payload]
        elif isinstance(first, tuple) and all(isinstance(t, torch.Tensor) for t in first):
            payload = tuple(torch.cat([b.payload[k] for b in bundles], dim=0) for k in range(len(first)))
        elif isinstance(first, torch.Tensor):
            payload = torch.cat([b.payload for b in bundles], dim=0)
        else:
            payload = [b.payload for b in bundles]
        return ConditionBundle(
            raw_text=" | ".join("" if b.raw_text is None else str(b.raw_text) for b in bundles),
            payload=payload,
            mode=mode or bundles[0].mode,
        )

    def encode_prompts_batch(self, texts: Sequence[str | None]) -> ConditionBundle:
        """Encode a batch of prompts into one collated ConditionBundle (subclasses override for single-forward speed)."""
        items = list(texts)
        if not items:
            raise ValueError("encode_prompts_batch requires at least one prompt")
        if len(items) == 1:
            return self.encode_prompt(items[0])
        return self._collate_condition_bundles([self.encode_prompt(t) for t in items])

    @staticmethod
    def select_condition_bundle(
        primary: ConditionBundle,
        fallback: ConditionBundle,
        use_fallback: Sequence[bool],
    ) -> ConditionBundle:
        """Per-sample merge of `primary` and `fallback` bundles for mixed-dropout micro-batches."""
        flags = [bool(f) for f in use_fallback]
        if not flags:
            return primary
        if not any(flags):
            return primary
        if all(flags):
            bsz = len(flags)
            fb_p = fallback.payload
            if isinstance(fb_p, list) and len(fb_p) == 1 and bsz > 1:
                return ConditionBundle(raw_text=fallback.raw_text, payload=[fb_p[0]] * bsz, mode=fallback.mode)
            if isinstance(fb_p, tuple) and all(isinstance(t, torch.Tensor) for t in fb_p):
                out_t = tuple(t.expand(bsz, *t.shape[1:]) if t.shape[0] == 1 else t for t in fb_p)
                return ConditionBundle(raw_text=fallback.raw_text, payload=out_t, mode=fallback.mode)
            if isinstance(fb_p, torch.Tensor) and fb_p.shape[0] == 1 and bsz > 1:
                return ConditionBundle(
                    raw_text=fallback.raw_text,
                    payload=fb_p.expand(bsz, *fb_p.shape[1:]),
                    mode=fallback.mode,
                )
            return fallback

        bsz = len(flags)
        p_pay = primary.payload
        f_pay = fallback.payload
        if isinstance(p_pay, list) and isinstance(f_pay, list):
            merged_list = [
                (f_pay[i] if len(f_pay) == bsz else f_pay[0]) if flags[i] else (p_pay[i] if len(p_pay) == bsz else p_pay[0])
                for i in range(bsz)
            ]
            return ConditionBundle(raw_text=primary.raw_text, payload=merged_list, mode=primary.mode)
        if isinstance(p_pay, tuple) and isinstance(f_pay, tuple) and all(isinstance(t, torch.Tensor) for t in p_pay):
            merged_tuple = []
            for pt, ft in zip(p_pay, f_pay):
                pt_b = pt.expand(bsz, *pt.shape[1:]) if pt.shape[0] == 1 else pt
                ft_b = ft.expand(bsz, *ft.shape[1:]) if ft.shape[0] == 1 else ft
                m = torch.tensor(flags, device=pt_b.device, dtype=torch.bool).view(bsz, *([1] * (pt_b.ndim - 1)))
                merged_tuple.append(torch.where(m, ft_b.to(device=pt_b.device, dtype=pt_b.dtype), pt_b))
            return ConditionBundle(raw_text=primary.raw_text, payload=tuple(merged_tuple), mode=primary.mode)
        if isinstance(p_pay, torch.Tensor) and isinstance(f_pay, torch.Tensor):
            pt_b = p_pay.expand(bsz, *p_pay.shape[1:]) if p_pay.shape[0] == 1 else p_pay
            ft_b = f_pay.expand(bsz, *f_pay.shape[1:]) if f_pay.shape[0] == 1 else f_pay
            m = torch.tensor(flags, device=pt_b.device, dtype=torch.bool).view(bsz, *([1] * (pt_b.ndim - 1)))
            return ConditionBundle(
                raw_text=primary.raw_text,
                payload=torch.where(m, ft_b.to(device=pt_b.device, dtype=pt_b.dtype), pt_b),
                mode=primary.mode,
            )
        merged_generic = [
            (f_pay[i] if isinstance(f_pay, list) and len(f_pay) == bsz else f_pay)
            if flags[i]
            else (p_pay[i] if isinstance(p_pay, list) and len(p_pay) == bsz else p_pay)
            for i in range(bsz)
        ]
        return ConditionBundle(raw_text=primary.raw_text, payload=merged_generic, mode=primary.mode)

    @abstractmethod
    def encode_clean(self, rgb_minus1_1: torch.Tensor) -> torch.Tensor:
        """Encode RGB image tensor in [-1, 1] into the generator's clean flow space (pixel or VAE latent)."""

    @abstractmethod
    def decode_preview(self, clean_tensor: torch.Tensor) -> Image.Image:
        """Decode a clean tensor in flow space into a displayable RGB PIL image."""

    @abstractmethod
    def predict_clean(
        self,
        z: torch.Tensor,
        p: float | torch.Tensor,
        cond: ConditionBundle,
        *,
        use_corrector: bool = False,
    ) -> torch.Tensor:
        """Predict clean data/latent x_0 from noisy state z at progress p."""

    def predict_v_clean(
        self,
        z: torch.Tensor,
        p: float | torch.Tensor,
        cond: ConditionBundle,
        *,
        use_corrector: bool = False,
    ) -> torch.Tensor:
        """Predict flow velocity v_to_clean = dz_p / dp = x_0 - eps_scaled at progress p."""
        x_clean = self.predict_clean(z, p, cond, use_corrector=use_corrector)
        return self.geometry.from_clean_to_v_clean(z, p, x_clean)

    def encode_edit_condition(
        self,
        *,
        feedback: str,
        original_prompt: str | None = None,
        target_rewrite: str | None = None,
        condition_mode: ConditionMode = "native_prompt_plus_feedback",
    ) -> ConditionBundle:
        """Build feedback conditioning according to ``condition_mode``."""
        fb = " ".join(str(feedback or "").split()).strip()
        if not fb:
            return self.encode_prompt(None)
        scene = " ".join(str(target_rewrite or original_prompt or "").split()).strip()
        if condition_mode == "feedback_only" or not scene:
            text = f"Edit request: {fb}"
        elif condition_mode == "native_prompt_plus_feedback":
            text = f"Prompt: {scene}\nEdit request: {fb}"
        else:
            raise ValueError(f"Unsupported condition_mode: {condition_mode}")
        bundle = self.encode_prompt(text)
        bundle.mode = condition_mode
        return bundle

    def encode_edit_conditions_batch(
        self,
        *,
        feedbacks: Sequence[str],
        original_prompts: Sequence[str | None] | None = None,
        target_rewrites: Sequence[str | None] | None = None,
        condition_mode: ConditionMode = "native_prompt_plus_feedback",
    ) -> ConditionBundle:
        """Batched feedback conditioning encoder matching `encode_edit_condition` semantics."""
        n = len(feedbacks)
        if n == 0:
            raise ValueError("encode_edit_conditions_batch requires at least one item")
        origs = list(original_prompts) if original_prompts is not None else [None] * n
        rews = list(target_rewrites) if target_rewrites is not None else [None] * n
        texts: list[str | None] = []
        for fb_raw, orig_raw, rew_raw in zip(feedbacks, origs, rews):
            fb = " ".join(str(fb_raw or "").split()).strip()
            if not fb:
                texts.append(None)
                continue
            scene = " ".join(str(rew_raw or orig_raw or "").split()).strip()
            if condition_mode == "feedback_only" or not scene:
                texts.append(f"Edit request: {fb}")
            elif condition_mode == "native_prompt_plus_feedback":
                texts.append(f"Prompt: {scene}\nEdit request: {fb}")
            else:
                raise ValueError(f"Unsupported condition_mode: {condition_mode}")
        bundle = self.encode_prompts_batch(texts)
        bundle.mode = condition_mode
        return bundle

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
        """Compute native CFG-guided velocity directly via predict_v_clean (no 1/(1-p) t_eps clamp)."""
        zf = z.float()
        v_pos = self.predict_v_clean(z, p, cond, use_corrector=False).float()
        lo, hi = float(cfg_interval[0]), float(cfg_interval[1])
        if uncond is None or float(cfg_scale) <= 1.0 + 1e-6 or not (lo <= p <= hi):
            x_pos = zf + (1.0 - float(p)) * v_pos
            return x_pos, v_pos
        v_neg = self.predict_v_clean(z, p, uncond, use_corrector=False).float()
        v_cfg = v_neg + float(cfg_scale) * (v_pos - v_neg)
        x_guided = zf + (1.0 - float(p)) * v_cfg
        return x_guided, v_cfg

    def _preview_nodes(
        self,
        start_p: float,
        steps: int,
        cfg_interval: tuple[float, float],
    ) -> list[float]:
        """Build lookahead/draft nodes respecting `cfg_interval[1]` without CFG overshoot.

        When `start_p < cfg_interval[1]`, places the last intermediate node just past
        `cfg_interval[1]` (`min(0.92, hi + 0.01)`) so CFG-guided Euler hops never overshoot
        beyond the model's native CFG cutoff (e.g. `hi=0.60` for BAGEL -> `[0.24, 0.425, 0.61, 1.0]`;
        `hi=0.80` for Z-Image/SD3.5/U1.5 -> `[0.24, 0.525, 0.81, 1.0]`), while keeping the final
        hop strictly unguided (exact 5 NFEs for `steps=3`).
        """
        k = max(1, int(steps))
        p_s = float(start_p)
        hi = float(cfg_interval[1])
        if k == 1:
            return [p_s, 1.0]
        if k == 2:
            if hi > p_s + 0.04:
                mid = min(0.92, hi + 0.01)
            else:
                mid = min(0.92, 0.5 * (p_s + 1.0))
            return [p_s, mid, 1.0] if mid > p_s + 1e-3 else [p_s, 1.0]
        if k == 3:
            if hi > p_s + 0.08:
                mid2 = min(0.92, hi + 0.01)
                mid1 = 0.5 * (p_s + mid2)
            else:
                mid2 = min(0.92, p_s + (2.0 / 3.0) * (1.0 - p_s))
                mid1 = p_s + (1.0 / 3.0) * (1.0 - p_s)
            if mid2 > mid1 + 1e-3 and mid1 > p_s + 1e-3:
                return [p_s, mid1, mid2, 1.0]
        return preview_progress_subgrid(self.progress_grid(), p_s, steps=k)

    @torch.no_grad()
    def sample_until(
        self,
        z_init: torch.Tensor,
        target_p: float,
        cond: ConditionBundle,
        uncond: ConditionBundle | None,
        cfg_scale: float,
        *,
        start_p: float = 0.0,
        cfg_interval: tuple[float, float] = (0.0, 0.80),
        return_clean_at_end: bool = True,
    ) -> tuple[LatentState, torch.Tensor | None]:
        """Integrate frozen native flow from ``start_p`` to ``target_p``."""
        times = segment_progress_grid(self.progress_grid(), start_p, target_p)
        z = z_init.detach().float().clone()
        for left, right in zip(times[:-1], times[1:]):
            _, v = self._native_guided_clean_and_v(z, left, cond, uncond, cfg_scale, cfg_interval)
            z = z + (right - left) * v
        cached_clean = (
            self.predict_clean(z, target_p, cond, use_corrector=False)
            if return_clean_at_end
            else None
        )
        return LatentState(tensor=z, progress=float(target_p)), cached_clean

    @torch.no_grad()
    def lookahead_preview(
        self,
        state: LatentState,
        cond: ConditionBundle,
        uncond: ConditionBundle | None,
        cfg_scale: float,
        *,
        steps: int = 3,
        cfg_interval: tuple[float, float] = (0.0, 0.80),
    ) -> Image.Image:
        """Multi-step Euler lookahead preview on a detached copy without mutating ``state``."""
        sub = self._preview_nodes(state.progress, steps, cfg_interval)
        z = state.tensor.detach().float().clone()
        for left, right in zip(sub[:-1], sub[1:]):
            _, v = self._native_guided_clean_and_v(z, left, cond, uncond, cfg_scale, cfg_interval)
            z = z + (right - left) * v
        return self.decode_preview(z)

    @torch.no_grad()
    def lookahead_preview_with_cache(
        self,
        state: LatentState,
        cond: ConditionBundle,
        uncond: ConditionBundle | None,
        cfg_scale: float,
        *,
        steps: int = 3,
        cfg_interval: tuple[float, float] = (0.0, 0.80),
    ) -> tuple[Image.Image, LatentState, torch.Tensor]:
        """Compute lookahead preview while reusing the exact p0 native evaluation.

        Returns `(preview_img, next_native_state, cached_clean_p0)` so untriggered prompts
        skip re-evaluating `p0` on `continue_native` (-2 DiT NFEs) and triggered prompts
        receive `cached_clean_p0` at 0 extra NFE.
        """
        p0 = float(state.progress)
        z0 = state.tensor.detach().float()
        x_guided0, v0 = self._native_guided_clean_and_v(z0, p0, cond, uncond, cfg_scale, cfg_interval)

        tail_grid = segment_progress_grid(self.progress_grid(), p0, 1.0)
        if len(tail_grid) >= 2:
            p_next_native = float(tail_grid[1])
            z_next_native = z0 + (p_next_native - p0) * v0
            next_native_state = LatentState(
                tensor=z_next_native, progress=p_next_native, valid_mask=state.valid_mask, meta=dict(state.meta)
            )
        else:
            next_native_state = state.detach_clone()

        sub = self._preview_nodes(p0, steps, cfg_interval)
        z_prev = z0 + (sub[1] - sub[0]) * v0
        for left, right in zip(sub[1:-1], sub[2:]):
            _, v = self._native_guided_clean_and_v(z_prev, left, cond, uncond, cfg_scale, cfg_interval)
            z_prev = z_prev + (right - left) * v
        return self.decode_preview(z_prev), next_native_state, x_guided0

    @torch.no_grad()
    def continue_native(
        self,
        state: LatentState,
        cond: ConditionBundle,
        uncond: ConditionBundle | None,
        cfg_scale: float,
        *,
        cfg_interval: tuple[float, float] = (0.0, 0.80),
    ) -> torch.Tensor:
        """Hand state back to frozen native generator to finish sampling to p=1.0."""
        final, _ = self.sample_until(
            state.tensor,
            1.0,
            cond,
            uncond,
            cfg_scale,
            start_p=state.progress,
            cfg_interval=cfg_interval,
            return_clean_at_end=False,
        )
        return final.tensor
