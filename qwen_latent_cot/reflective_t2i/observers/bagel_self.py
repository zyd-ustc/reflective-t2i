"""Single-model Self-Observer backed by BAGEL-7B-MoT's frozen UND expert (Qwen2.5-7B + SigLIP)."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Sequence

from PIL import Image
import torch

from ..core.contracts import ObserverBackend
from ..generators.bagel import BagelAdapter


def _autocast(device: torch.device, dtype: torch.dtype):
    if device.type == "cpu" or dtype == torch.float32:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


class BagelSelfObserver(ObserverBackend):
    """Reuses a resident `BagelAdapter`'s frozen UND + SigLIP branches for zero-overhead self-reflection.

    Supports both single-image structured visual auditing (`query_image`) and two-image pairwise
    Keep-Best judgment (`query_images`), with deterministic greedy decoding at `temperature=0.0`
    and zero additional model weights or HBM duplication.
    """

    def __init__(self, adapter: BagelAdapter) -> None:
        self.adapter = adapter
        self.model = adapter.model
        self.tokenizer = adapter.tokenizer
        self.new_token_ids = adapter.new_token_ids
        self.device = adapter.device
        self.dtype = adapter._model_dtype

    @staticmethod
    def _to_device(payload: dict, device: torch.device) -> dict:
        return {
            k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in payload.items()
        }

    def _prefill_text(self, cache, kv_lens: list[int], ropes: list[int], text: str):
        gen_in, kv_lens, ropes = self.model.prepare_prompts(
            curr_kvlens=kv_lens,
            curr_rope=ropes,
            prompts=[text],
            tokenizer=self.tokenizer,
            new_token_ids=self.new_token_ids,
        )
        gen_in = self._to_device(gen_in, self.device)
        with _autocast(self.device, self.dtype):
            cache = self.model.forward_cache_update_text(cache, **gen_in)
        return cache, kv_lens, ropes

    def _prefill_vit(self, cache, kv_lens: list[int], ropes: list[int], image: Image.Image):
        pil_fn = self.adapter._mods.get("pil_img2rgb")
        rgb = pil_fn(image) if pil_fn is not None else image.convert("RGB")
        if self.adapter.vit_transform is None:
            raise RuntimeError("BagelAdapter.vit_transform is required for BagelSelfObserver")
        gen_in, kv_lens, ropes = self.model.prepare_vit_images(
            curr_kvlens=kv_lens,
            curr_rope=ropes,
            images=[rgb],
            transforms=self.adapter.vit_transform,
            new_token_ids=self.new_token_ids,
        )
        gen_in = self._to_device(gen_in, self.device)
        with _autocast(self.device, self.dtype):
            cache = self.model.forward_cache_update_vit(cache, **gen_in)
        return cache, kv_lens, ropes

    @staticmethod
    def _decode_generated(tokenizer, token_ids: torch.Tensor) -> str:
        text = tokenizer.decode(token_ids.tolist())
        if "<|im_end|>" in text:
            text = text.split("<|im_end|>")[0]
        if "<|im_start|>" in text:
            text = text.split("<|im_start|>")[-1]
        return text.strip()

    @torch.no_grad()
    def query_images(
        self,
        images: Sequence[Image.Image],
        prompt: str,
        *,
        system_prompt: str | None = None,
        max_new_tokens: int = 384,
        temperature: float = 0.0,
    ) -> str:
        self.adapter.ensure_vit_on_device()
        if self.adapter.corrector is not None:
            self.adapter.corrector.set_active(False)

        naive_cache_cls = self.adapter._mods.get("NaiveCache")
        if naive_cache_cls is None:
            raise RuntimeError("NaiveCache class unavailable in BagelAdapter")
        num_layers = int(self.model.config.llm_config.num_hidden_layers)
        cache = naive_cache_cls(num_layers)
        kv_lens = [0]
        ropes = [0]

        # Match official Bagel.chat() turn structure for both single-image and multi-image queries:
        # prefill ALL ViT image(s) first, then fold `system_prompt` and image ordering labels into
        # the single post-image user text turn. Sending text turns ("Image A:", system prompt, etc.)
        # before ViT tokens puts BAGEL-UND out-of-distribution (that slot is reserved for
        # VLM_THINK_SYSTEM_PROMPT) and degrades pairwise/JSON accuracy.
        pil_imgs = [im.convert("RGB") for im in images]
        for pil_img in pil_imgs:
            cache, kv_lens, ropes = self._prefill_vit(cache, kv_lens, ropes, pil_img)

        prompt_parts: list[str] = []
        if system_prompt:
            prompt_parts.append(str(system_prompt).strip())
        if len(pil_imgs) == 2:
            prompt_parts.append("Image A is the first image shown above. Image B is the second image shown above.")
        elif len(pil_imgs) > 2:
            prompt_parts.append(
                f"The {len(pil_imgs)} images shown above are Image 1 through Image {len(pil_imgs)} in order."
            )
        prompt_parts.append(str(prompt))
        full_prompt = "\n\n".join(part for part in prompt_parts if part)
        cache, kv_lens, ropes = self._prefill_text(cache, kv_lens, ropes, full_prompt)

        start_in = self.model.prepare_start_tokens(kv_lens, ropes, self.new_token_ids)
        start_in = self._to_device(start_in, self.device)
        do_sample = float(temperature) > 0.0
        eff_temp = float(temperature) if do_sample else 1.0
        with _autocast(self.device, self.dtype):
            out_ids = self.model.generate_text(
                past_key_values=cache,
                max_length=int(max_new_tokens),
                do_sample=do_sample,
                temperature=eff_temp,
                end_token_id=int(self.new_token_ids["eos_token_id"]),
                **start_in,
            )
        return self._decode_generated(self.tokenizer, out_ids[:, 0])

    @torch.no_grad()
    def query_image(
        self,
        image: Image.Image,
        prompt: str,
        *,
        system_prompt: str | None = None,
        max_new_tokens: int = 384,
        temperature: float = 0.0,
    ) -> str:
        return self.query_images(
            [image],
            prompt,
            system_prompt=system_prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )

    @torch.no_grad()
    def query_text(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        max_new_tokens: int = 384,
        temperature: float = 0.0,
    ) -> str:
        return self.query_images(
            [],
            prompt,
            system_prompt=system_prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
