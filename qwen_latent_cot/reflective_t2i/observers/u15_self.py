"""Single-model Self-Observer backed by SenseNova-U1.5-8B-MoT's frozen Qwen3-8B UND + NEOVision."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Sequence

from PIL import Image
import torch

from ..core.contracts import ObserverBackend
from ..generators.u15 import U15Adapter


def _autocast(device: torch.device, dtype: torch.dtype):
    if device.type == "cpu" or dtype == torch.float32:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


class U15SelfObserver(ObserverBackend):
    """Reuses a resident `U15Adapter`'s frozen Qwen3-8B UND + NEOVision for zero-overhead self-reflection.

    Supports single-image structured auditing (`query_image`), two-image pairwise Keep-Best
    (`query_images`), and text-only queries (`query_text`), using official `neo1_0` ChatML
    formatting and optional Qwen3 non-thinking prefix (`<think>\\n\\n</think>\\n\\n`).
    """

    def __init__(self, adapter: U15Adapter, *, disable_thinking: bool = True) -> None:
        self.adapter = adapter
        self.model = adapter.model
        self.tokenizer = adapter.tokenizer
        self.device = adapter.device
        self.dtype = adapter._model_dtype
        self.disable_thinking = bool(disable_thinking)

    @torch.no_grad()
    def query_images(
        self,
        images: Sequence[Image.Image],
        prompt: str,
        *,
        system_prompt: str | None = None,
        max_new_tokens: int = 192,
        temperature: float = 0.0,
    ) -> str:
        self.adapter.ensure_und_on_device()
        if self.adapter.corrector is not None:
            self.adapter.corrector.set_active(False)

        img_start = "<img>"
        img_end = "</img>"
        img_ctx = "<IMG_CONTEXT>"
        self.model.img_context_token_id = int(self.tokenizer.convert_tokens_to_ids(img_ctx))
        self.model.img_start_token_id = int(self.tokenizer.convert_tokens_to_ids(img_start))

        get_conv_template = self.adapter._mods.get("get_conv_template")
        load_image_native = self.adapter._mods.get("load_image_native")
        if get_conv_template is None:
            raise RuntimeError("get_conv_template unavailable in U15Adapter")

        pil_imgs = [im.convert("RGB") for im in images]
        pixel_values: torch.Tensor | None = None
        grid_hw: torch.Tensor | None = None
        if pil_imgs:
            if load_image_native is None:
                raise RuntimeError("load_image_native unavailable in U15Adapter")
            pvs: list[torch.Tensor] = []
            ghws: list[torch.Tensor] = []
            max_pix = min(1024 * 1024, (2048 * 2048) // max(1, len(pil_imgs)))
            for pil_im in pil_imgs:
                pv, ghw = load_image_native(
                    pil_im,
                    patch_size=self.adapter.patch_size,
                    downsample_ratio=self.adapter.downsample_ratio,
                    min_pixels=65536,
                    max_pixels=max_pix,
                    upscale=False,
                )
                pvs.append(pv.to(device=self.device, dtype=self.dtype))
                ghws.append(ghw.to(device=self.device))
            pixel_values = torch.cat(pvs, dim=0)
            grid_hw = torch.cat(ghws, dim=0)

        if len(pil_imgs) == 2:
            question = f"Image A:<image>\nImage B:<image>\n{prompt}"
        elif len(pil_imgs) == 1:
            question = f"<image>\n{prompt}" if "<image>" not in prompt else str(prompt)
        elif len(pil_imgs) > 2:
            prefix = "".join(f"Image-{i + 1}:<image>\n" for i in range(len(pil_imgs)))
            question = f"{prefix}{prompt}"
        else:
            question = str(prompt)

        template = get_conv_template(getattr(self.model, "template", "neo1_0"))
        template.system_message = str(system_prompt).strip() if system_prompt else ""
        template.append_message(template.roles[0], question)
        template.append_message(template.roles[1], None)
        query = template.get_prompt()
        if self.disable_thinking:
            query = query + "<think>\n\n</think>\n\n"

        if grid_hw is not None:
            ds2 = self.adapter.downsample_ratio ** 2
            for i in range(int(grid_hw.shape[0])):
                n_tok = int(round(float(grid_hw[i, 0].item() * grid_hw[i, 1].item()) * ds2))
                image_tokens = img_start + (img_ctx * n_tok) + img_end
                query = query.replace("<image>", image_tokens, 1)

        model_inputs = self.tokenizer(query, return_tensors="pt")
        input_ids = model_inputs["input_ids"].to(self.device)
        attention_mask = model_inputs["attention_mask"].to(self.device)
        eos_token_id = int(self.tokenizer.convert_tokens_to_ids(template.sep.strip()))

        gen_kwargs: dict = {
            "max_new_tokens": int(max_new_tokens),
            "do_sample": float(temperature) > 0.0,
            "eos_token_id": eos_token_id,
            "pad_token_id": eos_token_id,
        }
        if float(temperature) > 0.0:
            gen_kwargs["temperature"] = float(temperature)

        with _autocast(self.device, self.dtype):
            gen_out = self.model.generate(
                pixel_values=pixel_values,
                input_ids=input_ids,
                grid_hw=grid_hw,
                attention_mask=attention_mask,
                **gen_kwargs,
            )
        response = self.tokenizer.batch_decode(gen_out, skip_special_tokens=True)[0]
        sep = template.sep.strip()
        if sep and sep in response:
            response = response.split(sep)[0]
        return response.strip()

    @torch.no_grad()
    def query_image(
        self,
        image: Image.Image,
        prompt: str,
        *,
        system_prompt: str | None = None,
        max_new_tokens: int = 192,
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
        max_new_tokens: int = 192,
        temperature: float = 0.0,
    ) -> str:
        return self.query_images(
            [],
            prompt,
            system_prompt=system_prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
