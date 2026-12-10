"""Comprehensive unit tests for Reflective T2I (canonical v4.1 configuration)."""

from __future__ import annotations

import json
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace

from PIL import Image
import pytest
import torch
from torch import nn

from qwen_latent_cot.reflective_t2i.core import (
    ConditionBundle,
    IsochronicTransitionV2,
    LatentState,
    LinearFlowGeometry,
    ObserverBackend,
    PipelineConfig,
    ReflectionDecision,
    ReflectionPolicy,
    ReflectionPolicyConfig,
    ReflectiveT2IPipeline,
    TransitionConfig,
    compile_concise_imperative,
)
from qwen_latent_cot.reflective_t2i.editors import (
    LatentLoRAConfig,
    LatentLoRACorrector,
    SwitchableLoRALinear,
    TokenMaskContext,
    resolve_layer_indices,
)
from qwen_latent_cot.reflective_t2i.generators.bagel import BagelAdapter, BagelConfig, sdpa_varlen_func
from qwen_latent_cot.reflective_t2i.generators.base import GeneratorAdapter
from qwen_latent_cot.reflective_t2i.generators.diffusers.sd35 import SD35Adapter, SD35Config
from qwen_latent_cot.reflective_t2i.observers.bagel_self import BagelSelfObserver
from qwen_latent_cot.reflective_t2i.training import (
    LossConfig,
    PreencodedEditPairDataset,
    ReflectiveCorrectionLoss,
    ReflectiveEditPairDataset,
    RolloutConfig,
    build_training_batch_step,
)
from qwen_latent_cot.reflective_t2i.training.dataset import load_shared_fov_pair
from qwen_latent_cot.reflective_t2i.training.train import TrainConfig, train_corrector, training_step


# ---------------------------------------------------------------------------
# Shared lightweight test doubles
# ---------------------------------------------------------------------------


class _DummySingleStreamBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.to_out = nn.ModuleList([nn.Linear(dim, dim)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.1 * self.to_out[0](self.to_q(x) + self.to_k(x) + self.to_v(x))


class _DummyS3DiT(nn.Module):
    def __init__(self, dim: int = 16, n_layers: int = 6):
        super().__init__()
        self.noise_refiner = nn.ModuleList([_DummySingleStreamBlock(dim)])
        self.context_refiner = nn.ModuleList([_DummySingleStreamBlock(dim)])
        self.layers = nn.ModuleList([_DummySingleStreamBlock(dim) for _ in range(n_layers)])

    def forward(self, x_img: torch.Tensor, x_txt: torch.Tensor, mask_ctx: TokenMaskContext):
        x_img = self.noise_refiner[0](x_img)
        x_txt = self.context_refiner[0](x_txt)
        unified = torch.cat([x_img, x_txt], dim=1)
        bsz, total_len, _ = unified.shape
        img_len = x_img.shape[1]
        mask = torch.zeros((bsz, total_len, 1), dtype=torch.bool, device=unified.device)
        mask[:, :img_len, 0] = True
        with mask_ctx.apply(mask):
            for layer in self.layers:
                unified = layer(unified)
        return unified[:, :img_len], unified[:, img_len:]


class _DummySD3Block(nn.Module):
    def __init__(self, dim: int = 8):
        super().__init__()
        attn_mod = nn.Module()
        attn_mod.to_q = nn.Linear(dim, dim)
        attn_mod.to_k = nn.Linear(dim, dim)
        attn_mod.to_v = nn.Linear(dim, dim)
        attn_mod.to_out = nn.ModuleList([nn.Linear(dim, dim)])
        attn_mod.add_q_proj = nn.Linear(dim, dim)
        attn_mod.add_k_proj = nn.Linear(dim, dim)
        attn_mod.add_v_proj = nn.Linear(dim, dim)
        attn_mod.to_add_out = nn.Linear(dim, dim)
        self.attn = attn_mod

        ff_img = nn.Module()
        ff0 = nn.Module()
        ff0.proj = nn.Linear(dim, dim)
        ff_img.net = nn.ModuleList([ff0, nn.Identity(), nn.Linear(dim, dim)])
        self.ff = ff_img

        ff_ctx = nn.Module()
        ff_ctx.net = nn.ModuleList([nn.Linear(dim, dim)])
        self.ff_context = ff_ctx


class _DummySD3Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(in_channels=4)
        self.transformer_blocks = nn.ModuleList([_DummySD3Block(8) for _ in range(6)])

    def forward(self, hidden_states, timestep, encoder_hidden_states, pooled_projections, return_dict=False):
        return (torch.zeros_like(hidden_states),)


class _ScriptedObserver(ObserverBackend):
    def __init__(self, responses: list[str], multi_responses: list[str] | None = None):
        self.responses = list(responses)
        self.multi_responses = list(multi_responses or [])
        self.calls = 0
        self.multi_calls = 0
        self.seen_prompts: list[str] = []

    def query_image(self, image, prompt, *, system_prompt=None, max_new_tokens=384, temperature=0.0) -> str:
        self.seen_prompts.append(prompt)
        resp = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        return resp

    def query_images(self, images, prompt, *, system_prompt=None, max_new_tokens=384, temperature=0.0) -> str:
        resp = (
            self.multi_responses[min(self.multi_calls, len(self.multi_responses) - 1)]
            if self.multi_responses
            else '{"winner":"B","reason":"better"}'
        )
        self.multi_calls += 1
        return resp


class _StubFlowGenerator(GeneratorAdapter):
    def __init__(self):
        self._geom = LinearFlowGeometry(prediction_type="v_to_clean", noise_scale=1.0, t_eps=0.05)
        self._device = torch.device("cpu")
        self.layers = nn.ModuleList([_DummySingleStreamBlock(16)])
        self.corrector = LatentLoRACorrector(
            self.layers,
            LatentLoRAConfig(
                rank=4,
                layer_scope="all",
                block_prefix="0",
                include_prefixes=("0.",),
                target_suffixes=("to_q", "to_k", "to_v", "to_out.0"),
            ),
            num_blocks=1,
        )

    @property
    def geometry(self) -> LinearFlowGeometry:
        return self._geom

    @property
    def device(self) -> torch.device:
        return self._device

    def progress_grid(self) -> list[float]:
        return [i / 20.0 for i in range(21)]

    def sample_initial_noise(self, *, seed: int, batch_size: int = 1) -> torch.Tensor:
        g = torch.Generator().manual_seed(seed)
        return self._geom.sample_noise((batch_size, 4, 2, 2), device=self._device, generator=g)

    def encode_prompt(self, text: str | None) -> ConditionBundle:
        bias = 0.0 if text is None else (sum(ord(c) for c in text) % 17) / 17.0
        return ConditionBundle(raw_text=text, payload=torch.tensor(bias, dtype=torch.float32))

    def encode_clean(self, rgb_minus1_1: torch.Tensor) -> torch.Tensor:
        if rgb_minus1_1.shape[1] >= 4:
            return rgb_minus1_1[:, :4, :2, :2]
        return rgb_minus1_1.mean(dim=1, keepdim=True).repeat(1, 4, 1, 1)[:, :, :2, :2]

    def decode_preview(self, clean_tensor: torch.Tensor) -> Image.Image:
        return Image.new("RGB", (16, 16), (120, 120, 120))

    def predict_clean(self, z, p, cond, *, use_corrector=False) -> torch.Tensor:
        self.corrector.set_active(bool(use_corrector))
        bsz = z.shape[0]
        flat = z.float().reshape(bsz, 1, 16) + float(cond.payload) * 0.1
        out = self.layers[0](flat).reshape_as(z)
        self.corrector.set_active(False)
        return self._geom.to_clean(z, p, out)


# ---------------------------------------------------------------------------
# 1. Linear Flow Geometry & Rewind / Trust-Region Invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pred_type", ["clean_x", "v_to_clean", "v_to_noise"])
@pytest.mark.parametrize("noise_scale", [1.0, 2.0])
def test_linear_flow_geometry_exact_roundtrips(pred_type, noise_scale):
    geom = LinearFlowGeometry(prediction_type=pred_type, noise_scale=noise_scale, t_eps=0.05)
    g = torch.Generator().manual_seed(7)
    x = torch.randn((2, 4, 8, 8), generator=g)
    eps = geom.sample_noise(tuple(x.shape), device=x.device, generator=g)
    p = 0.24
    z = geom.interpolate(x, eps, p)

    if pred_type == "clean_x":
        native_pred = x
    elif pred_type == "v_to_clean":
        native_pred = x - eps
    else:
        native_pred = eps - x

    x_rec = geom.to_clean(z, p, native_pred)
    eps_rec = geom.to_eps(z, p, native_pred)
    v_clean = geom.to_v_clean(z, p, native_pred)
    v_from_clean = geom.from_clean_to_v_clean(z, p, x_rec)

    assert torch.allclose(x_rec, x, atol=1e-5)
    assert torch.allclose(eps_rec, eps, atol=1e-5)
    assert torch.allclose(v_clean, x - eps, atol=1e-5)
    assert torch.allclose(v_from_clean, v_clean, atol=1e-5)
    assert torch.allclose(geom.compose_state(x_rec, eps_rec, p, eta=0.0), z, atol=1e-5)


@pytest.mark.parametrize("noise_scale", [1.0, 2.0])
def test_manifold_preserving_rewind_preserves_marginal_noise_scale(noise_scale):
    geom = LinearFlowGeometry(prediction_type="v_to_clean", noise_scale=noise_scale)
    g = torch.Generator().manual_seed(17)
    x = torch.randn((32, 4, 8, 8), generator=g)
    eps = geom.sample_noise(tuple(x.shape), device=x.device, generator=g)
    z_p0 = geom.interpolate(x, eps, 0.24)
    z_rew = geom.manifold_preserving_rewind(z_p0, 0.24, 0.06, generator=torch.Generator().manual_seed(29))
    residual_noise = (z_rew - 0.06 * x) / (1.0 - 0.06)
    assert abs(float(residual_noise.std().item()) - noise_scale) < 0.05

    with pytest.raises(ValueError):
        geom.manifold_preserving_rewind(z_p0, 0.24, 0.30)


def test_trust_region_clip_enforces_rms_bound():
    ref = torch.ones((2, 4, 8, 8))
    delta = torch.full((2, 4, 8, 8), 5.0)
    clipped = LinearFlowGeometry.trust_region_clip(delta, ref, rho=1.3)
    rms = clipped.square().mean(dim=(1, 2, 3)).sqrt()
    assert torch.allclose(rms, torch.full((2,), 1.3), atol=1e-5)


# ---------------------------------------------------------------------------
# 2. Decontaminated LoRA Isolation (S3-DiT Token-Mask & SD3.5 Dual-Stream)
# ---------------------------------------------------------------------------


def test_single_stream_token_masked_lora_zero_init_text_isolation_and_shape_guard():
    torch.manual_seed(0)
    model = _DummyS3DiT(dim=16, n_layers=6)
    x_img = torch.randn(2, 5, 16)
    x_txt = torch.randn(2, 4, 16)
    mask_ctx = TokenMaskContext()

    with torch.no_grad():
        base_img, base_txt = model(x_img, x_txt, mask_ctx)

    cfg = LatentLoRAConfig(
        rank=4,
        alpha=8.0,
        use_rslora=True,
        layer_scope="no_tail2",
        block_prefix="layers",
        include_prefixes=("layers.",),
        exclude_substrings=("context_refiner",),
        target_suffixes=("to_q", "to_k", "to_v", "to_out.0"),
        masked_prefixes=("layers.",),
    )
    corrector = LatentLoRACorrector(model, cfg, num_blocks=6, token_mask_ctx=mask_ctx)
    assert resolve_layer_indices(6, "no_tail2") == {0, 1, 2, 3}
    assert resolve_layer_indices(30, "no_tail2") == set(range(28))
    assert resolve_layer_indices(38, "no_tail2") == set(range(36))
    assert all(not n.startswith(("layers.4.", "layers.5.")) for n in corrector.wrapped)
    assert all(mod.scalings["corrector"] == pytest.approx(8.0 / 2.0) for mod in corrector.wrapped.values())

    # Zero-init parity
    corrector.set_active(True)
    with torch.no_grad():
        z_img, z_txt = model(x_img, x_txt, mask_ctx)
    assert torch.equal(z_img, base_img)
    assert torch.equal(z_txt, base_txt)

    # Non-zero LoRA alters image tokens only; text tokens & text-loss gradients stay strictly zero
    with torch.no_grad():
        for name, p in corrector.trainable_parameters().items():
            if ".lora_b." in name:
                p.fill_(0.25)

    out_img, out_txt = model(x_img, x_txt, mask_ctx)
    assert not torch.allclose(out_img, base_img)
    assert torch.equal(out_txt, base_txt)
    out_txt.square().mean().backward()
    for p in corrector.trainable_parameters().values():
        assert p.grad is None or float(p.grad.abs().max().item()) == 0.0

    # Round-trip trainable checkpoint
    sd = corrector.state_dict_trainable()
    with torch.no_grad():
        for p in corrector.trainable_parameters().values():
            p.zero_()
    corrector.load_state_dict_trainable(sd, strict=True)
    out_img_reloaded, _ = model(x_img, x_txt, mask_ctx)
    assert torch.allclose(out_img_reloaded, out_img, atol=1e-6)

    # Shape guard refuses silent unmasked bypass on 2-D tensors
    ctx = TokenMaskContext()
    lin = SwitchableLoRALinear(nn.Linear(8, 8), token_mask_ctx=ctx)
    lin.add_adapter("corr", rank=2)
    lin.active_adapter = "corr"
    with ctx.apply(torch.ones(1, 5, 1, dtype=torch.bool)):
        with pytest.raises(RuntimeError, match="TokenMaskContext"):
            _ = lin(torch.randn(1, 8))


def test_sd35_adapter_isolation_clip_t5_routing_f32_timestep_and_ema(tmp_path):
    recorded = {}

    class _DummyPipe:
        vae_scale_factor = 8

        def __init__(self):
            self.transformer = _DummySD3Transformer()
            self.vae = nn.Conv2d(3, 4, 1)
            self.vae.config = SimpleNamespace(shift_factor=0.0, scaling_factor=1.0)
            self.scheduler = SimpleNamespace(
                config=SimpleNamespace(num_train_timesteps=1000),
                sigmas=torch.linspace(1.0, 0.0, 5),
                set_timesteps=lambda n, device=None: None,
            )

        def encode_prompt(self, prompt, prompt_2, prompt_3, **kwargs):
            recorded["clip"] = prompt
            recorded["t5"] = prompt_3
            return torch.zeros(1, 4, 8), None, torch.zeros(1, 8), None

    adapter = SD35Adapter(
        _DummyPipe(),
        SD35Config(
            width=64,
            height=64,
            lora_rank=4,
            lora_alpha=2.0,
            layer_scope="no_tail2",
            include_ff=True,
            include_text_kv=True,
            include_adaln=False,
        ),
    )
    wrapped = adapter.corrector.wrapped
    # 4 active blocks * (4 image attn + 2 image ff + 2 text kv) = 32 modules
    assert len(wrapped) == 32
    assert all(not n.startswith(("transformer_blocks.4.", "transformer_blocks.5.")) for n in wrapped)
    assert any("add_k_proj" in n for n in wrapped)
    assert all("add_q_proj" not in n and "to_add_out" not in n and "ff_context" not in n for n in wrapped)
    assert all(mod.scalings["corrector"] == pytest.approx(1.0) for mod in wrapped.values())

    adapter.encode_edit_condition(
        feedback="Remove 1 hotdog so that it contains 5 instead of 6",
        original_prompt="Five hotdogs on a plate",
        target_rewrite="A photo of five hotdogs on a plate",
        condition_mode="native_prompt_plus_feedback",
    )
    assert recorded["clip"] == "A photo of five hotdogs on a plate"
    assert "Prompt: A photo of five hotdogs on a plate" in recorded["t5"]
    assert "Remove 1 hotdog" in recorded["t5"]

    # Timestep stays float32 under bf16 model_dtype
    seen_ts = {}
    orig_fwd = adapter.transformer.forward

    def _capture_fwd(hidden_states, timestep, encoder_hidden_states, pooled_projections, return_dict=False):
        seen_ts["dtype"] = timestep.dtype
        seen_ts["val"] = float(timestep[0].item())
        return orig_fwd(hidden_states, timestep, encoder_hidden_states, pooled_projections, return_dict=return_dict)

    adapter.transformer.forward = _capture_fwd  # type: ignore[method-assign]
    adapter._model_dtype = torch.bfloat16
    cond = adapter.encode_prompt("test")
    _ = adapter.predict_v_clean(torch.zeros(1, 4, 8, 8), 0.1234, cond, use_corrector=False)
    assert seen_ts["dtype"] == torch.float32
    assert seen_ts["val"] == pytest.approx((1.0 - 0.1234) * 1000.0, abs=1e-3)

    # EMA shadow checkpoint saves cleanly and diverges from raw after optimization
    gen = _StubFlowGenerator()
    sample = {
        "uid": "ema_1",
        "source_rgb": torch.zeros(3, 4, 4),
        "target_rgb": torch.ones(3, 4, 4),
        "valid": torch.ones(1, 4, 4),
        "edit_instruction": "Add 1 red apple.",
        "original_prompt": "One red apple.",
        "target_caption": "Two red apples.",
        "short_target_prompt": "Two red apples.",
        "semantic_task": "count",
    }
    train_corrector(
        gen,
        [sample, sample, sample, sample],
        TrainConfig(lr=1e-2, warmup_steps=0, ema_decay=0.9, micro_batch_size=1, grad_accum=1, save_every=2, log_every=10),
        output_dir=tmp_path,
        max_steps=2,
    )
    ckpt = tmp_path / "step_000002"
    assert (ckpt / "corrector.pt").exists()
    assert (ckpt / "corrector_ema.pt").exists()
    raw_sd = torch.load(ckpt / "corrector.pt", map_location="cpu", weights_only=True)
    ema_sd = torch.load(ckpt / "corrector_ema.pt", map_location="cpu", weights_only=True)
    assert set(raw_sd.keys()) == set(ema_sd.keys())
    assert any(not torch.allclose(raw_sd[k], ema_sd[k]) for k in raw_sd)


# ---------------------------------------------------------------------------
# 3. Early-Window [0.06, 0.16] Flow Bridge, Rollout & Delta-Weighted Vel MSE
# ---------------------------------------------------------------------------


def test_window_bridge_exact_endpoints_background_identity_and_reanchor():
    gen = _StubFlowGenerator()
    source = torch.zeros((2, 4, 2, 2))
    target = source.clone()
    target[:, :, 0, 0] = 2.0  # Localized edit; remaining spatial cells unchanged (T == S)
    edit_cond = gen.encode_prompt("Edit request: add object")
    null_cond = gen.encode_prompt(None)

    # 1. Exact linear bridge invariants on canonical v4.1 window [0.06, 0.16]
    cfg = RolloutConfig(
        read_progress=0.24,
        fixed_start_progress=0.06,
        train_max_progress=0.16,
        tau_margin=0.015,
        bridge_start_prob=0.0,
        rollout_prob=0.0,
        edit_prompt_dropout=0.0,
    )
    batch = build_training_batch_step(gen, source, target, edit_cond, null_cond, cfg, rng=random.Random(7), per_sample_batch=False)
    b_stop = gen.geometry.interpolate(target, batch.eps, 0.16)
    reconstructed_end = batch.state + (batch.stop_progress - batch.progress) * batch.v_target
    assert torch.allclose(reconstructed_end, b_stop, atol=1e-5)
    assert torch.allclose(batch.v_target[:, :, 1, 1], source[:, :, 1, 1] - batch.eps[:, :, 1, 1], atol=1e-5)

    # 2. No blind spot near p_stop: bridge_mid covers (p_stop - tau_margin, p_stop)
    taus = [
        build_training_batch_step(gen, source[:1], target[:1], edit_cond, null_cond, cfg, rng=random.Random(s)).progress
        for s in range(60)
    ]
    assert any(t > 0.146 for t in taus)

    # 3. Delta-weighted velocity MSE: zero on exact velocity, higher gradient on edited cell
    loss_fn = ReflectiveCorrectionLoss(LossConfig(delta_weight_lambda=1.5, delta_weight_max=3.0))
    perfect_v = batch.v_target.clone().requires_grad_(True)
    loss_zero, _ = loss_fn(perfect_v, batch.v_target, target_clean=batch.clean_target, source_clean=source)
    assert float(loss_zero.item()) == pytest.approx(0.0, abs=1e-5)

    blurred_v = (batch.v_target * 0.5).detach().requires_grad_(True)
    loss_blur, _ = loss_fn(blurred_v, batch.v_target, target_clean=batch.clean_target, source_clean=source)
    assert torch.isfinite(loss_blur)
    loss_blur.backward()
    assert torch.isfinite(blurred_v.grad).all()
    assert blurred_v.grad[:, :, 0, 0].abs().mean() > blurred_v.grad[:, :, 1, 1].abs().mean()

    # 4. Multi-step rollout re-anchor lands strictly on b_{0.16} with exact rem/span cancellation
    cfg_rollout = RolloutConfig(
        read_progress=0.24,
        fixed_start_progress=0.06,
        train_max_progress=0.16,
        tau_margin=0.015,
        rollout_prob=1.0,
        rollout_warmup_steps=0,
        rollout_max_steps=3,
        edit_prompt_dropout=0.0,
    )
    batch_rollout = build_training_batch_step(
        gen, source[:1], target[:1], edit_cond, null_cond, cfg_rollout, step=10, rng=random.Random(11)
    )
    assert batch_rollout.stats["branch"] == "rollout_reanchor"
    b_stop_rollout = gen.geometry.interpolate(target[:1], batch_rollout.eps, 0.16)
    assert torch.allclose(
        batch_rollout.state + (batch_rollout.stop_progress - batch_rollout.progress) * batch_rollout.v_target,
        b_stop_rollout,
        atol=1e-5,
    )
    assert batch_rollout.vel_loss_scale == pytest.approx((0.16 - batch_rollout.progress) / (0.16 - 0.06), abs=1e-6)


# ---------------------------------------------------------------------------
# 4. ReflectionPolicy: Strict Schema, <=16w Stateful R2 & Conservative Keep-Best
# ---------------------------------------------------------------------------


def test_reflection_policy_gating_strict_schema_stateful_r2_and_conservative_keep_best():
    from qwen_latent_cot.reflective_t2i.core.reflection_policy import (
        COMPACT_AUDIT_TEMPLATE,
        STATEFUL_HISTORY_BLOCK,
    )

    assert '"issue"' in COMPACT_AUDIT_TEMPLATE
    assert '"verdict_conf"' in COMPACT_AUDIT_TEMPLATE
    assert "NEVER output image-prompt match ratio" in COMPACT_AUDIT_TEMPLATE
    assert "WHICH object and WHERE" in COMPACT_AUDIT_TEMPLATE
    assert "<= 16 words" in STATEFUL_HISTORY_BLOCK
    assert "neutrally" in STATEFUL_HISTORY_BLOCK

    img = Image.new("RGB", (16, 16), (128, 128, 128))
    policy = ReflectionPolicy(ReflectionPolicyConfig(confidence_threshold=0.75, compact_schema=True, max_new_tokens=192))

    # High-confidence edit passes in 1 VLM call
    obs_edit = _ScriptedObserver(
        [
            "<think>checking</think>\n```json\n"
            + json.dumps(
                {
                    "counts": {"bee": 1},
                    "issue": "Only 1 bee visible instead of 2",
                    "match": False,
                    "action": "add",
                    "instruction": "Add 1 bee on the open grass on the right.",
                    "rewrite": "Two bees on grass",
                    "conf": 0.92,
                }
            )
            + "\n```"
        ]
    )
    dec = policy.reflect(obs_edit, img, "a photo of two bees")
    assert dec.outcome == "edit"
    assert dec.action == "add"
    assert obs_edit.calls == 1

    # Low confidence -> gated_noop
    obs_low = _ScriptedObserver([json.dumps({"match": False, "action": "attr", "instruction": "Recolor cup blue", "conf": 0.4})])
    dec_low = policy.reflect(obs_low, img, "a blue cup")
    assert dec_low.outcome == "gated_noop" and dec_low.gated_by == "low_confidence"

    # Strict schema validation rejects malformed fields
    malformed = [
        ({"action": "none", "instruction": "", "conf": 0.95}, "invalid_match"),
        ({"match": "false", "action": "add", "instruction": "Add a dog", "conf": 0.95}, "invalid_match"),
        ({"match": False, "action": "teleport", "instruction": "Move dog", "conf": 0.95}, "invalid_action"),
        ({"match": False, "action": "add", "instruction": "Add a dog", "conf": 1.25}, "invalid_confidence"),
        ({"match": False, "action": "add", "instruction": "   ", "conf": 0.95}, "missing_instruction"),
        ({"match": False, "action": "none", "instruction": "Add a dog", "conf": 0.95}, "contradictory_action"),
    ]
    for payload, expected_gate in malformed:
        d = policy.reflect(_ScriptedObserver([json.dumps(payload)]), img, "a photo of a dog")
        assert d.outcome == "gated_noop" and d.gated_by == expected_gate

    # Compatibility with new/legacy confidence keys (`verdict_conf`, `audit_conf`, `confidence`, `conf`, numeric string)
    # and action synonyms (`recolor`, `replace`, `delete`, `reposition`, `insert`, `swap`)
    compat_cases = [
        ({"match": False, "action": "recolor", "instruction": "Recolor the cup red", "verdict_conf": 0.95}, "attr", 0.95),
        ({"match": False, "action": "delete", "instruction": "Remove the extra apple", "audit_conf": 0.91}, "remove", 0.91),
        ({"match": False, "action": "reposition", "instruction": "Move the dog left", "confidence": "0.88"}, "move", 0.88),
        ({"match": False, "action": "insert", "instruction": "Add one vase on the table", "conf": 0.90}, "add", 0.90),
    ]
    for payload, exp_action, exp_conf in compat_cases:
        d = policy.reflect(_ScriptedObserver([json.dumps(payload)]), img, "test prompt")
        assert d.outcome == "edit"
        assert d.action == exp_action
        assert d.confidence == pytest.approx(exp_conf)
        assert d.gated_by is None

    # Repair BPE double-brace typo right after nested `"counts":{...}},"` without breaking strict parse failures
    typo_raw = (
        '{"counts":{"pizza":2}},"issue":"extra slice lines","match":false,"action":"remove",'
        '"instruction":"Remove the extra cut lines on the left pizza","rewrite":"two pizzas","verdict_conf":0.95}'
    )
    d_typo = policy.reflect(_ScriptedObserver([typo_raw]), img, "two pizzas")
    assert d_typo.outcome == "edit" and d_typo.action == "remove" and d_typo.confidence == pytest.approx(0.95)

    # Conservative pairwise Keep-Best: parse failure MUST default to winner="A" (rolled_back=True)
    obs_bad_kb = _ScriptedObserver([], multi_responses=["unparseable garbage response"])
    j_fail = policy.choose_better(obs_bad_kb, img, img, "two bees", round_idx=2)
    assert j_fail.winner == "A"
    assert j_fail.rolled_back is True

    obs_b_kb = _ScriptedObserver([], multi_responses=['{"winner":"B","reason":"Image B has exact count"}'])
    j_ok = policy.choose_better(obs_b_kb, img, img, "two bees", round_idx=2)
    assert j_ok.winner == "B"
    assert j_ok.rolled_back is False


def test_compile_concise_imperative_uniform_trimming():
    compound = "Add 1 backpack on the left; keep everything else unchanged. Add 2 rabbits on the right."
    assert compile_concise_imperative(compound) == "Add 1 backpack on the left. Add 2 rabbits on the right."
    assert compile_concise_imperative("Change the red cup to blue; keep everything else unchanged.") == "Change the red cup to blue."
    assert compile_concise_imperative("Move Mr. Bear 1.5 cm right.") == "Move Mr. Bear 1.5 cm right."


# ---------------------------------------------------------------------------
# 5. End-to-End Pipeline (Arms A-E), NFE Accounting, 3-Step Preview & Keep-Best
# ---------------------------------------------------------------------------


def test_end_to_end_pipeline_all_five_arms_and_training_step():
    gen = _StubFlowGenerator()
    with torch.no_grad():
        for name, p in gen.corrector.trainable_parameters().items():
            if ".lora_b." in name:
                p.fill_(0.1)

    edit_resp = json.dumps(
        {
            "counts": {"apple": 1},
            "issue": "Only 1 apple",
            "match": False,
            "action": "add",
            "instruction": "Add 1 red apple on the right; keep everything else unchanged.",
            "rewrite": "a photo of two red apples",
            "conf": 0.95,
        }
    )
    pcfg = PipelineConfig(
        read_progress=0.24,
        stop_progress=0.16,
        lookahead_steps=3,
        max_corrections=1,
        keep_best_mode="none",
        transition=TransitionConfig(
            read_progress=0.24,
            rewind_progress=0.06,
            stop_progress=0.16,
            edit_cfg_scale=1.45,
            edit_cfg_mode="base_anchor",
            trust_region_rho=1.3,
        ),
    )

    res_a = ReflectiveT2IPipeline(gen, None, pcfg).run("a photo of two red apples", seed=42, arm="A_native")
    assert not res_a.telemetry["triggered"]

    # Arm B uses fresh seed even when rewrite == prompt
    res_b = ReflectiveT2IPipeline(gen, _ScriptedObserver([edit_resp]), pcfg).run(
        "a photo of two red apples", seed=42, arm="B_rewrite_resample"
    )
    assert res_b.telemetry["triggered"]
    assert not torch.allclose(res_a.final_tensor, res_b.final_tensor, atol=1e-4)

    # Arm C executes decoupled 0.24 -> 0.06 -> 0.16 -> 1.0 transition
    res_c = ReflectiveT2IPipeline(gen, _ScriptedObserver([edit_resp]), pcfg).run(
        "a photo of two red apples", seed=42, arm="C_reflective"
    )
    assert res_c.telemetry["triggered"]
    tr_tel = res_c.transitions[0].telemetry
    assert tr_tel["transition"] == "window_bridge"
    assert tr_tel["rewound"] is True
    assert tr_tel["start_progress"] == pytest.approx(0.06)
    assert tr_tel["output_progress"] == pytest.approx(0.16)

    # Arms D vs E diverge strictly by instruction
    res_d = ReflectiveT2IPipeline(gen, None, pcfg).run(
        "a photo of two red apples", seed=42, arm="D_oracle_feedback", oracle_instruction="Add 1 red apple."
    )
    res_e = ReflectiveT2IPipeline(gen, None, pcfg).run(
        "a photo of two red apples", seed=42, arm="E_shuffled_feedback", shuffled_instruction="Change sky to green."
    )
    assert not torch.allclose(res_d.final_tensor, res_e.final_tensor)

    # Training step updates ONLY LoRA params; frozen base stays untouched
    base_snapshot = {n: p.detach().clone() for n, p in gen.layers.named_parameters() if "lora_" not in n}
    sample = {
        "uid": "demo_1",
        "source_rgb": torch.zeros(3, 4, 4),
        "target_rgb": torch.ones(3, 4, 4),
        "valid": torch.ones(1, 4, 4),
        "edit_instruction": "Add 1 red apple.",
        "original_prompt": "One red apple.",
        "target_caption": "Two red apples.",
        "short_target_prompt": "Two red apples.",
        "semantic_task": "count",
    }
    loss_fn = ReflectiveCorrectionLoss(LossConfig())
    t_cfg_rollout = TrainConfig(rollout=RolloutConfig(rollout_prob=1.0, rollout_warmup_steps=0, edit_prompt_dropout=0.0))
    loss_rollout, metrics_rollout = training_step(gen, sample, loss_fn, t_cfg_rollout, step=10, rng=random.Random(1))
    assert metrics_rollout["rollout_used"] == 1
    assert torch.isfinite(loss_rollout)
    loss_rollout.backward()

    t_cfg_drop = TrainConfig(rollout=RolloutConfig(edit_prompt_dropout=1.0))
    _, metrics_drop = training_step(gen, sample, loss_fn, t_cfg_drop, step=10, rng=random.Random(2))
    assert metrics_drop["branch"] == "dropout_identity"
    assert metrics_drop["prompt_dropped"] == 1

    for n, p in gen.layers.named_parameters():
        if "lora_" not in n:
            assert p.grad is None
            assert torch.equal(p.detach(), base_snapshot[n])


def test_reuse_preview_step_nfe_accounting_and_base_anchor_direct_v():
    # Clean import check (no circular imports)
    subprocess.run([sys.executable, "-c", "import qwen_latent_cot.reflective_t2i.generators"], check=True)

    class _CountingStubGenerator(_StubFlowGenerator):
        def __init__(self):
            super().__init__()
            self.gt = {"total": 0, "base": 0, "corrector": 0}

        def reset_gt(self):
            self.gt = {"total": 0, "base": 0, "corrector": 0}

        def predict_clean(self, z, p, cond, *, use_corrector=False) -> torch.Tensor:
            self.gt["total"] += 1
            self.gt["corrector" if use_corrector else "base"] += 1
            return super().predict_clean(z, p, cond, use_corrector=use_corrector)

    gen = _CountingStubGenerator()
    with torch.no_grad():
        for name, p in gen.corrector.trainable_parameters().items():
            if ".lora_b." in name:
                p.fill_(0.1)

    sat = json.dumps({"counts": {"apple": 2}, "match": True, "action": "none", "instruction": "", "rewrite": "", "conf": 0.96})
    pcfg_no_reuse = PipelineConfig(reuse_preview_step=False)
    pcfg_reuse = PipelineConfig(reuse_preview_step=True)

    gen.reset_gt()
    res_old = ReflectiveT2IPipeline(gen, _ScriptedObserver([sat]), pcfg_no_reuse).run("two red apples", seed=11, arm="C_reflective")
    nfe_old = gen.gt["total"]

    gen.reset_gt()
    res_reuse = ReflectiveT2IPipeline(gen, _ScriptedObserver([sat]), pcfg_reuse).run("two red apples", seed=11, arm="C_reflective")
    nfe_reuse = gen.gt["total"]

    assert nfe_reuse == nfe_old - 2
    assert res_reuse.telemetry["nfe"]["total_nfe"] == nfe_reuse
    assert res_reuse.telemetry["nfe"]["corrector_nfe"] == 0
    assert (
        res_reuse.telemetry["nfe"]["prefix_nfe"]
        + res_reuse.telemetry["nfe"]["preview_nfe"]
        + res_reuse.telemetry["nfe"]["tail_nfe"]
        == nfe_reuse
    )
    assert torch.allclose(res_reuse.final_tensor, res_old.final_tensor, atol=1e-6)

    # Triggered R=2 exact hook accounting
    edit_json = json.dumps(
        {"counts": {"apple": 1}, "issue": "missing 1", "match": False, "action": "add", "instruction": "Add a second apple", "rewrite": "Two apples", "conf": 0.94}
    )
    gen.reset_gt()
    res_r2 = ReflectiveT2IPipeline(gen, _ScriptedObserver([edit_json, edit_json], ['{"winner":"B","reason":"ok"}']), pcfg_reuse).run(
        "two apples", seed=3, arm="C_reflective"
    )
    nfe_r2 = res_r2.telemetry["nfe"]
    assert nfe_r2["total_nfe"] == gen.gt["total"]
    assert nfe_r2["base_nfe"] == gen.gt["base"]
    assert nfe_r2["corrector_nfe"] == gen.gt["corrector"] > 0
    assert nfe_r2["prefix_nfe"] + nfe_r2["preview_nfe"] + nfe_r2["bridge_nfe"] + nfe_r2["tail_nfe"] == gen.gt["total"]

    # Direct predict_v_clean avoids t_eps distortion near p=0.98
    class _ExactVGen(_StubFlowGenerator):
        def predict_v_clean(self, z, p, cond, *, use_corrector=False):
            return torch.full_like(z, 2.0)

        def predict_clean(self, z, p, cond, *, use_corrector=False):
            return z.float() + (1.0 - float(p)) * torch.full_like(z, 2.0)

    ev_gen = _ExactVGen()
    x_g, v_g = ev_gen._native_guided_clean_and_v(
        torch.zeros(1, 4, 2, 2), 0.98, ev_gen.encode_prompt("a"), ev_gen.encode_prompt(None), 4.0, (0.0, 0.80)
    )
    assert torch.allclose(v_g, torch.full_like(v_g, 2.0), atol=1e-6)
    assert torch.allclose(x_g, torch.full_like(x_g, 0.04), atol=1e-6)


def test_3step_preview_stateful_r2_keep_best_and_early_cfg_frac():
    from scripts.bench_reflective64 import _build_pipeline_config, _inst_jaccard

    # 1. 3-step preview nodes respect cfg_interval[1] without CFG overshoot -> exact 5 NFEs
    gen = _StubFlowGenerator()
    nodes3 = gen._preview_nodes(0.24, 3, (0.0, 0.80))
    assert nodes3 == [pytest.approx(0.24), pytest.approx(0.525), pytest.approx(0.81), pytest.approx(1.0)]
    nodes3_bagel = gen._preview_nodes(0.24, 3, (0.0, 0.60))
    assert nodes3_bagel == [pytest.approx(0.24), pytest.approx(0.425), pytest.approx(0.61), pytest.approx(1.0)]
    nodes3_u15 = gen._preview_nodes(0.34, 3, (0.0, 0.80))
    assert nodes3_u15 == [pytest.approx(0.34), pytest.approx(0.575), pytest.approx(0.81), pytest.approx(1.0)]
    state_p0 = LatentState(tensor=torch.zeros(1, 4, 2, 2), progress=0.24)
    orig_cond = gen.encode_prompt("two apples")
    null_cond = gen.encode_prompt(None)
    with gen.track_nfe() as nfe3:
        _, _, _ = gen.lookahead_preview_with_cache(state_p0, orig_cond, null_cond, 4.0, steps=3, cfg_interval=(0.0, 0.80))
    assert nfe3["total"] == 5
    with gen.track_nfe() as nfe3_bagel:
        _, _, _ = gen.lookahead_preview_with_cache(state_p0, orig_cond, null_cond, 4.0, steps=3, cfg_interval=(0.0, 0.60))
    assert nfe3_bagel["total"] == 5

    # 2. Distinct R1/R2 tensors verify stateful R2 history & Keep-Best exact rollback
    class _DeltaGen(_StubFlowGenerator):
        def __init__(self):
            super().__init__()
            self._edit_calls = 0

        def predict_clean(self, z, p, cond, *, use_corrector=False):
            if use_corrector:
                self._edit_calls += 1
                return z.float() + 0.25 * float(self._edit_calls)
            return super().predict_clean(z, p, cond, use_corrector=False)

    r1_json = json.dumps(
        {
            "counts": {"apple": 1},
            "issue": "missing second apple",
            "match": False,
            "action": "add",
            "instruction": "Add one red apple to the right of the plate",
            "rewrite": "Two red apples on a plate",
            "conf": 0.95,
        }
    )
    r2_json = json.dumps(
        {
            "counts": {"apple": 2},
            "issue": "wrong color",
            "match": False,
            "action": "attr",
            "instruction": "Recolor the right apple to bright red",
            "rewrite": "Two red apples on a plate",
            "conf": 0.90,
        }
    )

    torch.manual_seed(123)
    dgen = _DeltaGen()
    obs_rb = _ScriptedObserver([r1_json, r2_json], ['{"winner":"A","reason":"R1 was cleaner"}'])
    pcfg_r2_kb = PipelineConfig(
        transition=TransitionConfig(read_progress=0.24, rewind_progress=0.06, stop_progress=0.16, edit_cfg_scale=1.0),
    )
    res_rb = ReflectiveT2IPipeline(dgen, obs_rb, pcfg_r2_kb).run("Two red apples on a plate", seed=11, arm="C_reflective")
    assert len(obs_rb.seen_prompts) == 2
    assert "Round-1 edit(s) already applied" not in obs_rb.seen_prompts[0]
    assert "Round-1 edit(s) already applied" in obs_rb.seen_prompts[1]
    assert "Add one red apple to the right of the plate" in obs_rb.seen_prompts[1]
    assert obs_rb.multi_calls == 1
    assert res_rb.telemetry["rolled_back_rounds"] == [2]

    torch.manual_seed(123)
    dgen_r1 = _DeltaGen()
    pcfg_r1 = PipelineConfig(
        max_corrections=1,
        keep_best_mode="none",
        transition=TransitionConfig(read_progress=0.24, rewind_progress=0.06, stop_progress=0.16, edit_cfg_scale=1.0),
    )
    res_r1 = ReflectiveT2IPipeline(dgen_r1, _ScriptedObserver([r1_json]), pcfg_r1).run("Two red apples on a plate", seed=11, arm="C_reflective")
    assert torch.allclose(res_rb.final_tensor, res_r1.final_tensor, atol=1e-5)

    # r1_and_r2 rollback restores exact A_native
    torch.manual_seed(123)
    res_nat = ReflectiveT2IPipeline(_DeltaGen(), None, pcfg_r1).run("Two red apples on a plate", seed=11, arm="A_native")
    torch.manual_seed(123)
    pcfg_kb1 = PipelineConfig(
        max_corrections=1,
        keep_best_mode="r1_and_r2",
        transition=TransitionConfig(read_progress=0.24, rewind_progress=0.06, stop_progress=0.16, edit_cfg_scale=1.0),
    )
    res_kb1 = ReflectiveT2IPipeline(_DeltaGen(), _ScriptedObserver([r1_json], ['{"winner":"A","reason":"native ok"}']), pcfg_kb1).run(
        "Two red apples on a plate", seed=11, arm="C_reflective"
    )
    assert res_kb1.telemetry["rolled_back_rounds"] == [1]
    assert torch.allclose(res_kb1.final_tensor, res_nat.final_tensor, atol=1e-5)

    # 3. edit_cfg_early_frac=0.6 reduces bridge NFE cleanly & wires through bench_reflective64
    edit_c = gen.encode_edit_condition(feedback="Add apple", original_prompt="One apple", target_rewrite="Two apples")
    out_full = IsochronicTransitionV2(TransitionConfig(edit_cfg_scale=1.45, edit_cfg_early_frac=1.0)).apply(
        gen, state_p0, edit_c, orig_cond, null_cond, generator=torch.Generator().manual_seed(3)
    )
    out_early = IsochronicTransitionV2(TransitionConfig(edit_cfg_scale=1.45, edit_cfg_early_frac=0.6)).apply(
        gen, state_p0, edit_c, orig_cond, null_cond, generator=torch.Generator().manual_seed(3)
    )
    assert out_early.telemetry["bridge_nfe"] < out_full.telemetry["bridge_nfe"]

    z_cfg = json.loads((Path(__file__).resolve().parents[1] / "configs/reflective_t2i/z_image.json").read_text())
    built = _build_pipeline_config(z_cfg, max_corrections=2, edit_cfg_early_frac=0.6)
    assert built.read_progress == pytest.approx(0.24)
    assert built.stop_progress == pytest.approx(0.16)
    assert built.transition.rewind_progress == pytest.approx(0.06)
    assert built.transition.edit_cfg_scale == pytest.approx(1.45)
    assert built.transition.edit_cfg_early_frac == pytest.approx(0.6)
    assert _inst_jaccard("Add red apple left", "Add red apple left") == pytest.approx(1.0)
    assert _inst_jaccard("Add red apple left", "Move dog right") == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 6. Canonical v4.1 Config Verification (Sole Config, Zero Dead Keys)
# ---------------------------------------------------------------------------


def test_canonical_v41_configs_are_sole_configs_with_zero_dead_keys():
    cfg_dir = Path(__file__).resolve().parents[1] / "configs" / "reflective_t2i"
    # Strictly only bagel.json, sd35.json, sensenova_u15.json, and z_image.json
    assert sorted(p.relative_to(cfg_dir).as_posix() for p in cfg_dir.rglob("*.json")) == [
        "bagel.json",
        "sd35.json",
        "sensenova_u15.json",
        "z_image.json",
    ]
    forbidden_keys = {
        "restart_progress",
        "restart_source",
        "draft_steps",
        "restart_target_std",
        "self_ref_calibration",
        "spatial_mask_blend",
        "bridge_cps_eta",
        "escalation_rewind_progress",
        "trust_region_local_rho",
        "max_rollout_steps",
        "lookahead_use_heun",
        "use_ref_latent_cond",
        "ref_latent_mode",
        "grad_l1_lambda",
        "bg_anchor_lambda",
        "identity_use_source_cond",
        "rewind_min_progress",
        "rewind_prob",
        "rewind_non_move_prob",
        "loss_mode",
    }
    expected_specs = {
        # (read, rew, stop, scope, alpha, ef, kv_rank, kv_alpha, max_steps, rollout_p, rollout_k, drop)
        "z_image.json": (0.24, 0.06, 0.16, "no_tail2", 32.0, 1.0, None, None, 5000, 0.20, 3, 0.10),
        "sd35.json": (0.24, 0.06, 0.16, "no_tail2", 32.0, 1.0, None, None, 5000, 0.20, 3, 0.10),
        "bagel.json": (0.30, 0.04, 0.16, "no_tail4", 32.0, 0.6, 64, 16.0, 7500, 0.30, 4, 0.15),
        "sensenova_u15.json": (0.34, 0.04, 0.16, "no_tail4", 24.0, 0.6, 32, 8.0, 7500, 0.30, 4, 0.15),
    }
    for fname, adapter_name in (
        ("z_image.json", "z_image_s3dit"),
        ("sd35.json", "diffusers_sd35"),
        ("bagel.json", "bagel_mot"),
        ("sensenova_u15.json", "sensenova_u15"),
    ):
        cfg = json.loads((cfg_dir / fname).read_text(encoding="utf-8"))
        all_keys = set(cfg["reflection"]) | set(cfg["corrector"]) | set(cfg["training"])
        assert not (all_keys & forbidden_keys), f"Dead keys in {fname}: {all_keys & forbidden_keys}"

        (
            exp_read,
            exp_rew,
            exp_stop,
            exp_scope,
            exp_alpha,
            exp_ef,
            exp_kv_r,
            exp_kv_a,
            exp_steps,
            exp_rp,
            exp_rk,
            exp_drop,
        ) = expected_specs[fname]
        assert cfg["protocol"] == "reflective_t2i_v1"
        assert cfg["generator"]["adapter"] == adapter_name
        assert cfg["observer"]["max_new_tokens"] == 192
        assert cfg["observer"]["disable_thinking"] is True

        rcfg = cfg["reflection"]
        assert rcfg["read_progress"] == pytest.approx(exp_read)
        assert rcfg["rewind_progress"] == pytest.approx(exp_rew)
        assert rcfg["stop_progress"] == pytest.approx(exp_stop)
        assert rcfg["lookahead_steps"] == 3
        assert rcfg["reuse_preview_step"] is True
        assert rcfg["use_rewrite_in_tail"] is True
        assert rcfg["stateful_r2"] is True
        assert rcfg["keep_best_mode"] == "r2_only"

        ccfg = cfg["corrector"]
        assert ccfg["mode"] == "lora"
        assert ccfg["rank"] == 96
        assert ccfg["alpha"] == pytest.approx(exp_alpha)
        assert ccfg["use_rslora"] is True
        assert ccfg["layer_scope"] == exp_scope
        assert ccfg["edit_cfg_scale"] == pytest.approx(1.45)
        assert ccfg["edit_cfg_mode"] == "base_anchor"
        assert ccfg["edit_cfg_early_frac"] == pytest.approx(exp_ef)
        assert ccfg["trust_region_rho"] == pytest.approx(1.3)
        assert ccfg["condition_mode"] == "native_prompt_plus_feedback"
        if exp_kv_r is not None:
            assert ccfg["enable_text_kv_adapter"] is True
            assert ccfg["text_kv_rank"] == exp_kv_r
            assert ccfg["text_kv_alpha"] == pytest.approx(exp_kv_a)

        tcfg = cfg["training"]
        assert tcfg["fixed_start_progress"] == pytest.approx(exp_rew)
        assert tcfg["tau_margin"] == pytest.approx(0.015)
        assert tcfg["micro_batch_size"] == 2
        assert tcfg["grad_accum"] == 2
        assert tcfg["global_batch"] == 256
        assert tcfg["max_steps"] == exp_steps
        assert tcfg["rollout_prob"] == pytest.approx(exp_rp)
        assert tcfg["rollout_max_steps"] == exp_rk
        assert tcfg["edit_prompt_dropout"] == pytest.approx(exp_drop)
        assert tcfg["rollout_warmup_steps"] == 600
        assert tcfg["rollout_use_native_grid"] is True
        assert tcfg["filter_style"] is True
        assert tcfg["filter_ambiguous"] is True
        assert tcfg["require_target_caption"] is True
        assert tcfg["short_target_prompt_prob"] == pytest.approx(0.5)
        assert tcfg["require_scene_in_cond"] is True
        assert tcfg["move_oversample"] == 2
        assert tcfg["count_remove_oversample"] == 3


# ---------------------------------------------------------------------------
# 7. Dataset Purity, Edge Padding, Pre-Encoded Fast Path & Micro-Batch Training
# ---------------------------------------------------------------------------


def test_dataset_geometry_split_isolation_filtering_and_short_prompt_mix(tmp_path):
    # Edge-replicated padding prevents black cliff bars on non-square images
    src_rect = tmp_path / "rect_src.png"
    tar_rect = tmp_path / "rect_tar.png"
    tar_sq = tmp_path / "sq_tar.png"
    Image.new("RGB", (32, 64), (200, 120, 80)).save(src_rect)
    Image.new("RGB", (32, 64), (200, 120, 80)).save(tar_rect)
    Image.new("RGB", (64, 64), (200, 120, 80)).save(tar_sq)

    s_t, _, valid = load_shared_fov_pair(src_rect, tar_rect, 64, 64)
    assert float(valid[:, :, 0].sum().item()) == 0.0
    assert float(s_t[0, 32, 0].item()) > 0.5
    with pytest.raises(ValueError, match="aspect ratio mismatch"):
        load_shared_fov_pair(src_rect, tar_sq, 64, 64)

    # prompt_family cross-split leakage guard
    leak_manifest = tmp_path / "leak.jsonl"
    leak_manifest.write_text(
        "\n".join(
            [
                json.dumps({"uid": "u1", "split": "train", "source_family": "sf1", "prompt_family": "pf_dup", "source_image": str(src_rect), "target_image": str(tar_rect), "edit_instruction": "Add bird."}),
                json.dumps({"uid": "u2", "split": "val", "source_family": "sf2", "prompt_family": "pf_dup", "source_image": str(src_rect), "target_image": str(tar_rect), "edit_instruction": "Add 2 birds."}),
            ]
        ) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="prompt_family pf_dup crosses splits"):
        ReflectiveEditPairDataset(leak_manifest, width=64, height=64, split="train")

    # Style / ambiguity / missing-caption filtering + move 2x / count_remove 3x oversampling + 50/50 short prompt mix
    manifest = tmp_path / "clean.jsonl"
    records = [
        {"uid": "keep_move", "split": "train", "source_image": str(src_rect), "target_image": str(tar_rect), "edit_instruction": "Move cup left.", "source_caption": "Cup right.", "target_caption": "A ceramic cup on the left of a table.", "short_target_prompt": "Ceramic cup on the left.", "semantic_task": "spatial_move", "source_family": "f1", "is_global_style_filter": False, "is_ambiguous": False},
        {"uid": "keep_crem", "split": "train", "source_image": str(src_rect), "target_image": str(tar_rect), "edit_instruction": "Remove 1 apple.", "source_caption": "Three apples.", "target_caption": "Two apples on plate.", "short_target_prompt": "Two apples.", "semantic_task": "count_remove", "source_family": "f2", "is_global_style_filter": False, "is_ambiguous": False},
        {"uid": "drop_style", "split": "train", "source_image": str(src_rect), "target_image": str(tar_rect), "edit_instruction": "Anime style.", "source_caption": "Cat.", "target_caption": "Anime cat.", "short_target_prompt": "Anime cat.", "semantic_task": "attr", "source_family": "f3", "is_global_style_filter": True, "is_ambiguous": False},
        {"uid": "drop_ambig", "split": "train", "source_image": str(src_rect), "target_image": str(tar_rect), "edit_instruction": "Make better.", "source_caption": "Street.", "target_caption": "Street.", "short_target_prompt": "Street.", "semantic_task": "attr", "source_family": "f4", "is_global_style_filter": False, "is_ambiguous": True},
        {"uid": "drop_nocap", "split": "train", "source_image": str(src_rect), "target_image": str(tar_rect), "edit_instruction": "Add hat.", "source_caption": "Cat.", "target_caption": "", "short_target_prompt": "", "semantic_task": "object_add", "source_family": "f5", "is_global_style_filter": False, "is_ambiguous": False},
    ]
    manifest.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    ds = ReflectiveEditPairDataset(
        str(manifest),
        width=16,
        height=16,
        split="train",
        filter_style=True,
        filter_ambiguous=True,
        require_target_caption=True,
        move_oversample=2,
        count_remove_oversample=3,
    )
    assert ds.stats["rejected_style_filter"] == 1
    assert ds.stats["rejected_ambiguous"] == 1
    assert ds.stats["rejected_missing_caption"] == 1
    assert len(ds) == 5
    item0 = ds[0]

    gen = _StubFlowGenerator()
    seen_targets: list[str | None] = []
    orig_enc = gen.encode_edit_condition

    def _spy(**kw):
        seen_targets.append(kw.get("target_rewrite"))
        return orig_enc(**kw)

    gen.encode_edit_condition = _spy  # type: ignore[method-assign]
    loss_fn = ReflectiveCorrectionLoss(LossConfig())

    _, m_short = training_step(gen, item0, loss_fn, TrainConfig(short_target_prompt_prob=1.0, require_scene_in_cond=True), rng=random.Random(1))
    assert m_short["used_short_prompt"] == 1 and seen_targets[-1] == item0["short_target_prompt"]

    _, m_long = training_step(gen, item0, loss_fn, TrainConfig(short_target_prompt_prob=0.0, require_scene_in_cond=True), rng=random.Random(1))
    assert m_long["used_short_prompt"] == 0 and seen_targets[-1] == item0["target_caption"]

    with pytest.raises(ValueError, match="Missing scene prompt"):
        training_step(
            gen,
            {**item0, "original_prompt": "", "target_caption": "", "short_target_prompt": ""},
            loss_fn,
            TrainConfig(require_scene_in_cond=True),
            rng=random.Random(1),
        )


def test_preencoded_dataset_roundtrip_and_split_leak_guard(tmp_path):
    c, lh, lw, n_rows = 4, 4, 4, 5
    torch.manual_seed(17)
    src_bf16 = torch.randn((n_rows, c, lh, lw), dtype=torch.bfloat16)
    tar_bf16 = torch.randn((n_rows, c, lh, lw), dtype=torch.bfloat16)
    mask_u8 = torch.full((n_rows, 1, lh, lw), 255, dtype=torch.uint8)
    mask_u8[:, :, 0, :] = 0

    src_bf16.view(torch.uint16).numpy().tofile(tmp_path / "shard_000.src.bin")
    tar_bf16.view(torch.uint16).numpy().tofile(tmp_path / "shard_000.tar.bin")
    mask_u8.numpy().tofile(tmp_path / "shard_000.mask.bin")

    meta_rows = [
        {"row_idx": 0, "uid": "u0", "split": "train", "source_family": "sf0", "edit_instruction": "Move dog right", "source_caption": "Dog left", "target_caption": "Dog right", "short_target_prompt": "Dog right", "semantic_task": "spatial_move", "semantic_approved": True, "is_global_style_filter": False, "is_ambiguous": False},
        {"row_idx": 1, "uid": "u1", "split": "train", "source_family": "sf1", "edit_instruction": "Remove 1 apple", "source_caption": "3 apples", "target_caption": "2 apples", "short_target_prompt": "2 apples", "semantic_task": "count_remove", "semantic_approved": True, "is_global_style_filter": False, "is_ambiguous": False},
        {"row_idx": 2, "uid": "u2", "split": "train", "source_family": "sf2", "edit_instruction": "Anime style", "source_caption": "Cat", "target_caption": "Anime cat", "short_target_prompt": "Anime cat", "semantic_task": "style", "semantic_approved": True, "is_global_style_filter": True, "is_ambiguous": False},
        {"row_idx": 3, "uid": "u3", "split": "train", "source_family": "sf3", "edit_instruction": "Change nicely", "source_caption": "Tree", "target_caption": "", "short_target_prompt": "", "semantic_task": "other", "semantic_approved": True, "is_global_style_filter": False, "is_ambiguous": True},
        {"row_idx": 4, "uid": "u4", "split": "val", "source_family": "sf4", "edit_instruction": "Add bird", "source_caption": "Sky", "target_caption": "Bird in sky", "short_target_prompt": "Bird in sky", "semantic_task": "object_add", "semantic_approved": True, "is_global_style_filter": False, "is_ambiguous": False},
    ]
    (tmp_path / "shard_000.meta.jsonl").write_text("\n".join(json.dumps(r) for r in meta_rows) + "\n", encoding="utf-8")
    (tmp_path / "shard_000.done.json").write_text(
        json.dumps({"shard_idx": 0, "count": n_rows, "latent_shape": [c, lh, lw], "storage_dtype": "bfloat16"}),
        encoding="utf-8",
    )

    ds = PreencodedEditPairDataset(
        tmp_path,
        split="train",
        filter_style=True,
        filter_ambiguous=True,
        require_target_caption=True,
        move_oversample=2,
        count_remove_oversample=3,
    )
    assert len(ds) == 5
    assert ds.stats["preencoded"] is True
    item0 = ds[0]
    assert torch.allclose(item0["source_latent"], src_bf16[0].float(), atol=1e-6)
    assert torch.allclose(item0["target_latent"], tar_bf16[0].float(), atol=1e-6)
    assert torch.allclose(item0["valid"], mask_u8[0].float() / 255.0, atol=1e-6)

    leak_rows = list(meta_rows)
    leak_rows[-1] = {**leak_rows[-1], "source_family": "sf0"}
    (tmp_path / "shard_000.meta.jsonl").write_text("\n".join(json.dumps(r) for r in leak_rows) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="crosses splits"):
        PreencodedEditPairDataset(tmp_path, split="train")


def test_vectorized_micro_batch_balanced_rollout_and_preencoded_fast_path(tmp_path):
    class _BatchedStubGenerator(_StubFlowGenerator):
        def __init__(self):
            super().__init__()
            self.encode_clean_calls = 0
            self.encode_batch_calls = 0
            self.vae = nn.Linear(4, 4)

        def encode_clean(self, rgb_minus1_1: torch.Tensor) -> torch.Tensor:
            self.encode_clean_calls += 1
            return super().encode_clean(rgb_minus1_1)

        def encode_prompt(self, text: str | None) -> ConditionBundle:
            val = 0.0 if text is None else float(len(text) % 13 + 1) * 0.05
            return ConditionBundle(raw_text=text, payload=torch.full((1, 4, 1, 1), val), mode="stub")

        def encode_prompts_batch(self, texts):
            self.encode_batch_calls += 1
            return super().encode_prompts_batch(texts)

        def predict_clean(self, z, p, cond, *, use_corrector=False):
            c_t = cond.payload
            bias = (c_t.expand(z.shape[0], -1, -1, -1) if c_t.shape[0] != z.shape[0] else c_t) if isinstance(c_t, torch.Tensor) else 0.0
            return super().predict_clean(
                z + bias,
                p,
                ConditionBundle(raw_text=cond.raw_text, payload=0.0, mode=cond.mode),
                use_corrector=use_corrector,
            )

    class _PreencodedStubDS:
        stats = {"preencoded": True}

        def __init__(self, n: int = 16):
            self._n = n
            g = torch.Generator().manual_seed(11)
            self._s = torch.randn((n, 4, 2, 2), generator=g)
            self._t = self._s + 0.3

        def __len__(self):
            return self._n

        def __getitem__(self, idx):
            return {
                "uid": f"p_{idx}",
                "source_latent": self._s[idx],
                "target_latent": self._t[idx],
                "valid": torch.ones((1, 2, 2)),
                "edit_instruction": f"Add object {idx}",
                "original_prompt": "A table",
                "target_caption": f"A table with object {idx}",
                "short_target_prompt": f"Table object {idx}",
                "semantic_task": "object_add",
            }

    gen = _BatchedStubGenerator()
    tcfg = TrainConfig(
        lr=1e-3,
        lr_final=1e-4,
        warmup_steps=1,
        micro_batch_size=2,
        grad_accum=2,
        short_target_prompt_prob=0.5,
        require_scene_in_cond=True,
        save_every=10,
        log_every=5,
        rollout=RolloutConfig(
            read_progress=0.24,
            fixed_start_progress=0.06,
            train_max_progress=0.16,
            tau_margin=0.015,
            rollout_prob=0.20,
            rollout_warmup_steps=0,
            edit_prompt_dropout=0.10,
        ),
        loss=LossConfig(delta_weight_lambda=1.5, delta_weight_max=3.0),
    )
    summary = train_corrector(gen, _PreencodedStubDS(16), tcfg, output_dir=tmp_path / "run_b2", max_steps=10)
    assert summary["micro_batch_size"] == 2
    assert summary["global_batch"] == 4
    assert gen.encode_clean_calls == 0
    assert gen.encode_batch_calls == 20  # 10 steps * grad_accum 2
    rows = [json.loads(line) for line in (tmp_path / "run_b2/train.jsonl").read_text().splitlines() if line.strip()]
    assert len(rows) == 10
    # Step-level balanced rollout scheduler: rollout_prob=0.20 * grad_accum=2 -> at most 1/2 micro-batches per step
    assert all(r["rollout_frac"] <= 0.5 + 1e-6 for r in rows)
    assert all("loss_bridge_vel" in r and "loss_rollout_vel" in r and "loss_drop_vel" in r for r in rows)
    assert all("loss_bg_anchor" not in r and "loss_grad" not in r for r in rows)


def test_step_axis_probe_and_grid_mapping(tmp_path):
    from qwen_latent_cot.reflective_t2i.evaluation import probe_read_progress, step_indices_to_progress

    shift = 6.0
    z_grid = [
        round(1.0 - (0.0 if s <= 0 else (1.0 if s >= 1 else shift * s / (1.0 + (shift - 1.0) * s))), 7)
        for s in (1.0 - i / 30.0 for i in range(31))
    ]
    mapped = step_indices_to_progress(z_grid, [14, 16, 20])
    assert [m[0] for m in mapped] == [14, 16, 20]
    assert mapped[0][1] == pytest.approx(0.1273, abs=1e-3)
    assert mapped[1][1] == pytest.approx(0.1600, abs=1e-4)
    assert mapped[2][1] == pytest.approx(0.2500, abs=1e-4)

    class _ProbeObs(ObserverBackend):
        def query_image(self, image, prompt, *, system_prompt=None, max_new_tokens=384, temperature=0.0):
            if "Two red cups" in prompt:
                return '{"match":false,"action":"add","instruction":"Add red cup","conf":0.92}'
            return '{"match":true,"action":"none","instruction":"","conf":0.95}'

    gen = _StubFlowGenerator()
    rep = probe_read_progress(
        gen,
        ["A blue bowl", "Two red cups"],
        step_indices=[2, 4],
        lookahead_steps=3,
        seed=7,
        out_dir=tmp_path,
        observer=_ProbeObs(),
        native_correct_labels=[1, 0],
    )
    assert (tmp_path / "probe_summary.json").exists()
    assert len(rep["candidates"]) == 2
    for cand in rep["candidates"].values():
        assert cand["vlm_fail_recall_pct"] == pytest.approx(100.0)
        assert cand["vlm_pass_fp_pct"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 8. BAGEL-7B-MoT Adapter, Bottom-Right Causal SDPA Shim & Self-Observer
# ---------------------------------------------------------------------------


def test_sdpa_varlen_bottom_right_causal_alignment_and_gqa():
    torch.manual_seed(42)
    h_q, h_kv, dim = 4, 2, 8

    def _ref_attn(q, k, v, causal: bool):
        k_rep = k.repeat_interleave(h_q // h_kv, dim=1)
        v_rep = v.repeat_interleave(h_q // h_kv, dim=1)
        # (L_q, H, D) -> (H, L_q, D)
        scores = torch.einsum("qhd,khd->hqk", q, k_rep) / (dim ** 0.5)
        lq, lk = q.shape[0], k.shape[0]
        if causal:
            mask = torch.ones((lq, lk), dtype=torch.bool).tril(diagonal=lk - lq)
            scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        return torch.einsum("hqk,khd->qhd", probs, v_rep)

    # 1. Variable-length KV-cache bottom-right causal (L_q < L_k for both items, plus L_q=1 decode)
    q_list = [torch.randn(3, h_q, dim), torch.randn(1, h_q, dim)]
    k_list = [torch.randn(7, h_kv, dim), torch.randn(5, h_kv, dim)]
    v_list = [torch.randn(7, h_kv, dim), torch.randn(5, h_kv, dim)]
    q_cat = torch.cat(q_list, dim=0)
    k_cat = torch.cat(k_list, dim=0)
    v_cat = torch.cat(v_list, dim=0)
    cu_q = torch.tensor([0, 3, 4], dtype=torch.int32)
    cu_k = torch.tensor([0, 7, 12], dtype=torch.int32)

    out_causal = sdpa_varlen_func(q_cat, k_cat, v_cat, cu_q, cu_k, 3, 7, causal=True)
    ref_causal = torch.cat([_ref_attn(q_list[i], k_list[i], v_list[i], causal=True) for i in range(2)], dim=0)
    assert torch.allclose(out_causal, ref_causal, atol=1e-5)

    # 2. Equal-length batched bidirectional path (e.g. ViT / VAE image blocks)
    qb = torch.randn(8, h_q, dim)
    kb = torch.randn(12, h_kv, dim)
    vb = torch.randn(12, h_kv, dim)
    cu_qb = torch.tensor([0, 4, 8], dtype=torch.int32)
    cu_kb = torch.tensor([0, 6, 12], dtype=torch.int32)
    out_bi = sdpa_varlen_func(qb, kb, vb, cu_qb, cu_kb, 4, 6, causal=False)
    ref_bi = torch.cat(
        [_ref_attn(qb[0:4], kb[0:6], vb[0:6], causal=False), _ref_attn(qb[4:8], kb[6:12], vb[6:12], causal=False)],
        dim=0,
    )
    assert torch.allclose(out_bi, ref_bi, atol=1e-5)


def test_bagel_adapter_mot_isolation_renorm_batched_tau_checkpointing_and_self_observer():
    torch.manual_seed(13)

    class _DummyRMSNorm(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)
            return self.weight * out.to(x.dtype)

    class _DummyMLP(nn.Module):
        def __init__(self, dim: int, inter: int):
            super().__init__()
            self.gate_proj = nn.Linear(dim, inter, bias=False)
            self.up_proj = nn.Linear(dim, inter, bias=False)
            self.down_proj = nn.Linear(inter, dim, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))

    class _DummyMoTAttn(nn.Module):
        def __init__(self, dim: int, heads: int = 4, kv_heads: int = 2):
            super().__init__()
            self.num_heads = heads
            self.num_key_value_heads = kv_heads
            self.head_dim = dim // heads
            kv_dim = kv_heads * self.head_dim
            self.q_proj = nn.Linear(dim, dim)
            self.k_proj = nn.Linear(dim, kv_dim)
            self.v_proj = nn.Linear(dim, kv_dim)
            self.o_proj = nn.Linear(dim, dim, bias=False)
            self.q_norm = _DummyRMSNorm(self.head_dim)
            self.k_norm = _DummyRMSNorm(self.head_dim)
            self.q_proj_moe_gen = nn.Linear(dim, dim)
            self.k_proj_moe_gen = nn.Linear(dim, kv_dim)
            self.v_proj_moe_gen = nn.Linear(dim, kv_dim)
            self.o_proj_moe_gen = nn.Linear(dim, dim, bias=False)
            self.q_norm_moe_gen = _DummyRMSNorm(self.head_dim)
            self.k_norm_moe_gen = _DummyRMSNorm(self.head_dim)

    class _DummyMoTLayer(nn.Module):
        def __init__(self, dim: int, inter: int):
            super().__init__()
            self.self_attn = _DummyMoTAttn(dim)
            self.mlp = _DummyMLP(dim, inter)
            self.mlp_moe_gen = _DummyMLP(dim, inter)
            self.input_layernorm = _DummyRMSNorm(dim)
            self.input_layernorm_moe_gen = _DummyRMSNorm(dim)
            self.post_attention_layernorm = _DummyRMSNorm(dim)
            self.post_attention_layernorm_moe_gen = _DummyRMSNorm(dim)

    class _DummyRoPE(nn.Module):
        def __init__(self, head_dim: int):
            super().__init__()
            self.head_dim = head_dim

        def forward(self, x: torch.Tensor, pos_ids: torch.Tensor):
            b, l = pos_ids.shape
            angles = pos_ids.float().unsqueeze(-1) * 0.01
            cos = torch.cos(angles).expand(b, l, self.head_dim).to(dtype=x.dtype, device=x.device)
            sin = torch.sin(angles).expand(b, l, self.head_dim).to(dtype=x.dtype, device=x.device)
            return cos, sin

    class _DummyNaiveCache:
        def __init__(self, n_layers: int):
            self.key_cache = {k: None for k in range(n_layers)}
            self.value_cache = {k: None for k in range(n_layers)}

    class _DummyBagelModel(nn.Module):
        def __init__(self, dim: int = 16, inter: int = 32, n_layers: int = 6, z_ch: int = 4, ps: int = 2):
            super().__init__()
            self.latent_patch_size = ps
            self.latent_channel = z_ch
            self.latent_downsample = 8 * ps
            self.max_latent_size = 8
            self.config = SimpleNamespace(
                llm_config=SimpleNamespace(num_hidden_layers=n_layers, hidden_size=dim),
                vae_config=SimpleNamespace(downsample=8, z_channels=z_ch),
            )
            inner = nn.Module()
            inner.embed_tokens = nn.Embedding(64, dim)
            inner.layers = nn.ModuleList([_DummyMoTLayer(dim, inter) for _ in range(n_layers)])
            inner.norm = _DummyRMSNorm(dim)
            inner.norm_moe_gen = _DummyRMSNorm(dim)
            inner.rotary_emb = _DummyRoPE(dim // 4)
            lm = nn.Module()
            lm.model = inner
            self.language_model = lm
            self.vit_model = nn.Linear(4, 4)
            self.vae2llm = nn.Linear(ps * ps * z_ch, dim)
            self.llm2vae = nn.Linear(dim, ps * ps * z_ch)
            class _DummyTE(nn.Module):
                def __init__(self, d: int):
                    super().__init__()
                    self.net = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d))

                def forward(self, t: torch.Tensor) -> torch.Tensor:
                    return self.net(t.unsqueeze(-1))

            self.time_embedder = _DummyTE(dim)
            self.latent_pos_embed = nn.Embedding(64, dim)
            self._chat_log: list[str] = []

        def get_flattened_position_ids(self, h, w, ds, max_num_patches_per_side):
            nh, nw = h // ds, w // ds
            ch_idx = torch.arange(nh)
            cw_idx = torch.arange(nw)
            return (ch_idx[:, None] * max_num_patches_per_side + cw_idx).flatten()

        def prepare_prompts(self, curr_kvlens, curr_rope, prompts, tokenizer, new_token_ids):
            lens = [len(tokenizer.encode(p)) + 2 for p in prompts]
            newlens = [c + l for c, l in zip(curr_kvlens, lens)]
            new_rope = [r + l for r, l in zip(curr_rope, lens)]
            return {"prompts": prompts, "lens": lens}, newlens, new_rope

        def forward_cache_update_text(self, cache, prompts, lens):
            self._chat_log.extend(prompts)
            total = sum(lens)
            n_layers = self.config.llm_config.num_hidden_layers
            for l in range(n_layers):
                prev = cache.key_cache[l]
                add_k = torch.randn(total, 2, 4)
                add_v = torch.randn(total, 2, 4)
                cache.key_cache[l] = add_k if prev is None else torch.cat([prev, add_k], dim=0)
                cache.value_cache[l] = add_v if prev is None else torch.cat([prev, add_v], dim=0)
            return cache

        def prepare_vit_images(self, curr_kvlens, curr_rope, images, transforms, new_token_ids):
            return {"n_imgs": len(images)}, [c + 4 for c in curr_kvlens], [r + 1 for r in curr_rope]

        def forward_cache_update_vit(self, cache, n_imgs):
            self._chat_log.append(f"<vit:{n_imgs}>")
            return cache

        def prepare_start_tokens(self, kv_lens, ropes, new_token_ids):
            return {"start_tok": torch.tensor([new_token_ids["bos_token_id"]])}

        def generate_text(self, past_key_values, max_length, do_sample, temperature, end_token_id, start_tok):
            if self._chat_log.count("<vit:1>") >= 2 or any("Image A is the first image" in s for s in self._chat_log):
                return torch.tensor([[1], [3], [2]])  # maps to pairwise winner JSON
            return torch.tensor([[1], [4], [2]])  # maps to compact audit JSON

    class _DummyTok:
        def encode(self, s: str):
            return [10 + (ord(c) % 20) for c in s[:6]] or [10]

        def decode(self, ids):
            if 3 in ids:
                return '<|im_start|>{"winner":"B","reason":"better count"}<|im_end|>'
            return '<|im_start|>{"counts":{"apple":1},"issue":"missing apple","match":false,"action":"add","instruction":"Add one red apple on the right","rewrite":"Two red apples","conf":0.95}<|im_end|>'

    class _DummyVAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.reg = SimpleNamespace(sample=True)
            self.w = nn.Parameter(torch.ones(1))

        def encode(self, x: torch.Tensor) -> torch.Tensor:
            return x[:, :1].repeat(1, 4, 1, 1)[:, :, :4, :4]

        def decode(self, z: torch.Tensor) -> torch.Tensor:
            return z[:, :3].repeat(1, 1, 8, 8)

    dummy_model = _DummyBagelModel()

    def _apply_rope(q, k, cos, sin, unsqueeze_dim=2):
        c = cos.unsqueeze(unsqueeze_dim)
        s = sin.unsqueeze(unsqueeze_dim)
        return q * c + q * s, k * c + k * s

    mods = {
        "NaiveCache": _DummyNaiveCache,
        "apply_rotary_pos_emb": _apply_rope,
        "pil_img2rgb": lambda im: im.convert("RGB"),
    }
    adapter = BagelAdapter(
        model=dummy_model,
        vae=_DummyVAE(),
        tokenizer=_DummyTok(),
        new_token_ids={"bos_token_id": 1, "eos_token_id": 2, "start_of_image": 5, "end_of_image": 6},
        config=BagelConfig(
            width=32,
            height=32,
            num_inference_steps=50,
            timestep_shift=3.0,
            cfg_renorm_type="global",
            cfg_renorm_min=0.0,
            dtype="float32",
            lora_rank=4,
            lora_alpha=8.0,
            use_rslora=True,
            layer_scope="no_tail2",
            include_ff=True,
            enable_text_kv_adapter=True,
            text_kv_rank=4,
            text_kv_alpha=8.0,
            activation_checkpointing=True,
        ),
        bagel_mods=mods,
        attach_corrector=True,
    )
    adapter.vit_transform = lambda im: im

    # 1. Deterministic VAE reg.sample=False and physical MoT isolation (4 active layers * 7 GEN linears = 28 + 8 text-KV adapters)
    assert adapter.vae.reg.sample is False
    wrapped = adapter.corrector.wrapped
    assert len(wrapped) == 28
    assert all("_moe_gen" in k for k in wrapped)
    assert all(not k.startswith(("layers.4.", "layers.5.")) for k in wrapped)
    assert len(adapter.corrector.kv_adapters) == 8
    assert all(not k.startswith(("layers.4.", "layers.5.")) for k in adapter.corrector.kv_adapters)

    # 2. Progress grid check (50 nodes, p in [0, 1], window [0.06, 0.16] spans ~10 native intervals)
    grid = adapter.progress_grid()
    assert len(grid) == 50
    assert grid[0] == pytest.approx(0.0) and grid[-1] == pytest.approx(1.0)
    assert all(grid[i] < grid[i + 1] for i in range(len(grid) - 1))
    win_nodes = [p for p in grid if 0.06 < p < 0.16]
    assert len(win_nodes) >= 8

    # 3. 0-length unconditional cache & zero-init parity
    null_c = adapter.encode_prompt(None)
    assert null_c.payload[0].kv_len == 0 and null_c.payload[0].rope_pos == 0
    pos_c = adapter.encode_prompt("Two red apples")
    assert pos_c.payload[0].kv_len > 0

    z1 = adapter.sample_initial_noise(seed=5, batch_size=1)
    with torch.no_grad():
        v_base = adapter.predict_v_clean(z1, 0.10, pos_c, use_corrector=False)
        v_zero = adapter.predict_v_clean(z1, 0.10, pos_c, use_corrector=True)
    assert torch.allclose(v_base, v_zero, atol=1e-6)

    # 4. Native global CFG-renorm bounds ||v_cfg|| <= ||v_pos||
    with torch.no_grad():
        v_pos = adapter.predict_v_clean(z1, 0.10, pos_c, use_corrector=False)
        _, v_guided = adapter._native_guided_clean_and_v(z1, 0.10, pos_c, null_c, cfg_scale=4.0, cfg_interval=(0.0, 0.60))
    assert float(v_guided.norm().item()) <= float(v_pos.norm().item()) + 1e-4

    # 5. Batched B=2 per-sample tau_i + mixed dropout + activation checkpointing backward (no inplace error!)
    batch_c = adapter.encode_prompts_batch(["Prompt A", "Prompt B"])
    mixed_c = adapter.select_condition_bundle(batch_c, null_c, [False, True])
    assert mixed_c.payload[0].kv_len > 0 and mixed_c.payload[1].kv_len == 0
    z2 = adapter.sample_initial_noise(seed=9, batch_size=2)
    tau2 = torch.tensor([0.07, 0.14], dtype=torch.float32)
    v_out = adapter.predict_v_clean(z2, tau2, mixed_c, use_corrector=True)
    assert v_out.shape == z2.shape
    v_out.square().mean().backward()
    b_grads = [
        float(p.grad.abs().max().item())
        for name, p in adapter.corrector.trainable_parameters().items()
        if ".lora_b." in name
    ]
    assert len(b_grads) == 28 + 8
    assert all(g > 0.0 for g in b_grads), "All GEN-LoRA and Text-KV B matrices should receive non-zero gradients"
    # Verify frozen UND weights have zero/None gradients
    for layer in dummy_model.language_model.model.layers:
        assert layer.self_attn.q_proj.weight.grad is None
        assert layer.self_attn.k_proj.weight.grad is None
        assert layer.self_attn.v_proj.weight.grad is None
        assert layer.mlp.gate_proj.weight.grad is None

    # 5b. Non-zero Text-KV weights alter use_corrector=True ONLY while leaving use_corrector=False bit-exact
    with torch.no_grad():
        for name, p in adapter.corrector.trainable_parameters().items():
            if "text_" in name and ".lora_b." in name:
                p.fill_(0.25)
        v_base_after = adapter.predict_v_clean(z1, 0.10, pos_c, use_corrector=False)
        v_corr_after = adapter.predict_v_clean(z1, 0.10, pos_c, use_corrector=True)
    assert torch.equal(v_base_after, v_base), "Text-KV adapter must not contaminate use_corrector=False"
    assert not torch.allclose(v_corr_after, v_base, atol=1e-5)

    # 6. BagelSelfObserver single-image audit and two-image Keep-Best (official Bagel.chat() turn order, ZERO pre-ViT text turns)
    self_obs = BagelSelfObserver(adapter)
    policy = ReflectionPolicy(ReflectionPolicyConfig(confidence_threshold=0.75, compact_schema=True))
    dummy_model._chat_log.clear()
    dec = policy.reflect(self_obs, Image.new("RGB", (32, 32)), "Two red apples")
    assert dec.outcome == "edit" and dec.action == "add"
    # Official Bagel.chat() prefills image first, then folds system_prompt into the single post-image text turn
    assert len(dummy_model._chat_log) == 2
    assert dummy_model._chat_log[0] == "<vit:1>"
    assert "strict visual auditor" in dummy_model._chat_log[1]
    assert "Two red apples" in dummy_model._chat_log[1]
    dummy_model._chat_log.clear()
    judge = policy.choose_better(self_obs, Image.new("RGB", (32, 32)), Image.new("RGB", (32, 32)), "Two red apples")
    assert judge.winner == "B" and judge.rolled_back is False
    assert len(dummy_model._chat_log) == 3
    assert dummy_model._chat_log[0] == "<vit:1>"
    assert dummy_model._chat_log[1] == "<vit:1>"
    assert "Image A" in dummy_model._chat_log[2] and "Image B" in dummy_model._chat_log[2]


def test_u15_adapter_mot_isolation_batched_per_sample_tau_checkpointing_and_self_observer():
    """Verify refactored v4.1 U15Adapter (pixel-space MoT, per-sample tau_i, checkpointing) & U15SelfObserver."""
    from types import SimpleNamespace

    from qwen_latent_cot.reflective_t2i.generators.u15 import U15Adapter, U15Config, _npu_safe_create_block_causal_mask
    from qwen_latent_cot.reflective_t2i.observers.u15_self import U15SelfObserver

    torch.manual_seed(29)

    # 0. Device-safe block causal mask check
    idx_vec = torch.tensor([0, 1, 2, 3, 3, 3], dtype=torch.long)
    bcm = _npu_safe_create_block_causal_mask(idx_vec)
    assert bcm.shape == (1, 1, 6, 6)
    assert float(bcm[0, 0, 3, 5].item()) == 0.0  # bidirectional within same image block (idx==3)
    assert float(bcm[0, 0, 0, 3].item()) == float("-inf")  # text token 0 cannot attend to future block

    class _DummyRMSNorm(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            return self.weight * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(x.dtype)

    class _DummyMLP(nn.Module):
        def __init__(self, dim: int, inter: int):
            super().__init__()
            self.gate_proj = nn.Linear(dim, inter, bias=False)
            self.up_proj = nn.Linear(dim, inter, bias=False)
            self.down_proj = nn.Linear(inter, dim, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))

    class _DummyRoPE(nn.Module):
        def __init__(self, rot_dim: int):
            super().__init__()
            self.rot_dim = rot_dim

        def forward(self, x: torch.Tensor, pos_ids: torch.Tensor):
            bsz, slen = pos_ids.shape
            ang = pos_ids.float().unsqueeze(-1) * torch.linspace(0.1, 1.0, self.rot_dim, device=x.device)
            return ang.cos().to(x.dtype), ang.sin().to(x.dtype)

    class _DummyQwen3MoTAttn(nn.Module):
        def __init__(self, dim: int = 16, n_heads: int = 2, n_kv: int = 1):
            super().__init__()
            self.head_dim = dim // n_heads  # 8 -> t=4, h=2, w=2
            self.num_key_value_groups = n_heads // n_kv
            self.scaling = self.head_dim ** -0.5
            # UND expert (frozen)
            self.q_proj = nn.Linear(dim, n_heads * self.head_dim, bias=False)
            self.k_proj = nn.Linear(dim, n_kv * self.head_dim, bias=False)
            self.v_proj = nn.Linear(dim, n_kv * self.head_dim, bias=False)
            self.o_proj = nn.Linear(n_heads * self.head_dim, dim, bias=False)
            self.q_norm = _DummyRMSNorm(self.head_dim // 2)
            self.q_norm_hw = _DummyRMSNorm(self.head_dim // 2)
            self.k_norm = _DummyRMSNorm(self.head_dim // 2)
            self.k_norm_hw = _DummyRMSNorm(self.head_dim // 2)
            # GEN expert (LoRA targets)
            self.q_proj_mot_gen = nn.Linear(dim, n_heads * self.head_dim, bias=False)
            self.k_proj_mot_gen = nn.Linear(dim, n_kv * self.head_dim, bias=False)
            self.v_proj_mot_gen = nn.Linear(dim, n_kv * self.head_dim, bias=False)
            self.o_proj_mot_gen = nn.Linear(n_heads * self.head_dim, dim, bias=False)
            self.q_norm_mot_gen = _DummyRMSNorm(self.head_dim // 2)
            self.q_norm_hw_mot_gen = _DummyRMSNorm(self.head_dim // 2)
            self.k_norm_mot_gen = _DummyRMSNorm(self.head_dim // 2)
            self.k_norm_hw_mot_gen = _DummyRMSNorm(self.head_dim // 2)
            self.rotary_emb = _DummyRoPE(self.head_dim // 2)
            self.rotary_emb_hw = _DummyRoPE(self.head_dim // 4)

    class _DummyQwen3MoTLayer(nn.Module):
        def __init__(self, dim: int = 16, inter: int = 32):
            super().__init__()
            self.self_attn = _DummyQwen3MoTAttn(dim=dim)
            self.mlp = _DummyMLP(dim, inter)
            self.mlp_mot_gen = _DummyMLP(dim, inter)
            self.input_layernorm = _DummyRMSNorm(dim)
            self.input_layernorm_mot_gen = _DummyRMSNorm(dim)
            self.post_attention_layernorm = _DummyRMSNorm(dim)
            self.post_attention_layernorm_mot_gen = _DummyRMSNorm(dim)

    class _DummyTE(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(1, dim), nn.SiLU(), nn.Linear(dim, dim))

        def forward(self, t: torch.Tensor) -> torch.Tensor:
            return self.net(t.float().unsqueeze(-1))

    class _DummyPixelHead(nn.Module):
        def __init__(self, dim: int, super_patch: int):
            super().__init__()
            self.conv = nn.Conv2d(dim, 3 * super_patch * super_patch, kernel_size=1)
            self.ps = nn.PixelShuffle(super_patch)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.ps(self.conv(x))

    class _DummyU15Model(nn.Module):
        def __init__(self):
            super().__init__()
            dim = 16
            self.patch_size = 4
            self.downsample_ratio = 0.5  # super_patch = 8
            self.template = "neo1_0"
            self.noise_scale = 1.0
            self.noise_scale_mode = "resolution"
            self.noise_scale_base_image_seq_len = 4  # at 32x32 -> 4x4=16 tokens -> sqrt(16/4) = 2.0!
            self.noise_scale_max_value = 16.0
            self.add_noise_scale_embedding = True
            self.use_pixel_head = True
            self.use_deep_fm_head = False
            self.config = SimpleNamespace(t_eps=0.05)

            inner = nn.Module()
            inner.embed_tokens = nn.Embedding(128, dim)
            inner.layers = nn.ModuleList([_DummyQwen3MoTLayer(dim=dim, inter=32) for _ in range(4)])
            inner.norm = _DummyRMSNorm(dim)
            inner.norm_mot_gen = _DummyRMSNorm(dim)
            lm = nn.Module()
            lm.model = inner
            lm.lm_head = nn.Linear(dim, 128, bias=False)
            self.language_model = lm
            self.vision_model = nn.Linear(3 * 16, dim)

            vgen = nn.Module()
            vgen.embeddings = nn.Module()
            vgen.embeddings.patch_embedding = nn.Linear(3 * 16, dim)
            self.fm_modules = nn.ModuleDict(
                {
                    "vision_model_mot_gen": vgen,
                    "timestep_embedder": _DummyTE(dim),
                    "noise_scale_embedder": _DummyTE(dim),
                    "fm_head": _DummyPixelHead(dim, super_patch=8),
                }
            )
            self._chat_queries: list[str] = []

        def _apply_time_schedule(self, t: torch.Tensor, image_seq_len: int, timestep_shift: float) -> torch.Tensor:
            del image_seq_len
            sigma = 1.0 - t
            sigma = timestep_shift * sigma / (1.0 + (timestep_shift - 1.0) * sigma)
            return 1.0 - sigma

        def patchify(self, images: torch.Tensor, patch_size: int, channel_first: bool = False) -> torch.Tensor:
            b, c, h, w = images.shape
            gh, gw = h // patch_size, w // patch_size
            x = images.reshape(b, c, gh, patch_size, gw, patch_size)
            x = x.permute(0, 2, 4, 1, 3, 5) if channel_first else x.permute(0, 2, 4, 3, 5, 1)
            return x.contiguous().reshape(b, gh * gw, c * patch_size * patch_size)

        def extract_feature(self, flat_pixels: torch.Tensor, gen_model: bool = False, grid_hw=None) -> torch.Tensor:
            bsz = int(grid_hw.shape[0])
            gh, gw = int(grid_hw[0, 0].item()), int(grid_hw[0, 1].item())
            emb = self.fm_modules["vision_model_mot_gen"].embeddings.patch_embedding(flat_pixels)
            emb = emb.reshape(bsz, gh, gw, -1).reshape(bsz, gh // 2, 2, gw // 2, 2, -1).mean(dim=(2, 4))
            return emb.reshape(bsz * (gh // 2) * (gw // 2), -1)

        def _build_t2i_query(self, prompt_text: str, system_message: str | None = None, append_text: str | None = None) -> str:
            return f"SYS:{system_message or ''}|U:{prompt_text}|A:{append_text or ''}"

        def _build_t2i_text_inputs(self, tokenizer, query: str):
            toks = tokenizer.encode(query)
            ids = torch.tensor([toks], dtype=torch.long)
            t_idx = torch.arange(len(toks), dtype=torch.long)
            indexes = torch.stack([t_idx, torch.zeros_like(t_idx), torch.zeros_like(t_idx)], dim=0)
            return ids, indexes, {"full_attention": None}

        def _build_t2i_image_indexes(self, token_h: int, token_w: int, text_len: int, device):
            n = token_h * token_w
            t_img = torch.full((n,), text_len, dtype=torch.long, device=device)
            idx = torch.arange(n, dtype=torch.long, device=device)
            return torch.stack([t_img, idx // token_w, idx % token_w], dim=0)

        def _t2i_prefix_forward(self, input_ids, indexes, attention_mask):
            del indexes, attention_mask
            slen = int(input_ids.shape[1])
            layers = [
                SimpleNamespace(keys=torch.randn(1, 1, slen, 8), values=torch.randn(1, 1, slen, 8))
                for _ in range(4)
            ]
            return SimpleNamespace(layers=layers), torch.zeros(1, slen, 16)

        def generate(self, pixel_values=None, input_ids=None, grid_hw=None, attention_mask=None, **kw):
            del pixel_values, grid_hw, attention_mask, kw
            q_str = self._last_tok_query
            self._chat_queries.append(q_str)
            if "Image A:" in q_str and "Image B:" in q_str:
                return torch.tensor([[3]])
            return torch.tensor([[4]])

    class _DummyConv:
        def __init__(self):
            self.system_message = ""
            self.roles = ("<|im_start|>user\n", "<|im_start|>assistant\n")
            self.sep = "<|im_end|>\n"
            self.messages: list[tuple[str, str | None]] = []

        def append_message(self, role: str, msg: str | None) -> None:
            self.messages.append((role, msg))

        def get_prompt(self) -> str:
            out = f"<|im_start|>system\n{self.system_message}{self.sep}" if self.system_message else ""
            for r, m in self.messages:
                out += f"{r}{m}{self.sep}" if m is not None else r
            return out

    dummy_model = _DummyU15Model()

    class _DummyTok:
        def encode(self, s: str) -> list[int]:
            return [10 + (ord(c) % 20) for c in s[: max(4, min(24, len(s)))]]

        def convert_tokens_to_ids(self, tok: str) -> int:
            return {"<img>": 100, "</img>": 101, "<IMG_CONTEXT>": 102, "<|im_end|>": 103}.get(tok, 104)

        def __call__(self, query: str, return_tensors: str = "pt"):
            del return_tensors
            dummy_model._last_tok_query = query
            ids = torch.tensor([self.encode(query)], dtype=torch.long)
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

        def batch_decode(self, ids: torch.Tensor, skip_special_tokens: bool = True) -> list[str]:
            del skip_special_tokens
            if int(ids[0, 0].item()) == 3:
                return ['{"winner":"B","reason":"exact apple count"}']
            return ['{"counts":{"apple":1},"issue":"only 1 apple","match":false,"action":"add","instruction":"Add one red apple on the right","rewrite":"Two red apples","conf":0.92}']

    def _apply_rope(q, k, cos, sin, unsqueeze_dim=1):
        c = cos.unsqueeze(unsqueeze_dim)
        s = sin.unsqueeze(unsqueeze_dim)
        return q * c + q * s, k * c + k * s

    def _dummy_load_img(im, patch_size=4, downsample_ratio=0.5, **_kw):
        del im, downsample_ratio
        return torch.zeros(64, 3 * patch_size * patch_size), torch.tensor([[8, 8]], dtype=torch.long)

    mods = {
        "SYSTEM_MESSAGE_FOR_GEN": "You are a helpful image generator.",
        "apply_rotary_pos_emb": _apply_rope,
        "get_conv_template": lambda _name: _DummyConv(),
        "load_image_native": _dummy_load_img,
    }
    adapter = U15Adapter(
        model=dummy_model,
        tokenizer=_DummyTok(),
        config=U15Config(
            width=32,
            height=32,
            num_inference_steps=50,
            timestep_shift=3.0,
            dtype="float32",
            lora_rank=4,
            lora_alpha=8.0,
            use_rslora=True,
            layer_scope="no_tail2",
            include_ff=True,
            enable_text_kv_adapter=True,
            text_kv_rank=4,
            text_kv_alpha=8.0,
            activation_checkpointing=True,
        ),
        u15_mods=mods,
        attach_corrector=True,
    )

    # 1. Exact pixel-space geometry (noise_scale=2.0, clean_x) and 50-step shifted grid
    assert adapter.geometry.prediction_type == "clean_x"
    assert adapter.geometry.noise_scale == pytest.approx(2.0)
    grid = adapter.progress_grid()
    assert len(grid) == 51 and grid[0] == pytest.approx(0.0) and grid[-1] == pytest.approx(1.0)
    assert sum(1 for p in grid if 0.06 <= p <= 0.16) >= 8

    # 2. MoT GEN-only no_tail2 isolation: 2 active layers * 7 linears = 14 wrapped + 4 text-KV adapters; UND + layers.2..3 frozen
    assert adapter.corrector is not None
    assert adapter.corrector.telemetry["num_wrapped_linears"] == 14
    assert adapter.corrector.telemetry["num_text_kv_adapters"] == 4
    for name in adapter.corrector.wrapped:
        assert name.startswith(("layers.0.", "layers.1.")), f"Unexpected layer wrapped: {name}"
        assert "_mot_gen" in name, f"UND linear accidentally wrapped: {name}"
    for name in adapter.corrector.kv_adapters:
        assert name.startswith(("layers.0.", "layers.1.")), f"Unexpected KV layer wrapped: {name}"

    # 3. Zero-init identity
    pos_c = adapter.encode_prompt("Two red apples on a wooden table")
    null_c = adapter.encode_prompt(None)
    z1 = adapter.sample_initial_noise(seed=7, batch_size=1)
    assert z1.shape == (1, 3, 32, 32)
    with torch.no_grad():
        x_base = adapter.predict_clean(z1, 0.10, pos_c, use_corrector=False)
        x_zero = adapter.predict_clean(z1, 0.10, pos_c, use_corrector=True)
    assert torch.allclose(x_base, x_zero, atol=1e-6)

    # 4. Per-sample tau_i produces genuinely distinct outputs (guards against legacy scalar-mean tau bug!)
    z_dup = torch.cat([z1, z1], dim=0)
    with torch.no_grad():
        x_diff_tau = adapter.predict_clean(
            z_dup, torch.tensor([0.07, 0.15], dtype=torch.float32), pos_c, use_corrector=False
        )
    assert float((x_diff_tau[0] - x_diff_tau[1]).abs().max().item()) > 1e-4

    # 5. Batched B=2 mixed-length + mixed-dropout + activation checkpointing backward + UND gradient isolation
    batch_c = adapter.encode_prompts_batch(["Short prompt", "A much longer edit prompt for testing variable KV"])
    mixed_c = adapter.select_condition_bundle(batch_c, null_c, [False, True])
    assert mixed_c.payload[0].kv_len != mixed_c.payload[1].kv_len
    z2 = adapter.sample_initial_noise(seed=11, batch_size=2)
    v_out = adapter.predict_v_clean(z2, torch.tensor([0.08, 0.14], dtype=torch.float32), mixed_c, use_corrector=True)
    assert v_out.shape == z2.shape
    v_out.square().mean().backward()
    b_grads = [
        float(p.grad.abs().max().item())
        for name, p in adapter.corrector.trainable_parameters().items()
        if ".lora_b." in name
    ]
    assert len(b_grads) == 14 + 4 and all(g > 0.0 for g in b_grads)
    for layer in dummy_model.language_model.model.layers:
        assert layer.self_attn.q_proj.weight.grad is None
        assert layer.self_attn.k_proj.weight.grad is None
        assert layer.self_attn.v_proj.weight.grad is None
        assert layer.mlp.gate_proj.weight.grad is None

    # 5b. Non-zero Text-KV weights alter use_corrector=True ONLY while leaving use_corrector=False bit-exact
    with torch.no_grad():
        for name, p in adapter.corrector.trainable_parameters().items():
            if "text_" in name and ".lora_b." in name:
                p.fill_(0.25)
        x_base_after = adapter.predict_clean(z1, 0.10, pos_c, use_corrector=False)
        x_corr_after = adapter.predict_clean(z1, 0.10, pos_c, use_corrector=True)
    assert torch.equal(x_base_after, x_base), "U1.5 Text-KV adapter must not contaminate use_corrector=False"
    assert not torch.allclose(x_corr_after, x_base, atol=1e-5)

    # 5c. Save/load strict round-trip includes Text-KV parameters cleanly
    saved_sd = adapter.corrector.state_dict_trainable()
    assert any("text_k_adapter.lora_b." in k for k in saved_sd)
    assert any("text_v_adapter.lora_b." in k for k in saved_sd)
    with torch.no_grad():
        for p in adapter.corrector.trainable_parameters().values():
            p.zero_()
    adapter.corrector.load_state_dict_trainable(saved_sd, strict=True)
    with torch.no_grad():
        x_reloaded = adapter.predict_clean(z1, 0.10, pos_c, use_corrector=True)
    assert torch.allclose(x_reloaded, x_corr_after, atol=1e-6)

    # 6. Training offload / Self-Observer restore & U15SelfObserver single-image + two-image Keep-Best
    adapter.offload_unused_for_training()
    self_obs = U15SelfObserver(adapter, disable_thinking=True)
    policy = ReflectionPolicy(ReflectionPolicyConfig(confidence_threshold=0.75, compact_schema=True))
    dummy_model._chat_queries.clear()
    dec = policy.reflect(self_obs, Image.new("RGB", (32, 32)), "Two red apples")
    assert dec.outcome == "edit" and dec.action == "add"
    assert "<think>\n\n</think>\n\n" in dummy_model._chat_queries[-1]
    assert "<IMG_CONTEXT>" in dummy_model._chat_queries[-1]

    judge = policy.choose_better(self_obs, Image.new("RGB", (32, 32)), Image.new("RGB", (32, 32)), "Two red apples")
    assert judge.winner == "B" and judge.rolled_back is False
    assert "Image A:" in dummy_model._chat_queries[-1] and "Image B:" in dummy_model._chat_queries[-1]


def test_bench_scripted_observer_r2_skips_inline_keep_best():
    """Regression guard: bench_reflective64 cmd_gen_r1/cmd_gen_r2 replay via _ScriptedObserver
    must pass keep_best_mode='none' so Round-2 never triggers query_images() NotImplementedError."""
    from scripts.bench_reflective64 import _ScriptedObserver as BenchScriptedObserver
    from scripts.bench_reflective64 import _build_pipeline_config

    r1_json = json.dumps(
        {
            "counts": {"apple": 1},
            "issue": "missing second apple",
            "match": False,
            "action": "add",
            "instruction": "Add a second red apple to the right",
            "rewrite": "Two red apples on a wooden table",
            "conf": 0.95,
        }
    )
    r2_json = json.dumps(
        {
            "counts": {"apple": 2},
            "issue": "wrong color",
            "match": False,
            "action": "attr",
            "instruction": "Recolor the right apple to bright red",
            "rewrite": "Two bright red apples on a wooden table",
            "conf": 0.90,
        }
    )

    cfg_dir = Path(__file__).resolve().parents[1] / "configs" / "reflective_t2i"
    for cfg_name in ("z_image.json", "sd35.json", "bagel.json", "sensenova_u15.json"):
        cfg = json.loads((cfg_dir / cfg_name).read_text(encoding="utf-8"))
        # Default preserves config keep_best_mode ('r2_only') for live inference
        assert _build_pipeline_config(cfg, max_corrections=2).keep_best_mode == "r2_only"
        # Explicit override used by cmd_gen_r1 / cmd_gen_r2 disables inline Keep-Best
        pcfg_r2 = _build_pipeline_config(cfg, max_corrections=2, keep_best_mode="none")
        assert pcfg_r2.keep_best_mode == "none"

        gen = _StubFlowGenerator()
        res = ReflectiveT2IPipeline(gen, BenchScriptedObserver([r1_json, r2_json]), pcfg_r2).run(
            "Two bright red apples on a wooden table", seed=7, arm="C_reflective"
        )
        assert len(res.decisions) == 2
        assert res.telemetry["keep_best_judgments"] == []
        assert res.telemetry["rolled_back_rounds"] == []


def test_no_tail_k_layer_scope_and_v43_policy_guards():
    from qwen_latent_cot.reflective_t2i.core.reflection_policy import sanitize_target_rewrite

    # 1. Generic no_tail<K> scope resolution
    assert resolve_layer_indices(28, "no_tail4") == set(range(24))
    assert resolve_layer_indices(42, "no_tail4") == set(range(38))
    assert resolve_layer_indices(6, "no_tail4") == {0, 1}
    assert resolve_layer_indices(4, "no_tail4") == {0, 1, 2, 3}

    # 2. Target rewrite fidelity guard rejects corrupted counts, dropped spatial relations & text hallucinations
    assert sanitize_target_rewrite("a photo of four books", "a photo of three books") == "a photo of four books"
    assert sanitize_target_rewrite("a photo of a boat", "a photo of a boat with text on it") == "a photo of a boat"
    assert (
        sanitize_target_rewrite("a photo of an orange left of a carrot", "a photo of an orange right of a carrot")
        == "a photo of an orange left of a carrot"
    )
    assert (
        sanitize_target_rewrite("a photo of a sign with text Hello", "a photo of a sign with text Hello clearly visible")
        == "a photo of a sign with text Hello clearly visible"
    )
    assert (
        sanitize_target_rewrite("a photo of two red apples", "a crisp photo of two red apples on a wooden table")
        == "a crisp photo of two red apples on a wooden table"
    )

    # 3. Non-visual meta-instruction hallucination gated safely to noop
    class _MetaObs:
        def query_image(self, *args, **kwargs):
            return json.dumps(
                {
                    "counts": {"cup": 3},
                    "issue": "Three cups are present, but prompt specifies three cups.",
                    "match": False,
                    "action": "other",
                    "instruction": "Provide a clear and specific prompt that matches the image.",
                    "rewrite": "a photo of three cups",
                    "verdict_conf": 0.9,
                }
            )

    policy = ReflectionPolicy(ReflectionPolicyConfig(confidence_threshold=0.75, compact_schema=True))
    dec = policy.reflect(_MetaObs(), Image.new("RGB", (32, 32)), "a photo of three cups")
    assert dec.outcome == "gated_noop"
    assert dec.gated_by == "non_visual_instruction"
    assert dec.action == "none"


def test_geneval_4rounds_parsers_timing_and_mmdet_summary(tmp_path):
    from scripts.eval_geneval_4rounds import (
        _parse_uig_eval,
        _parse_umm_controller_output,
        _summarize_timing,
    )
    from scripts.score_geneval_mmdet_mp import _format_suite_markdown, summarize_results

    # 1. UiG evaluation output parser
    assert _parse_uig_eval("<think>looks fine</think>\nMATCH: The image successfully represents the prompt.") == (False, "")
    assert _parse_uig_eval("<think>wrong color</think>\nEDIT_NEEDED: Change the car to red.") == (True, "Change the car to red.")
    assert _parse_uig_eval("The image matches the prompt successfully.") == (False, "")

    # 2. UMM-Reflection controller parser
    assert _parse_umm_controller_output(
        "<think>\n[CURRENT_ROUND] Round#0\n[SCORE] 5/10\n[ACTION] edit\n[THINKING] missing apple\n"
        "[SOURCE_IMAGE] Image #0\n</think>\n[EDIT] Add one red apple on the right"
    ) == ("edit", "Add one red apple on the right")
    assert _parse_umm_controller_output(
        "<think>\n[CURRENT_ROUND] Round#1\n[SCORE] 10/10\n[ACTION] done\n[THINKING] complete\n"
        "[SOURCE_IMAGE] Image #1\n</think>\n[EDIT] None"
    ) == ("done", "")
    assert _parse_umm_controller_output(
        "<think>\n[ACTION] edit\n</think>\n[EDIT] None"
    ) == ("done", "")

    # 3. Synchronized timing summarizer (including idempotent resume deduplication)
    tdir = tmp_path / "suite" / "timing_shards"
    tdir.mkdir(parents=True)
    rows = [
        {
            "mode": "reflective",
            "prompt_idx": 0,
            "sample_idx": 0,
            "r1_triggered": True,
            "c_rolled_back": [],
            "c_round_times": {"R0": 10.0, "R1": 14.0, "R2": 16.0},
            "c_round_nfes": {"R0": 80, "R1": 105, "R2": 105},
            "b_round_times": {"R1": 21.0, "R2": 23.0},
            "peak_hbm_gb": 32.5,
        },
        # Duplicate (0, 0) from resumed run supersedes earlier entry
        {
            "mode": "reflective",
            "prompt_idx": 0,
            "sample_idx": 0,
            "r1_triggered": True,
            "c_rolled_back": [1],
            "c_round_times": {"R0": 10.0, "R1": 15.0, "R2": 17.0},
            "c_round_nfes": {"R0": 80, "R1": 108, "R2": 108},
            "b_round_times": {"R1": 22.0, "R2": 24.0},
            "peak_hbm_gb": 33.0,
        },
        {"mode": "native_think", "arm": "Native_Think", "prompt_idx": 0, "sample_idx": 0, "wall_sec": 12.5, "peak_hbm_gb": 29.0},
        {"mode": "uig", "prompt_idx": 0, "sample_idx": 0, "edits_done": 2, "round_times": {"R0": 12.0, "R1": 26.0, "R2": 40.0}, "peak_hbm_gb": 30.0},
        {"mode": "umm_reflection", "arm": "UMM_rl", "prompt_idx": 0, "sample_idx": 0, "edits_done": 1, "parse_valid": True, "round_times": {"R0": 11.0, "R1": 24.0, "R2": 26.0}, "peak_hbm_gb": 31.0},
    ]
    (tdir / "all_r00.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    _summarize_timing(tmp_path / "suite")
    tsumm = json.loads((tmp_path / "suite" / "timing_summary.json").read_text(encoding="utf-8"))
    assert tsumm["arms"]["A_native"]["samples"] == 1
    assert tsumm["arms"]["C_kb_R1"]["mean_wall_sec"] == pytest.approx(15.0)
    assert tsumm["arms"]["C_kb_R1"]["mean_nfe"] == pytest.approx(108.0)
    assert tsumm["arms"]["UiG_R2"]["mean_wall_sec"] == pytest.approx(40.0)
    assert tsumm["arms"]["UMM_rl_R1"]["mean_wall_sec"] == pytest.approx(24.0)
    assert tsumm["diagnostics"]["reflective"]["r1_trigger_rate"] == pytest.approx(1.0)
    assert tsumm["diagnostics"]["reflective"]["r1_rollback_rate_of_triggered"] == pytest.approx(1.0)
    assert tsumm["diagnostics"]["UMM_rl"]["parse_valid_rate"] == pytest.approx(1.0)

    # 4. Official mmdet macro-average summarizer + Markdown leaderboard
    res_path = tmp_path / "mmdet_results.jsonl"
    mmdet_rows = [
        {"filename": "00000/samples/00000.png", "tag": "single_object", "metadata": '{"prompt":"a dog"}', "correct": True},
        {"filename": "00000/samples/00001.png", "tag": "single_object", "metadata": '{"prompt":"a dog"}', "correct": True},
        {"filename": "00001/samples/00000.png", "tag": "counting", "metadata": '{"prompt":"two dogs"}', "correct": True},
        {"filename": "00001/samples/00001.png", "tag": "counting", "metadata": '{"prompt":"two dogs"}', "correct": False},
    ]
    res_path.write_text("\n".join(json.dumps(r) for r in mmdet_rows) + "\n", encoding="utf-8")
    msumm = summarize_results(res_path)
    assert msumm["total_images"] == 4
    assert msumm["total_prompts"] == 2
    assert msumm["correct_images_pct"] == pytest.approx(75.0)
    assert msumm["correct_prompts_pct"] == pytest.approx(100.0)
    assert msumm["tasks"]["single_object"]["accuracy_pct"] == pytest.approx(100.0)
    assert msumm["tasks"]["counting"]["accuracy_pct"] == pytest.approx(50.0)
    assert msumm["overall"] == pytest.approx(75.0)
    md = _format_suite_markdown({"C_kb_R1": msumm}, tsumm["arms"])
    assert "`C_kb_R1`" in md and "`75.00%`" in md and "`15.00 s`" in md



