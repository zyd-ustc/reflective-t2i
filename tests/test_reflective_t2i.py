"""Comprehensive unit tests for the Model-Agnostic Reflective T2I Framework (reflective_t2i_v1)."""

from __future__ import annotations

import json
import random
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
    ReflectionPolicy,
    ReflectionPolicyConfig,
    ReflectiveT2IPipeline,
    TransitionConfig,
)
from qwen_latent_cot.reflective_t2i.editors import (
    LatentLoRAConfig,
    LatentLoRACorrector,
    TokenMaskContext,
    resolve_layer_indices,
)
from qwen_latent_cot.reflective_t2i.generators.base import GeneratorAdapter
from qwen_latent_cot.reflective_t2i.generators.diffusers.sd35 import SD35Adapter, SD35Config
from qwen_latent_cot.reflective_t2i.training import (
    LossConfig,
    ReflectiveCorrectionLoss,
    RolloutConfig,
    build_training_batch_step,
)
from qwen_latent_cot.reflective_t2i.training.train import TrainConfig, training_step


# ---------------------------------------------------------------------------
# 1. Unified LinearFlowGeometry algebraic invariants (clean_x / Z-Image / SD3.5)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pred_type", ["clean_x", "v_to_clean", "v_to_noise"])
@pytest.mark.parametrize("noise_scale", [1.0, 2.0])
def test_linear_flow_geometry_exact_roundtrips(pred_type, noise_scale):
    geom = LinearFlowGeometry(prediction_type=pred_type, noise_scale=noise_scale, t_eps=0.05)
    g = torch.Generator().manual_seed(7)
    x = torch.randn((2, 4, 8, 8), generator=g)
    eps = geom.sample_noise(tuple(x.shape), device=x.device, generator=g)
    p = 0.36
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

    # Strict isochronic reprojection with eta=0 recovers exact z
    z_reproj = geom.compose_state(x_rec, eps_rec, p, eta=0.0)
    assert torch.allclose(z_reproj, z, atol=1e-5)

    # CPS step with eta=0 matches exact deterministic linear path
    z_next = geom.cps_step(z, p, 0.60, x_rec, eta=0.0)
    assert torch.allclose(z_next, geom.interpolate(x, eps, 0.60), atol=1e-5)


def test_trust_region_clip_enforces_rms_bound():
    ref = torch.ones((2, 4, 8, 8))
    delta = torch.full((2, 4, 8, 8), 5.0)
    clipped = LinearFlowGeometry.trust_region_clip(delta, ref, rho=0.5)
    rms = clipped.square().mean(dim=(1, 2, 3)).sqrt()
    assert torch.allclose(rms, torch.full((2,), 0.5), atol=1e-5)


# ---------------------------------------------------------------------------
# 2. Token-masked single-stream S3-DiT LoRA & dual-stream SD3.5 LoRA isolation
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


def test_single_stream_token_masked_lora_zero_init_and_text_isolation():
    torch.manual_seed(0)
    model = _DummyS3DiT(dim=16, n_layers=6)
    x_img = torch.randn(2, 5, 16)
    x_txt = torch.randn(2, 4, 16)
    mask_ctx = TokenMaskContext()

    with torch.no_grad():
        base_img, base_txt = model(x_img, x_txt, mask_ctx)

    cfg = LatentLoRAConfig(
        rank=4,
        layer_scope="middle_third",
        block_prefix="layers",
        include_prefixes=("layers.",),
        exclude_substrings=("context_refiner",),
        target_suffixes=("to_q", "to_k", "to_v", "to_out.0"),
        masked_prefixes=("layers.",),
    )
    corrector = LatentLoRACorrector(model, cfg, num_blocks=6, token_mask_ctx=mask_ctx)

    # Only layers 2 and 3 (middle third of 6) should be wrapped; context_refiner untouched
    assert resolve_layer_indices(6, "middle_third") == {2, 3}
    assert all(name.startswith(("layers.2.", "layers.3.")) for name in corrector.wrapped)
    assert not any("context_refiner" in name for name in corrector.wrapped)

    # Zero-init parity: active corrector == frozen base bit-for-bit
    corrector.set_active(True)
    with torch.no_grad():
        z_img, z_txt = model(x_img, x_txt, mask_ctx)
    assert torch.equal(z_img, base_img)
    assert torch.equal(z_txt, base_txt)

    # Non-zero LoRA weights: image tokens change, text tokens stay EXACTLY identical!
    with torch.no_grad():
        for name, p in corrector.trainable_parameters().items():
            if ".lora_b." in name:
                p.fill_(0.25)

    out_img, out_txt = model(x_img, x_txt, mask_ctx)
    assert not torch.allclose(out_img, base_img)
    assert torch.equal(out_txt, base_txt)

    # Text-only loss must produce ZERO gradient on LoRA parameters!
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


class _DummySD3Block(nn.Module):
    def __init__(self, dim: int = 8):
        super().__init__()
        self.attn = SimpleNamespace(
            to_q=nn.Linear(dim, dim),
            to_k=nn.Linear(dim, dim),
            to_v=nn.Linear(dim, dim),
            to_out=nn.ModuleList([nn.Linear(dim, dim)]),
            add_q_proj=nn.Linear(dim, dim),
            add_k_proj=nn.Linear(dim, dim),
            add_v_proj=nn.Linear(dim, dim),
            to_add_out=nn.Linear(dim, dim),
        )
        # Register as proper nn.Module submodules
        attn_mod = nn.Module()
        for k, v in self.attn.__dict__.items():
            setattr(attn_mod, k, v)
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


def test_sd35_adapter_wraps_only_image_stream_and_splits_clip_t5_conditions():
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
            layer_scope="middle_third",
            include_ff=False,
            include_text_kv=False,
            include_adaln=False,
        ),
    )
    assert adapter.corrector is not None
    wrapped_names = list(adapter.corrector.wrapped.keys())
    assert len(wrapped_names) == 8  # 2 middle blocks * 4 image attn projections
    assert all("add_" not in n and "ff_context" not in n for n in wrapped_names)

    adapter.encode_edit_condition(
        feedback="Remove 1 hotdog so that it contains 5 instead of 6",
        original_prompt="Five hotdogs on a plate",
        target_rewrite="A photo of five hotdogs on a plate",
        condition_mode="native_prompt_plus_feedback",
    )
    assert recorded["clip"] == "A photo of five hotdogs on a plate"
    assert "Original: Five hotdogs on a plate" in recorded["t5"]
    assert "Remove 1 hotdog" in recorded["t5"]


# ---------------------------------------------------------------------------
# 3. Window-Bounded Flow Bridge & Velocity + Spatial-Gradient L1 Loss
# ---------------------------------------------------------------------------


def test_window_bridge_exact_endpoints_background_identity_and_reanchor():
    gen = _StubFlowGenerator()
    source = torch.zeros((2, 4, 2, 2))
    target = source.clone()
    target[:, :, 0, 0] = 2.0  # Localized edit; remaining 3 spatial cells stay unchanged (T == S)
    edit_cond = gen.encode_prompt("Edit request: add object")
    null_cond = gen.encode_prompt(None)

    # 1. Exact linear bridge invariants: noise coeff == (1 - tau), endpoint lands on b_{p_stop},
    #    and unchanged cells satisfy v_target == S - eps identically.
    cfg = RolloutConfig(
        read_progress=0.32,
        train_max_progress=0.56,
        bridge_start_prob=0.0,
        rollout_prob=0.0,
        edit_prompt_dropout=0.0,
    )
    batch = build_training_batch_step(gen, source, target, edit_cond, null_cond, cfg, rng=random.Random(7))
    b_stop = gen.geometry.interpolate(target, batch.eps, 0.56)
    reconstructed_end = batch.state + (batch.stop_progress - batch.progress) * batch.v_target
    assert torch.allclose(reconstructed_end, b_stop, atol=1e-5)
    # Unchanged background cells have exact native velocity S - eps
    assert torch.allclose(batch.v_target[:, :, 1, 1], source[:, :, 1, 1] - batch.eps[:, :, 1, 1], atol=1e-5)

    # 2. Exact implied clean target recovers T noise-free when predicted_v == v_target
    loss_fn = ReflectiveCorrectionLoss(LossConfig(delta_weight_lambda=1.0, delta_weight_max=3.0, grad_l1_lambda=0.25))
    perfect_v = batch.v_target.clone().requires_grad_(True)
    loss_zero, stats_zero = loss_fn(
        perfect_v,
        batch.v_target,
        state=batch.state,
        progress=batch.progress,
        stop_progress=batch.stop_progress,
        eps=batch.eps,
        target_clean=batch.clean_target,
        source_clean=source,
    )
    assert float(loss_zero.item()) == pytest.approx(0.0, abs=1e-5)
    assert stats_zero["pred_grad_ratio"] == pytest.approx(1.0, abs=1e-4)

    # 3. Noisy/blurred prediction produces finite loss and strictly higher grad on edited region
    blurred_v = (batch.v_target * 0.5).detach().requires_grad_(True)
    loss_blur, stats_blur = loss_fn(
        blurred_v,
        batch.v_target,
        state=batch.state,
        progress=batch.progress,
        stop_progress=batch.stop_progress,
        eps=batch.eps,
        target_clean=batch.clean_target,
        source_clean=source,
    )
    assert torch.isfinite(loss_blur)
    assert stats_blur["loss_grad"] > 0.0
    loss_blur.backward()
    assert torch.isfinite(blurred_v.grad).all()
    assert blurred_v.grad[:, :, 0, 0].abs().mean() > blurred_v.grad[:, :, 1, 1].abs().mean()

    # 4. Multi-step rollout re-anchor velocity lands strictly on b_{p_stop} and cancels 1/(p_stop - tau)
    cfg_rollout = RolloutConfig(
        read_progress=0.32,
        train_max_progress=0.56,
        rollout_prob=1.0,
        rollout_warmup_steps=0,
        rollout_max_steps=3,
        edit_prompt_dropout=0.0,
    )
    batch_rollout = build_training_batch_step(gen, source, target, edit_cond, null_cond, cfg_rollout, step=10, rng=random.Random(11))
    assert batch_rollout.stats["branch"] == "rollout_reanchor"
    b_stop_rollout = gen.geometry.interpolate(target, batch_rollout.eps, 0.56)
    assert torch.allclose(
        batch_rollout.state + (batch_rollout.stop_progress - batch_rollout.progress) * batch_rollout.v_target,
        b_stop_rollout,
        atol=1e-5,
    )
    probe_v = torch.zeros_like(batch_rollout.v_target)
    lhs = batch_rollout.vel_loss_scale * (probe_v - batch_rollout.v_target)
    rhs = (batch_rollout.state + (batch_rollout.stop_progress - batch_rollout.progress) * probe_v - b_stop_rollout) / (0.56 - 0.32)
    assert torch.allclose(lhs, rhs, atol=1e-5)


# ---------------------------------------------------------------------------
# 4. ReflectionPolicy: Task-agnostic single-pass JSON audit + confidence gate
# ---------------------------------------------------------------------------


class _ScriptedObserver(ObserverBackend):
    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.calls = 0

    def query_image(self, image, prompt, *, system_prompt=None, max_new_tokens=384, temperature=0.0) -> str:
        resp = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        return resp


def test_reflection_policy_task_agnostic_single_pass_gating():
    img = Image.new("RGB", (32, 32), (128, 128, 128))
    policy = ReflectionPolicy(ReflectionPolicyConfig(confidence_threshold=0.75))

    # 1. High-confidence edit passes in a single VLM call regardless of action type
    obs_edit = _ScriptedObserver(
        [
            "<think>checking</think>\n```json\n"
            + json.dumps(
                {
                    "observed_objects": [{"name": "bee", "count": 1}],
                    "missing_or_wrong": ["missing 1 bee"],
                    "match": False,
                    "action": "add",
                    "instruction": "Add 1 bee on the open grass on the right; keep everything else unchanged.",
                    "target_rewrite": "Two bees on grass",
                    "confidence": 0.88,
                }
            )
            + "\n```"
        ]
    )
    dec = policy.reflect(obs_edit, img, "a photo of two bees")
    assert dec.outcome == "edit"
    assert dec.action == "add"
    assert obs_edit.calls == 1

    # 2. Low confidence triggers gated_noop in 1 call
    obs_low_conf = _ScriptedObserver(
        [
            json.dumps(
                {
                    "match": False,
                    "action": "attr",
                    "instruction": "Change the red cup to blue.",
                    "confidence": 0.40,
                }
            )
        ]
    )
    dec2 = policy.reflect(obs_low_conf, img, "a photo of a blue cup")
    assert dec2.outcome == "gated_noop"
    assert dec2.gated_by == "low_confidence"
    assert obs_low_conf.calls == 1

    # 3. Satisfied response exits cleanly
    obs_ok = _ScriptedObserver([json.dumps({"match": True, "action": "none", "instruction": "", "confidence": 0.95})])
    dec3 = policy.reflect(obs_ok, img, "a photo of a blue cup")
    assert dec3.outcome == "satisfied"
    assert obs_ok.calls == 1


# ---------------------------------------------------------------------------
# 5. End-to-end Pipeline (all 5 causal arms A-E) + rollout training_step
# ---------------------------------------------------------------------------


class _StubFlowGenerator(GeneratorAdapter):
    def __init__(self):
        self._geom = LinearFlowGeometry(prediction_type="v_to_clean", noise_scale=1.0, t_eps=0.05)
        self._device = torch.device("cpu")
        self.backbone = nn.Sequential(nn.Linear(16, 16))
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
        return [i / 10.0 for i in range(11)]

    def sample_initial_noise(self, *, seed: int, batch_size: int = 1) -> torch.Tensor:
        g = torch.Generator().manual_seed(seed)
        return self._geom.sample_noise((batch_size, 4, 2, 2), device=self._device, generator=g)

    def encode_prompt(self, text: str | None) -> ConditionBundle:
        bias = 0.0 if text is None else (sum(ord(c) for c in text) % 17) / 17.0
        return ConditionBundle(raw_text=text, payload=torch.tensor(bias, dtype=torch.float32))

    def encode_clean(self, rgb_minus1_1: torch.Tensor) -> torch.Tensor:
        return rgb_minus1_1[:, :4, :2, :2] if rgb_minus1_1.shape[1] >= 4 else rgb_minus1_1.mean(dim=1, keepdim=True).repeat(1, 4, 1, 1)[:, :, :2, :2]

    def decode_preview(self, clean_tensor: torch.Tensor) -> Image.Image:
        return Image.new("RGB", (16, 16), (120, 120, 120))

    def predict_clean(self, z, p, cond, *, use_corrector=False) -> torch.Tensor:
        self.corrector.set_active(bool(use_corrector))
        bsz = z.shape[0]
        flat = z.float().reshape(bsz, 1, 16) + float(cond.payload) * 0.1
        out = self.layers[0](flat).reshape_as(z)
        self.corrector.set_active(False)
        return self._geom.to_clean(z, p, out)


def test_end_to_end_pipeline_all_five_arms_and_rollout_training_step():
    gen = _StubFlowGenerator()
    # Give LoRA non-zero B so correction actually alters the trajectory
    with torch.no_grad():
        for name, p in gen.corrector.trainable_parameters().items():
            if ".lora_b." in name:
                p.fill_(0.1)

    obs = _ScriptedObserver(
        [
            json.dumps(
                {
                    "observed_objects": [{"name": "apple", "count": 1}],
                    "match": False,
                    "action": "add",
                    "instruction": "Add 1 red apple on the right; keep everything else unchanged.",
                    "target_rewrite": "Two red apples on a table",
                    "confidence": 0.95,
                }
            ),
        ]
    )
    pipe = ReflectiveT2IPipeline(
        gen,
        obs,
        PipelineConfig(
            read_progress=0.36,
            stop_progress=0.60,
            lookahead_steps=3,
            max_corrections=1,
            transition=TransitionConfig(
                read_progress=0.36,
                stop_progress=0.60,
                edit_cfg_scale=1.0,
                trust_region_rho=0.65,
            ),
        ),
    )

    res_a = pipe.run("a photo of two red apples", seed=42, arm="A_native")
    assert not res_a.telemetry["triggered"]

    obs_b = _ScriptedObserver(list(obs.responses))
    pipe.observer = obs_b
    res_b = pipe.run("a photo of two red apples", seed=42, arm="B_rewrite_resample")
    assert res_b.telemetry["triggered"]

    obs_c = _ScriptedObserver(list(obs.responses))
    pipe.observer = obs_c
    res_c = pipe.run("a photo of two red apples", seed=42, arm="C_reflective")
    assert res_c.telemetry["triggered"]
    assert res_c.transitions[0].telemetry["transition"] == "window_bridge"
    assert res_c.transitions[0].state.progress == pytest.approx(0.60)

    res_d = pipe.run("a photo of two red apples", seed=42, arm="D_oracle_feedback", oracle_instruction="Add 1 red apple.")
    res_e = pipe.run("a photo of two red apples", seed=42, arm="E_shuffled_feedback", shuffled_instruction="Change sky to green.")
    assert not torch.allclose(res_d.final_tensor, res_e.final_tensor)

    # Verify re-anchor rollout + S-anchored dropout + backward pass updates ONLY LoRA params
    base_snapshot = {
        n: p.detach().clone()
        for n, p in gen.layers.named_parameters()
        if "lora_" not in n
    }
    sample = {
        "uid": "demo_1",
        "source_rgb": torch.zeros(3, 4, 4),
        "target_rgb": torch.ones(3, 4, 4),
        "valid": torch.ones(1, 4, 4),
        "edit_instruction": "Add 1 red apple.",
        "original_prompt": "One red apple.",
        "target_caption": "Two red apples.",
        "semantic_task": "count",
    }
    loss_fn = ReflectiveCorrectionLoss(LossConfig())
    t_cfg_rollout = TrainConfig(
        rollout=RolloutConfig(rollout_prob=1.0, rollout_warmup_steps=0, edit_prompt_dropout=0.0),
    )
    loss_rollout, metrics_rollout = training_step(gen, sample, loss_fn, t_cfg_rollout, step=10, rng=random.Random(1))
    assert metrics_rollout["rollout_used"] == 1
    assert torch.isfinite(loss_rollout)
    loss_rollout.backward()

    t_cfg_drop = TrainConfig(
        rollout=RolloutConfig(edit_prompt_dropout=1.0),
    )
    _, metrics_drop = training_step(gen, sample, loss_fn, t_cfg_drop, step=10, rng=random.Random(2))
    assert metrics_drop["branch"] == "dropout_identity"
    assert metrics_drop["prompt_dropped"] == 1

    # Frozen base weights must remain untouched and have zero grad
    for n, p in gen.layers.named_parameters():
        if "lora_" not in n:
            assert p.grad is None
            assert torch.equal(p.detach(), base_snapshot[n])


def test_compile_concise_imperative_uniform_trimming():
    from qwen_latent_cot.reflective_t2i.core import compile_concise_imperative

    compound = "Add 1 backpack on the left; keep everything else unchanged. Add 2 rabbits on the right."
    assert compile_concise_imperative(compound) == "Add 1 backpack on the left."
    assert compile_concise_imperative("Change the red cup to blue; keep everything else unchanged.") == "Change the red cup to blue."


def test_reflection_policy_compact_schema_preserves_gating_and_fields():
    policy = ReflectionPolicy(ReflectionPolicyConfig(compact_schema=True))
    obs = _ScriptedObserver(
        [
            json.dumps(
                {
                    "counts": {"apple": 2},
                    "match": False,
                    "action": "add",
                    "instruction": "Add 1 apple on the right",
                    "rewrite": "Three apples on a table",
                    "conf": 0.92,
                }
            ),
        ]
    )
    dec = policy.reflect(obs, Image.new("RGB", (16, 16)), "A photo of three apples")
    assert dec.outcome == "edit"
    assert dec.action == "add"
    assert dec.target_rewrite == "Three apples on a table"
    assert dec.confidence == pytest.approx(0.92)
    assert obs.calls == 1


def test_sd35_interior_scope_ff_text_kv_and_ema_checkpoint(tmp_path):
    from qwen_latent_cot.reflective_t2i.training.train import train_corrector

    # 1. Verify interior scope drops fragile outer 10% blocks
    assert resolve_layer_indices(38, "interior") == set(range(3, 35))
    assert resolve_layer_indices(30, "interior") == set(range(3, 27))
    assert resolve_layer_indices(6, "interior") == {1, 2, 3, 4}

    # 2. Verify SD35Config with include_ff + include_text_kv + custom alpha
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

    adapter = SD35Adapter(
        _DummyPipe(),
        SD35Config(
            width=64,
            height=64,
            lora_rank=4,
            lora_alpha=2.0,
            layer_scope="interior",
            include_ff=True,
            include_text_kv=True,
        ),
    )
    wrapped = adapter.corrector.wrapped
    # 4 interior blocks * (4 image attn + 2 image ff + 2 text kv) = 32 modules
    assert len(wrapped) == 32
    assert all(not n.startswith(("transformer_blocks.0.", "transformer_blocks.5.")) for n in wrapped)
    assert any("ff.net.0.proj" in n for n in wrapped)
    assert any("add_k_proj" in n for n in wrapped)
    assert all("add_q_proj" not in n and "to_add_out" not in n and "ff_context" not in n for n in wrapped)
    # Default use_rslora=True -> alpha / sqrt(rank) = 2.0 / sqrt(4) = 1.0
    assert all(mod.scalings["corrector"] == pytest.approx(1.0) for mod in wrapped.values())

    # 3. Verify EMA shadow weights are saved alongside raw corrector.pt and differ after updates
    gen = _StubFlowGenerator()
    sample = {
        "uid": "ema_1",
        "source_rgb": torch.zeros(3, 4, 4),
        "target_rgb": torch.ones(3, 4, 4),
        "valid": torch.ones(1, 4, 4),
        "edit_instruction": "Add 1 red apple.",
        "original_prompt": "One red apple.",
        "target_caption": "Two red apples.",
        "semantic_task": "count",
    }
    train_corrector(
        gen,
        [sample, sample, sample],
        TrainConfig(lr=1e-2, warmup_steps=0, ema_decay=0.9, save_every=2, log_every=10),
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


def test_rewind_matches_state_and_marginal_noise_scale():
    from qwen_latent_cot.reflective_t2i.training.rollout import manifold_preserving_rewind_noise

    src, eps, xi = torch.randn(3, 1, 2, 3, 4)
    refreshed, alpha, beta = manifold_preserving_rewind_noise(eps, xi, .24, .16)
    actual = alpha * (.24 * src + .76 * eps) + beta * xi
    torch.testing.assert_close(actual, .16 * src + .84 * refreshed)
    assert (alpha * .76) ** 2 + beta ** 2 == pytest.approx(.84 ** 2)


def test_rewound_bridge_endpoint_and_rank_forward_count():
    geom = LinearFlowGeometry()
    src, tar = torch.randn(2, 1, 2, 3, 4)
    cfg = RolloutConfig(read_progress=.24, train_max_progress=.52, rewind_min_progress=.16,
                        rewind_prob=1, rollout_prob=1, rollout_warmup_steps=0, edit_prompt_dropout=0)
    calls = []

    def predict(z, p, cond, **kwargs):
        calls.append(p)
        return torch.zeros_like(z)

    adapter = SimpleNamespace(geometry=geom, predict_v_clean=predict)
    counts = []
    for action in ('move', 'attr'):
        calls.clear()
        batch = build_training_batch_step(adapter, src, tar, None, None, cfg, rng=random.Random(2), semantic_task=action)
        endpoint = geom.interpolate(tar, batch.eps, .52)
        torch.testing.assert_close(batch.state + (.52-batch.progress)*batch.v_target, endpoint)
        assert batch.stats['rewound'] == int(action == 'move')
        assert batch.vel_loss_scale == pytest.approx((.52-batch.progress)/(.52-calls[0]))
        counts.append(len(calls))
    assert counts[0] == counts[1] > 0


def test_move_oversample_only_duplicates_moves(tmp_path):
    from qwen_latent_cot.reflective_t2i.training.dataset import ReflectiveEditPairDataset

    path = tmp_path / 'pairs.jsonl'
    path.write_text(''.join(json.dumps({'uid': a, 'task': a, 'source_image': 's.png', 'target_image': 't.png', 'instruction': 'Change this'}) + '\n' for a in ('move', 'attr')))
    ds = ReflectiveEditPairDataset(str(path), width=16, height=16, move_oversample=3)
    assert [r['uid'] for r in ds.rows].count('move') == 3
    assert [r['uid'] for r in ds.rows].count('attr') == 1


def test_progressive_reflective_escalation_stays_fwd_or_escalates_to_rewind():
    gen = _StubFlowGenerator()
    with torch.no_grad():
        for name, p in gen.corrector.trainable_parameters().items():
            if ".lora_b." in name:
                p.fill_(0.1)

    tcfg = TransitionConfig(
        read_progress=0.24,
        stop_progress=0.52,
        restart_progress=0.26,
        restart_source="native_tail",
        restart_target_std=(1.0, 1.0, 1.0, 1.0),
        restart_adain_max_scale=1.8,
        edit_cfg_scale=1.0,
    )
    pcfg = PipelineConfig(
        read_progress=0.24,
        stop_progress=0.52,
        lookahead_steps=3,
        reuse_preview_step=False,
        guidance_scale=4.0,
        escalation_rewind_progress=0.16,
        transition=tcfg,
    )

    edit_json = json.dumps(
        {
            "match": False,
            "action": "move",
            "instruction": "Move the cow to the right of the laptop.",
            "target_rewrite": "A laptop to the left of a cow.",
            "confidence": 0.92,
        }
    )
    sat_json = json.dumps({"match": True, "action": "none", "instruction": "", "confidence": 0.95})

    # Case 1: Forward edit passes observer verification -> no rewind escalation
    obs_pass = _ScriptedObserver([edit_json, sat_json])
    res_pass = ReflectiveT2IPipeline(gen, obs_pass, pcfg).run("a laptop left of a cow", seed=42, arm="C_reflective")
    assert obs_pass.calls == 2
    assert res_pass.telemetry["triggered"] is True
    assert res_pass.telemetry["escalated"] is False
    assert res_pass.telemetry["num_corrections"] == 1
    assert len(res_pass.transitions) == 1
    assert res_pass.transitions[0].telemetry["rewound"] is False
    assert res_pass.transitions[0].telemetry["start_progress"] == pytest.approx(0.24)
    assert res_pass.transitions[0].telemetry["output_progress"] == pytest.approx(0.26)

    # Case 2: Forward edit still unsatisfied -> escalates from z_{p0} to shallow rewind 0.16
    obs_esc = _ScriptedObserver([edit_json, edit_json])
    res_esc = ReflectiveT2IPipeline(gen, obs_esc, pcfg).run("a laptop left of a cow", seed=42, arm="C_reflective")
    assert obs_esc.calls == 2
    assert res_esc.telemetry["triggered"] is True
    assert res_esc.telemetry["escalated"] is True
    assert res_esc.telemetry["num_corrections"] == 2
    assert len(res_esc.transitions) == 2
    assert res_esc.transitions[0].telemetry["rewound"] is False
    assert res_esc.transitions[1].telemetry["rewound"] is True
    assert res_esc.transitions[1].telemetry["start_progress"] == pytest.approx(0.16)
    assert res_esc.transitions[1].telemetry["output_progress"] == pytest.approx(0.26)
    assert not torch.allclose(res_pass.final_tensor, res_esc.final_tensor)


def test_euler_three_step_lookahead_reduces_nfe():
    gen = _StubFlowGenerator()
    orig_predict = gen.predict_clean
    calls = {"n": 0}

    def counting_predict(*args, **kwargs):
        calls["n"] += 1
        return orig_predict(*args, **kwargs)

    gen.predict_clean = counting_predict  # type: ignore[method-assign]

    sat_json = json.dumps({"match": True, "action": "none", "instruction": "", "confidence": 0.95})
    cfg_heun4 = PipelineConfig(
        read_progress=0.24,
        stop_progress=0.52,
        lookahead_steps=4,
        lookahead_use_heun=True,
        reuse_preview_step=False,
        guidance_scale=4.0,
        escalation_rewind_progress=0.16,
    )
    cfg_euler3 = PipelineConfig(
        read_progress=0.24,
        stop_progress=0.52,
        lookahead_steps=3,
        lookahead_use_heun=False,
        reuse_preview_step=False,
        guidance_scale=4.0,
        escalation_rewind_progress=0.16,
    )

    calls["n"] = 0
    ReflectiveT2IPipeline(gen, _ScriptedObserver([sat_json]), cfg_heun4).run("a red apple", seed=7, arm="C_reflective")
    nfe_heun4 = calls["n"]

    calls["n"] = 0
    ReflectiveT2IPipeline(gen, _ScriptedObserver([sat_json]), cfg_euler3).run("a red apple", seed=7, arm="C_reflective")
    nfe_euler3 = calls["n"]

    assert nfe_euler3 < nfe_heun4


def test_u15_gen_corrector_lora_und_isolation():
    from qwen_latent_cot.reflective_t2i.generators.u15 import U15Adapter, U15Config, U15GenCorrector

    class _DummyU15Attn(nn.Module):
        def __init__(self, d=8):
            super().__init__()
            self.q_proj = nn.Linear(d, d)  # UND projection (must stay frozen)
            self.q_proj_mot_gen = nn.Linear(d, d)
            self.k_proj_mot_gen = nn.Linear(d, d)
            self.v_proj_mot_gen = nn.Linear(d, d)
            self.o_proj_mot_gen = nn.Linear(d, d)

    class _DummyU15Mlp(nn.Module):
        def __init__(self, d=8):
            super().__init__()
            self.gate_proj = nn.Linear(d, d)
            self.up_proj = nn.Linear(d, d)
            self.down_proj = nn.Linear(d, d)

    class _DummyU15Layer(nn.Module):
        def __init__(self, d=8):
            super().__init__()
            self.self_attn = _DummyU15Attn(d)
            self.mlp_mot_gen = _DummyU15Mlp(d)

        def forward(self, hidden, **_kwargs):
            a = self.self_attn
            m = self.mlp_mot_gen
            h = a.o_proj_mot_gen(a.q_proj_mot_gen(hidden) + a.k_proj_mot_gen(hidden) + a.v_proj_mot_gen(hidden))
            return hidden + 0.1 * m.down_proj(m.gate_proj(h) + m.up_proj(h))

    class _DummyU15Model(nn.Module):
        def __init__(self, d=8):
            super().__init__()
            self.config = SimpleNamespace(t_eps=0.05)
            self.patch_size = 2
            self.downsample_ratio = 1
            self.noise_scale = 1.0
            self.noise_scale_mode = "fixed"
            self.noise_scale_max_value = 4.0
            self.add_noise_scale_embedding = False
            self.use_pixel_head = True
            self.use_deep_fm_head = False
            self.language_model = nn.Module()
            self.language_model.model = nn.Module()
            self.language_model.model.layers = nn.ModuleList([_DummyU15Layer(d) for _ in range(2)])
            self.language_model.model.norm_mot_gen = nn.LayerNorm(d)
            emb = nn.Module()
            emb.patch_embedding = nn.Linear(d, d)
            vis = nn.Module()
            vis.embeddings = emb
            self.fm_modules = nn.ModuleDict(
                {
                    "vision_model_mot_gen": vis,
                    "timestep_embedder": nn.Linear(1, d),
                    "fm_head": nn.Conv2d(d, 3, 1),
                }
            )

        def patchify(self, x, p, channel_first=True):
            return x

        def extract_feature(self, flat_pixels, gen_model=True, grid_hw=None):
            return torch.zeros((1, 4, 8), dtype=torch.float32)

    class _DummyU15Runtime:
        def __init__(self):
            self.model = _DummyU15Model(8)
            self.decoder = self.model.language_model.model
            self.device = torch.device("cpu")
            self.height = 4
            self.width = 4
            self.patch = 2
            self.grid = (2, 2)
            self.tokens = 4

        def noise_scale(self):
            return 1.0

        def times(self):
            return [0.0, 0.25, 0.5, 0.75, 1.0]

        def prefix(self, text):
            return SimpleNamespace(cache=None, indexes=None)

    # LoRA mode: zero-init parity, UND stays frozen, legacy {"weights": ...} load works
    rt_lora = _DummyU15Runtime()
    ad_lora = U15Adapter(rt_lora, U15Config(width=4, height=4, lora_rank=2))
    assert isinstance(ad_lora.corrector, U15GenCorrector)
    assert all("q_proj." not in k for k in ad_lora.corrector.trainable_parameters())
    assert not rt_lora.decoder.layers[0].self_attn.q_proj.weight.requires_grad
    sd_lora = ad_lora.corrector.state_dict_trainable()
    ad_lora.corrector.load_state_dict_trainable({"weights": sd_lora}, strict=True)


def test_canonical_three_backbone_configs_and_calibrated_priors():
    from pathlib import Path
    from qwen_latent_cot.reflective_t2i.generators import (
        SD35_NATIVE_LATENT_STD,
        U15_NATIVE_PIXEL_STD,
        Z_IMAGE_NATIVE_LATENT_STD,
    )

    cfg_dir = Path(__file__).resolve().parents[1] / "configs" / "reflective_t2i"
    expected = {
        "z_image.json": ("z_image_s3dit", 16, Z_IMAGE_NATIVE_LATENT_STD),
        "sd35.json": ("diffusers_sd35", 16, SD35_NATIVE_LATENT_STD),
        "sensenova_u15.json": ("sensenova_u15", 3, U15_NATIVE_PIXEL_STD),
    }
    assert sorted(p.name for p in cfg_dir.glob("*.json")) == sorted(expected.keys())
    for fname, (adapter_name, ch, prior) in expected.items():
        cfg = json.loads((cfg_dir / fname).read_text(encoding="utf-8"))
        assert cfg["protocol"] == "reflective_t2i_v1"
        assert cfg["generator"]["adapter"] == adapter_name
        assert cfg["corrector"]["mode"] == "lora"
        assert cfg["corrector"]["rank"] == 96
        assert cfg["corrector"]["condition_mode"] == "native_prompt_plus_feedback"
        assert len(prior) == ch
        ocfg = cfg["observer"]
        assert ocfg["max_new_tokens"] == 144
        assert ocfg["disable_thinking"] is True
        rcfg = cfg["reflection"]
        assert rcfg["compact_schema"] is True
        assert rcfg["lookahead_steps"] == 2
        assert rcfg["lookahead_use_heun"] is False
        assert rcfg["reuse_preview_step"] is True
        assert "include_region_hint" not in rcfg
        assert rcfg["use_rewrite_in_tail"] is True
        assert rcfg["restart_progress"] is None
        assert 0.0 < rcfg["rewind_progress"] < rcfg["read_progress"] < rcfg["stop_progress"] < 1.0
        tcfg = cfg["training"]
        assert tcfg["ema_decay"] > 0.0
        assert tcfg["loss_mode"] == "vel_mse"
        assert tcfg["grad_l1_lambda"] == pytest.approx(0.0)
        assert tcfg["rewind_min_progress"] == pytest.approx(rcfg["rewind_progress"])
        assert tcfg["rewind_prob"] == pytest.approx(tcfg["rewind_non_move_prob"])
        assert tcfg["move_oversample"] == 1


@pytest.mark.parametrize("noise_scale", [1.0, 2.0])
def test_manifold_preserving_rewind_and_channel_std_calibration(noise_scale):
    geom = LinearFlowGeometry(prediction_type="v_to_clean", noise_scale=noise_scale)
    g = torch.Generator().manual_seed(17)
    x = torch.randn((32, 4, 8, 8), generator=g)
    eps = geom.sample_noise(tuple(x.shape), device=x.device, generator=g)
    z_p0 = geom.interpolate(x, eps, 0.24)
    z_rew = geom.manifold_preserving_rewind(z_p0, 0.24, 0.16, generator=torch.Generator().manual_seed(29))
    residual_noise = (z_rew - 0.16 * x) / (1.0 - 0.16)
    assert abs(float(residual_noise.std().item()) - noise_scale) < 0.05

    with pytest.raises(ValueError):
        geom.manifold_preserving_rewind(z_p0, 0.24, 0.30)

    collapsed = torch.randn((1, 4, 16, 16), generator=torch.Generator().manual_seed(5))
    collapsed[:, 0] = collapsed[:, 0] * 0.25 + 3.0
    collapsed[:, 1] = collapsed[:, 1] * 2.0 - 1.0
    target = (1.0, 1.0, 1.0, 1.0)
    cal, ratio = geom.calibrate_channel_std(collapsed, target, min_scale=1.0, max_scale=1.8)
    assert ratio > 0.0
    # Collapsed channel boosted by clamped 1.8x while preserving its spatial mean
    assert float(cal[:, 0].mean().item()) == pytest.approx(float(collapsed[:, 0].mean().item()), abs=1e-5)
    assert float(cal[:, 0].std().item()) == pytest.approx(float(collapsed[:, 0].std().item()) * 1.8, rel=1e-4)
    # Already-sharp channel (> target_std) stays untouched (upward-only)
    assert torch.allclose(cal[:, 1], collapsed[:, 1], atol=1e-6)


@pytest.mark.parametrize("restart_source", ["native_tail", "exit_clean"])
def test_transition_and_pipeline_with_shallow_rewind_and_restart_projection(restart_source):
    gen = _StubFlowGenerator()
    with torch.no_grad():
        for name, p in gen.corrector.trainable_parameters().items():
            if ".lora_b." in name:
                p.fill_(0.1)

    tcfg = TransitionConfig(
        read_progress=0.30,
        stop_progress=0.60,
        rewind_progress=0.20,
        restart_progress=0.26,
        restart_source=restart_source,
        restart_target_std=(1.0, 1.0, 1.0, 1.0),
        restart_adain_max_scale=1.8,
        edit_cfg_scale=1.0,
    )
    pipe = ReflectiveT2IPipeline(
        gen,
        None,
        PipelineConfig(
            read_progress=0.30,
            stop_progress=0.60,
            guidance_scale=4.0,
            transition=tcfg,
        ),
    )
    res = pipe.run(
        "a photo of a laptop left of a cow",
        seed=42,
        arm="D_oracle_feedback",
        oracle_instruction="Move the cow to the right of the laptop.",
    )
    assert res.telemetry["triggered"] is True
    assert len(res.transitions) == 1
    tel = res.transitions[0].telemetry
    assert tel["transition"] == "window_bridge_restart"
    assert tel["rewound"] is True
    assert tel["start_progress"] == pytest.approx(0.20)
    assert tel["output_progress"] == pytest.approx(0.26)
    assert tel["restart_progress"] == pytest.approx(0.26)
    assert tel["restart_source"] == restart_source
    assert tel["restart_std_ratio"] is not None
    assert res.transitions[0].state.progress == pytest.approx(0.26)
    assert torch.isfinite(res.final_tensor).all()


def test_p0_self_ref_calibration_spatial_noise_blend_and_fast_draft():
    geom = LinearFlowGeometry(prediction_type="v_to_clean", noise_scale=1.5)
    g = torch.Generator().manual_seed(99)
    x_ref = torch.randn((2, 4, 16, 16), generator=g) * 0.6
    x_edit = x_ref.clone()
    x_edit[:, :, 2:8, 2:8] = x_edit[:, :, 2:8, 2:8] * 0.3 + 1.2

    mask = geom.spatial_diff_mask(x_edit, x_ref)
    assert mask.shape == (2, 1, 16, 16)
    assert float(mask[:, :, 4:6, 4:6].mean().item()) > float(mask[:, :, 12:15, 12:15].mean().item())

    x_cal, ratio = geom.calibrate_self_referenced_std(x_edit, x_ref, mask=mask, max_scale=1.45)
    assert ratio > 0.0
    # Untouched corner stays identical where mask == 0
    assert torch.allclose(x_cal[:, :, 14:, 14:], x_edit[:, :, 14:, 14:], atol=1e-4)

    # Variance-preserving noise blend keeps exact marginal noise_scale across arbitrary mask values
    eps_a = geom.sample_noise((64, 4, 16, 16), device=x_ref.device, generator=torch.Generator().manual_seed(1))
    eps_b = geom.sample_noise((64, 4, 16, 16), device=x_ref.device, generator=torch.Generator().manual_seed(2))
    blended = geom.variance_preserving_noise_blend(eps_a, eps_b, mask[:1].expand(64, -1, -1, -1))
    assert abs(float(blended.std().item()) - 1.5) < 0.04


def test_p0_reuse_preview_fast_draft_rewrite_tail_and_direct_routing():
    from qwen_latent_cot.reflective_t2i.core import compile_concise_imperative

    assert compile_concise_imperative("Add 1 yellow duck") == "Add 1 yellow duck."
    assert compile_concise_imperative("Add 1 yellow duck on the left; keep everything else unchanged.") == "Add 1 yellow duck on the left."

    gen = _StubFlowGenerator()
    with torch.no_grad():
        for name, p in gen.corrector.trainable_parameters().items():
            if ".lora_b." in name:
                p.fill_(0.1)

    # Verify reuse_preview_step saves 2 NFEs on untriggered prompts while producing bit-identical native image
    calls = {"n": 0}
    orig_pred = gen.predict_clean

    def count_pred(*a, **kw):
        calls["n"] += 1
        return orig_pred(*a, **kw)

    gen.predict_clean = count_pred  # type: ignore[method-assign]
    sat = json.dumps({"counts": {"apple": 2}, "match": True, "action": "none", "instruction": "", "rewrite": "", "hint": "", "conf": 0.96})

    calls["n"] = 0
    res_old = ReflectiveT2IPipeline(
        gen,
        _ScriptedObserver([sat]),
        PipelineConfig(
            read_progress=0.30,
            stop_progress=0.40,
            lookahead_steps=3,
            reuse_preview_step=False,
            transition=TransitionConfig(read_progress=0.30, stop_progress=0.40, rewind_progress=0.10, restart_progress=None),
        ),
    ).run("two red apples", seed=11, arm="C_reflective")
    nfe_old = calls["n"]

    calls["n"] = 0
    res_reuse = ReflectiveT2IPipeline(
        gen,
        _ScriptedObserver([sat]),
        PipelineConfig(
            read_progress=0.30,
            stop_progress=0.40,
            lookahead_steps=3,
            reuse_preview_step=True,
            transition=TransitionConfig(read_progress=0.30, stop_progress=0.40, rewind_progress=0.10, restart_progress=None),
            reflection=ReflectionPolicyConfig(compact_schema=True),
        ),
    ).run("two red apples", seed=11, arm="C_reflective")
    nfe_reuse = calls["n"]

    assert nfe_reuse == nfe_old - 2
    assert torch.allclose(res_reuse.final_tensor, res_old.final_tensor, atol=1e-6)


def test_rslora_no_tail2_edge_padding_and_unified_action_free_state_transition(tmp_path):
    from qwen_latent_cot.reflective_t2i.editors.latent_lora import SwitchableLoRALinear
    from qwen_latent_cot.reflective_t2i.training.dataset import load_shared_fov_pair

    # 1. Verify rank-stabilized LoRA scaling = alpha / sqrt(r) and no_tail2 freezes final 2 blocks
    assert resolve_layer_indices(30, "no_tail2") == set(range(28))
    assert resolve_layer_indices(38, "no_tail2") == set(range(36))
    lin = nn.Linear(64, 128)
    sl = SwitchableLoRALinear(lin)
    sl.add_adapter("corrector", rank=16, alpha=8.0, use_rslora=True)
    assert sl.scalings["corrector"] == pytest.approx(8.0 / 4.0)

    # 2. Verify edge-replicated padding avoids (-1,-1,-1) black cliff bars on non-square images
    src_p = tmp_path / "src.png"
    tar_p = tmp_path / "tar.png"
    Image.new("RGB", (32, 64), (200, 120, 80)).save(src_p)
    Image.new("RGB", (32, 64), (200, 120, 80)).save(tar_p)
    s_t, _, valid = load_shared_fov_pair(src_p, tar_p, 64, 64)
    assert float(valid[:, :, 0].sum().item()) == 0.0
    # Left padded column replicates image edge color (200/127.5 - 1 > 0.5), NOT black (-1.0)
    assert float(s_t[0, 32, 0].item()) > 0.5

    # 3. Verify unified action-free, seed-preserving state transition treats attr and add identically
    gen = _StubFlowGenerator()
    with torch.no_grad():
        for name, p in gen.corrector.trainable_parameters().items():
            if ".lora_b." in name:
                p.fill_(0.15)

    attr_compact = json.dumps(
        {"counts": {"mug": 1}, "match": False, "action": "attr", "instruction": "Change mug to blue", "rewrite": "A blue mug.", "hint": "center", "conf": 0.93}
    )
    add_compact = json.dumps(
        {"counts": {"apple": 1}, "match": False, "action": "add", "instruction": "Add a second red apple", "rewrite": "Two red apples.", "hint": "on the left", "conf": 0.94}
    )
    sat_compact = json.dumps(
        {"counts": {"apple": 2}, "match": True, "action": "none", "instruction": "", "rewrite": "", "hint": "", "conf": 0.97}
    )
    pcfg = PipelineConfig(
        read_progress=0.30,
        stop_progress=0.40,
        max_corrections=2,
        reuse_preview_step=True,
        transition=TransitionConfig(read_progress=0.30, stop_progress=0.40, rewind_progress=0.10, restart_progress=None),
    )

    res_attr = ReflectiveT2IPipeline(gen, _ScriptedObserver([attr_compact, sat_compact]), pcfg).run("a blue mug", seed=7, arm="C_reflective")
    res_add = ReflectiveT2IPipeline(gen, _ScriptedObserver([add_compact, sat_compact]), pcfg).run("two red apples", seed=7, arm="C_reflective")
    for r in (res_attr, res_add):
        assert r.telemetry["num_corrections"] == 1
        assert r.transitions[0].telemetry["transition"] == "window_bridge"
        assert r.transitions[0].telemetry["rewound"] is True
        assert r.transitions[0].telemetry["start_progress"] == pytest.approx(0.10)
        assert r.transitions[0].telemetry["output_progress"] == pytest.approx(0.40)

    # Round-2 refinement preserves original trajectory noise anchor (zero seed reset)
    res_r2 = ReflectiveT2IPipeline(gen, _ScriptedObserver([add_compact, add_compact]), pcfg).run("two red apples", seed=7, arm="C_reflective")
    assert res_r2.telemetry["num_corrections"] == 2
    assert res_r2.telemetry["escalated"] is True
    assert not torch.allclose(res_add.final_tensor, res_r2.final_tensor)


def test_p1_strict_reflection_schema_validation():
    policy = ReflectionPolicy(ReflectionPolicyConfig(confidence_threshold=0.75, compact_schema=True))
    dummy_img = Image.new("RGB", (16, 16), (128, 128, 128))

    malformed_cases = [
        # Missing `match` must NOT default to satisfied
        ({"action": "none", "instruction": "", "conf": 0.95}, "invalid_match"),
        # String `"false"` must NOT evaluate to bool("false") == True
        ({"match": "false", "action": "add", "instruction": "Add a dog", "conf": 0.95}, "invalid_match"),
        ({"match": 0, "action": "add", "instruction": "Add a dog", "conf": 0.95}, "invalid_match"),
        # Invalid or missing action enum
        ({"match": False, "action": "teleport", "instruction": "Move dog", "conf": 0.95}, "invalid_action"),
        ({"match": False, "instruction": "Add a dog", "conf": 0.95}, "invalid_action"),
        # Missing, bool, or out-of-range confidence
        ({"match": False, "action": "add", "instruction": "Add a dog"}, "invalid_confidence"),
        ({"match": False, "action": "add", "instruction": "Add a dog", "conf": True}, "invalid_confidence"),
        ({"match": False, "action": "add", "instruction": "Add a dog", "conf": 1.25}, "invalid_confidence"),
        ({"match": False, "action": "add", "instruction": "Add a dog", "conf": -0.05}, "invalid_confidence"),
        # match=False with empty/missing instruction must NOT masquerade as satisfied
        ({"match": False, "action": "add", "instruction": "   ", "conf": 0.95}, "missing_instruction"),
        ({"match": False, "action": "add", "conf": 0.95}, "missing_instruction"),
        # match=False with action="none" is contradictory
        ({"match": False, "action": "none", "instruction": "Add a dog", "conf": 0.95}, "contradictory_action"),
    ]
    for payload, expected_gate in malformed_cases:
        dec = policy.reflect(_ScriptedObserver([json.dumps(payload)]), dummy_img, "a photo of a dog")
        assert dec.outcome == "gated_noop", f"Expected gated_noop for {payload}, got {dec.outcome}"
        assert dec.gated_by == expected_gate


def test_p1_clean_vlm_fields_and_joint_condition_defaults():
    from qwen_latent_cot.reflective_t2i.core.contracts import ReflectionDecision
    from qwen_latent_cot.reflective_t2i.core.reflection_policy import (
        COMPACT_AUDIT_TEMPLATE,
        STRUCTURED_AUDIT_TEMPLATE,
    )

    assert "coarse_region_hint" not in STRUCTURED_AUDIT_TEMPLATE
    assert '"hint"' not in COMPACT_AUDIT_TEMPLATE
    assert not hasattr(ReflectionDecision(outcome="satisfied"), "coarse_region_hint")
    assert PipelineConfig().condition_mode == "native_prompt_plus_feedback"

    gen = _StubFlowGenerator()
    pipe = ReflectiveT2IPipeline(gen, None, PipelineConfig())
    dec = ReflectionDecision(
        outcome="edit",
        action="add",
        instruction="Add 1 blue mug on the right; keep everything else unchanged.",
        target_rewrite="Two red apples and one blue mug",
        confidence=0.92,
    )
    cond = pipe._build_edit_condition("two red apples", dec)
    assert cond.mode == "native_prompt_plus_feedback"
    assert cond.raw_text == "Prompt: Two red apples and one blue mug\nEdit request: Add 1 blue mug on the right."


def test_p1_dataset_aspect_ratio_guard_prompt_family_isolation_and_audit(tmp_path):
    from qwen_latent_cot.reflective_t2i.training.dataset import (
        ReflectiveEditPairDataset,
        load_shared_fov_pair,
    )

    src_ok = tmp_path / "src_ok.png"
    tar_ok = tmp_path / "tar_ok.png"
    tar_bad_ar = tmp_path / "tar_bad_ar.png"
    Image.new("RGB", (64, 48), (120, 130, 140)).save(src_ok)
    Image.new("RGB", (128, 96), (120, 130, 140)).save(tar_ok)     # Same 4:3 aspect ratio
    Image.new("RGB", (64, 64), (120, 130, 140)).save(tar_bad_ar)  # Mismatched 1:1 aspect ratio

    # 1. Loader rejects mismatched target aspect ratio rather than silently stretching
    s_rgb, t_rgb, _ = load_shared_fov_pair(src_ok, tar_ok, 64, 64)
    assert s_rgb.shape == t_rgb.shape == (3, 64, 64)
    with pytest.raises(ValueError, match="aspect ratio mismatch"):
        load_shared_fov_pair(src_ok, tar_bad_ar, 64, 64)

    # 2. Split check catches prompt_family cross-split leakage even when source_family differs
    leak_manifest = tmp_path / "leak.jsonl"
    leak_manifest.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "uid": "u1",
                        "split": "train",
                        "source_family": "sf_train",
                        "prompt_family": "pf_shared",
                        "source_image": str(src_ok),
                        "target_image": str(tar_ok),
                        "edit_instruction": "Add a bird.",
                    }
                ),
                json.dumps(
                    {
                        "uid": "u2",
                        "split": "val",
                        "source_family": "sf_val",
                        "prompt_family": "pf_shared",
                        "source_image": str(src_ok),
                        "target_image": str(tar_ok),
                        "edit_instruction": "Add two birds.",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="prompt_family pf_shared crosses splits"):
        ReflectiveEditPairDataset(leak_manifest, width=64, height=64, split="train")

    # 3. Geometry audit & non-strict mode report inconsistent pairs in dataset stats
    mix_manifest = tmp_path / "mix.jsonl"
    mix_manifest.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "uid": "good_1",
                        "split": "train",
                        "source_family": "sf1",
                        "prompt_family": "pf1",
                        "source_image": str(src_ok),
                        "target_image": str(tar_ok),
                        "edit_instruction": "Add a cat.",
                    }
                ),
                json.dumps(
                    {
                        "uid": "bad_ar_1",
                        "split": "train",
                        "source_family": "sf2",
                        "prompt_family": "pf2",
                        "source_image": str(src_ok),
                        "target_image": str(tar_bad_ar),
                        "edit_instruction": "Add a dog.",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Aspect ratio mismatch in uid=bad_ar_1"):
        ReflectiveEditPairDataset(mix_manifest, width=64, height=64, split="train", verify_geometry=True, strict_geometry=True)

    ds_filtered = ReflectiveEditPairDataset(
        mix_manifest, width=64, height=64, split="train", verify_geometry=True, strict_geometry=False
    )
    assert len(ds_filtered) == 1
    assert ds_filtered.stats["rejected_aspect_mismatch"] == 1
    assert ds_filtered.stats["aspect_mismatches"][0]["uid"] == "bad_ar_1"

    ds_lazy = ReflectiveEditPairDataset(mix_manifest, width=64, height=64, split="train", verify_geometry=False)
    report = ds_lazy.audit_geometry()
    assert report["aspect_mismatch_count"] == 1
    assert report["aspect_mismatches"][0]["uid"] == "bad_ar_1"


def test_p1_unified_forward_hook_nfe_accounting():
    from dataclasses import replace
    import subprocess
    import sys

    # Verify importing `generators` before `core` in a clean interpreter has zero circular-import issues
    subprocess.run(
        [sys.executable, "-c", "import qwen_latent_cot.reflective_t2i.generators"],
        check=True,
    )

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

    pcfg = PipelineConfig(
        read_progress=0.30,
        stop_progress=0.50,
        lookahead_steps=2,
        reuse_preview_step=True,
        guidance_scale=4.0,
        cfg_interval=(0.0, 0.80),
        max_corrections=2,
        transition=TransitionConfig(
            read_progress=0.30,
            stop_progress=0.50,
            rewind_progress=0.10,
            restart_progress=None,
            edit_cfg_scale=1.5,
            max_rollout_steps=4,
        ),
    )

    # 1. Native baseline
    gen.reset_gt()
    res_a = ReflectiveT2IPipeline(gen, None, pcfg).run("two apples", seed=3, arm="A_native")
    assert res_a.telemetry["nfe"]["total_nfe"] == gen.gt["total"]
    assert res_a.telemetry["nfe"]["base_nfe"] == gen.gt["base"]
    assert res_a.telemetry["nfe"]["corrector_nfe"] == 0

    # 2. Untriggered C_reflective (+1 preview step beyond p0, 0 corrector forwards)
    sat_json = json.dumps({"counts": {"apple": 2}, "match": True, "action": "none", "instruction": "", "rewrite": "", "conf": 0.96})
    gen.reset_gt()
    res_c_pass = ReflectiveT2IPipeline(gen, _ScriptedObserver([sat_json]), pcfg).run("two apples", seed=3, arm="C_reflective")
    assert res_c_pass.telemetry["nfe"]["total_nfe"] == gen.gt["total"]
    assert res_c_pass.telemetry["nfe"]["corrector_nfe"] == 0
    assert (
        res_c_pass.telemetry["nfe"]["prefix_nfe"]
        + res_c_pass.telemetry["nfe"]["preview_nfe"]
        + res_c_pass.telemetry["nfe"]["tail_nfe"]
        == gen.gt["total"]
    )

    # 3. Triggered C_reflective (R=2 rounds, 4 bridge steps * 2 CFG forwards * 2 rounds = 16 corrector NFEs)
    edit_json = json.dumps(
        {"counts": {"apple": 1}, "match": False, "action": "add", "instruction": "Add a second apple", "rewrite": "Two apples", "conf": 0.94}
    )
    gen.reset_gt()
    res_c_r2 = ReflectiveT2IPipeline(gen, _ScriptedObserver([edit_json, edit_json]), pcfg).run("two apples", seed=3, arm="C_reflective")
    nfe_r2 = res_c_r2.telemetry["nfe"]
    assert nfe_r2["total_nfe"] == gen.gt["total"]
    assert nfe_r2["base_nfe"] == gen.gt["base"]
    assert nfe_r2["corrector_nfe"] == gen.gt["corrector"] == 16
    assert nfe_r2["bridge_nfe"] == 16
    assert nfe_r2["prefix_nfe"] + nfe_r2["preview_nfe"] + nfe_r2["bridge_nfe"] + nfe_r2["tail_nfe"] == gen.gt["total"]

    # 4. Restart with `native_tail` counts BOTH pre-restart native tail (`restart_draft_nfe`) AND post-restart tail (`tail_nfe`)
    pcfg_restart = replace(
        pcfg,
        transition=TransitionConfig(
            read_progress=0.30,
            stop_progress=0.50,
            rewind_progress=0.10,
            restart_progress=0.30,
            restart_source="native_tail",
            edit_cfg_scale=1.5,
            max_rollout_steps=4,
        ),
    )
    gen.reset_gt()
    res_d_res = ReflectiveT2IPipeline(gen, None, pcfg_restart).run(
        "two apples", seed=3, arm="D_oracle_feedback", oracle_instruction="Add one apple."
    )
    nfe_res = res_d_res.telemetry["nfe"]
    tr_tel = res_d_res.transitions[0].telemetry
    assert tr_tel["draft_nfe"] > 0
    assert tr_tel["correction_nfe"] == tr_tel["bridge_nfe"] + tr_tel["draft_nfe"]
    assert nfe_res["restart_draft_nfe"] == tr_tel["draft_nfe"]
    assert nfe_res["tail_nfe"] > 0
    assert nfe_res["total_nfe"] == gen.gt["total"]
    assert (
        nfe_res["prefix_nfe"] + nfe_res["bridge_nfe"] + nfe_res["restart_draft_nfe"] + nfe_res["tail_nfe"]
        == gen.gt["total"]
    )


def test_restart_source_corrector_clean_uses_corrector_and_edit_cond():
    gen = _StubFlowGenerator()
    with torch.no_grad():
        for p in gen.corrector.trainable_parameters().values():
            p.fill_(0.25)

    state_p0 = LatentState(tensor=torch.ones(1, 4, 2, 2) * 0.3, progress=0.24)
    orig_cond = gen.encode_prompt("one apple")
    edit_cond = gen.encode_edit_condition(feedback="Add one apple.", original_prompt="one apple")
    null_cond = gen.encode_prompt(None)

    base_kw = dict(
        read_progress=0.24,
        stop_progress=0.32,
        rewind_progress=0.14,
        restart_progress=0.24,
        edit_cfg_scale=1.5,
        trust_region_rho=2.0,
        max_rollout_steps=4,
    )
    tr_b = IsochronicTransitionV2(TransitionConfig(restart_source="exit_clean", **base_kw)).apply(
        gen,
        state_p0,
        edit_cond,
        original_cond=orig_cond,
        null_cond=null_cond,
        tail_cond=orig_cond,
        generator=torch.Generator(device="cpu").manual_seed(77),
    )
    tr_c = IsochronicTransitionV2(TransitionConfig(restart_source="corrector_clean", **base_kw)).apply(
        gen,
        state_p0,
        edit_cond,
        original_cond=orig_cond,
        null_cond=null_cond,
        tail_cond=orig_cond,
        generator=torch.Generator(device="cpu").manual_seed(77),
    )
    assert tr_b.telemetry["restart_source"] == "exit_clean"
    assert tr_c.telemetry["restart_source"] == "corrector_clean"
    assert tr_b.telemetry["draft_nfe"] == 1
    assert tr_c.telemetry["draft_nfe"] == 1
    assert not torch.allclose(tr_b.clean_target_est, tr_c.clean_target_est)
    assert not torch.allclose(tr_b.state.tensor, tr_c.state.tensor)
