# Inference (`ReflectiveT2IPipeline`)

Reflective T2I embeds a decoupled visual self-reflection loop, a window-bounded flow bridge, a training-free asymmetric restart manifold projection, and action-label-free progressive escalation inside any frozen flow-matching text-to-image generator.

## 1. Closed-Loop Progressive Escalation Architecture

```
prompt, z_0
  │
  ▼  1. Native Prefix (0 → p₀)                   [Frozen base generator]
z_{p0} ──► 2. 4-Step Lookahead Preview           [Heun + 3 Euler steps on detached copy]
  │                │
  │                ▼  3. External VLM Observer + ReflectionPolicy
  │             Qwen3-VL-8B-Instruct (vllm-ascend, --enable-prefix-caching)
  │             Single-pass structured JSON audit + confidence gate (>= 0.75)
  │                │
  │         ┌──────┴──────┐
  │    satisfied        edit (compile_concise_imperative)
  │         │             │
  │         │             ▼  4a. Stage 1 — Minimal-Perturbation Forward Bridge
  │         │          Window bridge (p₀ → p_stop) → Native tail clean draft x_sem
  │         │          → Upward-only fixed-std AdaIN (min_scale=1.0, max_scale=1.8)
  │         │          → Fresh isotropic noise at p_restart → Native tail (p_restart → 1.0) → I_fwd
  │         │             │
  │         │             ▼  4b. Closed-Loop Verification (same VLM Observer, zero action tags)
  │         │       ┌─────┴─────┐
  │         │   satisfied   still edit
  │         │       │           │
  │         │       │           ▼  4c. Stage 2 — Shallow-Rewind Escalation from saved z_{p0}
  │         │       │        Manifold-preserving rewind (p₀ → p_rew)
  │         │       │        → Bridge (p_rew → p_stop) → x_sem → FixStd → p_restart → Native tail
  ▼         ▼       ▼           ▼
Native Tail      Keep I_fwd  Escalated Output
```

## 2. Why Asymmetric Restart Projection + Progressive Escalation Works

1. **Training-Free Asymmetric Restart Projection (`IsochronicTransitionV2`)**:
   - After the mid-window bridge (`p_start -> p_stop`), integrating the short native tail (`p_stop -> 1.0`, `restart_source="native_tail"`) solidifies thin edited object contours into clean semantic draft `x_sem`.
   - Upward-only per-channel spatial variance calibration (`calibrate_channel_std`) restores MMSE-collapsed channel variance against an **offline, image-agnostic native channel-std prior** (`Z_IMAGE_NATIVE_LATENT_STD`, `SD35_NATIVE_LATENT_STD`, `U15_NATIVE_PIXEL_STD`; zero target leakage).
   - Re-injecting fresh isotropic noise at `p_restart` (`0.26` for Z-Image/SD3.5, `0.32` for U1.5) and finishing with the frozen native tail eliminates Stage-1 haze and ghosting with zero extra training.

2. **Action-Label-Free Progressive Escalation (`C_P1_Escalate`)**:
   - Every triggered prompt first attempts the minimal-perturbation forward pass (`p_0 -> p_stop`), preserving maximum background fidelity (`BG = 8.4–9.3`, `L1 ~ 0.14`, `0%` ghosting).
   - Only when the VLM observer judges `I_fwd` still unsatisfied does the pipeline escalate from the saved `z_{p0}` to shallow manifold-preserving rewind (`p_0 -> p_rew`), unlocking stubborn layout/spatial/count edits without relying on heuristic action tags or brittle latent thresholds.

## 3. Production Backbone Defaults

| Setting | Z-Image Base 6B | SD3.5-Large 8B | SenseNova-U1.5-8B-MoT |
|---|---:|---:|---:|
| Config | [z_image.json](../configs/reflective_t2i/z_image.json) | [sd35.json](../configs/reflective_t2i/sd35.json) | [sensenova_u15.json](../configs/reflective_t2i/sensenova_u15.json) |
| Native Steps / Guidance | `30` / `4.0` | `40` / `4.5` | `50` / `4.0` |
| Window `[p₀, p_stop]` | `[0.24, 0.52]` | `[0.24, 0.52]` | `[0.36, 0.60]` |
| Escalation Rewind `p_rew` | `0.16` | `0.16` | `0.24` |
| Restart Progress `p_restart` | `0.26` | `0.26` | `0.32` |
| Calibrated Channel-Std Prior | 16-ch VAE (`mean=0.655`) | 16-ch VAE (`mean=0.618`) | 3-ch RGB (`mean=0.467`) |
| `edit_cfg_scale` / `condition_mode` | `1.0` / `feedback_only` | `1.0` / `feedback_only` | `1.0` / `feedback_only` |

## 4. Production Deployment & CLI

### VLM Observer Serving (`vllm-ascend`)

```bash
export ASCEND_RT_VISIBLE_DEVICES=3
/data/zyd_workspace/qwen_pe/venv/qwen-pe-vllm-ascend/bin/vllm serve \
  /data/zyd_workspace/models/Qwen3-VL-8B-Instruct \
  --host 127.0.0.1 --port 8192 \
  --served-model-name qwen3-vl-8b \
  --dtype bfloat16 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.85 \
  --enable-prefix-caching \
  --enforce-eager
```

### Single-Prompt Inference (Any Backbone)

```bash
PY=/data/zyd_workspace/bagel-LatentCoT/venvs/u15-NPU/bin/python

"$PY" scripts/run_reflective_t2i.py infer \
  --config configs/reflective_t2i/z_image.json \
  --checkpoint /path/to/checkpoint_dir \
  --observer-url http://127.0.0.1:8192/v1 \
  --prompt "a photo of three red apples on a wooden table" \
  --seed 42 --arm C_reflective --out /path/to/out
```

### Distributed Multi-Benchmark Evaluation

```bash
"$PY" scripts/bench_reflective_t2i64.py prepare --out "$OUT" --include-geneval --include-t2i-compbench
"$PY" scripts/bench_reflective_t2i64.py gen-prefix --config "$CFG" --out "$OUT" --rank 0 --world 16 --device npu:0
"$PY" scripts/bench_reflective_t2i64.py reflect    --config "$CFG" --out "$OUT" --vllm-url http://127.0.0.1:8192/v1 --concurrency 16 --rank 0 --world 1
"$PY" scripts/bench_reflective_t2i64.py gen-arms   --config "$CFG" --checkpoint "$CKPT" --out "$OUT" --rank 0 --world 16 --device npu:0
"$PY" scripts/bench_reflective_t2i64.py gen-r1-imp --config "$CFG" --checkpoint "$CKPT" --base-dir "$OUT" --out "$OUT" --rank 0 --world 16 --device npu:0
"$PY" scripts/bench_reflective_t2i64.py reflect-r2 --config "$CFG" --base-dir "$OUT" --out "$OUT" --vllm-url http://127.0.0.1:8192/v1 --concurrency 16 --rank 0 --world 1
"$PY" scripts/bench_reflective_t2i64.py gen-r2     --config "$CFG" --checkpoint "$CKPT" --base-dir "$OUT" --out "$OUT" --rank 0 --world 16 --device npu:0
"$PY" scripts/bench_reflective_t2i64.py score-iter --base-dir "$OUT" --out "$OUT" --vllm-url http://127.0.0.1:8192/v1 --concurrency 16 --rank 0 --world 1
"$PY" scripts/bench_reflective_t2i64.py merge-iter --base-dir "$OUT" --out "$OUT"
```
