# Inference

Reflective T2I wraps any frozen flow-matching generator in a lightweight mid-trajectory **Preview → Critique → Correct → Verify** loop.

---

## How It Works

```
Prompt, z₀
   │
   ▼  1. Native Prefix (0 → p₀)                [Frozen generator, computed once]
 z_{p0} ──► 2. 3-Step Euler Preview            [Fast lookahead on detached copy]
   │              │
   │              ▼  3. Visual Critique        [External VLM observer]
   │       ┌──────┴──────┐
   │   satisfied        edit
   │       │             │
   │       │             ▼  4. Stage 1 — Forward Correction
   │       │         Bridge (p₀ → p_stop) → Asymmetric Restart → Native Tail → I_fwd
   │       │             │
   │       │             ▼  5. Closed-Loop Verification
   │       │       ┌─────┴─────┐
   │       │   satisfied   still edit
   │       │       │           │
   │       │       │           ▼  6. Stage 2 — Shallow-Rewind Escalation (from saved z_{p0})
   │       │       │       Rewind (p₀ → p_rew) → Bridge → Asymmetric Restart → Native Tail
   ▼       ▼       ▼           ▼
Native Tail    Keep I_fwd   Escalated Output
```

### Key Mechanisms

1. **Fast Mid-Trajectory Preview**: A 3-step Euler lookahead from $z_{p_0}$ reveals global layout, object counts, and attributes early—allowing the generator to reuse the shared high-noise prefix (`0 → p₀`) for every subsequent branch.
2. **Training-Free Asymmetric Restart Projection**: After the correction window exits at $p_{\text{stop}}$, extracting the clean semantic draft, applying calibrated variance restoration where needed, and re-noising at $p_{\text{restart}}$ lets the frozen native generator project the edited layout back onto its sharp photorealistic manifold.
3. **Action-Label-Free Progressive Escalation**: Every triggered prompt first attempts minimal-perturbation forward correction (`p₀ → p_stop`) to preserve background fidelity. Only when visual verification judges the result still unsatisfied does the pipeline escalate from the saved $z_{p_0}$ to shallow rewind (`p_rew → p_stop`), requiring zero hand-crafted routing rules.

---

## Default Inference Settings

| Backbone | Steps / CFG | Preview | Window `[p₀, p_stop]` | Rewind `p_rew` | Restart `p_restart` |
|---|---:|---|---:|---:|---:|
| **Z-Image Base 6B** | `30` / `4.0` | `3-step Euler` | `[0.24, 0.52]` | `0.16` | `0.26` |
| **SD3.5-Large 8B** | `40` / `4.5` | `3-step Euler` | `[0.24, 0.52]` | `0.16` | `0.26` |
| **SenseNova-U1.5-8B-MoT** | `50` / `4.0` | `3-step Euler` | `[0.36, 0.60]` | `0.24` | `0.32` |

---

## Usage

### 1. Start an OpenAI-Compatible VLM Observer

Serve `Qwen3-VL-8B-Instruct` via any OpenAI-compatible vision server (e.g., `vllm serve`):

```bash
vllm serve Qwen/Qwen3-VL-8B-Instruct --host 127.0.0.1 --port 8192
```

### 2. Run Closed-Loop Generation

```bash
python scripts/run_reflective_t2i.py infer \
  --config configs/reflective_t2i/z_image.json \
  --checkpoint ./checkpoints/z_image/corrector_ema.pt \
  --observer-url http://127.0.0.1:8192/v1 \
  --prompt "a photo of three red apples to the left of a blue mug" \
  --seed 42 \
  --out ./outputs/demo
```

To run the frozen baseline without reflection for side-by-side comparison, pass `--arm A_native`.
