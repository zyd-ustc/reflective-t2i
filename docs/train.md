# Training (`reflective_t2i_v1`)

Reflective T2I trains a single, unified mid-trajectory state corrector across all three supported flow-matching generator families (**Z-Image Base 6B**, **SD3.5-Large 8B**, **SenseNova-U1.5-8B-MoT**) using one shared training loop (`scripts/run_reflective_t2i.py train` / `train_corrector`).

## 1. Unified Linear Flow Geometry & Three Backbones

All three generator families operate on a single normalized denoising progress axis $p \in [0, 1]$ ($p = 0$: pure noise, $p = 1$: clean image/latent) with linear interpolation $z_p = p x_0 + (1 - p)\sigma\epsilon$:

| Model | Config | Flow Space | Native Prediction | Production Corrector (`mode="full_dit"`) | Optional LoRA (`mode="lora"`) |
|---|---|---|---|---|---|
| **Z-Image Base 6B** | [z_image.json](../configs/reflective_t2i/z_image.json) | 16-ch VAE Latent (`64×64`) | `v_to_clean` ($x_0 - \epsilon$) | FSDP FULL_SHARD 6.15B S3-DiT + activation checkpointing + EMA (`0.999`) | Token-masked image-only LoRA (`rank=32`) |
| **SD3.5-Large 8B** | [sd35.json](../configs/reflective_t2i/sd35.json) | 16-ch VAE Latent (`64×64`) | `v_to_noise` ($\epsilon - x_0$) | FSDP FULL_SHARD 8.06B MMDiT + gradient checkpointing + EMA (`0.999`) | Image-stream-only LoRA (`rank=32`) |
| **SenseNova-U1.5-8B-MoT** | [sensenova_u15.json](../configs/reflective_t2i/sensenova_u15.json) | 3-ch Pixel (`512×512`) | `clean_x` ($x_0$) | Full GEN-branch fine-tuning (UND 100% frozen) + activation checkpointing + EMA (`0.999`) | GEN attention + MLP LoRA (`rank=64`) |

At inference (`keep_base_copy=True`), the frozen native backbone is preserved identically for prefix (`0 -> p_0`), lookahead preview, and native tail continuation (`p_stop -> 1.0` / `p_restart -> 1.0`), while the fine-tuned corrector runs strictly inside the mid-trajectory correction window.

## 2. Training Objective: Window-Bounded Flow Bridge + Shallow Rewind + SOAR

Given clean source $S$, clean target $T$, noise $\epsilon$, window entry $p_0$, shallow rewind floor $p_{\text{rew}} < p_0$, and window exit $p_{\text{stop}}$:

1. **Manifold-Preserving Shallow Rewind Entry (`rewind_min_progress`, `rewind_prob=0.75`, `rewind_non_move_prob=0.10`, `move_oversample=3`)**:
   To unlock global geometric relocation (`move`) and stubborn compositional edits without leaving the native noisy manifold, training stochastically rewinds the bridge start from $p_0$ to $p_{\text{start}} \in [p_{\text{rew}}, p_0]$ with exact variance-preserving noise refresh:
   $$\alpha = \frac{p_{\text{start}}}{p_0}, \quad \beta = \sqrt{(1 - p_{\text{start}})^2 - \big(\alpha(1 - p_0)\big)^2}, \quad \tilde{\epsilon} = \frac{\alpha(1 - p_0)\epsilon + \beta\xi}{1 - p_{\text{start}}}$$
   All FSDP ranks draw random variates before action inspection so multi-rank forward counts remain strictly synchronized.

2. **Exact Window-Bounded Linear Bridge ($a_{p_{\text{start}}} \to b_{p_{\text{stop}}}$)**:
   $$a_{p_{\text{start}}} = p_{\text{start}} S + (1 - p_{\text{start}})\sigma\tilde{\epsilon}, \qquad b_{p_{\text{stop}}} = p_{\text{stop}} T + (1 - p_{\text{stop}})\sigma\tilde{\epsilon}$$
   For $\tau \in [p_{\text{start}}, p_{\text{stop}} - \delta]$ (`bridge_start_prob = 0.25`, $\delta = 0.04$), let $s = (\tau - p_{\text{start}}) / (p_{\text{stop}} - p_{\text{start}})$:
   $$z_\tau = (1 - s)a_{p_{\text{start}}} + s\, b_{p_{\text{stop}}}, \qquad v^* = \frac{b_{p_{\text{stop}}} - a_{p_{\text{start}}}}{p_{\text{stop}} - p_{\text{start}}}$$
   Intermediate states satisfy exact native noise weight $(1 - \tau)\sigma\tilde{\epsilon}$, land 100% on the native target manifold at $\tau = p_{\text{stop}}$, and reduce identically to native velocity $S - \sigma\tilde{\epsilon}$ wherever $T = S$.

3. **Multi-Step Re-Anchored SOAR Rollout (`soar_rollout_prob=0.20`, `soar_warmup_steps=1500`, `soar_max_steps=3`)**:
   Integrates $k \in \{1, 2, 3\}$ detached Euler steps from $a_{p_{\text{start}}}$ to $\tau$ under the current corrector and supervises the endpoint-normalized residual:
   $$\frac{p_{\text{stop}} - \tau}{p_{\text{stop}} - p_{\text{start}}}\big(\hat{v} - v^*_{\text{reanchor}}\big)$$

4. **Source-Identity CFG Dropout (`edit_prompt_dropout = 0.10`)**:
   Replaces the edit prompt with `None` and supervises $v^* = S - \sigma\tilde{\epsilon}$.

5. **Task-Agnostic Velocity MSE + Noise-Free Spatial-Gradient L1 (`vel_mse_plus_grad_l1`)**:
   With $\hat{T}_{\text{implied}} = \big(z_\tau + (p_{\text{stop}} - \tau)\hat{v} - (1 - p_{\text{stop}})\sigma\tilde{\epsilon}\big) / p_{\text{stop}}$ and continuous edit-magnitude weight $w = \mathrm{clip}(1 + \lambda_\Delta \|T - S\|_2 / \mathrm{mean}\|T - S\|_2,\; 1,\; w_{\max})$:
   $$\mathcal{L} = \mathbb{E}_M\!\left[w \|\hat{v} - v^*\|_2^2\right] + \lambda_{\text{grad}}\,\mathbb{E}_M\!\left[\|\nabla_x \hat{T}_{\text{implied}} - \nabla_x T\|_1 + \|\nabla_y \hat{T}_{\text{implied}} - \nabla_y T\|_1\right]$$

## 3. Production Hyperparameters

All three configs train in `bf16` at `512 × 512` with `condition_mode = "feedback_only"` (`Edit request: <feedback>`), `ema_decay = 0.999`, `global_batch = 64`, `loss_mode = "vel_mse_plus_grad_l1"`, `(\lambda_\Delta, w_{\max}, \lambda_{\text{grad}}) = (1.0, 3.0, 0.25)`, and `move_oversample = 3`:

| Hyperparameter | Z-Image Base 6B | SD3.5-Large 8B | SenseNova-U1.5-8B-MoT |
|---|---|---|---|
| Config | [z_image.json](../configs/reflective_t2i/z_image.json) | [sd35.json](../configs/reflective_t2i/sd35.json) | [sensenova_u15.json](../configs/reflective_t2i/sensenova_u15.json) |
| Window `[p₀, p_stop]` | `[0.24, 0.52]` | `[0.24, 0.52]` | `[0.36, 0.60]` |
| Rewind Floor `rewind_min_progress` | `0.16` | `0.16` | `0.24` |
| Learning Rate (`warmup=200`) | `5e-5 → 5e-6` | `5e-5 → 5e-6` | `3e-5 → 5e-6` |
| Warm-Start (`--init-weights`) | Supported | Supported | Supported |

## 4. Launch Commands

```bash
export REFLECTIVE_WORKSPACE="${REFLECTIVE_WORKSPACE:-$(cd ../.. && pwd)}"
PY="${REFLECTIVE_WORKSPACE}/venvs/u15-NPU/bin/python"

# Single-node 16-NPU FSDP/DDP (replace config with z_image.json, sd35.json, or sensenova_u15.json)
"$PY" -m torch.distributed.run --nproc_per_node=16 scripts/run_reflective_t2i.py train \
  --config configs/reflective_t2i/z_image.json \
  --grad-accum 4 --max-steps 12000 --save-every 1000 \
  --out /data/zyd_workspace/outputs/reflective_zimage_fulldit

# 64-NPU multi-node training (4x16 NPUs, global batch 64 via grad_accum=1)
"$PY" scripts/launch_reflective64.py \
  --config configs/reflective_t2i/sd35.json \
  --output /data/zyd_workspace/outputs/reflective_sd35_fulldit
```
