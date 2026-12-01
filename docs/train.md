# Training

Reflective T2I trains a mid-trajectory state corrector on top of any frozen flow-matching generator using one unified objective and training loop.

---

## Core Method

All supported generators share a single normalized progress axis $p \in [0, 1]$ ($p = 0$: pure noise, $p = 1$: clean data) along the linear flow path $z_p = p x_0 + (1 - p)\sigma\epsilon$.

```
Source x_S ──► Noisy State a_{p_start} ══[ Learned Flow Bridge ]══► Target State b_{p_stop}
                     ▲                                                      │
                     │ (optional)                                           ▼
               Shallow Rewind                                       Frozen Native Tail
               p₀ ──► p_start                                        (p_stop ──► 1.0)
```

### 1. Window-Bounded Flow Bridge
Given a paired source $S$ and edited target $T$ sharing noise $\tilde{\epsilon}$, we construct an exact linear transport bridge between entry state $a_{p_{\text{start}}}$ and exit state $b_{p_{\text{stop}}}$:

$$z_\tau = (1 - s)\,a_{p_{\text{start}}} + s\,b_{p_{\text{stop}}}, \qquad v^* = \frac{b_{p_{\text{stop}}} - a_{p_{\text{start}}}}{p_{\text{stop}} - p_{\text{start}}}, \qquad s = \frac{\tau - p_{\text{start}}}{p_{\text{stop}} - p_{\text{start}}}$$

- **Manifold Alignment**: Every intermediate state $z_\tau$ retains exact native noise weight $(1 - \tau)\sigma\tilde{\epsilon}$ and lands directly on the native target manifold at $p_{\text{stop}}$.
- **Background Invariance**: Wherever the image is unchanged ($T = S$), the bridge velocity reduces identically to the native velocity $S - \sigma\tilde{\epsilon}$.

### 2. Manifold-Preserving Shallow Rewind
At intermediate progress $p_0$, object layout is partially locked in. To enable global rearrangements (e.g., spatial relocation or counting), training stochastically rewinds the bridge start from $p_0$ to $p_{\text{start}} \in [p_{\text{rew}}, p_0]$ via variance-preserving noise refresh:

$$\alpha = \frac{p_{\text{start}}}{p_0}, \qquad \beta = \sqrt{(1 - p_{\text{start}})^2 - \big(\alpha(1 - p_0)\big)^2}, \qquad \tilde{\epsilon} = \frac{\alpha(1 - p_0)\epsilon + \beta\xi}{1 - p_{\text{start}}}$$

### 3. Multi-Step Re-Anchored Supervision
To bridge the gap between single-step velocity matching and multi-step inference rollouts, a fraction of training steps integrates $1$–$3$ short Euler steps from $a_{p_{\text{start}}}$ under the current corrector and supervises the re-anchored velocity toward $b_{p_{\text{stop}}}$.

### 4. Spatial-Gradient Preservation Objective
Alongside edit-weighted velocity MSE, an auxiliary spatial-gradient $\ell_1$ loss on the noise-free implied target $\hat{T}$ preserves crisp object contours without requiring pixel-level masks:

$$\mathcal{L} = \mathbb{E}\!\left[w\,\|\hat{v} - v^*\|_2^2\right] + \lambda_{\text{grad}}\,\mathbb{E}\!\left[\|\nabla_x \hat{T} - \nabla_x T\|_1 + \|\nabla_y \hat{T} - \nabla_y T\|_1\right]$$

---

## Backbone Configurations

| Backbone | Flow Space | Window `[p₀, p_stop]` | Rewind Floor `p_rew` | Config |
|---|---|---:|---:|---|
| **Z-Image Base 6B** | 16-ch VAE Latent | `[0.24, 0.52]` | `0.16` | [z_image.json](../configs/reflective_t2i/z_image.json) |
| **SD3.5-Large 8B** | 16-ch VAE Latent | `[0.24, 0.52]` | `0.16` | [sd35.json](../configs/reflective_t2i/sd35.json) |
| **SenseNova-U1.5-8B-MoT** | 3-ch RGB Pixel | `[0.36, 0.60]` | `0.24` | [sensenova_u15.json](../configs/reflective_t2i/sensenova_u15.json) |

Training runs in two stages: **Stage 1** (1 epoch over the full 1.2M editing corpus for broad semantic generalization) followed by an optional **Stage 2** refinement pass over the high-precision subset with elevated rewind and relocation sampling.

---

## Quick Launch

### Single-Node Training

```bash
torchrun --nproc_per_node=16 scripts/run_reflective_t2i.py train \
  --config configs/reflective_t2i/z_image.json \
  --out ./outputs/z_image_stage1
```

### Multi-Node Training (64 Devices)

```bash
# Stage 1: Full-corpus training
python scripts/launch_reflective64.py \
  --config configs/reflective_t2i/z_image.json \
  --output ./outputs/z_image_stage1

# Stage 2: High-precision refinement
python scripts/launch_reflective64.py \
  --config configs/reflective_t2i/z_image.json \
  --stage2 \
  --init-weights ./outputs/z_image_stage1/step_009375/corrector_ema.pt \
  --output ./outputs/z_image_stage2
```
