# 模型训练

Reflective T2I 在冻结的流匹配（Flow-Matching）生成基座上挂载 `LoRA`，在早期窗口 $[p_{\text{rew}}, p_{\text{stop}}]$ 内训练连续潜空间状态转移算子。

---

## 1. `Flow Bridge` 与联合条件机制

各生成基座共享归一化进度轴 $p \in [0, 1]$（$p = 0$ 为纯噪声，$p = 1$ 为干净图像），沿线性流匹配路径 $z_p = p x_0 + (1 - p)\sigma\epsilon$ 演化。

```
源图潜变量 x_S ──► 浅回退起点 a_{p_start} ══[ Flow Bridge (LoRA) ]══► 出口状态 b_{p_stop}
                        ▲                                                   │
                        │                                                   ▼
               保方差流形浅回退                                     原生冻结 ODE 尾部续生
                 p₀ ──► p_start                                        (p_stop ──► 1.0)
```

### 1.1 `Flow Bridge`（`[p_rew, p_stop]`）
给定配对的源潜变量 $x_S$、目标潜变量 $x_T$ 与共享噪声 $\tilde{\epsilon}$，在起点 $p_{\text{start}}$ 与出口 $p_{\text{stop}}$（潜空间 DiT 取 $p_{\text{stop}} = 0.32$）之间构造线性 `Flow Bridge`：

$$a_{p_{\text{start}}} = p_{\text{start}} x_S + (1 - p_{\text{start}})\sigma\tilde{\epsilon}, \qquad b_{p_{\text{stop}}} = p_{\text{stop}} x_T + (1 - p_{\text{stop}})\sigma\tilde{\epsilon}$$

$$z_\tau = (1 - s)\,a_{p_{\text{start}}} + s\,b_{p_{\text{stop}}}, \qquad v^* = \frac{b_{p_{\text{stop}}} - a_{p_{\text{start}}}}{p_{\text{stop}} - p_{\text{start}}}, \qquad s = \frac{\tau - p_{\text{start}}}{p_{\text{stop}} - p_{\text{start}}}$$

在 $p_{\text{stop}} = 0.32$ 处结束修正，使 `LoRA` 专注于早期全局构图、物体增删与粗粒度属性调整，剩余 `68%` 的高频细节与材质交由冻结基座生成。

### 1.2 保方差流形浅回退
训练时所有样本统一以 `0.85` 的概率将起点从 $p_0$ 浅回退至 $p_{\text{start}} \in [p_{\text{rew}}, p_0]$，引入独立高斯噪声 $\xi \sim \mathcal{N}(0, I)$ 保持边缘噪声方差不变：

$$\alpha = \frac{p_{\text{start}}}{p_0}, \qquad \beta = \sqrt{(1 - p_{\text{start}})^2 - \big(\alpha(1 - p_0)\big)^2}, \qquad \tilde{\epsilon} = \frac{\alpha(1 - p_0)\epsilon + \beta\xi}{1 - p_{\text{start}}}$$

### 1.3 联合条件与损失函数
- **联合文本条件（`native_prompt_plus_feedback`）**：条件输入统一为 `Prompt: <target_scene>\nEdit request: <instruction>`，让模型在回退修改局部偏差时保留场景中其余物体的语义和位置。
- **速度场匹配与 `rollout` 自演进**：损失函数为编辑区域加权的速度场均方误差（`loss_mode = "vel_mse"`, `delta_weight_lambda = 1.5, delta_weight_max = 3.0`）。前 `1,000` 步预热结束后，以 `20%` 概率执行 `1–2` 步无梯度 `rollout` 并重算指向 $b_{p_{\text{stop}}}$ 的目标速度，降低推理时多步积分的累积偏差；同时以 `10%` 概率将条件替换为源恒等描述，用于支持推理期编辑引导（`edit_cfg_scale = 1.5`）。

---

## 2. 可训练 `LoRA` 参数与冻结模块清单

各基座均在单个冻结主干上原位挂载可切换 `LoRA`（`mode = "lora"`）。被封装线性层的前向计算为：

$$y = W_0 x + \mathbb{I}_{\text{active}} \cdot \frac{\alpha}{\sqrt{r}}\, B A x$$

其中原始权重 $W_0$ 与偏置冻结（`requires_grad = False`）；$A \in \mathbb{R}^{r \times d_{\text{in}}}$ 采用 Kaiming 均匀初始化，$B \in \mathbb{R}^{d_{\text{out}} \times r}$ 零初始化；潜空间 DiT 取 `rank = 96, alpha = 32.0`，采用 $\alpha / \sqrt{r}$ 缩放。当 `LoRA` 关闭（`active = False`）时，前向即为原线性层 $W_0 x$。

**模块冻结原则**：
- **冻结 Patch 输入/输出投影头**：输出反嵌入层（如 Z-Image 的 `all_final_layer`、SD3.5 的 `proj_out`）直接输出 $2 \times 2 \times 16$ 折叠潜变量块，冻结首尾投影头可避免奇偶像素列产生通道增益偏差，防止出现网格竖纹。
- **冻结末端 2 层 Transformer（`no_tail2`）**：末端层主要负责高频边缘与微观纹理重建，保持冻结以保留基座原生画质先验。

| 生成基座 | 可训练 `LoRA` 模块（仅 `lora_a` / `lora_b` 更新） | 冻结模块（`requires_grad = False`，不挂 `LoRA`） | 可训练参数量 |
|---|---|---|---|
| **Z-Image Base 6B**<br>（单流 S3-DiT，共 30 层 `layers.0..29`） | **层范围**：`noise_refiner.0..1`（2 块）+ `layers.0..27`（28 块，共 30 块）<br>**每块 8 个线性层**：<br>• 注意力：`attention.to_q`, `to_k`, `to_v`, `to_out.0`<br>• 前馈网络：`feed_forward.w1`, `w2`, `w3`<br>• 自适应调制：`adaLN_modulation.0`<br>**图像 Token 掩码**：在图文拼接层 `layers.0..27` 中仅对图像 token 区间 `[0 : L_img)` 生效，文本 token 位置增量为零 | • 主干原权重 $W_0$、VAE、文本编码器<br>• 输入/输出投影头：`all_x_embedder`、`all_final_layer`<br>• 文本与时间条件支路：`context_refiner.0..1`、`t_embedder`、`cap_embedder`<br>• 末端 2 层高频块：`layers.28..29`（`no_tail2`） | `240` 个线性层<br>`255.10M` 参数<br>（`r=96, α=32`） |
| **SD3.5-Large 8B**<br>（双流 MMDiT，共 38 层 `transformer_blocks.0..37`） | **层范围**：`transformer_blocks.0..35`（前 36 块）<br>**每块 9 个线性层**：<br>• 图像流注意力：`attn.to_q`, `to_k`, `to_v`, `to_out.0`<br>• 图像流前馈：`ff.net.0.proj`, `ff.net.2`<br>• 图像流调制：`norm1.linear`<br>• 跨模态文本键值：`attn.add_k_proj`, `attn.add_v_proj` | • 主干原权重 $W_0$、VAE、三路文本编码器（CLIP-L/G、T5-XXL）<br>• 输入/输出投影头：`pos_embed`、`norm_out`、`proj_out`<br>• 全局条件嵌入：`time_text_embed`、`context_embedder`<br>• 文本流其余支路：`attn.add_q_proj`、`attn.to_add_out`、`ff_context`、`norm1_context`<br>• 末端 2 层高频块：`transformer_blocks.36..37`（`no_tail2`） | `324` 个线性层<br>（`r=96, α=32`） |
| **SenseNova-U1.5-8B-MoT**<br>（双专家 MoT，像素流匹配） | **层范围**：视觉生成（`GEN`）专家各解码层<br>**每层 7 个线性层**：<br>• 生成注意力：`self_attn.q_proj_mot_gen`, `k_proj_mot_gen`, `v_proj_mot_gen`, `o_proj_mot_gen`<br>• 生成前馈：`mlp_mot_gen.gate_proj`, `up_proj`, `down_proj` | • 主干原权重 $W_0$ 与词表嵌入<br>• 多模态理解（`UND`）专家全部参数与文本前缀 KV 通路<br>• 生成归一化与像素输入输出头：`norm_mot_gen`、`fm_modules` | `GEN` 专家线性层<br>（`r=96`） |

---

## 3. 默认训练参数

| 配置项 | Z-Image Base 6B | SD3.5-Large 8B | SenseNova-U1.5-8B-MoT |
|---|---:|---:|---:|
| 配置文件 | [z_image.json](../configs/reflective_t2i/z_image.json) | [sd35.json](../configs/reflective_t2i/sd35.json) | [sensenova_u15.json](../configs/reflective_t2i/sensenova_u15.json) |
| 预览进度 `read_progress` ($p_0$) | `0.24` | `0.24` | `0.36` |
| 浅回退下界 `rewind_min_progress` ($p_{\text{rew}}$) | `0.14` | `0.14` | `0.24` |
| `Flow Bridge` 终点 `stop_progress` ($p_{\text{stop}}$) | `0.32` | `0.32` | `0.46` |
| 浅回退概率 | `0.85` | `0.85` | `0.85` |
| `LoRA` 配置 | `r=96, α=32`（$\alpha/\sqrt{r}$） | `r=96, α=32`（$\alpha/\sqrt{r}$） | `r=96` |
| 学习率（余弦退火） | `1.2e-4 → 1.5e-5` | `1.2e-4 → 1.5e-5` | `1.2e-4 → 1.5e-5` |
| 全局批大小 / 步数（1 Epoch） | `128` / `9,375` | `128` / `9,375` | `128` / `9,375` |
| EMA 衰减率 | `0.999` | `0.999` | `0.999` |

---

## 4. 启动命令

```bash
# 单机 16 卡训练
torchrun --nproc_per_node=16 scripts/run_reflective_t2i.py train \
  --config configs/reflective_t2i/z_image.json \
  --out ./outputs/z_image_lora_1ep

# 多机 64 卡训练（1 Epoch = 9,375 步，global_batch = 128）
python scripts/launch_reflective64.py \
  --config configs/reflective_t2i/z_image.json \
  --output ./outputs/z_image_lora_1ep
```

训练默认每 `1,875` 步保存一次检查点（包含 `corrector.pt` 与滑动平均权重 `corrector_ema.pt`），推理与评测默认加载 `corrector_ema.pt`。
