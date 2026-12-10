# 模型训练

Reflective T2I 在四类冻结的流匹配（Flow-Matching）文生图基座（单流 DiT `Z-Image`、双流 MMDiT `SD3.5-Large`、潜空间统一多模态 `BAGEL-7B-MoT`、像素空间统一多模态 `SenseNova-U1.5-8B-MoT`）上，通过统一的 `GeneratorAdapter` 抽象原位挂载零初始化可切换 `LoRA`（MoT 额外挂载仅在修正路径生效的可切换文本 KV 残差适配器），在固定早期窗口内训练单斜率连续状态转移算子。

---

## 1. 早期单斜率 `Flow Bridge` 与联合条件机制

四类生成基座均统一映射至归一化去噪进度轴 $p \in [0, 1]$（`p = 0` 为纯噪声，`p = 1` 为干净样本），沿线性流匹配路径 $z_p = p x_0 + (1 - p)\sigma\epsilon$ 演化（潜空间基座 Z-Image / SD3.5 / BAGEL 中 $\sigma = 1.0$；无 VAE 像素空间基座 SenseNova-U1.5 中 $\sigma = 2.0$，统一由 `LinearFlowGeometry(noise_scale=σ)` 处理）。

```
源图状态 x_S ──► 固定起点 a_{p_start} ══[ Flow Bridge (LoRA [+ Switchable Text-KV], p_start → 0.16) ]══► 出口状态 b_{0.16}
                                                                                                              │
                                                                                                              ▼
                                                                                         原生冻结 ODE 尾部续生 (0.16 → 1.0)
                                                                            (Z-Image 14 步 / SD3.5 26 步 / BAGEL 31 步 / U1.5 32 步)
```

### 1.1 固定单斜率 `Flow Bridge`（统一出口 `p_stop = 0.16`）

给定配对的源状态 $x_S$、目标状态 $x_T$ 与共享标准高斯噪声 $\epsilon \sim \mathcal{N}(0, I)$，在固定起点 $p_{\text{start}}$（DiT `0.06` / 50 步 MoT `0.04`）与统一出口 $p_{\text{stop}} = 0.16$ 之间构造线性 `Flow Bridge`：

$$a_{p_{\text{start}}} = p_{\text{start}} x_S + (1 - p_{\text{start}})\sigma\epsilon, \qquad b_{p_{\text{stop}}} = p_{\text{stop}} x_T + (1 - p_{\text{stop}})\sigma\epsilon$$

$$z_\tau = (1 - s)\,a_{p_{\text{start}}} + s\,b_{p_{\text{stop}}}, \qquad v^* = \frac{b_{p_{\text{stop}}} - a_{p_{\text{start}}}}{p_{\text{stop}} - p_{\text{start}}}, \qquad s = \frac{\tau - p_{\text{start}}}{p_{\text{stop}} - p_{\text{start}}}$$

- **与推理保方差回退的精确分布等价**：推理时从观测节点 `p_0`（DiT `0.24` / BAGEL `0.30` / U1.5 `0.34`）保方差回退至 `p_start`，噪声项边缘分布严格为 $\mathcal{N}(0, \sigma^2 I)$。训练期直接在 `p_start` 采样单次噪声构造 $a_{p_{\text{start}}}$，与推理分布完全一致且 100% 无动作标签路由。
- **早窗口退出与充分冻结尾部**：四个基座统一在 `p_stop = 0.16` 处关闭修正器，将剩余高频细节合成完全交还冻结主干（Z-Image 保留 `14` 步、SD3.5 保留 `26` 步、BAGEL 保留 `31` 步、U1.5 保留 `32` 步原生冻结尾部），从机理上消除晚窗口编辑引发的模糊、鬼影与接缝伪影。
- **未编辑区精确恒等**：在任意满足 $x_T = x_S$ 的空间位置上，目标速度严格退化为原生流匹配速度 $v^* = x_S - \sigma\epsilon$。

### 1.2 联合文本条件与长短提示词混合

- **联合条件格式（`native_prompt_plus_feedback`）**：
  - **Z-Image / BAGEL / SenseNova-U1.5**：组装为 `Prompt: <target_scene>\nEdit request: <instruction>` 送入对应单流 / MoT 理解前缀编码器；
  - **SD3.5**：将声明式目标场景描述 `<target_scene>` 送入 CLIP-L/G，将 `Prompt: <target_scene> | Edit: <instruction>` 送入 T5-XXL，避免 CLIP 词袋对祈使句的误解。
- **训练-推理分布对齐**：全部四模型均以 `50%` 概率从 `short_target_prompt`（10–22 词组合式短描述）采样 `<target_scene>`、以 `50%` 概率从完整 `target_caption` 采样，并强制 `require_scene_in_cond = true`。
- **条件失活（Prompt Dropout）**：以 `10%`（DiT `v4.1`）或 `15%`（MoT `v4.3`）概率将条件替换为无条件空提示 `null_cond` 并监督源恒等速度 $v_{\text{id}} = x_S - \sigma\epsilon$，支撑推理期编辑引导（`edit_cfg_scale = 1.45`）。

### 1.3 损失函数与自演进 `Rollout` 重锚定

- **编辑区连续加权速度场 MSE**：采用无外部掩码的连续加权速度均方误差（DiT `λ = 1.5, max = 3.0`；BAGEL `v4.3` `λ = 1.2, max = 2.5`；U1.5 `v4.3` 像素空间 `λ = 1.0, max = 2.0`），不叠加任何辅助正则项。
- **多步 `Rollout` 重锚定**：前 `600` 步预热结束后，按步级均衡调度以 `20%` / `1–3` 步（DiT `v4.1`）或 `30%` / `1–4` 步（MoT `v4.3`）在原生调度网格上执行无梯度欧拉自演进得到在线状态 $q_\tau$（$\tau \in [p_{\text{start}} + 0.015,\; p_{\text{stop}} - 0.015]$），并监督指向终点 $b_{p_{\text{stop}}}$ 的重锚定速度：

$$v_{\text{reanchor}}^* = \frac{b_{p_{\text{stop}}} - q_\tau}{p_{\text{stop}} - \tau}, \qquad \mathcal{L}_{\text{rollout}} = \left\|\frac{p_{\text{stop}} - \tau}{p_{\text{stop}} - p_{\text{start}}}\left(\hat{v}(q_\tau, \tau) - v_{\text{reanchor}}^*\right)\right\|_w^2$$

  缩放因子 $(p_{\text{stop}} - \tau)/(p_{\text{stop}} - p_{\text{start}})$ 精确抵消分母放大效应，使 `rollout` 步与常规 `bridge` 步梯度量级一致。

---

## 2. 去污染 `LoRA` 参数与冻结模块清单

各基座均在单个冻结主干上原位挂载零初始化可切换 `LoRA`（`mode = "lora"`, `rank = 96, alpha = 32.0`, `use_rslora = true`）：

$$y = W_0 x + \mathbb{I}_{\text{active}} \cdot \frac{\alpha}{\sqrt{r}}\, B A x$$

其中 $W_0$ 与偏置完全冻结（`requires_grad = False`），$A$ 为 Kaiming 均匀初始化，$B$ 严格零初始化。当关闭修正器（`active = False`）时，前向与原生冻结基座逐比特一致。

**去污染冻结原则**：
1. **冻结输入/输出投影头**：防止潜空间/像素空间通道增益漂移与条纹伪影；
2. **冻结无条件预编码与时间自适应调制层（`noise_refiner` / `adaLN`）**：防止时间步条件增益偏移造成全局对比度或清晰度退化；
3. **冻结末端 Transformer 层（DiT `no_tail2` / MoT `v4.3` `no_tail4`）**：完整保留基座末端高频重建先验；
4. **MoT 理解支路物理零污染**：在 BAGEL / SenseNova-U1.5 上仅向 GEN-MoT 线性层挂载 `LoRA`，并仅当 `use_corrector = true` 时对缓存的文本前缀 `K/V` 施加零初始化 `SwitchableKVResidual`，保证 `use_corrector = false` 的原生生成与内置自反思路径 **100% 比特级零污染**。

| 生成基座（版本） | 可训练模块（仅 `lora_a` / `lora_b` 更新） | 冻结模块（`requires_grad = False`） | 可训练参数量（实测） |
|---|---|---|---|
| **Z-Image Base 6B**（`v4.1`<br>单流 S3-DiT，`layers.0..29`） | **层范围**：`layers.0..27`（`no_tail2`）<br>**每块 7 层**：`to_q/k/v/to_out.0`, `feed_forward.w1/w2/w3`（`r = 96, α = 32`）<br>**图像 Token 掩码**：增量严格掩码至 `[0 : L_img)` | 主干 $W_0$、VAE、文本编码器、`all_x_embedder`、`all_final_layer`、`noise_refiner`、`adaLN`、`context_refiner`、`layers.28..29` | `196` 线性层<br>**`196.12M`** |
| **SD3.5-Large 8B**（`v4.1`<br>双流 MMDiT，`blocks.0..37`） | **层范围**：`transformer_blocks.0..35`（`no_tail2`）<br>**每块 8 层**：图像流 `attn.to_q/k/v/to_out.0`、`ff.net.0.proj`, `ff.net.2` + 文本键值 `add_k_proj`, `add_v_proj`（`r = 96, α = 32`） | 主干 $W_0$、VAE、CLIP-L/G、T5-XXL、`pos_embed`、`norm_out`、`proj_out`、`time_text_embed`、`norm1`、`add_q/to_add_out/ff_context`、`blocks.36..37` | `288` 线性层<br>**`184.91M`** |
| **BAGEL-7B-MoT**（`v4.3`<br>潜空间 UMM，`layers.0..27`） | **层范围**：`layers.0..23`（`no_tail4`）<br>**GEN-MoT 每块 7 层**：`*_moe_gen` QKV/O + MLP（`r = 96, α = 32`）<br>**可切换文本 KV**：每块 `text_k/v_adapter`（`r = 64, α = 16`） | 主干 $W_0$、VAE、SigLIP ViT、**全部 UND-MoT 理解塔**、`time_embedder`、`vae2llm`、`llm2vae`、`layers.24..27` | `168` 线性层（`207.62M`）+ `48` KV 适配器（`3.15M`）= **`210.76M`** |
| **SenseNova-U1.5-8B-MoT**（`v4.3`<br>像素空间 UMM，`layers.0..41`） | **层范围**：`layers.0..37`（`no_tail4`）<br>**GEN-MoT 每块 7 层**：`*_mot_gen` QKV/O + MLP（`r = 96, α = 24`）<br>**可切换文本 KV**：每块 `text_k/v_adapter`（`r = 32, α = 8`） | 主干 $W_0$、NEOVision、**全部 Qwen3-8B UND 理解塔**、像素 patch 嵌入/输出头、`layers.38..41` | `266` 线性层（`276.43M`）+ `76` KV 适配器（`4.98M`）= **`281.41M`** |

---

## 3. 四模型标准训练配置总览

| 配置项 | Z-Image Base 6B (`v4.1`) | SD3.5-Large 8B (`v4.1`) | BAGEL-7B-MoT (`v4.3`) | SenseNova-U1.5-8B (`v4.3`) |
|---|---:|---:|---:|---:|
| 配置文件 | [z_image.json](../configs/reflective_t2i/z_image.json) | [sd35.json](../configs/reflective_t2i/sd35.json) | [bagel.json](../configs/reflective_t2i/bagel.json) | [sensenova_u15.json](../configs/reflective_t2i/sensenova_u15.json) |
| 数据输入 | 离线预编码 `bf16` 潜变量 | 离线预编码 `bf16` 潜变量 | 离线预编码 `bf16` 潜变量 | 像素空间在线流式（`σ = 2.0`） |
| 数据清洗与重采样 | `filter_style/ambiguous/require_target_caption = true`, `move 2×`, `count_remove 3×` | 同左 | 同左 | 同左 |
| 联合条件与长短混训 | `native_prompt_plus_feedback`, `short_prompt_prob = 0.5`, `require_scene = true` | 同左 | 同左 | 同左 |
| 固定训练窗口 `[p_start, p_stop]` | `[0.06, 0.16]` | `[0.06, 0.16]` | `[0.04, 0.16]` | `[0.04, 0.16]` |
| `bridge_start_prob` / `tau_margin` | `0.30` / `0.015` | `0.30` / `0.015` | `0.30` / `0.015` | `0.30` / `0.015` |
| `rollout` 概率 / 预热 / 最大步数 | `0.20` / `600` / `3` | `0.20` / `600` / `3` | `0.30` / `600` / `4` | `0.30` / `600` / `4` |
| `edit_prompt_dropout` | `0.10` | `0.10` | `0.15` | `0.15` |
| 加权速度损失 `λ / max` | `1.5 / 3.0` | `1.5 / 3.0` | `1.2 / 2.5` | `1.0 / 2.0` |
| `LoRA` 与 `layer_scope` | `r=96, α=32, rsLoRA, no_tail2` | `r=96, α=32, rsLoRA, no_tail2` | `r=96, α=32, rsLoRA, no_tail4` + KV `r=64/α=16` | `r=96, α=24, rsLoRA, no_tail4` + KV `r=32/α=8` |
| 批大小配置（64 卡 DDP） | `mbs=2, ga=2, global=256` | `mbs=2, ga=2, global=256` | `mbs=2, ga=2, global=256`（开梯度检查点） | `mbs=2, ga=2, global=256`（开梯度检查点） |
| 优化器与学习率（余弦退火） | AdamW `1.5e-4 → 1.5e-5`（warmup `200`） | AdamW `1.5e-4 → 1.5e-5`（warmup `200`） | AdamW `1.0e-4 → 1.0e-5`（warmup `300`） | AdamW `1.0e-4 → 1.0e-5`（warmup `300`） |
| 训练步数 / EMA | `5,000` 步（`1.0` Epoch），`ema=0.999` | `5,000` 步（`1.0` Epoch），`ema=0.999` | `7,500` 步（`1.5` Epoch），`ema=0.999` | `7,500` 步（`1.5` Epoch），`ema=0.999` |

---

## 4. 启动命令

```bash
# 1. 离线预编码 Z-Image 潜变量（64 卡并行，约 12.4 分钟，零长宽比/IO 丢失）
export VC_WORKER_HOSTS="host0,host1,host2,host3"
python scripts/launch_preencode64.py \
  --manifest-glob /path/to/clean_manifests/manifest_*.jsonl \
  --out-dir /path/to/preencoded_zimage_512

# 2. 64 卡分布式训练 Z-Image（5,000 步，global_batch = 256）
python scripts/launch_reflective64.py \
  --config configs/reflective_t2i/z_image.json \
  --output ./outputs/z_image_lora_1ep

# 单机 16 卡调试或训练
torchrun --nproc_per_node=16 scripts/run_reflective_t2i.py train \
  --config configs/reflective_t2i/z_image.json \
  --out ./outputs/z_image_lora_16npu
```

训练按 `save_every`（DiT 每 `1,000` 步 / MoT 每 `1,250` 步）保存检查点（`corrector.pt`、`corrector_ema.pt`、`optimizer.pt`、`manifest.json`），推理与评测默认加载终步滑动平均权重（DiT `step_005000/corrector_ema.pt`，MoT `v4.3` `step_007500/corrector_ema.pt`）。MoT `v4.3` 一键 64 卡队列脚本见 [run_mot_v43_retrain_only64.sh](../scripts/run_mot_v43_retrain_only64.sh)。
