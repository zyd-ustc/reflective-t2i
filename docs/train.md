# 模型训练

Reflective T2I 在冻结的流匹配（Flow-Matching）文生图基座上原位挂载零初始化可切换 `LoRA`，在固定的早期潜空间窗口 `[0.06, 0.16]` 内训练单斜率连续状态转移算子。

---

## 1. 早期单斜率 `Flow Bridge` 与联合条件机制

生成基座统一映射至归一化去噪进度轴 $p \in [0, 1]$（`p = 0` 为纯噪声，`p = 1` 为干净潜变量），沿线性流匹配路径 $z_p = p x_0 + (1 - p)\sigma\epsilon$ 演化（潜空间 DiT 中 $\sigma = 1.0$）。

```
源图潜变量 x_S ──► 固定起点 a_{0.06} ══[ Flow Bridge (LoRA, 0.06 → 0.16) ]══► 出口状态 b_{0.16}
                                                                                     │
                                                                                     ▼
                                                                      原生冻结 ODE 尾部续生 (0.16 → 1.0)
                                                                      (Z-Image 14 步 / SD3.5 26 步)
```

### 1.1 固定单斜率 `Flow Bridge`（`[0.06, 0.16]`）

给定配对的源潜变量 $x_S$、目标潜变量 $x_T$ 与共享标准高斯噪声 $\epsilon \sim \mathcal{N}(0, I)$，在固定起点 $p_{\text{start}} = 0.06$ 与出口 $p_{\text{stop}} = 0.16$ 之间构造线性 `Flow Bridge`：

$$a_{p_{\text{start}}} = p_{\text{start}} x_S + (1 - p_{\text{start}})\epsilon, \qquad b_{p_{\text{stop}}} = p_{\text{stop}} x_T + (1 - p_{\text{stop}})\epsilon$$

$$z_\tau = (1 - s)\,a_{p_{\text{start}}} + s\,b_{p_{\text{stop}}}, \qquad v^* = \frac{b_{p_{\text{stop}}} - a_{p_{\text{start}}}}{p_{\text{stop}} - p_{\text{start}}}, \qquad s = \frac{\tau - p_{\text{start}}}{p_{\text{stop}} - p_{\text{start}}}$$

- **与推理保方差回退的精确分布等价**：推理时从观测节点 `p_0 = 0.24` 保方差回退至 `p_start = 0.06`，其噪声项为两项独立标准高斯的保方差线性组合，边缘分布严格为标准高斯 $\mathcal{N}(0, I)$。因此训练期直接在 `p_start = 0.06` 处采样单次标准高斯 $\epsilon$ 构造 $a_{0.06}$，与推理期回退后边缘分布完全一致且不依赖动作标签路由（推理 100% 无动作分支）。
- **早窗口退出与充分冻结尾部**：在 `p_stop = 0.16` 处结束 `LoRA` 干预，让状态修正器专注执行高自由度的全局构图、物体增删与空间位移；剩余高频细节与材质合成完全交由冻结基座独立完成（Z-Image 30 步 `shift = 6.0` 保留 **`14` 步**原生冻结尾部；SD3.5 40 步 `shift = 3.0` 保留 **`26` 步**原生冻结尾部），从机理上消除晚窗口编辑导致的发糊、鬼影与接缝伪影。
- **未编辑区精确恒等**：在任意满足 $x_T = x_S$ 的空间位置上，目标速度严格退化为原生流匹配速度 $v^* = x_S - \epsilon$。

### 1.2 联合文本条件与长短提示词混合

- **联合条件格式（`native_prompt_plus_feedback`）**：
  - **Z-Image**：组装为 `Prompt: <target_scene>\nEdit request: <instruction>` 送入单流文本编码器；
  - **SD3.5**：将声明式目标场景描述 `<target_scene>` 送入 CLIP-L/G，将 `Prompt: <target_scene> | Edit: <instruction>` 送入 T5-XXL，避免 CLIP 词袋对祈使句的误解。
- **训练-推理分布对齐**：训练时以 `50%` 概率从 `short_target_prompt`（10–22 词组合式短描述）采样 `<target_scene>`、以 `50%` 概率从完整 `target_caption` 采样，并强制 `require_scene_in_cond = true`，确保推理期面对短提示词或详细改写提示词均表现稳定。
- **条件失活（Prompt Dropout）**：以 `10%` 概率将条件替换为无条件空提示 `null_cond` 并监督源恒等速度 $v_{\text{id}} = x_S - \epsilon$，支撑推理期编辑引导（`edit_cfg_scale`）。

### 1.3 损失函数与自演进 `Rollout` 重锚定

- **编辑区连续加权速度场 MSE**：采用无外部掩码的连续加权速度均方误差（`delta_weight_lambda = 1.5, delta_weight_max = 3.0`），像素权重由干净潜变量差值 $\|x_T - x_S\|_2$ 相对整图均值自适应决定，不叠加破坏高频或造成梯度冲突的辅助正则项。
- **多步 `Rollout` 重锚定**：前 `600` 步预热结束后，以 `20%` 概率按步级均衡调度在原生调度网格上执行 `1–3` 步无梯度欧拉自演进得到在线状态 $q_\tau$（$\tau \in [p_{\text{start}} + 0.015,\; p_{\text{stop}} - 0.015]$），并监督指向终点 $b_{p_{\text{stop}}}$ 的重锚定速度：

$$v_{\text{reanchor}}^* = \frac{b_{p_{\text{stop}}} - q_\tau}{p_{\text{stop}} - \tau}, \qquad \mathcal{L}_{\text{rollout}} = \left\|\frac{p_{\text{stop}} - \tau}{p_{\text{stop}} - p_{\text{start}}}\left(\hat{v}(q_\tau, \tau) - v_{\text{reanchor}}^*\right)\right\|_w^2$$

  缩放因子 $(p_{\text{stop}} - \tau)/(p_{\text{stop}} - p_{\text{start}})$ 精确抵消分母放大效应，使 `rollout` 步与常规 `bridge` 步梯度量级一致。

---

## 2. 去污染 `LoRA` 参数与冻结模块清单

各基座均在单个冻结主干上原位挂载零初始化可切换 `LoRA`（`mode = "lora"`, `rank = 96, alpha = 32.0`, `use_rslora = true`）：

$$y = W_0 x + \mathbb{I}_{\text{active}} \cdot \frac{\alpha}{\sqrt{r}}\, B A x$$

其中 $W_0$ 与偏置完全冻结（`requires_grad = False`），$A$ 为 Kaiming 均匀初始化，$B$ 严格零初始化。当关闭修正器（`active = False`）时，前向与原生冻结基座逐比特一致。

**去污染冻结原则**：
1. **冻结输入/输出投影头**：防止潜空间通道增益漂移与条纹伪影；
2. **冻结无条件预编码与时间自适应调制层（`noise_refiner` / `adaLN`）**：防止时间步条件增益偏移造成全局对比度或清晰度退化；
3. **冻结末端 2 层 Transformer（`no_tail2`）**：完整保留基座末端高频重建先验。

| 生成基座 | 可训练 `LoRA` 模块（仅 `lora_a` / `lora_b` 更新） | 冻结模块（`requires_grad = False`，不挂 `LoRA`） | 可训练参数量 |
|---|---|---|---|
| **Z-Image Base 6B**<br>（单流 S3-DiT，`layers.0..29`） | **层范围**：`layers.0..27`（前 28 块）<br>**每块 7 个线性层**：`attention.to_q`, `to_k`, `to_v`, `to_out.0`, `feed_forward.w1`, `w2`, `w3`<br>**图像 Token 掩码**：通过 `layers[0]` 前向钩子将 `LoRA` 增量严格掩码至图像 token 区间 `[0 : L_img)`，文本 token 增量与梯度恒为零 | • 主干原权重 $W_0$、VAE、文本编码器<br>• 输入/输出头：`all_x_embedder`、`all_final_layer`<br>• 预编码与时间调制：`noise_refiner.0..1`、`adaLN_modulation.0`<br>• 文本与时间条件支路：`context_refiner.0..1`、`t_embedder`、`cap_embedder`<br>• 末端 2 层：`layers.28..29`（`no_tail2`） | `196` 线性层<br>`196.12M` 参数 |
| **SD3.5-Large 8B**<br>（双流 MMDiT，`transformer_blocks.0..37`） | **层范围**：`transformer_blocks.0..35`（前 36 块）<br>**每块 8 个线性层**：图像流 `attn.to_q/k/v/to_out.0`、`ff.net.0.proj`, `ff.net.2`，以及跨模态文本键值 `attn.add_k_proj`, `attn.add_v_proj` | • 主干原权重 $W_0$、VAE、CLIP-L/G 与 T5-XXL<br>• 输入/输出头：`pos_embed`、`norm_out`、`proj_out`<br>• 全局条件与图像调制：`time_text_embed`、`context_embedder`、`norm1.linear`<br>• 文本流查询与输出支路：`attn.add_q_proj`、`attn.to_add_out`、`ff_context`、`norm1_context`<br>• 末端 2 层：`transformer_blocks.36..37`（`no_tail2`） | `288` 线性层<br>`184.91M` 参数 |

---

## 3. 标准训练配置

| 配置项 | Z-Image Base 6B | SD3.5-Large 8B |
|---|---:|---:|
| 配置文件 | [z_image.json](../configs/reflective_t2i/z_image.json) | [sd35.json](../configs/reflective_t2i/sd35.json) |
| 数据输入 | 离线预编码 `bf16` 潜变量（`16 × 64 × 64`，训练时卸载 VAE） | 清洗后成对图像清单（支持离线预编码） |
| 数据清洗与重采样 | `filter_style = true`, `filter_ambiguous = true`, `require_target_caption = true`, `move 2×`, `count_remove 3×` | 同左 |
| 联合条件与长短混训 | `native_prompt_plus_feedback`, `short_target_prompt_prob = 0.5`, `require_scene_in_cond = true` | 同左 |
| 固定训练窗口 `[fixed_start_progress, stop_progress]` | `[0.06, 0.16]` | `[0.06, 0.16]` |
| `bridge_start_prob` / `tau_margin` | `0.30` / `0.015` | `0.30` / `0.015` |
| `rollout` 概率 / 预热步数 / 最大步数 | `0.20` / `600` / `3`（原生网格） | `0.20` / `600` / `3`（原生网格） |
| 损失函数 | `delta_weighted_velocity_mse`（`λ = 1.5, max = 3.0`） | 同左 |
| `LoRA` 配置 | `r = 96, α = 32`, `rsLoRA`, `no_tail2` | `r = 96, α = 32`, `rsLoRA`, `no_tail2` |
| 批大小配置（64 卡 DDP） | `micro_batch_size = 2`, `grad_accum = 2`, `global_batch = 256` | `micro_batch_size = 2`, `grad_accum = 2`, `global_batch = 256` |
| 优化器与学习率 | AdamW (`β = (0.9, 0.95)`, `wd = 0.01`), `1.5e-4 → 1.5e-5`（warmup `200` 步，余弦退火） | 同左 |
| 训练步数 / 耗时 / EMA | `5,000` 步（`1.003` Epoch，64 张 Ascend 910C 实测 **`3.18 h`**，`114.3 smp/s`），`ema_decay = 0.999` | `5,000` 步（`1` Epoch），`ema_decay = 0.999` |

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

训练每 `1,000` 步保存检查点（`corrector.pt`、`corrector_ema.pt`、`optimizer.pt`、`manifest.json`），推理与评测默认加载滑动平均权重 `step_005000/corrector_ema.pt`。
