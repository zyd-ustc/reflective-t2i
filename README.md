# Reflective T2I

**面向冻结流匹配（Flow-Matching）文生图基座的早期自反思与连续潜空间状态转移框架。**

Reflective T2I 在去噪轨迹早期进度 $p_0$ 处通过快速积分预览读取草图语义，利用VLM定位组合性偏差，随后执行**连续状态转移算子**——经保方差浅回退 $p_0 \to p_{\text{rew}}$ 与早期窗口 `[p_rew, p_stop]` 内的 `Flow Bridge`修正全局构图，再于 $p_{\text{stop}}$ 处直接交还给原生冻结 ODE 轨迹完成中高频纹理合成。

```
原生前缀采样 (0 → p₀) ──► 2 步复用前瞻预览 ──► 紧凑 VLM 视觉审校 (~1.47 s)
                                                        │
                                   ┌────────────────────┴────────────────────┐
                               无需修改                                    触发修正
                                   │                                         ▼
                                   │                      保方差流形浅回退 (p₀ → p_rew)
                                   │                      → Flow Bridge (p_rew → p_stop)
                                   │                      → 原生冻结 ODE 尾部续生 (p_stop → 1.0, rewrite)
                                   │                                         │
                                   ▼                                         ▼
                        从缓存状态 z_{p_next} 继续原生采样             闭环复核（按需重投影迭代）
```

---

## 核心机制

1. **早期前瞻预览**：在 $p_0$ 处，第 1 步欧拉前瞻严格对应原生调度器的下一网格状态 $z_{p_{\text{next}}}$。审校通过的样本（占常规提示词 `60%–80%`）直接从缓存的 $z_{p_{\text{next}}}$ 处续跑原生轨迹，仅额外付出 1 步前瞻计算且成图与原生基座完全一致。
2. **VLM视觉审校**：关闭思维链（`disable_thinking = true`）并在单次前向（上限 `144` tokens，`Qwen3-VL-8B-Instruct` 实测 `1.47 s`）内输出压缩 JSON，一次性完成物体计数核对、偏差诊断、原子级修改指令 `instruction` 与消歧后的完整目标描述 `rewrite`。
3. **状态转移算子**：所有触发修正的样本执行：
   - 保方差流形浅回退：$p_0 \to p_{\text{rew}}$；
   - `Flow Bridge`：$p_{\text{rew}} \to p_{\text{stop}}$（挂载 `LoRA`，以 `Prompt + Edit request` 联合条件引导）；
   - 原生流形接管：$p_{\text{stop}} \to 1.0$（关闭 `LoRA`，由冻结基座在 `rewrite` 引导下独立完成剩余 `68%` 轨迹的高频细节渲染，零二次加噪重启）。
4. `LoRA`：在单个冻结主干上原位挂载零初始化可切换 `LoRA`（`rank = 96, alpha = 32.0`，采用 $\alpha / \sqrt{r}$ 缩放），仅训练内部 Transformer 块的注意力、前馈网络与自适应调制线性层，**严格冻结 Patch 输入/输出投影头、文本条件编码支路以及末端 2 层高频解码块（**`no_tail2`**）**，希望从结构上消除网格竖纹并完整保留原生画质先验。

---

## 支持的生成基座

| 生成基座 | 流匹配空间 | 默认配置 | 预览进度 `p₀` | 连续状态转移窗口 `[p_rew, p_stop]` | 状态修正器（`mode: "lora"`） |
|---|---|---|---:|---:|---|
| **Z-Image Base 6B** | 16 通道 VAE 潜空间 | [z_image.json](configs/reflective_t2i/z_image.json) | `0.24` | `[0.14, 0.32]` | `LoRA`（`r=96, α=32`，冻结首尾投影头与末 2 层） |
| **SD3.5-Large 8B** | 16 通道 VAE 潜空间 | [sd35.json](configs/reflective_t2i/sd35.json) | `0.24` | `[0.14, 0.32]` | `LoRA`（`r=96, α=32`，冻结首尾投影头与末 2 层） |
| **SenseNova-U1.5-8B-MoT** | 3 通道 RGB 像素空间 | [sensenova_u15.json](configs/reflective_t2i/sensenova_u15.json) | `0.36` | `[0.24, 0.46]` | `LoRA`（`r=96`，仅挂载 `GEN` 专家线性层） |

---

## 快速开始

```bash
# 64 卡分布式训练 Z-Image LoRA 状态修正器（1 完整 Epoch = 9,375 步，global_batch = 128）
python scripts/launch_reflective64.py \
  --config configs/reflective_t2i/z_image.json \
  --output ./outputs/z_image_lora_1ep

# 运行闭环自反思文生图推理
python scripts/run_reflective_t2i.py infer \
  --config configs/reflective_t2i/z_image.json \
  --checkpoint ./outputs/z_image_lora_1ep/step_009375/corrector_ema.pt \
  --observer-url http://127.0.0.1:8192/v1 \
  --prompt "a photo of a red mug to the left of two blue books" \
  --seed 42 --out ./outputs/infer_demo
```

---

## 文档导航

| 文档                         | 内容概览                                             |
| -------------------------- | ------------------------------------------------ |
| [数据与评测集](docs/data.md)     | `120 万` 成对图像编辑语料、画幅几何对齐规范与组合性评测基准                |
| [模型训练](docs/train.md)      | `Flow Bridge`、可训练 `LoRA` 参数与冻结模块精确清单、联合条件机制与启动命令 |
| [闭环推理](docs/inference.md)  | 预览、VLM 审校、连续状态转移与多轮闭环流程                          |
| [实验评测](docs/evaluation.md) | 组合性基准评测协议、分项准确率、画质与伪影审计以及单卡时延显存剖析                |

## 仓库目录结构

```
configs/reflective_t2i/           # 三大基座标准配置文件 (z_image, sd35, sensenova_u15)
docs/                             # 中文技术文档（数据、训练、推理、评测）
qwen_latent_cot/reflective_t2i/   # 核心框架实现 (core, editors, generators, observers, training)
qwen_latent_cot/benchmarks/       # 组合性文生图基准评分器
scripts/                          # 分布式训练、64 卡并行评测与命令行推理入口
tests/                            # 单元测试套件
```
