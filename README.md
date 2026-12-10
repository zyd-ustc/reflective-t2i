# Reflective T2I

**面向冻结流匹配（Flow-Matching）文生图基座的观测-编辑噪级解耦闭环自反思与潜空间状态转移框架。**

Reflective T2I 在**单个冻结生成主干**上通过原位可切换 `LoRA` 构建两轮闭环自反思生成流程，同时支持**冻结 DiT + 轻量外部 VLM 审校器**（`Z-Image Base 6B`、`SD3.5-Large 8B`）与**统一多模态 MoT 单模型零额外显存自反思**（`BAGEL-7B-MoT`、`SenseNova-U1.5-8B-MoT`，直接复用基座自身冻结理解支路 UND，并通过仅在修正路径激活的可切换文本 KV 零初始化残差适配器保证自反思侧零污染）。核心设计为**观测-编辑噪级解耦（Observation–Editing Decoupling）**：

- **高信噪比观测（DiT `read_progress = 0.24` / BAGEL `0.30` / 像素空间 U1.5 `0.34`）**：在结构清晰、低误报的去噪节点（如 Z-Image 30 步 `shift = 6.0` 第 `20` 步）执行 `3` 步复用前瞻预览，由外部 `Qwen3-VL-8B-Instruct` 或统一多模态基座自身的冻结理解支路精准识别组合性缺陷；
- **早窗口状态转移（DiT `[0.06, 0.16]` / MoT `v4.3` `[0.04, 0.16]`）**：触发修正时执行保方差浅回退，在早期窗口内启用零初始化去污染 `LoRA`（MoT 额外激活可切换文本 KV 残差适配器，并采用 `no_tail4` 冻结末端 4 层保护高频纹理）执行 `Flow Bridge` 修正，随后统一在 `p_stop = 0.16` 退出并交还冻结主干完成原生去噪尾部；
- **指令细化与择优（RefineR2 + Anytime Keep-Best）**：支持 `1–4` 轮闭环反思，次轮采用“中性复核 + 具体化单句改写（`≤ 16` 词）”打破重复指令死循环，配合改写防幻觉守卫（`sanitize_target_rewrite`）与保守两两择优（`Keep-Best`，解析异常保守回退旧图 + 连续回滚早停）严格保障画质与语义单调不回退。

```
原生前缀采样 (0 → p_0) ──► 3 步复用前瞻预览 ──► 紧凑视觉审校（外置 VLM 或 MoT 自身 UND）
                                                        │
                                   ┌────────────────────┴────────────────────┐
                               无需修改                                    触发修正
                                   │                                         ▼
                                   │                      保方差浅回退 (p_0 → p_rew)
                                   │                      → Flow Bridge [p_rew, p_stop] (LoRA [+ Switchable Text-KV])
                                   │                      → 原生冻结 ODE 尾部续生 (p_stop → 1.0)
                                   │                                         │
                                   ▼                                         ▼
                        从缓存状态 z_{p_0} 续跑原生轨迹             有状态 ≤16 词复核 + 保守 Keep-Best
```

---

## 核心指标亮点（独立异族裁判 `Qwen3.8-27B`，`N = 1,633`）

### 四架构总览（DiT 外置审校 & UMM 零额外显存自反思）

| 生成基座（版本） | 审校模式（额外审校显存） | `A_native` | `B_R2_kb_r2`（重采 + KB） | **Reflective T2I（最优臂，Δ vs 原生）** | GenEval-VLM（`pos`） / GenEval++ / GenEval2 | 构图保持 `Layout16 ↑`（相对 `B_R2`） | 27B 盲审 `Q / Ghost%` | 主干显存增量 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Z-Image Base 6B**（`v4.1`） | 外置 `Qwen3-VL-8B`（`~16.5 GB` 共享） | `55.80%` | `63.57%` | **`64.00%`**（`+8.20 pp`, `C_R2_kb_r2`, **#1**） | `92.32%` (`73.0%`) / `76.07%` / `23.62%` | **`0.693`**（**`3.30×`**） | `6.96 / 0.0%` | `+0.84 GB` |
| **SD3.5-Large 8B**（`v4.1`） | 外置 `Qwen3-VL-8B`（`~16.5 GB` 共享） | `42.87%` | `47.43%` | **`47.59%`**（`+4.72 pp`, `C_R2_kb_both`, **#1**） | `85.63%` (`61.0%`) / `44.64%` / `12.50%` | **`0.680`**（**`5.08×`**） | `6.60 / 4.2%` | `+0.70 GB` |
| **BAGEL-7B-MoT**（`v4.2`） | **单模型自反思 `bagel_self`（`0 GB`）** | `46.45%` | `49.36%` | **`49.58%`**（`+3.13 pp`, `C_R2_kb_both`, **#1 vs `B_R2_kb_r2`**） | `89.10%` (`67.0%`) / `47.14%` / `12.50%` | **`0.647`**（**`1.95×`**） | `7.33 / 0.0%` | `+0.90 GB` |
| **SenseNova-U1.5-8B-MoT**（`v4.2`） | **单模型自反思 `u15_self`（`0 GB`）** | `61.46%` | `67.86%` | **`64.92%`**（`+3.46 pp`, `ef=0.6 C_R2_kb_both`） | `98.53%` (`99.0%`) / `70.36%` / `25.88%` | **`0.775`**（**`1.55×`**） | `6.45 / 5.2%` | `+1.40 GB` |

> 注：上表记录已完成的 `v4.1 / v4.2` 全量 `Qwen3.8-27B` 三基准评测结果；`Layout16` 统一汇报同批首轮触发样本上 `C_R2_kb_r2` 相对 `B_R2` 的保持度与倍率。两大 MoT 基座已完成 `v4.3` 最终重训（见下表最新配置），统一的**四模型官方 GenEval (`mmdet`, `553 × 4 = 2,212` 图 × 1–4 轮) + UMM 自反思基线（`Native-Think` / `UiG` / `UMM-Reflection base & RL`）评测计划与目标产物**见 [实验评测 §11](docs/evaluation.md#11-统一四模型官方-genevalmmdet1234-轮与-umm-自反思基线评测计划及目标产物)。

### 主基座详细对照（Z-Image Base 6B `v4.1`，`Qwen3.8-27B`，`N = 1,633`）

| 方法 | GenEval-VLM (`553`) | 空间方位 `position` | GenEval++-VLM (`280`) | GenEval2-VLM (`800`) | **三基准宏平均** | 修复 / 误损 | 27B 盲审 `Q / Ghost%` | 构图保持 `Layout16 ↑` (`n = 812`) | 端到端期望时延 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_native`（原生冻结 30 步） | `85.27%` | `48.0%` | `65.00%` | `17.12%` | `55.80%` | — | `7.75 / 0.0%` | `1.000` | `8.77 s` |
| `B_posthoc_kb_r2`（成图重采 + Keep-Best） | `89.97%` | `65.0%` | `76.07%` | `22.75%` | `62.93%` | `+135 / -32 (+103)` | `7.88 / 0.0%` | — | `17.64 s` |
| `B_R2_kb_r2`（同门槛两轮重采 + Keep-Best） | `90.97%` | `65.0%` | `75.36%` | `24.38%` | `63.57%` | `+148 / -28 (+120)` | `7.79 / 0.0%` | `0.210` | `17.16 s` |
| **Reflective T2I（`C_R2_kb_r2`）** | **`92.32%`** | **`73.0%`** | **`76.07%`** | `23.62%` | **`64.00%`** | **`+143 / -19 (+124)`** | `6.96 / 0.0%` | **`0.693`（`3.30×`）** | **`15.59 s`** |

> 完整 20 组对照、因果消融（零训练 SDEdit / 无 Tail Rewrite 纯 LoRA / 错配指令 Arm E）、版本演进对比、显存双栏拆解以及 **SD3.5-Large**、**BAGEL-7B-MoT**、**SenseNova-U1.5-8B-MoT** 全量 27B 评测与自反思归因诊断见 [实验评测](docs/evaluation.md)。

---

## 支持的生成基座

| 生成基座 | 架构与流匹配空间 | 默认配置 | 审校后端 | 观测进度 `p_0` | 状态转移窗口 `[p_rew, p_stop]` | 状态修正器（`mode: "lora"`） |
|---|---|---|---|---:|---:|---|
| **Z-Image Base 6B** | 单流 DiT / 16 通道 VAE 潜空间（`30` 步，`shift=6.0`） | [z_image.json](configs/reflective_t2i/z_image.json) | 外部 `Qwen3-VL-8B` | `0.24`（第 20 步） | `[0.06, 0.16]`（8 步桥 + 14 步冻结尾部） | `LoRA`（`r = 96, α = 32, rsLoRA`，`196` 线性层 / `196.12M` 参数，仅作用于图像 token，冻结 `noise_refiner`、`adaLN` 与末 2 层） |
| **SD3.5-Large 8B** | 双流 MMDiT / 16 通道 VAE 潜空间（`40` 步，`shift=3.0`） | [sd35.json](configs/reflective_t2i/sd35.json) | 外部 `Qwen3-VL-8B` | `0.24`（第 20 步） | `[0.06, 0.16]`（9 步桥 + 26 步冻结尾部） | `LoRA`（`r = 96, α = 32, rsLoRA`，`288` 线性层 / `184.91M` 参数，冻结 `adaLN`、文本输出支路与末 2 层） |
| **BAGEL-7B-MoT**（`v4.3`） | 统一多模态 MoT / 16 通道 VAE 潜空间（`50` 步，`shift=3.0`） | [bagel.json](configs/reflective_t2i/bagel.json) | 内置自反思 `bagel_self`（零额外显存） | `0.30`（第 27 步） | `[0.04, 0.16]`（12 步桥 + 31 步冻结尾部） | GEN-MoT `LoRA`（`r = 96, α = 32, no_tail4`，`168` 层 / `207.62M`）+ 可切换文本 KV 残差（`48` 适配器 / `3.15M`, `r = 64, α = 16`），共 `210.76M`（UND 自反思零污染） |
| **SenseNova-U1.5-8B-MoT**（`v4.3`） | 统一多模态 MoT / 像素空间 `σ = 2.0`（`50` 步，`shift=3.0`） | [sensenova_u15.json](configs/reflective_t2i/sensenova_u15.json) | 内置自反思 `u15_self`（零额外显存） | `0.34`（第 31 步） | `[0.04, 0.16]`（12 步桥 + 32 步冻结尾部） | GEN-MoT `LoRA`（`r = 96, α = 24, no_tail4`，`266` 层 / `276.43M`）+ 可切换文本 KV 残差（`76` 适配器 / `4.98M`, `r = 32, α = 8`），共 `281.41M`（UND 自反思零污染） |

---

## 快速开始

```bash
# 1. 64 卡离线预编码训练潜变量（120 万对，约 12.4 分钟）
python scripts/launch_preencode64.py \
  --manifest-glob /path/to/clean_manifests/manifest_*.jsonl \
  --out-dir /path/to/preencoded_zimage_512

# 2. 64 卡分布式训练 Z-Image LoRA 状态修正器（1 Epoch = 5,000 步，global_batch = 256，约 3.18 小时）
python scripts/launch_reflective64.py \
  --config configs/reflective_t2i/z_image.json \
  --output ./outputs/z_image_lora_1ep

# 3. 启动 VLM 审校服务并运行闭环推理
vllm serve Qwen/Qwen3-VL-8B-Instruct --host 127.0.0.1 --port 8192

python scripts/run_reflective_t2i.py infer \
  --config configs/reflective_t2i/z_image.json \
  --checkpoint ./outputs/z_image_lora_1ep/step_005000/corrector_ema.pt \
  --observer-url http://127.0.0.1:8192/v1 \
  --prompt "a photo of a red mug to the left of two blue books" \
  --seed 42 --out ./outputs/infer_demo
```

---

## 文档导航

| 文档 | 内容概览 |
|---|---|
| [数据与评测集](docs/data.md) | 清洗后的 `120 万` 成对编辑语料、四模型潜变量/像素输入规范、官方 GenEval (`mmdet`) 与独立 `Qwen3.8-27B` VLM 双评测协议 |
| [模型训练](docs/train.md) | 四模型统一 `Flow Bridge`、去污染 `LoRA` 与 MoT 可切换文本 KV 适配器清单、损失函数与 64 卡训练配方 |
| [闭环推理](docs/inference.md) | 四模型观测-编辑解耦流水线（外置 VLM 与零显存自反思）、`verdict_conf` 与防幻觉守卫、1–4 轮 Anytime Keep-Best 与 NFE 拆解 |
| [实验评测](docs/evaluation.md) | 历史四架构 `Qwen3.8-27B` 全量对照与因果消融、以及**四模型统一官方 GenEval (`mmdet`) 1–4 轮 + UMM 自反思基线评测计划与目标产物** |

## 仓库目录结构

```
configs/reflective_t2i/           # 标准配置文件 (z_image.json, sd35.json, bagel.json, sensenova_u15.json)
docs/                             # 中文技术文档（数据、训练、推理、评测）
qwen_latent_cot/reflective_t2i/   # 核心框架实现 (core, editors, evaluation, generators, observers, training)
qwen_latent_cot/benchmarks/       # 组合性文生图基准评分器
scripts/                          # 数据清洗、潜变量预编码、64 卡训练/评测与命令行推理入口
tests/                            # 单元测试套件
```
