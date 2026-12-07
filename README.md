# Reflective T2I

**面向冻结流匹配（Flow-Matching）文生图基座的观测-编辑噪级解耦闭环自反思与潜空间状态转移框架。**

Reflective T2I 在**单个冻结生成主干**上通过原位可切换 `LoRA` 与轻量外部 VLM 审校器构建两轮闭环自反思生成流程，核心设计为**观测-编辑（Observation–Editing ）**：

- **高信噪比观测（**`read_progress = 0.24`**）**：在结构清晰、低误报的去噪节点（Z-Image 30 步 `shift = 6.0` 第 `20` 步）执行 `3` 步复用前瞻预览，由 `Qwen3-VL-8B-Instruct` 精准识别组合性缺陷；
- **早窗口状态转移（**`[0.06, 0.16]`**）**：触发修正时执行浅回退（`0.24 → 0.06`），在早期潜空间窗口 `[0.06, 0.16]` 内启用零初始化去污染 `LoRA` 执行 `8` 步 `Flow Bridge` 修正，随后在 `p_stop = 0.16` 退出并交还冻结主干完成 `14` **步原生去噪尾部**（`0.16 → 1.00`）以重建自然高频纹理；
- **指令细化与择优（RefineR2 + Pairwise Keep-Best）**：次轮复核采用“中性复核 + 具体化单句改写（`≤ 16` 词）”打破重复指令死循环，并通过零训练两两择优（`keep_best_mode = "r2_only"`，解析异常保守回退旧图）严格阻断次轮画质与语义回退。

```
原生前缀采样 (0 → 0.24) ──► 3 步复用前瞻预览 ──► 紧凑 VLM 视觉审校 (~1.30 s)
                                                        │
                                   ┌────────────────────┴────────────────────┐
                               无需修改                                    触发修正
                                   │                                         ▼
                                   │                      浅回退 (0.24 → 0.06)
                                   │                      → Flow Bridge [0.06, 0.16] (LoRA, 8 步)
                                   │                      → 原生冻结 ODE 尾部续生 (0.16 → 1.0, 14 步)
                                   │                                         │
                                   ▼                                         ▼
                        从缓存状态 z_{0.25} 续跑原生轨迹           有状态 ≤16 词复核 + 保守 Keep-Best (R2)
```

---

## 核心指标亮点（Z-Image Base 6B，裁判 `Qwen3.8-27B`，`N = 1,633`）

| 方法                                  | GenEval-VLM (`553`) | 空间方位 `position` | GenEval++-VLM (`280`) | GenEval2-VLM (`800`) | **三基准宏平均** | 修复 / 误损             | 27B 盲审 `Q / Ghost%` | 构图保持 `Layout16 ↑` (`n = 812`) | 端到端期望时延   |
| ----------------------------------- | ------------------: | --------------: | --------------------: | -------------------: | ---------: | ------------------: | ------------------: | ----------------------------: | --------: |
| `A_native`（原生冻结 30 步）               | `85.27%`            | `48.0%`         | `65.00%`              | `17.12%`             | `55.80%`   | —                   | `7.75 / 0.0%`       | `1.000`                       | `8.77 s`  |
| `B_posthoc_kb_r2`（成图重采 + Keep-Best） | `89.97%`            | `65.0%`         | `76.07%`              | `22.75%`             | `62.93%`   | `+135 / -32 (+103)` | `7.88 / 0.0%`       | —                             | `17.64 s` |
| `B_R2_kb_r2`（同门槛两轮重采 + Keep-Best）   | `90.97%`            | `65.0%`         | `75.36%`              | `24.38%`             | `63.57%`   | `+148 / -28 (+120)` | `7.79 / 0.0%`       | `0.210`                       | `17.16 s` |
| `Reflective T2I`**（**`C_R2_r2`**）** | `92.32%`            | `73.0%`         | `76.07%`              | `23.62%`             | `64.00%`   | `+143 / -19 (+124)` | `6.96 / 0.0%`       | `0.693`**（**`3.30×`**）**      | `15.59 s` |

> 完整 20 组对照、因果消融（零训练 SDEdit / 无 Tail Rewrite 纯 LoRA / 错配指令 Arm E）、版本演进对比、显存双栏拆解与 SD3.5 跨架构结果见 [实验评测](docs/evaluation.md)。

---

## 支持的生成基座

| 生成基座 | 流匹配空间 | 默认配置 | 观测进度 `p_0` | 状态转移窗口 `[p_rew, p_stop]` | 状态修正器（`mode: "lora"`） |
|---|---|---|---:|---:|---|
| **Z-Image Base 6B** | 16 通道 VAE 潜空间 | [z_image.json](configs/reflective_t2i/z_image.json) | `0.24`（第 20 步） | `[0.06, 0.16]`（8 步桥 + 14 步冻结尾部） | `LoRA`（`r = 96, α = 32`, `rsLoRA`，`196` 线性层 / `196.12M` 参数，仅作用于图像 token，冻结 `noise_refiner`、`adaLN` 与末 2 层） |
| **SD3.5-Large 8B** | 16 通道 VAE 潜空间 | [sd35.json](configs/reflective_t2i/sd35.json) | `0.24`（第 20 步） | `[0.06, 0.16]`（9 步桥 + 26 步冻结尾部） | `LoRA`（`r = 96, α = 32`, `rsLoRA`，`288` 线性层 / `184.91M` 参数，冻结 `adaLN`、文本输出支路与末 2 层） |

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
| [数据与评测集](docs/data.md) | 清洗后的 `120 万` 成对编辑语料、`bf16` 潜变量预编码规范与非官方 VLM 组合性评测协议说明 |
| [模型训练](docs/train.md) | 早期单斜率 `Flow Bridge` `[0.06, 0.16]`、去污染 `LoRA` 参数与冻结模块清单、损失函数与 64 卡训练配方 |
| [闭环推理](docs/inference.md) | 观测-编辑解耦流水线、精确 NFE 拆解、有状态 `≤ 16` 词复核与保守两两择优机制 |
| [实验评测](docs/evaluation.md) | 独立 `Qwen3.8-27B` 裁判全量 20 组对照、因果消融、构图保持度、版本演进对比、硬件双栏开销与 SD3.5 结果 |

## 仓库目录结构

```
configs/reflective_t2i/           # 标准配置文件 (z_image.json, sd35.json)
docs/                             # 中文技术文档（数据、训练、推理、评测）
qwen_latent_cot/reflective_t2i/   # 核心框架实现 (core, editors, evaluation, generators, observers, training)
qwen_latent_cot/benchmarks/       # 组合性文生图基准评分器
scripts/                          # 数据清洗、潜变量预编码、64 卡训练/评测与命令行推理入口
tests/                            # 单元测试套件
```
