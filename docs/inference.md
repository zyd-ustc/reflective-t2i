# 闭环推理

Reflective T2I 采用**观测-编辑噪级解耦**架构，在单个冻结生成主干上依次执行**高信噪比前瞻预览 → 紧凑 VLM 审校 → 早期窗口** `Flow Bridge` **状态转移 → 冻结原生尾部续生 → 有状态次轮细化与保守两两择优**。

---

## 1. 端到端闭环流程

```
Prompt, 初始噪声 z₀
   │
   ▼  1. 原生前缀采样 (0 → 0.24)                   [冻结基座，LoRA 关闭；Z-Image 前 20 步]
 z_{0.24} ──► 2. 3 步复用前瞻预览                  [缓存下一原生节点 z_{0.25}；仅多付出 3 NFE]
   │              │
   │              ▼  3. VLM 视觉审校          [Qwen3-VL-8B，关闭思维链，≤ 192 tokens，~1.30 s]
   │       ┌──────┴──────┐
   │   无需修改        触发修正 (issue, instruction, rewrite)
   │       │             │
   │       │             ▼  4. Round-1 早期窗口状态转移
   │       │         保方差流形浅回退 (0.24 → 0.06)
   │       │         → Flow Bridge [0.06, 0.16]（开启 LoRA，8 步原生网格，edit_cfg = 1.45）
   │       │         → 原生冻结 ODE 尾部续生 (0.16 → 1.00，关闭 LoRA，14 步，rewrite 引导)
   │       │             │
   │       │             ▼  5. Round-2 有状态闭环复核（max_corrections = 2）
   │       │       ┌─────┴─────┐
   │       │   审校通过      仍需修正（≤ 16 词中性复核 + 细化指令）
   │       │       │             │
   │       │       │             ▼  新鲜标准高斯重投影回 p₀ = 0.24 → 重复步骤 4
   │       │       │             ▼  6. 保守两两择优（Keep-Best r2_only，~0.96 s）
   ▼       ▼       ▼                比较 (R1, R2)：胜者为 A 则回退 R1，解析失败默认保留 A
从 z_{0.25} 续跑    输出最终图像
```

### 各阶段说明

1. **高信噪比前瞻观测（**`read_progress = 0.24`**,** `lookahead_steps = 3`**）**：
   - 在 Z-Image 的 `shift = 6.0` 时间调度下，`p_0 = 0.24` 对应第 `20 / 30` 步（前缀消耗 `40 NFE`，占原生总 NFE 的 `65.6%`）。选择该观测点而非更早步数，是因为实测标定表明更早步数（如第 14 步）的前瞻草图误差大，会显著拉高 VLM 误报率；而在第 20 步执行 3 步前瞻（节点 `[0.24, 0.525, 0.81, 1.0]`，第 3 步位于 `cfg_interval = [0, 0.80]` 之外仅耗 1 NFE）既能获得清晰预览，又将第 1 步精确复用为原生下一网格节点 `z_{0.25}`。
   - **未触发快速退出**：若 VLM 判定已满足全部约束，管线直接从缓存状态 `z_{0.25}` 继续运行剩余 `10` 步原生去噪，仅额外付出 `+3 NFE`（`64` vs 原生 `61 NFE`），且成图与冻结原生基座一致。
2. **结构化紧凑视觉审校（外置 VLM 或 MoT 零额外显存自反思）**：
   - 冻结 DiT（`Z-Image`、`SD3.5-Large`）使用冻结的 `Qwen3-VL-8B-Instruct`（支持 `openai_vlm` HTTP 或同卡 `local_hf`）；统一多模态 MoT（`BAGEL-7B-MoT`、`SenseNova-U1.5-8B-MoT`）直接复用自身冻结理解支路（`bagel_self` / `u15_self`，**额外显存 `0 GB`**）。
   - 统一关闭思维链（`disable_thinking = true`, `max_new_tokens = 192`, `temperature = 0.0`），输出压缩 JSON：`counts`、`issue`、`match`、`action`、`instruction`、`rewrite`、`verdict_conf`（明确定义为“裁决确信度”，禁止输出图文匹配比例；解析器同时兼容旧键名 `conf` / `confidence` 及动作同义词）。
   - 仅核对原始提示词显式约束（物体、精确计数、颜色/属性、相对位置），强制 `instruction` 锚定具体对象（`WHICH`）与目标位置（`WHERE`）；并叠加三重防幻觉守卫：严格 Schema 校验（`verdict_conf < 0.75` 退化为 `gated_noop`）、非视觉元指令拦截（`non_visual_instruction`）与目标改写保真校验（`sanitize_target_rewrite`，防止改写篡改数量词、空间方位或凭空塞入文字）。
3. **观测-编辑噪级解耦与状态转移（**`0.24 → 0.06 → 0.16 → 1.00`**）**：
   - **保方差流形浅回退（**`0.24 → 0.06`**）**：通过保方差混合 $z_{0.06} = \alpha z_{0.24} + \beta \xi$（$\alpha = 0.06 / 0.24 = 0.25$, $\beta = \sqrt{0.94^2 - (0.25 \times 0.76)^2} \approx 0.9206$）将潜变量平滑回退至高可塑性低噪级流形，在赋予足够结构修改空间的同时，实测在 812 条触发样本上仍保持显著高于全轨迹重采样的构图相关性（`Layout16 = 0.791 vs 0.219`, `DINOv3 = 0.859 vs 0.775`）。
   - **早期单斜率** `Flow Bridge`**（**`[0.06, 0.16]`**）**：开启 `LoRA`，在原生调度网格的 `8` **个子步**（`[0.06, 0.0667, 0.0769, 0.0880, 0.1000, 0.1130, 0.1273, 0.1429, 0.16]`）上以联合条件 `Prompt: <rewrite>\nEdit request: <instruction>` 执行欧拉积分，并采用基于冻结原基座锚点的编辑引导（`edit_cfg_scale = 1.45, edit_cfg_mode = "base_anchor"`）与全局 RMS 置信域截断（`trust_region_rho = 1.3`）：
     $$
     v_{\text{guided}} = v_{\text{base}} + s_{\text{edit}} \cdot \operatorname{clip}_{\text{RMS}}\!\big(v_{\text{edit}} - v_{\text{base}},\; \rho \|v_{\text{base}}\|_{\text{RMS}}\big)
     $$

     可选低模糊工作点设置 `edit_cfg_early_frac = 0.6`（仅在前 60% 桥步开启双前向引导，减少 3 NFE 并进一步降低模糊率）。
   - **原生冻结尾部（**`0.16 → 1.00`**）**：在 `p_stop = 0.16` 处彻底关闭 `LoRA`，交由冻结基座在 `rewrite` 引导下完成 `14` **步**原生去噪（SD3.5 为 `26` **步**），生成自然的图像纹理。
4. **多轮细化（1–4 轮 Anytime Monotonicity）、新鲜噪声重投影与保守两两择优**：
   - **有状态 `≤ 16` 词中性复核（`stateful_r2 = true`）**：将已执行的历史指令注入后续轮次复核上下文，要求审校器先中性检验当前最优图是否达标；若同一缺陷仍存在，禁止原样复读，而是结合当前画面具体空位或特征生成 `≤ 16` 词的细化祈使指令。
   - **新鲜噪声重投影**：若第 $k \ge 2$ 轮触发，将当前最优干净状态 $x_1^{(k-1)}$ 与独立新采样的单位方差高斯噪声 $\epsilon_{\text{fresh}} \sim \mathcal{N}(0, I)$ 重新混合至 $z_{p_0}^{(k)} = p_0 x_1^{(k-1)} + (1 - p_0)\sigma\epsilon_{\text{fresh}}$（杜绝 Round-0 鬼影回流），随后重复步骤 3。
   - **保守两两择优（`Keep-Best`）与连续回滚早停**：使用同一审校器对 `(Image A = 当前最优图, Image B = 本轮候选图)` 执行单次短输出对比（`max_new_tokens = 48`），胜者为 `A` 或解析失败均**保守回退保留 `A`**；默认配置中 DiT 使用 `keep_best_mode = "r2_only"`，高触发 MoT 自反思评测推荐同时开启 R1 Keep-Best（`r1_and_r2` / `--kb-r1`）。在 1–4 轮全量评测（[eval_geneval_4rounds.py](../scripts/eval_geneval_4rounds.py)）中启用 `max_consecutive_rollbacks = 2`（连续两轮回滚自动早停），保障每增加一轮的精确度单调不降且不浪费无效算力。

---

## 2. 精确 NFE 拆解（Z-Image Base 6B，`30` 步，`shift = 6.0`，`cfg_interval = [0.0, 0.80]`）

管线通过 `GeneratorAdapter.track_nfe()` 前向钩子精确统计每次主干网络前向次数，**条件（cond）与无条件（uncond）CFG 前向分别计为 1 次 NFE**（`cfg_interval` 内每欧拉步计 `2 NFE`，区间外计 `1 NFE`）：

| 推理路径                                 | `prefix_nfe` (`0 → 0.24`) | `preview_nfe` (3 步) | `bridge_nfe` (`[0.06, 0.16]`, 8 步) | `tail_nfe` (`0.16 → 1.0`, 14 步) | `base / corrector` | `total_nfe` |
| ------------------------------------ | ------------------------: | ------------------: | ---------------------------------: | ------------------------------: | -----------------: | ----------: |
| `A_native`（原生 30 步基座）                | `40`                      | `0`                 | `0`                                | `21`（`0.24 → 1.0`）              | `61 / 0`           | `61`        |
| `C_reflective`（未触发，复用 `z_{0.25}`）    | `40`                      | `5`                 | `0`                                | `19`（`0.25 → 1.0`）              | `64 / 0`           | `64`        |
| `C_reflective`（单轮 `C_R1`，`ef = 1.0`） | `40`                      | `5`                 | `16`                               | `27`                            | `80 / 8`           | `88`        |
| `C_reflective`（单轮 `C_R1`，`ef = 0.6`） | `40`                      | `5`                 | `13`                               | `27`                            | `77 / 8`           | `85`        |
| `C_reflective`（两轮 `C_R2`，`ef = 1.0`） | `40`                      | `5`                 | `32`                               | `54`                            | `115 / 16`         | `131`       |

> 注：单轮 `B_R1`（预览触发后从 `p = 0` 全轨迹重采）消耗 `40 + 5 + 61 = 106 NFE`；两轮 `B_R2` 消耗 `40 + 5 + 61 + 61 = 167 NFE`。`C_R1` / `C_R2` 分别比 `B_R1` / `B_R2` 少 `18` / `36 NFE`。

---

## 3. 四模型默认推理参数

| 生成基座（版本） | 采样步数 / CFG / `cfg_interval` | 审校后端（额外显存） | 观测进度 `p_0`（3 步预览） | 桥窗口 `[p_rew, p_stop]`（桥步数） | `edit_cfg` / `early_frac` / `rho` | 冻结尾部步数 | 次轮与择优机制 |
|---|---:|---|---:|---:|---|---:|---|
| **Z-Image Base 6B** (`v4.1`) | `30` / `4.0` / `[0.0, 0.8]` | 外置 `Qwen3-VL-8B` (`~16.5 GB`) | `0.24`（第 20 步） | `[0.06, 0.16]`（8 步） | `1.45` / `1.0` / `1.3` | `14` | `stateful_r2` + `Keep-Best`（默认 `r2_only`） |
| **SD3.5-Large 8B** (`v4.1`) | `40` / `4.5` / `[0.0, 0.8]` | 外置 `Qwen3-VL-8B` (`~16.5 GB`) | `0.24`（第 20 步） | `[0.06, 0.16]`（9 步） | `1.45` / `1.0` / `1.3` | `26` | `stateful_r2` + `Keep-Best`（默认 `r2_only`） |
| **BAGEL-7B-MoT** (`v4.3`) | `50` / `4.0` / `[0.0, 0.6]` | 内置 `bagel_self` (**`0 GB`**) | `0.30`（第 27 步） | `[0.04, 0.16]`（12 步） | `1.45` / `0.6` / `1.3` | `31` | `stateful_r2` + `Keep-Best`（评测推荐 `--kb-r1`） |
| **SenseNova-U1.5-8B** (`v4.3`) | `50` / `4.0` / `[0.0, 0.8]` | 内置 `u15_self` (**`0 GB`**) | `0.34`（第 31 步） | `[0.04, 0.16]`（12 步） | `1.45` / `0.6` / `1.3` | `32` | `stateful_r2` + `Keep-Best`（评测推荐 `--kb-r1`） |

---

## 4. 调用方式

```bash
# 1. 启动兼容 OpenAI 接口的 VLM 审校服务
vllm serve Qwen/Qwen3-VL-8B-Instruct --host 127.0.0.1 --port 8192

# 2. 运行闭环自反思推理（默认两轮 + 有状态复核 + 保守 Keep-Best）
python scripts/run_reflective_t2i.py infer \
  --config configs/reflective_t2i/z_image.json \
  --checkpoint ./outputs/z_image_lora_1ep/step_005000/corrector_ema.pt \
  --observer-url http://127.0.0.1:8192/v1 \
  --prompt "a photo of three red apples to the left of a blue mug" \
  --seed 42 \
  --out ./outputs/demo
# 3. 统一多模态单模型零额外显存自反思推理（无需外部 VLM 服务）
python scripts/run_reflective_t2i.py infer \
  --config configs/reflective_t2i/bagel.json \
  --checkpoint ./outputs/bagel_v43/step_007500/corrector_ema.pt \
  --keep-best-mode r1_and_r2 \
  --prompt "a photo of three red apples to the left of a blue mug" \
  --seed 42 \
  --out ./outputs/demo_bagel
```

常用命令行覆盖项：

- `--edit-cfg-early-frac 0.6`：启用低模糊省算工作点（仅前 60% 桥步开启编辑引导；MoT `v4.3` 已设为默认）；
- `--max-corrections 1..4`：设置反思轮数上限（默认 `2`；官方 GenEval 多轮评测使用 `eval_geneval_4rounds.py --max-rounds 4`）；
- `--keep-best-mode r1_and_r2`：在 R1 与后续轮次均启用保守择优（MoT 自反思与严格单调 Anytime 评测推荐）；
- `--arm A_native` / `--arm B_rewrite_resample`：运行同种子原生基线或独立新种子全轨迹重采样基线。
