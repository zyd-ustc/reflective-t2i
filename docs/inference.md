# 闭环推理

Reflective T2I 在单个冻结主干上依次执行**早期预览 → VLM 审校 → 连续状态转移 → 原生轨迹续生**。

---

## 1. 推理流程

```
Prompt, 初始噪声 z₀
   │
   ▼  1. 原生前缀采样 (0 → p₀)                   [冻结基座，LoRA 关闭]
 z_{p0} ──► 2. 2 步复用前瞻预览                   [缓存下一网格状态 z_{p_next} 与干净预测 x̂₀]
   │              │
   │              ▼  3. VLM 视觉审校              [关闭思维链，≤144 tokens，~1.47 s]
   │       ┌──────┴──────┐
   │   无需修改        触发修正 (instruction, rewrite)
   │       │             │
   │       │             ▼  4. 连续状态转移算子
   │       │         保方差流形浅回退 (p₀ → p_rew)
   │       │         → Flow Bridge (p_rew → p_stop，开启 LoRA，Prompt + Edit request)
   │       │         → 原生冻结 ODE 尾部续生 (p_stop → 1.0，关闭 LoRA，rewrite 引导)
   │       │             │
   │       │             ▼  5. 闭环复核（max_corrections = 2）
   │       │       ┌─────┴─────┐
   │       │   审校通过      仍需微调 ──► 沿初始噪声锚点 ε_anchor 重投影至 p₀ 并重复步骤 4
   ▼       ▼       ▼
从 z_{p_next} 续生    输出最终图像
```

### 各阶段说明

1. **早期前瞻预览**：在 $p_0 = 0.24$ 处执行 2 步欧拉前瞻，第 1 步落点对应原生调度器的下一网格状态 $z_{p_{\text{next}}}$，同时缓存 $p_0$ 处的干净预测 $\hat{x}_0$。若审校通过，直接从 $z_{p_{\text{next}}}$ 继续原生采样，仅多付出 1 步前瞻计算，成图与原生基座完全一致。
2. **VLM 视觉审校**：关闭思维链（`disable_thinking = true`），单次输出压缩 JSON（`counts`, `match`, `action`, `instruction`, `rewrite`, `conf`，上限 `144` tokens）。解析器执行严格 Schema 校验：`match` 必须为 JSON 布尔值，`action` 必须属于合法枚举，`conf` 必须位于 `[0, 1]`，且 `match = false` 时必须提供非空 `instruction`（且 `action != "none"`）；缺失字段或格式异常统一进入 `gated_noop`，不会误判为 `satisfied`。当校验通过、`match = false` 且 `conf ≥ 0.75` 时触发修正。
3. **状态转移算子**：触发修正的样本统一执行：
   - **保方差浅回退（$p_0 \to p_{\text{rew}}$）**：由 $z_{p_0}$ 与缓存的 $\hat{x}_0$ 提取当前轨迹噪声锚点 $\epsilon_{\text{anchor}}$，保方差浅回退至 $p_{\text{rew}} = 0.14$；
   - **`Flow Bridge`（$p_{\text{rew}} \to p_{\text{stop}}$）**：开启 `LoRA`，将第 1 句原子化 `instruction` 与目标场景描述 `rewrite` 组装为 `Prompt: <rewrite>\nEdit request: <instruction>`，经 4 步积分至 $p_{\text{stop}} = 0.32$（编辑引导 `edit_cfg_scale = 1.5`，信赖域裁剪 `trust_region_rho = 2.0`，`max_rollout_steps = 4`）；
   - **原生流形接管（$p_{\text{stop}} \to 1.0$）**：关闭 `LoRA`，由冻结基座在 `rewrite` 引导下完成剩余 `68%` 轨迹去噪。
4. **全链路 NFE 统计口径**：管线通过 `GeneratorAdapter` 前向钩子精确记录每次推理的主干网络前向次数（`telemetry["nfe"]`），**条件（conditional）与无条件（unconditional）CFG 前向分别计为 1 次 NFE**（即 `cfg_interval` 内的 1 个欧拉步计 `2` 次 NFE，`cfg_interval` 外的无引导步计 `1` 次 NFE），并分项输出 `prefix_nfe`、`preview_nfe`、`bridge_nfe`、`restart_draft_nfe`、`tail_nfe`、`total_nfe` 以及 `base_nfe`（`LoRA` 关闭）与 `corrector_nfe`（`LoRA` 开启）。以 **Z-Image Base 6B**（30 步调度，`shift = 6.0`，`cfg_interval = [0.0, 0.80]`，$p_0 = 0.24$）实测前向钩子计数为例：

   | 推理分支 | `prefix_nfe` | `preview_nfe` | `bridge_nfe` | `restart_draft_nfe` | `tail_nfe` | `base / corrector` | **`total_nfe`** |
   |---|---:|---:|---:|---:|---:|---:|---:|
   | `A_native`（共享 $p_0$ 切分点） | `40` | `0` | `0` | `0` | `21` | `61 / 0` | **`61`** |
   | `C_reflective`（审校通过，复用预览第 1 步） | `40` | `4` | `0` | `0` | `19` | `63 / 0` | **`63`** |
   | `C_reflective`（单轮修正，默认零重启 `restart = null`） | `40` | `4` | `8` | `0` | `15` | `59 / 8` | **`67`** |
   | `C_reflective`（两轮修正，默认零重启 `restart = null`） | `40` | `4` | `16` | `0` | `30` | `74 / 16` | **`90`** |
   | `C_reflective`（单轮修正 + 可选 `native_tail` 二次重启） | `40` | `4` | `8` | `15` | `21` | `80 / 8` | **`88`** |
5. **多轮闭环复核**：当 `max_corrections = 2` 且首轮成图复核仍需修改时，将首轮干净潜变量 $x_1^{(1)}$ 沿同一噪声锚点 $\epsilon_{\text{anchor}}$ 重投影回 $p_0$：

   $$z_{p_0}^{(2)} = p_0\,x_1^{(1)} + (1 - p_0)\,\sigma\epsilon_{\text{anchor}}$$

   随后重复步骤 4 完成二次修正，保持背景构图稳定。

---

## 2. 默认推理参数

| 生成基座 | 采样步数 / CFG | 预览进度 `p₀` | 状态转移窗口 `[p_rew, p_stop]` | `edit_cfg_scale` | 最大修正轮数 |
|---|---:|---|---:|---:|---:|
| **Z-Image Base 6B** | `30` / `4.0` | `0.24`（2 步预览） | `[0.14, 0.32]`（4 步） | `1.5` | `2` |
| **SD3.5-Large 8B** | `40` / `4.5` | `0.24`（2 步预览） | `[0.14, 0.32]`（4 步） | `1.5` | `2` |
| **SenseNova-U1.5-8B-MoT** | `50` / `4.0` | `0.36`（2 步预览） | `[0.24, 0.46]` | `1.25` | `2` |

---

## 3. 调用方式

```bash
# 1. 启动兼容 OpenAI 接口的 VLM 服务
vllm serve Qwen/Qwen3-VL-8B-Instruct --host 127.0.0.1 --port 8192

# 2. 运行闭环推理
python scripts/run_reflective_t2i.py infer \
  --config configs/reflective_t2i/z_image.json \
  --checkpoint ./outputs/z_image_lora_1ep/step_009375/corrector_ema.pt \
  --observer-url http://127.0.0.1:8192/v1 \
  --prompt "a photo of three red apples to the left of a blue mug" \
  --seed 42 \
  --out ./outputs/demo
```

可选参数：
- `--max-corrections 1`：只执行单轮修正；
- `--arm A_native`：输出同种子原生基座结果；
- `--arm B_rewrite_resample`：运行同种子提示词改写重采样基线。
