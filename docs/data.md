# 数据与评测集

Reflective T2I 使用清洗后的成对图像编辑三元组 `(source_image, target_image, edit_instruction)` 训练状态修正器，不需要边界框标注、分割掩码或教师采样轨迹。

---

## 1. 训练语料与清洗规范（`120 万` 成对图像编辑样本）

训练与验证语料按源图簇（`source_family`）与提示词簇（`prompt_family`）互斥切分为 `64` 个分片（`cross_split_leaks = 0`）：

| 数据集划分                | 原始样本对数      | 说明                                                                                                                                     |
| -------------------- | ----------: | -------------------------------------------------------------------------------------------------------------------------------------- |
| **训练集（**`train`**）** | `1,200,000` | 过滤风格迁移与模糊指令后保留 `1,157,505` 对；经训练期重采样（`move 2×`, `count_remove 3×`）构成 `1,275,793` 有效训练行（`global_batch = 256` 下 1.003 Epoch = `5,000` 步） |
| **验证集（**`val`**）**   | `8,022`     | 留出集成对编辑评估与背景保持度检验                                                                                                                      |
| **测试集（**`test`**）**  | `8,072`     | 最终留出集评估                                                                                                                                |

### 1.1 文本清洗与长短提示词对齐

为消除训练-推理条件分布漂移，对语料进行统一清洗（ `scripts/phase2_stage1..4*.py`）：

1. **目标描述补全**：对缺失prompt的样本使用 `Qwen3-VL-8B-Instruct` 补全视觉描述；训练时启用 `require_target_caption = true` 与 `require_scene_in_cond = true` 严格拒收无场景描述样本。
2. **噪声过滤**：利用本地 `Qwen3` 文本审校标记并过滤训练集中的全局风格滤镜/无关换景样本（`39,849` 条，`filter_style = true`）及空洞/乱码/歧义指令（`2,649` 条，`filter_ambiguous = true`），保留 `1,157,505` 条高信噪比结构/物体/属性编辑样本。
3. **短提示词蒸馏（**`short_target_prompt`**）**：为每条记录蒸馏 `10–22` 词的组合式声明目标提示词（均值 `19.6` 词，p10/p50/p90 = `13 / 19 / 27` 词），训练时以 `short_target_prompt_prob = 0.5` 与完整 `target_caption` 等比例混合，消除长视觉描述与短评测提示词之间的分布差距。
4. **训练期均衡重采样**：仅在训练数据加载器中对难项执行 `move 2×` 与 `count_remove 3×` 重采样；推理期完全无动作分类或动作路由分支（100% action-free）。

### 1.2 画幅几何对齐与离线 `bf16` 潜变量预编码

- **同视野缩放与边缘延拓**：配对源图与目标图保持一致长宽比，等比缩放至 `512 × 512`。非正方形画幅留白区采用边缘像素延拓（`mode = "edge"`）替代黑边填充，并记录有效区域掩码 `valid` 在损失计算中屏蔽填充区。
- **离线 VAE 预编码（`scripts/preencode_latents64.py`）**：对三个潜空间基座（`Z-Image`、`SD3.5-Large`、`BAGEL-7B-MoT`），分别使用与在线推理完全一致的原生冻结 VAE 将全部 `1,200,000` 对训练图像离线编码为 `[16, 64, 64] bfloat16` 潜变量分片（`preencoded_{zimage,sd35,bagel}_512`，64 张 Ascend 910C 约 `12.4 min`，零长宽比/IO 丢弃），训练时卸载 VAE（BAGEL 同步卸载 ViT）以提升吞吐；无 VAE 的像素空间基座 `SenseNova-U1.5-8B-MoT` 直接流式读取清洗后图像对（`preencoded_dir = null`）。

---

## 2. 组合性评测基准与双裁判协议

本仓库同时支持两套严格区分的评测协议：

1. **官方 GenEval (`mmdet`) 标准化主榜协议（推荐，主论文统一评测）**：
   - 使用与上游 `djghosh13/geneval` 比特级一致的离线 `mmdet 2.28.2`（Mask2Former Swin-S）+ OpenAI `ViT-L-14` 环境（`geneval-mmdet`），严格按官方标准在 `553` 条提示词上每条生成 `4` 张图（**`2,212` 图/臂**），通过 [eval_geneval_4rounds.py](../scripts/eval_geneval_4rounds.py) 与 [score_geneval_mmdet_mp.py](../scripts/score_geneval_mmdet_mp.py) 覆盖 1/2/3/4 轮反思、UMM 自反思基线与同步单卡速度审计（详见 [实验评测 §11](evaluation.md)）。
2. **三基准独立异族 VLM 裁判协议（扩展高难组合性与盲审画质）**：
   - 在 `GenEval`（`553`）、`GenEval++`（`280`）与 `GenEval2`（`800`）共 `1,633` 条提示词上使用固定提示模板的 VLM 评分协议（代码见 [t2i_protocols.py](../qwen_latent_cot/benchmarks/reference/t2i_protocols.py) 与 [scoring_sources](../qwen_latent_cot/benchmarks/reference/scoring_sources)），文中统一标注为 `GenEval-VLM`、`GenEval++-VLM` 与 `GenEval2-VLM`（**不与官方 Mask2Former+CLIP 指标混用**）。主榜全部采用**独立异族大参数裁判 `Qwen3.8-27B`** 统一打分，并提供 `Qwen3-VL-8B-Instruct` 交叉复核。

| 评测基准 | 样本规模 | 裁判后端 | 考察维度与主要指标 |
|---|---:|---|---|
| **Official GenEval (`mmdet`)** | `553 × 4 = 2,212` / 臂 | Mask2Former Swin-S + OpenAI `ViT-L-14` | 官方 6 类子任务宏平均准确率（`single_object`, `two_object`, `counting`, `colors`, `position`, `color_attr`）+ 同步墙钟/NFE/HBM |
| **GenEval-VLM** | `553` | 独立 `Qwen3.8-27B`（+ `Qwen3-VL-8B` 复核） | 6 类宏平均准确率（Macro Acc） |
| **GenEval++-VLM** | `280` | 独立 `Qwen3.8-27B`（+ `Qwen3-VL-8B` 复核） | 7 类多属性、多物体与空间-数量复合约束精确通过率（Exact Acc） |
| **GenEval2-VLM** | `800` | 独立 `Qwen3.8-27B`（+ `Qwen3-VL-8B` 复核） | 高密度多约束组合场景全约束通过率（Exact Acc）与原子问答准确率 |
| **盲审画质与伪影审计** | `96` | 独立 `Qwen3.8-27B` | 无提示盲审画质分 `Q` (1–10)、模糊率、鬼影率、接缝/拼贴率 |
| **构图与背景保持度** | 全量首轮触发样本 | `DINOv3 ViT-S/16+` / 像素统计 | 相对原生图 `A_native` 的 `DINOv3`、`DINOv3 Spatial`、`SSIM`、`Layout16`、`Pixel L1` |
