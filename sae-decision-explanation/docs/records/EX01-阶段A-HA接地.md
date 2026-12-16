# EX01 · 2026-12-15 · 阶段 A：H-A 语义标签 ↔ SAE 特征接地（含 v2 修正）

## 目的 / 假设

- 检验 **H-A 接地有效性**：语义标签 C 能命名/接地 SAE 特征（feature 激活富集于对应语义类，显著高于随机对照）。

## 配置（可复现）

- 模型：**EleutherAI/pythia-70m-deduped**（本地 F:/models/pythia-70m-deduped）
- SAE：`pythia-70m-deduped-res-sm`，`blocks.3.hook_resid_post`，d_in=512，d_sae=32768（本地 F:/models/sae_pythia70m_L3）
- 语义对齐表：`artifacts/token_to_lex_v2.json`（只给整词贴 WordNet lexname；单字母/子词= NONE；46 类含 NONE，覆盖 28,661/50,254 token）
- 语料：`F:/fmf-data/text/en-50mb.txt`（FineWeb 采样）
- 样本：100,352 token（其中语义类非 NONE 的 52,627 个）
- 指标：每个 feature 取激活 top-K=50 的位置（只计非 NONE 整词），dominant class share vs 语料先验；随机对照=全局打乱类标签

## 关键修正（踩坑记录）

1. **模型不匹配**：SAE 训练在 `pythia-70m-deduped`，最初误用 `pythia-70m`（非 deduped）→ SAE 激活密集（mean L0=10,736，非零 20%），接地噪声大；换 deduped 后 **mean L0=83.9**（正常稀疏）。
2. **子词/单字母伪标签**：旧对齐让 `' B'`（单字母）、`able`、`'mb'` 等碎片获得 WordNet 类（如 B→noun.animal），产生伪对齐；v2 只给整词贴类。
3. **高富集度被小样本放大**：旧指标中「稀有类/单次激活」也能拿高 enrichment（如 f8856 仅 1 次激活 0.05）；v2 改为 top-K 激活集中度 + 最小有效样本 + 随机对照。

## 结果（v2，deduped 模型，layer 3）

| 指标 | 实际 | 随机对照 |
|---|---:|---:|
| mean L0（每 token 激活 feature 数） | **83.9** | — |
| 合格 feature 数（top50 中 ≥20 语义 token） | 7,241 | — |
| dominant class share 均值 | **0.300** | 0.173 |
| enrichment 均值 | **8.36** | 2.85（**2.9×**） |
| enrichment p90 | **16.16** | 3.73（**4.3×**） |

Top 特征（可读、通过 top-token 验证）：
- **f16870 → noun.motive**：top tokens `why, why, why, why, why`（"原因/理由"特征）
- **f7477 → verb.consumption**：`worn, undertaken, used, consumed, uses`（"使用/消耗"特征）
- **f575 → noun.process**：`gardening, Gap, economy, investment, investment`（过程/经济类）
- **f5292 → verb.emotion**：`short, shorter, 'er', prolonged, long`（长度/时长特征；类标签是 WordNet 第一义项的粗糙处）
- f30610 → noun.motive：`Who, why, rings, Who, why`（疑问/原因特征）

## 结论

- **H-A 初判：通过（修正后）**。整词对齐 + deduped 模型下，enrichment 8.36 vs 随机 2.85（2.9×），p90 16.2 vs 3.7（4.3×）；top feature 的 top-token 可读且与语义类吻合（why→原因、used/consumed→使用）。
- 映射的**代表意义**：feature 是残差流里的一个方向（W_dec 的一行），"f16870 → noun.motive" 表示「这个方向主要在『原因/理由』类词的位置被激活」——是一个**可读的候选概念名**，不是证明该 feature 就是"原因概念"（需人工/行为验证）。
- 边界：仅 layer 3；44/46 类；WordNet 第一义项粗糙（如 short→verb.emotion 实为长度特征）；「top-token 验证」仍有噪声。

## 下一步

- 层 4/5 复验（SAE 权重已下载）；
- H-B：正确 vs 幻觉样本的语义类级归因；
- 过程可视化（见 03-可视化计划.md）。
