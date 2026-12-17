# EX02 · 2026-12-17 · P0-2：数据驱动 top-k / greedy 特征子集 patching

## 目的 / 假设

- 检验 **H3-2**：实验二按语义类筛特征（类子集 0/50）失败后，改用数据驱动排序能否用少量跨类特征复现 all_union（66%）的 flip-to-donor？
- 排序分数（一阶 donor 答案 logit 贡献）：`score_f = (act_B[f] − act_A[f]) · (W_dec[f] · g)`，其中 `g = ∂ logit_donor / ∂ h_A` 在 L14 prelast（clean recipient 前向）求导。
- 对照排序：`|score|`（grad_abs）、`|Δact|`（delta_abs，即实验二 top-diff 口径）、`|Δact|·||W_dec||`（delta_norm）、随机；另做 greedy：每步从 grad_signed 剩余 top-6 候选中实际前向选 donor logit 最大者，最多 10 步。

## 配置（可复现）

- 模型：`Qwen/Qwen3-1.7B-Base`（bf16，RTX 4060 8GB）
- SAE：`Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50` layer14（TopK k=50, d_in=2048, d_sae=32768）
- 层/位置：L14 prelast（`hidden_states[15]` 的倒数第二位置，after block 14）
- 数据：与实验二 EX04 相同——50 条模型答对的首都题，循环配对（recipient i, donor i+1），共 50 对；每题 union 活跃特征数均值 74.5（min 66, max 83）
- 超参：k ∈ {1,2,3,5,10,20,50}；greedy M=6, K=10；seed=0；无训练
- 代码：`code/h3_feature_selection.py`（公共工具 `code/h3_common.py`）
- 输出：`artifacts/h3_feature_selection.json`

## 结果

### 1) Top-k feature patching flip-to-donor（n=50 对）

| 排序方式 | k=1 | k=2 | k=3 | k=5 | k=10 | k=20 | k=50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `grad_signed`（带符号梯度贡献） | 0.00 | 0.04 | 0.16 | 0.32 | 0.40 | 0.62 | 0.64 |
| `grad_abs`（\|score\|） | 0.00 | 0.04 | 0.16 | 0.32 | **0.46** | 0.62 | **0.72** |
| `delta_abs`（\|Δact\|，top-diff） | 0.00 | 0.02 | 0.12 | 0.26 | 0.46 | 0.62 | 0.72 |
| `delta_norm`（\|Δact\|·‖W_dec‖） | 0.00 | 0.02 | 0.12 | 0.26 | 0.46 | 0.62 | 0.72 |
| `random`（随机子集） | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.06 | 0.36 |
| 对照：`all_union`（全活跃，均值 74.5 个） | — | — | — | — | — | — | **0.66** |
| 对照：`class_donor`（donor 语义类，n=40, 均值 17.9 个） | — | — | — | — | — | — | **0.025 (1/40)** |

- 数据驱动排序在 k≤10 时显著优于随机（k=10 最好 0.46 vs 随机 0.00）和语义类子集（0.025），但**不是 1–3 个特征就能翻转**：k=1 全为 0、k=3 最高 0.16、k=5 最高 0.32。
- k=20 时四种排序都到 0.62，已接近 all_union 0.66；k=50 时 `grad_abs`/`delta_abs`/`delta_norm` 到 **0.72（36/50）**，甚至略高于 all_union（33/50）——去掉低贡献特征反而减少相互抵消/噪声。
- `grad_signed` 在小 k（3/5/10）略优或持平，但 k=50 为 0.64（32/50），低于绝对值排序 0.72；说明一阶带符号梯度近似在组合后期有非线性偏差，但排序方向总体有效。

### 2) Greedy（每步从 grad_signed 剩余 top-6 候选中按实际 donor logit 选最好，K=10）

| 步数 k | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| flip rate | 0.00 | 0.08 | 0.20 | 0.30 | 0.32 | 0.36 | 0.44 | 0.46 | 0.54 | **0.56** |
| 平均 donor logit | 23.96 | 26.32 | 27.57 | 28.18 | 28.59 | 28.86 | 29.07 | 29.23 | 29.33 | 29.41 |
| 平均 donor logit gain | +2.43 | +4.79 | +6.04 | +6.65 | +7.06 | +7.33 | +7.54 | +7.70 | +7.80 | +7.88 |

- greedy@10 = **0.56（28/50）**，高于静态 top-10（0.40–0.46），说明逐步组合能捕捉非可加交互；但仍低于 all_union 0.66（33/50），需要 ~20 个特征才接近 all_union。
- greedy 选中的 500 个特征（50 对 × 10 步）语义类分布高度**跨类混合**：`noun.location` 203（40.6%）、`FUNC` 185（37.0%）、`noun.person` 64（12.8%）、`noun.group` 15、`noun.communication` 7、其余少量。没有任何单一语义类能代表因果子集（与 class_donor 1/40 一致）。

### 3) 具体例子（pair 0：`The capital of France is` → donor `The capital of Italy is` / 答案 Rome）

- 分解实验：full flip=True（donor logit 31.12）、sae_part=True（31.12）、err_part=False（26.00）、donor_recon=True（31.00）、rec_recon=False、random=False。
- greedy：第 1 步选 f24734（noun.person）flip=False；第 2 步选 f9505（noun.location，富集 ×6）flip=True（donor logit 30.25）；第 3 步选 f12503（FUNC）flip=True（31.12）。
- 说明：答案交换可以由**跨类组合**（location + FUNC + person 等）完成，而不是只靠 `noun.location` 一个类。

## 结论

- **H3-2 判定：数据驱动（梯度/Δact 贡献排序）明显优于语义类和随机，但因果信号不是超稀疏的 1–3 个特征，而是分布在大约 20–50 个跨类混合特征中。**
  1. 语义类子集 `class_donor` 仅 1/40 = 2.5%（与实验二 0/50 一致）→ 按语义类筛特征不是正确的因果分组；
  2. k=10 时最好 0.46、k=20 时 0.62、k=50 时 0.72，随机对应 0.00/0.06/0.36 → 排序抓住了大部分因果信号；
  3. greedy@10 0.56 > 静态 top-10 0.40–0.46，但仍未到 all_union 0.66；选中的特征跨 `noun.location`/`FUNC`/`noun.person` 等类。
- 与 H3-1 合并解释：full slope 92% 中，SAE 全活跃部分 66% 可由「跨类混合的约 20–50 个特征」解释（排序 top-50 可达 72%，略优于全 union）；剩余 26pp 与 SAE 重构误差交互（误差项单独 0/50）。

## 异常 / 坑

- `class_donor` 在本次脚本中用答案 token 查语义表得到（n=40 有类），与实验二固定 `noun.location`（0/50）口径略有差异；结论一致（≈0）。
- 单对前向数量大（k 扫描 + greedy ≈ 4850 次前向），全程约 10 分钟；本次无 OOM。
- 一阶梯度 `g` 在 clean recipient 上求；若在 patched 状态求导可能排序略不同（留作后续消融）。

## 下一步

- 把 P0-1/P0-2 结果合并进里程碑可视化与汇报。
- 后续可选：把 top-20/50 特征的关键集合做跨类 pair 复验；做 P0-3 多层（L7/L14/L21）扫描与 P0-4 v4 表重检；MoE/更大模型按计划 P2 请示租 GPU 后再做。

## 可视化

- [可视化/2026-12-17-EX01-EX02-SAE因果定位.html](../可视化/2026-12-17-EX01-EX02-SAE因果定位.html)（EX01/EX02 里程碑交互页）
- 静态面板：[2026-12-17-EX01-EX02-SAE因果定位-静态面板.png](../可视化/2026-12-17-EX01-EX02-SAE因果定位-静态面板.png)、内部视图静态面板：[france](../可视化/2026-12-17-EX01-EX02-内部视图-france-静态面板.png)
