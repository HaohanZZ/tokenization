# EX01 · 2026-12-17 · P0-1：SAE 重构误差 vs 残差 patch 分解

## 目的 / 假设

- 检验 **H3-1**：实验二 EX04 中 full residual patching flip 92%，但 SAE 全活跃特征（all_union）只有 66%，差 26% 是否来自 SAE 重构误差？
- 分解 `dh = hB − hA = (hhatB − hhatA) + ((hB − hhatB) − (hA − hhatA)) = dh_sae + de`，分别 patch 回 recipient，看误差项是否独立携带交换信号。

## 配置（可复现）

- 模型：`Qwen/Qwen3-1.7B-Base`（bf16，RTX 4060 8GB）
- SAE：`Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50` layer14（TopK k=50, d_in=2048, d_sae=32768，`hhat = a @ W_dec + b_dec`）
- 层/位置：L14 prelast（`hidden_states[15]` 的倒数第二位置，after block 14）
- 数据：71 条首都题中模型答对者（50 条），循环配对 recipient i / donor i+1，共 50 对（与实验二 EX04 同口径）
- seed：0（随机方向）；无训练
- 代码：`code/h3_sae_decomposition.py`（公共工具 `code/h3_common.py`）
- 输出：`artifacts/h3_sae_decomposition.json`

## 结果

### 1) 向量范数 / 重构统计（50 对均值；括号中位数）

| 指标 | 均值（中位数） | 说明 |
|---|---:|---|
| ‖hA‖ | 204.51（204.77） | L14 prelast 残差范数 |
| ‖eA‖ / ‖hA‖ | 0.341（0.339） | 重构误差占残差范数 34.1% |
| SAE 重构 MSE | 2.392（2.370） | `mean((hA − hhatA)²)` |
| ‖dh‖ | 122.12（121.23） | donor−recipient 差范数 |
| ‖dh_sae‖ / ‖dh‖ | 0.846（0.843） | SAE 部分占差范数 84.6% |
| ‖de‖ / ‖dh‖ | 0.581（0.589） | 误差部分占差范数 58.1% |
| cos(dh_sae, dh) | 0.813（0.808） | SAE 部分与总差方向高度一致 |
| cos(de, dh) | 0.530（0.543） | 误差部分也有同向分量（两项非正交） |

### 2) 六种 patch 的 flip-to-donor 与 donor 答案 logit/prob（n=50）

| Patch 内容 | 定义 | Flip / 50 | Flip rate | donor logit 均值 | donor prob 均值 | logit gain |
|---|---|---:|---:|---:|---:|---:|
| `full_residual` | hB | **46** | **0.92** | 30.18 | 0.2411 | +8.64 |
| `sae_part` | hA + dh_sae（= all_union） | **33** | **0.66** | 29.84 | 0.1854 | +8.31 |
| `err_part` | hA + de | **0** | **0.00** | 22.27 | 0.0007 | +0.74 |
| `donor_recon` | hhatB（只保留 donor 的 SAE 重构，去掉 recipient 误差 eA） | **39** | **0.78** | 29.72 | 0.2035 | +8.19 |
| `rec_recon` | hhatA（SAE 往返、不交换） | 0 | 0.00 | 21.05 | 0.0002 | −0.47 |
| `random_dir` | hA + 同范数随机方向 | 0 | 0.00 | 21.80 | 0.0005 | +0.27 |

## 结论

- **H3-1 判定：误差项不是独立的因果载体，但与 SAE 部分存在必要交互。**
  1. 单独 patch 误差项 `err_part` 的 flip = **0/50**（与同范数随机方向、SAE 往返一样为 0），说明 SAE 未解释的误差差向量本身不携带可交换的答案信号——不是「SAE 漏掉了一个可独立搬运的方向」。
  2. 但 full 92% 与 SAE part 66% 的差距确实与误差有关：
     - 去掉 recipient 的误差（`sae_part` → `donor_recon`）flip 从 66% 升到 **78%**（+12 个百分点，+6 对）：recipient 误差 eA 会干扰交换；
     - 在 donor SAE 重构上再加回 donor 误差（`donor_recon` → `full`）flip 从 78% 升到 **92%**（+14 个百分点，+7 对）：donor 误差 eB 只有与 donor SAE 部分同时存在时才起作用。
  3. 数值上：SAE 部分（all_union）解释了 full residual flip 效应的 **33/46 ≈ 72%**；剩余 28% 需要 SAE 部分与误差项的交互（而不是误差项单独作用）。
- 对 H-C 的解释：实验二 H-C 的语义类子集 0/50 不能简单归因于「SAE 重构不完整」——误差项本身也传不了答案；因果信号主要位于 SAE 可解释部分（但跨类、分布式），误差项只起调制作用。

## 异常 / 坑

- `sae_part` 与实验二 EX04 的 `all_union` 在数学上等价（`aB−aA` 在 union 上求和，`b_dec` 抵消），结果一致（均 33/50 = 0.66），验证了脚本口径正确。
- 误差与 SAE 两部分并不正交（cos(de, dh)=0.53），所以「范数占比 84.6% + 58.1%」不能相加按比例分配效应；应以 patch flip 为准。
- 必须注意 `sae.encode` 的输入是 L14 block 输出（`hidden_states[15]`），不是 `hidden_states[14]`；否则与 SAE 层不匹配。

## 下一步

- 做 P0-2（数据驱动 top-k/greedy 特征子集 patching），看能否用少量跨类特征解释 all_union 的 66%（记录 EX02）。
- 若 P0-2 找到稀疏可定位特征集，再扩展跨类 pair/多层验证。

## 可视化

- [可视化/2026-12-17-EX01-EX02-SAE因果定位.html](../可视化/2026-12-17-EX01-EX02-SAE因果定位.html)（EX01/EX02 里程碑交互页：过程动画、代码讲解、结果图表、模型内部四视图）
- 静态面板：[2026-12-17-EX01-EX02-SAE因果定位-静态面板.png](../可视化/2026-12-17-EX01-EX02-SAE因果定位-静态面板.png)
