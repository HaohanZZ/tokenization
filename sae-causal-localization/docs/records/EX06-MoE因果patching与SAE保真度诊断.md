# EX06 · 2026-12-17 · MoE 补充（H4-3）：OLMoE 因果 patching 与 SAE 保真度诊断

## 目的 / 假设

- 在 OLMoE-1B-7B-0924 上检验 **H4-3**：层 8 的全局 residual SAE 语义类子集能否像 Qwen3 一样被用于因果 patching（residual / all_union / class_donor / random / FUNC），并定位答案交换信号所在层/位置。
- 同时诊断 L8 SAE 在该任务上的重构保真度（EX01 式残差分解），判断 H4-3 结果是否可解释。

## 配置（可复现）

- 模型：`allenai/OLMoE-1B-7B-0924`（A4000 16GB 实例 2166313）
- SAE：`global_sae.pt`（EX05 训练：L8 residual，d_sae=16384，k=50，1500 steps）；`moe_sae_dom_map.json`（L8 特征主导类 map，eligible 5994/16384）
- 数据：71 条首都题中 **69 条答对**；循环配对 recipient i / donor i+1（答案 token 不同）→ **68 对**
- 残差层扫描：L4 / L8 / L12 × 位置 prelast / last
- SAE 子集 patching：L8 × prelast / last；子集 residual / all_union / class_donor（donor 答案语义类）/ random（与 class 同数量）/ FUNC
- 诊断：前 14 对，分解 `hhat = (a@W_dec + b_dec)*scale`，`dh = dh_sae + de`；分别 patch full / sae_part / donor_recon / err_part / rec_recon
- 代码：`code/moe_causal_patching.py`、`code/moe_decomp_check.py`
- 输出：`artifacts/moe_causal_patching.json`、`artifacts/moe_sae_dom_map.json`

## 结果

### 1) OLMoE 残差 patch 层/位置扫描（flip-to-donor，n=68 对）

| 层/位置 | flip / 68 | Flip rate | 平均 donor logit |
|---|---:|---:|---:|
| L4 prelast | 64 | **0.941** | 13.51 |
| L4 last | 0 | 0.000 | 4.07 |
| L8 prelast | 61 | **0.897** | 13.39 |
| L8 last | 0 | 0.000 | 4.15 |
| L12 prelast | 30 | 0.441 | 11.09 |
| L12 last | 20 | 0.294 | 11.36 |

- 与 Qwen3 的 EX04 类似：答案信息在**实体 token 位（prelast）**的早期/中期层（L4 94%、L8 90%）可交换；到 L12 已部分迁移到 last（29%）并下降。OLMoE 的 16 层结构中 L8 对应中间层，位置迁移模式与 Qwen3 一致。

### 2) L8 SAE 子集 patching（n=68 对，L8 prelast）

| 子集 | flip / total | Flip rate | 平均特征数 |
|---|---:|---:|---:|
| residual | 61 / 68 | **0.897** | 1 |
| all_union | 1 / 68 | **0.015** | 67.8 |
| class_donor | 0 / 64 | 0.000 | 10.8 |
| random（同数量） | 0 / 68 | 0.000 | 10.8 |
| FUNC | 0 / 68 | 0.000 | 16.6 |

L8 last 所有条件 flip 均为 0/68（该位置 residual 本身也为 0，符合层/位置定位）。

### 3) SAE 保真度诊断（n=14 对，L8 prelast）

| 指标 | 值 |
|---|---:|
| ‖hA‖ | 1.5 |
| ‖dh‖ | 0.9 |
| ‖dh_sae‖ | 0.4 |
| ‖de‖ | 0.9 |
| ‖eA‖ | 1.0 |
| cos(dh_sae, dh) | 0.36 |
| cos(de, dh) | 0.88 |

| Patch | flip / 14 | Flip rate |
|---|---:|---:|
| full residual | 14 | 1.00 |
| donor_recon | 7 | 0.50 |
| sae_part（all_union） | 1 | 0.07 |
| err_part（只换误差） | 13 | **0.93** |
| rec_recon | 0 | 0.00 |

- **根因**：L8 全局 SAE 在事实题 prompt 的残差上保真度不足——`dh_sae` 范数只有 `dh` 的约 44%（cos 0.36），重构误差 `de` 与 `dh` 方向高度一致（cos 0.88）；误差部分单独 patch 就能翻转 **13/14 (93%)**，而 SAE 可解释部分单独只有 1/14。SAE 在 50k token 语料上整体重构 MSE 0.0268（train 样本相对误差~0.47），但在这些短事实 prompt 上的残差范数（~1.5）明显低于训练语料平均尺度（scale=0.068，对应平均范数~3.1），分布不匹配使误差方向主导了答案交换差。
- **因此 H4-3 的 SAE 类子集结论不可下**：class_donor 0/64 与 all_union 1/68 是同一现象（SAE 未覆盖交换方向），不能解读为「语义类在 MoE 上不是因果」；需要先训练保真度更高的 MoE SAE（例如按 token 归一化输入、扩大语料/步数、换层或提高 k/d_sae）再检验。
- **可下的结论**：① 残差层/位置定位在 OLMoE 上复现（prelast L4/L8 90–94%，last L12 29%）；② 当前简易 L8 SAE 不适合做 MoE 因果子集检验（误差项携带 93% 效应）；③ 这再次印证 EX01 的教训：SAE 因果结论必须伴随重构保真度诊断，不能只看 SAE 接地 enrichment（EX05 的 5.78× 并不保证在具体 prompt 上覆盖残差差）。

## 异常 / 坑

- 诊断脚本使用同一 L8 SAE/残差口径，复现 full residual 14/14，证明 patching 接口正确；all_union 低不是 hook/位置 bug，而是 SAE 重构误差大。
- OLMoE `experts` 自动 dispatch 问题同 EX05：`use_kernels=False` + `config._experts_implementation="eager"`。
- 训练 SAE 的 scale 是全局语料 RMS（0.068），事实题 prompt 的残差 RMS 约 0.033，存在尺度/分布差异；下一步应改为 per-token RMS 归一化或混合 prompt 数据训练。

## 下一步

- 重新训练 MoE global residual SAE（per-token RMS normalization / 更多步数 / 更大 d_sae 或 k；可加 prompt 分布数据），目标：在事实题 prelast 上 `‖dh_sae‖/‖dh‖` 接近 Qwen3 的 0.85、all_union flip 接近 residual 的 60%+；再重做 L8 类子集/数据驱动子集 patching（H4-3）。
- 也可在 MoE 上用 EX03 的层残差梯度归因做 H-B 对照。

## 可视化

- [可视化/2026-12-17-EX05-EX06-MoE扩展.html](../可视化/2026-12-17-EX05-EX06-MoE扩展.html)（交互页：过程动画、代码讲解、4 张结果图、模型内部四视图）
- 静态面板：[2026-12-17-EX05-EX06-MoE扩展-静态面板.png](../可视化/2026-12-17-EX05-EX06-MoE扩展-静态面板.png)
