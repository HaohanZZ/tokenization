# EX03 · 2026-12-15 · Qwen3-1.7B 上的 H-A / H-B / H-C 结果

## 环境与配置

- 模型：`Qwen/Qwen3-1.7B-Base`（本地 F:/models/qwen3-1.7b，bf16，RTX 4060 8GB / 3.44GB 显存）
- SAE：`Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50` layer14（TopK k=50，d_in=2048，d_sae=32768；本地 F:/models/sae_qwen3_1.7b_L14）
- 语义对齐：`artifacts/token_to_lex_qwen3.json`（整词 + FUNC；39,798 词，47 类）
- torch：2.9.1+cu128（SJTU 并行下载安装）；CUDA 可用
- 语料：`F:/fmf-data/text/en-50mb.txt`

## H-A 接地（layer 14，50,176 token）

| 指标 | 实际 | 随机对照 |
|---|---:|---:|
| mean L0 | **50.0**（TopK k=50） | — |
| 合格 feature | 21,937 / 32,768 | — |
| dom_share 均值 | 0.427 | 0.403 |
| enrichment 均值 | **2.71** | 1.02（**2.65×**） |
| enrichment p90 | **4.62** | 1.27（3.6×） |

top 特征示例（top tokens 验证）：
- f17921 → adj.pert：`Commercial, panoramic, municipal, financial, Federal`
- f17843 → noun.animal：`ant, deer, Dog`
- f3930 → noun.feeling：`love, Love`
- f14279 → verb.emotion：`interested, Serious, stuck, prepared, intoxicated`

**结论：H-A 支持**（Qwen3 layer14 上接地信号弱于 Pythia 70M 的 6–8×，但显著高于随机；top 特征语义可读）。

## H-B 归因（事实 QA：91 题 = 70 首都 + 20 元素符号）

- 模型正确 62–65 题 / 错误 26–29 题（不同 attention 实现 bf16 数值略有差异）。

| 归因方法 | n | JS | CV AUC |
|---|---:|---:|---:|
| 注意力（各层各头平均） | 91 (65/26) | 0.0036 | 0.588 |
| attention rollout | 91 | ~0 | 0.480（退化：~100% FUNC） |
| **梯度归因（grad × emb L2，+PROPER 类）** | 91 (62/29) | 0.0197 | **0.7925** |

梯度归因 top class 差异：`noun.location` 正确 0.224 vs 错误 0.139（+0.085）；`noun.substance` 0.060 vs 0.093（−0.033）；FUNC 0.482 vs 0.506。

**结论：H-B 支持（需梯度归因）**：语义类级梯度归因能区分正确/错误的决策（AUC 0.79）；注意力归因很弱（AUC 0.59）。

## H-C 因果干预

**① 语义类方向 steering（layer14 最后位置，α 网格）**

| α | class dlogit / flip | random dlogit / flip | other-class dlogit / flip |
|---:|---|---|---|
| 5–50 | 很小（α=50: dlogit 0.14, flip 0.05） | — | — |
| 200 | 3.89 / **1.00** | 0.66 / 0.28 | 3.52 / 0.80 |
| 1000 | 13.87 / 1.00 | 14.01 / 1.00 | 11.74 / 1.00 |

观察到 α=200 时 class/other 方向都使输出塌成 `'is'`（FUNC），random 多保持原答案 → 并非语义类特异。

**② 实体 token 位置消融「活跃且类对齐」的 SAE 特征（n=53）**

| 消融特征组 | mean Δlogit | mean Δprob | flip rate |
|---|---:|---:|---:|
| 类对齐活跃特征（11–15 个） | 0.295 | 0.083 | 0.302 |
| 随机活跃特征（同数量） | 0.337 | 0.055 | 0.283 |
| FUNC 活跃特征（同数量） | 0.573 | 0.089 | 0.396 |

paired class>random = 0.453。

**结论：H-C 不支持**。消融类对齐特征不比随机特征更伤决策；steering 大 α 下塌成 `;is'` 非语义特异。

## 总结（阶段 A–C）

| 假设 | 判定 | 证据 |
|---|---|---|
| H-A 接地 | ✅ 支持 | Qwen3 L14 enrichment 2.71 vs 1.02（2.65×）；Pythia L3/L4 8.95/7.29 vs 1.15 |
| H-B 归因 | ✅ 支持（梯度归因） | 事实 QA AUC 0.7925；正确更依赖 noun.location |
| H-C 因果 | ❌ 不支持 | 实体位置类特征消融 ≈ 随机（flip 30% vs 28%）；steering 塌缩非类特异 |

## 异常 / 坑

- 本地下载：hf-mirror 慢 → ModelScope（16MB/s）；torch CUDA wheel 用 SJTU 镜像并行分片下载。
- 模型/ SAE 匹配：Pythia 是 deduped，`pythia-70m` 错了；Qwen3 SAE 是 topk k=50，cfg 要顶层 "k":50（否则默认 100）。
- Qwen3 SAE 是 TopK，激活稀疏度恒为 k=50。
- attention 需要 `attn_implementation="eager"`。
- transformers 5.x decoder layer 输出为 Tensor（非 tuple）。
- CAPITALS 元组是 (国家, 首都)，拼 prompt 时别直接把元素当 prompt。

## 下一步

- 全部实验完成 → 按用户要求产出统一过程可视化（V1/V2/V3）。
- 可选：H-C 再试 activation patching（跨 prompt 残差 patch）+ 更强类特异指标；MoE 扩展未做。

## 可视化

- [可视化/2026-12-15-EX03-阶段A-C结果.html](../可视化/2026-12-15-EX03-阶段A-C结果.html)（阶段 A–C 过程与结果：接地、归因、消融、代码与动画）
