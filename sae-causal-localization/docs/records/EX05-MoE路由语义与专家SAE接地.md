# EX05 · 2026-12-17 · MoE 扩展：OLMoE router 语义分析 + 全局/专家 SAE 接地

## 目的 / 假设

在 OLMoE-1B-7B-0924 上检验（原实验二线② / P2）：
- **H4-1（Router 语义专门化）**：语义类在专家路由上非均匀；`NMI(semantic class, top-1 expert)` 显著高于打乱类标签对照；用专家身份预测语义类准确率显著高于多数类基线。
- **H4-2（MoE SAE 接地）**：第 8 层 residual 全局 SAE 与 per-expert SAE（top-4 路由负载专家）是否能接地语义类（enrichment vs 打乱对照）；per-expert 是否比全局更单义。

## 配置（可复现）

- 云主机：矩池云 RTX A4000 16GB（1区，¥1.35/h，实例 ID 2166313，Pytorch 2.6.0 镜像；因 4090 24GB 无库存而选 A4000）
- 模型：`allenai/OLMoE-1B-7B-0924`（16 层，hidden=2048，64 experts，top-8，bf16 ~13.8GB，ModelScope 下载）
- 语料：/mnt/en-1.9gb.txt.gz（FineWeb 英文采样）前 50,000 token；其中非 NONE 语义 token 32,487
- 语义表：`artifacts/token_to_lex_olmoe.json`（OLMoE tokenizer 50,280 tokens；整词 + FUNC，47 类；覆盖 28,869 tokens = wordnet 28,243 + func 626；规则同实验二 v3）
- Router 分析：全部 16 层 top-1 expert；NMI vs 打乱类标签（seed 0）；5 折 CV 专家多数类预测准确率 vs 多数类基线
- 激活抽取层：sae_layer=8；top-4 路由负载专家 = [5, 18, 11, 15]（top-8 assignments: 13,590 / 11,426 / 9,869 / 9,692）
- SAE（自研 TopK，输入按 RMS 归一化；MSE 损失；Adam lr 1e-3，batch 1024，seed 0）：
  - 全局 residual SAE：d_sae=16384, k=50, 1500 steps, n=50,000
  - per-expert SAE：d_sae=8192, k=32, 800 steps；分别训练在 expert **输入**（post_attention_layernorm 后、被路由到该专家的 token 向量）与 expert **输出**（未加权 down_proj 输出向量）上
- 接地：实验二同款（feature top-50 激活位置只计非 NONE 的主导类 share / 类先验 enrichment；全局打乱类标签对照）
- 代码：`code/align_semantics_olmoe.py`、`code/moe_router_analysis.py`、`code/moe_sae_train.py`
- 输出：`artifacts/moe_router_analysis.json`、`artifacts/moe_sae_grounding.json`、`artifacts/moe_sae_dom_map.json`

## 结果

### 1) H4-1 Router 语义分析（16 层）

| 层 | NMI (class, top-1 expert) | NMI shuffled | 专家预测类 5 折准确率 | 多数类基线 |
|---|---:|---:|---:|---:|
| L0 | 0.0898 | 0.0123 | 0.407 | 0.404 |
| L2 | 0.1928 | 0.0131 | 0.456 | 0.404 |
| L3 | 0.1950 | 0.0128 | 0.464 | 0.404 |
| L8 | 0.1654 | 0.0127 | 0.449 | 0.404 |
| L9 | 0.2017 | 0.0128 | 0.469 | 0.404 |
| **L10** | **0.2276** | **0.0127** | **0.474** | 0.404 |
| L12 | 0.1826 | 0.0122 | 0.447 | 0.404 |
| L15 | 0.1407 | 0.0130 | 0.430 | 0.404 |

- 全部 16 层 NMI 均远高于打乱对照（shuffled ≈0.012–0.014）；峰值在 **L10（NMI 0.2276，≈18× shuffled）**，L9/L3/L2 次之；专家预测类准确率 0.407–0.474 vs 多数类 0.404（L10 最高 +7.0pp）→ 信号真实但整体幅度中等（多数类为 FUNC/常见类，专类专家拉高有限）。
- **专家分工示例（L10 top 5 专家）**：

| Expert | 负载占比 | Top 语义类 | Top 类占比 |
|---|---:|---|---:|
| 60 | 0.052 | FUNC | **99.8%** |
| 58 | 0.043 | FUNC | **98.8%** |
| 26 | 0.048 | FUNC | **87.7%** |
| 24 | 0.063 | noun.communication | 22.0% |
| 29 | 0.044 | adj.all | 18.4% |

- 存在高度专门化的 **FUNC 专家**（60/58/26 几乎纯功能词）；名词/形容词专家纯度较低（top 类 18–22%），说明 router 语义专门化主要体现为「功能词 vs 实词/词性类」的粗分工，而不是细粒度 WordNet 类分工。
- L8 top 5 专家（与 SAE 专家选择相关）：expert 11 FUNC 38.5%、53 FUNC 89.4%、6 noun.communication 21.0%、44 noun.substance 14.4%、18 FUNC 80.7%。

### 2) H4-2 SAE 接地（enrichment vs 打乱类标签对照）

| SAE 训练对象 | 样本数 | 语义 token | eligible | enrichment 均值（实际 / 打乱） | 倍数 | p90 |
|---|---:|---:|---:|---:|---:|---:|
| **全局 residual SAE（L8）** | 50,000 | 32,487 | 5,994 | **5.819 / 1.007** | **5.78×** | 14.04 / 1.26 |
| expert 5 输入 | 13,590 | 8,513 | 2,672 | 4.215 / 1.048 | **4.02×** | — |
| expert 11 输入 | 9,869 | 7,495 | 2,934 | 3.395 / 1.008 | **3.37×** | — |
| expert 18 输入 | 11,426 | 6,357 | 2,299 | 1.873 / 0.999 | **1.87×** | — |
| expert 15 输入 | 9,692 | 7,797 | 2,724 | 1.853 / 1.000 | **1.85×** | — |
| expert 5 输出 | 13,590 | 8,513 | 2,985 | 2.012 / 1.027 | 1.96× | — |
| expert 11 输出 | 9,869 | 7,495 | 3,165 | 1.527 / 1.007 | 1.52× | — |
| expert 18 输出 | 11,426 | 6,357 | 2,488 | 1.114 / 1.000 | 1.11× | — |
| expert 15 输出 | 9,692 | 7,797 | 3,400 | 1.032 / 0.9996 | 1.03× | — |

- 全局 residual SAE 接地很强，top 特征可读：`f4893 → noun.process`（top tokens: growth/growth/growth，enrichment 259.9）；`f14785 → adj.pert`（technical…，178.5）；`f15936 → verb.creation`（creating/create/created，170.0）；`f10641 → noun.Tops`（food…，160.7）。
- **per-expert 输入** SAE 接地中等（1.85–4.02×），**per-expert 输出** SAE 接地弱（1.03–1.96×）；同一专家/同配置下输入 SAE 明显高于输出 SAE（ex5 4.02 vs 1.96；ex11 3.37 vs 1.52；ex18 1.87 vs 1.11；ex15 1.85 vs 1.03）→ 专家输出向量比路由输入更偏离 WordNet 语义类结构（更功能化/方向化），或训练目标不同所致。
- 与全局 residual SAE 相比，per-expert SAE 的接地倍数更低（1.03–4.02× vs 5.78×）；注意全局 SAE d_sae/步数/样本量更大（16384/1500/50k vs 8192/800/~10k），是混杂因素，不能仅凭此断言「专家粒度更差」；但同配置内输入 vs 输出差异是可控比较。

## 结论

- **H4-1 支持（中等强度）**：router 与语义类显著相关（NMI 全层显著 > shuffled，峰值 L10 0.228 vs 0.013；专家可预测语义类 47.4% vs 基线 40.4%）；专门化主要体现在 FUNC 专家（top 类占比 87–99.8%）与粗粒度词性/名词类分工。
- **H4-2 部分支持**：全局 residual SAE 接地强（5.78×）；per-expert 输入 SAE 中等（1.85–4.02×），per-expert 输出 SAE 弱（1.03–1.96×）。**没有证据表明 per-expert SAE 比全局 residual SAE 更单义**；per-expert 输出 SAE 的较差的接地提示「专家输出方向」不等同于可读语义概念。
- 对原问题「MoE 上语义类是否更细粒度/因果」：router 层面只看到粗粒度语义/功能分工；更细的因果检验见 EX06（受 SAE 保真度限制）。

## 异常 / 坑

- **transformers 5.27.1 + torch 2.6 兼容问题**：① 首次 forward 触发 `kernels-community/rotary` hub kernel，离线失败 → 传 `use_kernels=False`；② MoE experts 自动 dispatch 访问 `torch._C._CudaDeviceProperties.memory_clock_rate` 不存在 → 设 `model.config._experts_implementation="eager"` 走原始 OlmoeExperts.forward。
- **SAE 打乱对照修正**：初版「每个 feature 内部 shuffle top-K 类标签」保留了该 feature 的类组成，shuffled enrichment 虚高（4.58）；改为**全局打乱语义 token 类标签**（同实验二 ground_qwen），shuffled 回到 ~1.0，报告采用修正后结果。
- **A4000 16GB 刚好装载 OLMoE bf16**（~13.8GB 权重 + 激活），窗口 512 token 可跑；下载用 ModelScope 3 并发 ~20MB/s，约 15min。
- 上传文件覆盖同名会生成带时间戳的新文件名，需按实际文件名运行；`/mnt/moe_exp` 为网盘共享目录。

## 下一步

- EX06：在 OLMoE 上做残差/SAE 子集 patching，检验 H4-3；需先解决 L8 SAE 在事实题 prompt 上的重构保真度问题（见 EX06 诊断）。
- 后续可训练更强/更多步/更合适归一化的 MoE SAE，或比较不同层/更多专家。

## 可视化

- [可视化/2026-12-17-EX05-EX06-MoE扩展.html](../可视化/2026-12-17-EX05-EX06-MoE扩展.html)（交互页：过程动画、代码讲解、4 张结果图、模型内部四视图）
- 静态面板：[2026-12-17-EX05-EX06-MoE扩展-静态面板.png](../可视化/2026-12-17-EX05-EX06-MoE扩展-静态面板.png)
