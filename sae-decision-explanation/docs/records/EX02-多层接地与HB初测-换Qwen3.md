# EX02 · 2026-12-15 · 层 3–5 接地复验（v3）+ H-B 初测（Pythia-70M）+ 换 Qwen3 决策

## 一、多层 H-A 接地复验（v3 对齐：整词 + FUNC 类，47 类）

配置：Pythia-70m-deduped，SAE `pythia-70m-deduped-res-sm`，100,352 token（en-50mb.txt）。

| 层 | mean L0 | 合格 feature | enrichment 均值 | 随机对照 | 倍数 | enrichment p90 |
|---|---:|---:|---:|---:|---:|---:|
| 3 | 83.9 | 7,276 | **8.95** | 1.15 | **7.8×** | — |
| 4 | 67.6 | 8,770 | **7.29** | 1.15 | **6.3×** | — |
| 5 | 权重下载截断（sae_weights.safetensors 损坏）→ 待重下 | | | | | |

top 特征示例（layer 4）：f2681→verb.consumption（used/use/occur…）、f21776→verb.emotion（shorter/long/prolonged，实际为长度类）、f2450→noun.Tops（food/bread…）、f27517→verb.perception（appear/looks/feel…）。

**结论**：H-A 在 layer 3、4 一致成立（enrichment 显著高于随机，v3 下 6–8×）。layer 5 需补跑。

## 二、H-B 初测（Pythia-70M，语义类级注意力归因）

**事实 QA 探针**（16 条常见事实，如 "The capital of France is"）：
- Pythia-70M top-1 全部是 ` the` → **知识太弱**，无法构造「正确 vs 幻觉」样本。

**改用 next-token 正确/错误代理**（en-50mb 前缀 32 token，top-1 是否命中实际下一 token）：
- 样本 400：正确 109 / 错误 291；score = 最后一位置注意力（各层各头平均）聚合到 47 类。
- JS 散度 0.018；entropy 正确 2.58 vs 错误 2.53；
- 类分布特征训练 5 折 CV logistic：**AUC = 0.5406（接近随机）**。
- 逐类差异最大：noun.time 正确 0.081 vs 错误 0.025（+0.055）——疑似局部时间词导致，噪声大。

**结论**：在 Pythia-70M + 简单注意力归因下，**H-B 不支持（AUC 0.54）**；归因方法弱 + 模型知识弱是主要原因。

## 三、决策：换知识更强的模型（Qwen3-1.7B-Base）

- 用户要求：换知识更强的模型；本地算力不够再汇报用矩池云。
- 本地有 RTX 4060 8GB（驱动 591.86 / CUDA 13.1，~6.4GB 空闲），可跑 Qwen3-1.7B bf16（权重 3.44GB）+ SAE（每层 537MB），**暂不需要矩池云**。
- 选型：`Qwen/Qwen3-1.7B-Base`（hf-mirror 可达）+ SAELens `qwen-scope-3-1.7b-base-w32k-l50`（repo `Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50`，28 层，d_sae=32768，L0≈50，文件名 `layer{L}.sae.pt`）。
- 计划：主用 layer 14（中间层），后续可加 layer 7/21；先重做 H-A 接地，再做 H-B（知识更强，可用事实 QA 或自然文本正确/错误），最后 H-C。

## 四、当前后台任务（2026-12-15）

- [ ] 安装 CUDA torch 到 F:/sae_venv（`--index-url https://download.pytorch.org/whl/cu128`）
- [ ] 下载 Qwen3-1.7B-Base（model.safetensors 3.44GB + tokenizer/config）
- [ ] 下载 Qwen SAE layer14（`layer14.sae.pt` 537MB）
- [ ] 重下 Pythia layer5 SAE（129MB 截断）

## 下一步

1. 装完 CUDA torch 后验证 `torch.cuda.is_available()`；
2. Qwen3 tokenizer 对齐表（`align_semantics` 适配 Qwen tokenizer 的 Ġ/词形）；
3. H-A 接地（Qwen3 layer14 SAE）；
4. H-B（Qwen3 知识强，可用事实 QA + 自然文本两套）。
