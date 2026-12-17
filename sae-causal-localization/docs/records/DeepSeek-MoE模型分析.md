# DeepSeek MoE 模型分析（DeepSeek-V2-Lite，DeepSeekMoE 架构）

> 依据：`deepseek-ai/DeepSeek-V2-Lite` 官方 `config.json`、model card（ModelScope/HuggingFace）与 DeepSeek-V2 技术报告（arXiv:2405.04434）公开架构信息。  
> 本轮**未跑** DeepSeek-V2-Lite 的 router/SAE 实验：权重 31.4GB（bf16）超出 A4000 16GB 显存；实例到 ModelScope 的单流下载仅 ~1.6MB/s，31GB 下载约 5 小时，成本/时间不划算；本分析为架构与可检验假设，供下一轮 4-bit/更大 GPU 验证。

## 1. 基本规格（config.json）

| 项目 | 值 |
|---|---|
| 架构 | `DeepseekV2ForCausalLM`（DeepSeekMoE + MLA） |
| 总参数 / 激活参数 | **15.7B / 2.4B**（官方称 16B total, 2.4B active） |
| 预训练 token | 5.7T（官方 model card） |
| 层数 | **27** 层（`first_k_dense_replace=1`：第 0 层为 dense MLP，其余 **26 层为 MoE**） |
| hidden size | 2048 |
| 词表 | 102,400 |
| 最大位置 | 163,840（YaRN RoPE，factor=40，原 4096） |
| Routed experts | **64** 个/层，每个 expert 中间维度 **1408**（细粒度） |
| Shared experts | **2** 个/层，始终激活；中间维度 `moe_intermediate_size × n_shared_experts = 1408×2 = 2816` |
| Top-k 路由 | **top-6** routed experts / token（`num_experts_per_tok=6`） |
| 门控 | softmax，`topk_method="greedy"`，`n_group=1`（V2-Lite 未启用分组路由），`norm_topk_prob=false`，`routed_scaling_factor=1.0`，`aux_loss_alpha=0.001`，`seq_aux=true` |
| 注意力 | MLA：`kv_lora_rank=512`，`qk_nope_head_dim=128`，`qk_rope_head_dim=64`，`v_head_dim=128`，16 heads，q_lora_rank=None |
| 训练精度 | bfloat16 |

## 2. 参数构成（按 config 推算）

单个 routed expert（SwiGLU：gate/up/down 三个矩阵）：
`3 × 2048 × 1408 = 8,650,752`（≈8.65M）

- 每层 routed experts：`64 × 8.65M = 553.6M`
- 每层 shared experts：`3 × 2048 × 2816 = 17.3M`（等价 2 个 1408 中间维专家）
- 每层 MoE 块合计：**≈570.9M**；26 个 MoE 层合计：**≈14.84B**
- 加上 embedding + lm_head（`2 × 102400 × 2048 ≈ 0.42B`，tie=false）与 MLA 注意力/SSM 等，总量约 15.7B（与官方 16B 一致）。

**每 token 激活**（MoE 层）：
`6 routed × 8.65M + 17.3M shared = 69.2M/层 × 26 ≈ 1.80B`；加上每层注意力/embedding 约 0.6B → **≈2.4B active**，与官方一致。  
激活专家比例：routed 6/64 = **9.4%**；含 shared 的等效专家参数占比 `(6×8.65 + 17.3)/(66×8.65) ≈ 12.1%`。

## 3. DeepSeekMoE 的关键设计（与 OLMoE 的差异）

| 维度 | OLMoE-1B-7B-0924（本实验实测） | DeepSeek-V2-Lite（config 分析） |
|---|---|---|
| 总参 / 激活 | 6.9B / 1.3B | **15.7B / 2.4B** |
| 层数 | 16 | **27**（1 dense + 26 MoE） |
| Routed experts | 64 / 层，无 shared | **64 / 层 + 2 shared（始终激活）** |
| Top-k | 8 | **6** |
| Expert 中间维 | 1024 | **1408**（细粒度；dense MLP 为 10944） |
| 注意力 | 标准 MHA（16 heads） | **MLA**（KV 压缩到 latent 512） |
| 词表 / 上下文 | 50,304 / 4096 | **102,400 / 163,840（YaRN）** |
| 路由算法 | 原生 top-8（+ aux load loss 0.01） | top-6 greedy softmax，`aux_loss_alpha=0.001`，`seq_aux` |
| 输入/输出语义 | 本实验：router NMI 峰值 L10 0.228；FUNC 专家纯度 99.8% | 待测（见 §4 假设） |

**DeepSeekMoE 两大核心设计**（V2 技术报告）：
1. **Fine-grained expert segmentation（细粒度专家切分）**：把每个专家 FFN 的中间维切小、专家数量增多（64 个 1408 维 expert），使每个 token 激活更多专家（top-6 + 2 shared），组合空间更大、专家更容易专业化；
2. **Shared expert isolation（共享专家隔离）**：2 个 shared expert 对所有 token 始终激活，专门承载通用/共性知识，减少 routed experts 之间的冗余，让 routed experts 更专注于各自的特化方向。

> 注：DeepSeek-V3 进一步使用 sigmoid 路由 + aux-loss-free 负载均衡 + 分组 top-k；V2-Lite 的 config 仍是 softmax + greedy top-6 + 辅助负载损失（`n_group=1` 表示未分组），不要混淆两代细节。

## 4. 结合本实验结果的推断与可检验假设（待下一轮 4-bit/大显存验证）

1. **Router 语义分工更粗/更功能化？** OLMoE 上 router NMI 峰值仅 0.228，且高纯度专家集中在 FUNC（expert 60：99.8% FUNC）。DeepSeek-V2-Lite 有 2 个 shared expert 承担通用语义知识，**routed experts 可能比 OLMoE 更偏句法/位置/语言特定功能**，语义类 NMI 未必更高；shared experts 的表示可能更接近全局 residual 语义（假设 S1）。
2. **SAE 接地的差异（假设 S2）**：OLMoE 全局 residual SAE 接地 5.78×，per-expert 输入 1.85–4.02×、输出 1.03–1.96×。DeepSeek-V2-Lite 的 routed experts 更细粒度（1408 中间维、top-6）→ per-expert **输出** 可能比 OLMoE 更弱语义可读；但 **shared experts** 的输出可能比 routed experts 更贴近语义类；需分别对 shared / routed 训练 SAE 做对照。
3. **因果与保真度（假设 S3）**：OLMoE 上 SAE 因果检验受限于 L8 SAE 重构误差（err_part 93%、all_union 1.5%）。DeepSeek-V2-Lite 26 个 MoE 层 + MLA latent KV，建议先做 per-token RMS 归一化、更大步数/容量的 SAE 并报告 EX01 式分解（full / sae_part / err_part），通过保真度门槛后再做 class/subset patching。
4. **量化注意**：在 16GB A4000 上只能用 4-bit NF4 加载（~8–9GB）；router gate 在 HF 原生实现中是 `nn.Parameter` + `F.linear`（不是 `nn.Linear`），不经 bitsandbytes 量化，router logits 相对保真；但 hidden states 来自 4-bit 专家/注意力，NMI 数值仅作探索性对照，需在 24–48GB GPU 上用 bf16 复验。

## 5. 本轮未执行的原因与下一步

- 本轮阶段：实验三主体（P0-1~P0-4 + OLMoE MoE 扩展）已全部完成；DeepSeek-V2-Lite 31.4GB 权重下载在矩池云实例带宽下 ~1.6MB/s（单流），预计 5h+，超出本轮租用预算；未强行启动。
- 下一步（需更大存储/更高带宽或预量化权重）：
  1. 用 4-bit 预量化版或高带宽环境下载 DeepSeek-V2-Lite；
  2. 按 OLMoE 的 `moe_router_analysis.py` 适配 hook `layer.mlp.gate`（返回 `router_logits, topk_weights, topk_indices`，top-6）跑 50k token 语义路由分析；
  3. 分别训练 routed-expert 与 shared-expert SAE，复验 §4 的 S1–S3。
