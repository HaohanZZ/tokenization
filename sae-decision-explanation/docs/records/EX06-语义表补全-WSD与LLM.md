# EX06 · 2026-12-15 · 线 ③：WSD / LLM 语义表补全

## 目的

把 Qwen3 语义表（v3：WordNet 第一义项整词 + FUNC，39,798 覆盖）补全/提质：多义项分析、上下文 WSD 分类器、LLM 标注。

## 配置

- Qwen3-1.7B-Base，layer14 hidden（2048d），en-50mb 前 60,000 token
- WordNet（nltk）+ `token_to_lex_qwen3.json`（47 类）
- 脚本：`code/wsd_qwen3.py`

## 结果

### A) 多义项分析
- WordNet 标注 token 39,121 个；其中 **26,578 个有多个 lexname**；**多数义项与第一义项不同 = 10,405** 词（说明第一义项噪声不小）。

### B) 上下文 WSD 分类器（Qwen3 layer14 hidden → 47 类；按 token id 划分 train/val）
- held-out **top1 = 0.523，top5 = 0.794**（对比 Pythia-70M：0.301 / 0.583）
- 在语料中对未标注整词按出现位置聚合预测，置信度≥0.5 补全 **88 个 OOV token**

### C) LLM few-shot 标注（Qwen3-1.7B，46 类选择）
- 60 个 WordNet 词验证：仅解析出 20/60，一致率 **0.05**（生成格式/解析失败）→ **弃用**（未加入 v4）

### v4 语义表
- 覆盖 39,886（wordnet 39,121 + func 677 + ctx_clf 88）
- H-A 接地（50,000 token，Qwen3 L14）：
  - enrichment **2.78 vs 随机 0.99（2.84×）**；语义 token 31,290；eligible 21,974
  - 对比 v3：2.71 vs 1.02（2.65×），语义 token 30,796 → 覆盖与富集度均略升

## 结论

- **上下文 WSD 分类器有效**（top1 52% / top5 79%），补了 88 个 OOV；v4 覆盖与 H-A 信号略优于 v3。
- **多数义项 vs 第一义项差异大**（10,405 词）→ 语义表噪声来源明确，后续可用「多数义项」或 soft label 替换第一义项。
- **LLM few-shot 标注失败**（解析率 20/60、一致率 5%）→ 需改用类别名 log-likelihood 打分或更强模型/结构化输出。

## 下一步

- 线 ② MoE 扩展：本机 4060 8GB 不够（OLMoE-1B-7B bf16 约 14GB）→ 待用户确认租矩池云 GPU。
