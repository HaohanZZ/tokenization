# Where Semantic Classes Fail: SAE Reconstruction Error, Data-Driven Causal Subsets, and a Mixture-of-Experts Test in Qwen3-1.7B and OLMoE-1B-7B

[![Preprint PDF](https://img.shields.io/badge/preprint-PDF%20(19%20pp)-blue)](preprint/PAPER.pdf)
[![Paper source](https://img.shields.io/badge/paper-Markdown-lightgrey)](paper/PAPER.md)
[![Code](https://img.shields.io/badge/code-reproducible-green)](code/)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow)](LICENSE)

**Preprint (PDF):** [preprint/PAPER.pdf](preprint/PAPER.pdf) · **Paper source:** [paper/PAPER.md](paper/PAPER.md) · **Records:** [docs/records/](docs/records/) · **Visualizations:** [docs/visualizations/](docs/visualizations/)

> Experiment 3, following *Grounded but Not Causal* ([../sae-decision-explanation/](../sae-decision-explanation/)): we localize where the causal signal of factual answer swaps actually lives in Qwen3-1.7B dense and OLMoE-1B-7B MoE models, after semantic-class SAE subsets failed causally.

## TL;DR

- **EX01 SAE error decomposition**: full residual 92%, SAE part 66%, donor reconstruction 78%, error part **0/50** — error alone is not a carrier, but it interacts: removing recipient error +12pp, adding donor error +14pp; the SAE part explains 33/46 ≈ **72%** of full flips.
- **EX02 data-driven subsets**: first-order gradient/Δact rankings reach **46% at top-10, 62% at top-20, 72% at top-50** (vs. all-union 66%, random 0/6/36%, class subset 2.5%); greedy reaches **56% at 10 features** but stays below all-union; selected features are **cross-class** (noun.location 40.6%, FUNC 37.0%, noun.person 12.8%) → causal signal is moderately sparse (~20–50 mixed features), not a single semantic class.
- **EX03 multi-layer (Qwen3 SAE L7/L14/L21)**: grounding 2.86×/2.65×/2.57×; layer-residual gradient attribution AUC 0.952/0.960/0.865 (emb 0.793); class-subset patching **≤2.3% at every layer/position** while residual/all-union transfer 46–98% at causally valid positions; L21-last FUNC subset 46% = all-union 46%.
- **EX04 v4 semantic table**: grounding 2.81× (v3 2.65×); 439/21,937 (2.0%) feature dominant classes change; H-B numerically identical; H-C class subset 0/44 → 1/44 (2.3%) → conclusion robust to label quality.
- **EX05 OLMoE MoE extension**: router NMI 0.09–0.228 vs. 0.013 shuffled (peak L10 ≈18×), expert→class acc 47.4% vs. baseline 40.4%, expert 60 **99.8% FUNC**; global residual SAE grounding **5.78×**, per-expert **input** 1.85–4.02× > **output** 1.03–1.96×.
- **EX06 OLMoE causal + fidelity gate**: residual patching L4/L8 prelast **94%/90%**, L12 last 29%; but L8 SAE all-union **1.5%**, class 0/64, error part **93%** in diagnostic → compact L8 SAE fails reconstruction-fidelity gate; H4-3 inconclusive (not negative).
- **DeepSeek-V2-Lite (DeepSeekMoE) analysis**: 16B total / 2.4B active, 27 layers (layer 0 dense + 26 MoE), **64 routed + 2 shared experts**, top-6, fine-grained intermediate 1408, MLA, vocab 102,400, context 163,840; parameter accounting and testable hypotheses S1–S3 (not run this round due 31.4GB weight/bandwidth).

## Repository layout

```
sae-causal-localization/
├── paper/
│   ├── PAPER.md                 # full paper (Markdown)
│   └── figures/                 # fig1–fig6 (.svg/.png) + make_figures.py
├── preprint/
│   ├── PAPER.pdf                # compiled preprint (19 pp)
│   ├── make_pdf.py
│   └── arxiv_metadata.md
├── code/                        # Qwen3 dense + OLMoE MoE + DeepSeek alignment scripts
├── results/artifacts/           # raw JSON results (EX01–EX06, semantic tables)
├── docs/
│   ├── records/                 # EX01–EX06 records + DeepSeek-MoE analysis
│   └── visualizations/          # interactive milestone HTML + static PNG/SVG
├── CITATION.cff
└── LICENSE
```

## Reproduce

```bash
# Qwen3 dense experiments (RTX 4060 8 GB, F:/sae_venv)
python code/h3_sae_decomposition.py        # EX01
python code/h3_feature_selection.py        # EX02
python code/h3_ground_layer.py --layers 7,14,21 --lex_file token_to_lex_qwen3.json   # EX03 H-A
python code/h3_attribution_layer.py --lex token_to_lex_qwen3.json --tag v3           # EX03 H-B
python code/h3_layer_patching.py --layers 7,14,21 --positions prelast,last           # EX03 H-C
python code/h3_ground_layer.py --layers 14 --lex_file token_to_lex_qwen3_v4.json --tag _v4  # EX04
python code/h3_layer_patching.py --layers 14 --tag _v4 --lex token_to_lex_qwen3_v4.json

# OLMoE MoE experiments (Matpool RTX A4000 16 GB; see docs/records/EX05, EX06)
python code/align_semantics_olmoe.py
python code/moe_router_analysis.py
python code/moe_sae_train.py
python code/moe_causal_patching.py
python code/moe_decomp_check.py

# Figures / PDF
cd paper/figures && python make_figures.py
cd preprint && python make_pdf.py
```

## 中文速览

本论文是实验三（承接实验二「接地但不因果」）：语义类子集 patching 0/50 之后，因果信号到底在哪？
- **误差分解**：SAE 重构误差单独换不动答案（0/50），但与 SAE 部分交互：去 recipient 误差 66%→78%，加 donor 误差 78%→92%；SAE 部分解释 full flip 的 72%。
- **数据驱动子集**：梯度/Δact 排序 top-10 达 46%、top-20 62%、top-50 72%（略超全活跃 66%），greedy@10 56%；选中特征跨类（location 40.6%、FUNC 37.0%、person 12.8%）——因果信号是约 20–50 个跨类特征，不是单一语义类。
- **多层与 v4**：L7/L14/L21 接地 2.86×/2.65×/2.57×；层残差梯度归因 AUC 0.952/0.960/0.865；class 子集所有层/位置 ≤2.3%；v4 表接地 2.81×、改 2.0% 特征类，但 H-B/H-C 结论不变。
- **OLMoE MoE 扩展**：router 语义专门化真实但偏粗（NMI 峰值 0.228 vs 0.013，FUNC 专家 99.8%，专家预测类 47.4% vs 40.4%）；全局 residual SAE 接地 5.78×，per-expert 输入 1.85–4.02× > 输出 1.03–1.96×；残差 patching L4/L8 prelast 90–94%，但简易 L8 SAE 保真度不足（误差项占 93%、all_union 1.5%），H4-3 暂不可下结论——SAE 因果实验必须先过保真度门槛。
- **DeepSeek-V2-Lite 分析**：16B 总参/2.4B 激活、27 层、64 routed + 2 shared、top-6、细粒度 1408、MLA；给出参数拆解与 S1–S3 可检验假设（本轮因 31.4GB 权重与带宽限制未跑推理）。

## Citation

```bibtex
@misc{haohanzz2026where,
  title={Where Semantic Classes Fail: SAE Reconstruction Error, Data-Driven Causal Subsets, and a Mixture-of-Experts Test in Qwen3-1.7B and OLMoE-1B-7B},
  author={HaohanZZ},
  year={2026},
  url={https://github.com/HaohanZZ/tokenization}
}
```
