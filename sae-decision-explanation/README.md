# Grounded but Not Causal: WordNet Semantic Classes for SAE Feature Grounding and Decision Attribution in Qwen3-1.7B

[![Preprint PDF](https://img.shields.io/badge/preprint-PDF%20(16%20pp)-blue)](preprint/PAPER.pdf)
[![Paper source](https://img.shields.io/badge/paper-Markdown-lightgrey)](paper/PAPER.md)
[![Code](https://img.shields.io/badge/code-reproducible-green)](code/)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow)](LICENSE)

**Preprint (PDF):** [preprint/PAPER.pdf](preprint/PAPER.pdf) · **Paper source:** [paper/PAPER.md](paper/PAPER.md) · **Records:** [docs/records/](docs/records/) · **Visualizations:** [docs/visualizations/](docs/visualizations/)

> A controlled study of whether a human-readable WordNet semantic class table can ground SAE features, explain attribution of correct vs. wrong factual decisions, and act as a causal variable in Qwen3-1.7B-Base (and Pythia-70M-deduped). Code, figures, raw result JSONs and interactive internal-visualization examples are released here. This folder is part of the public preprint repository [HaohanZZ/llm_labs](https://github.com/HaohanZZ/llm_labs).

## TL;DR

- **H-A Grounding (supported)**: SAE features are strongly enriched on their grounded semantic class — Pythia-70M L3/L4 enrichment **7.8× / 6.3×** over shuffled labels; Qwen3-1.7B L14 **2.65×** (v4 table: **2.84×**).
- **H-B Attribution (supported with gradient attribution)**: on 91 factual cloze questions, class-level gradient × embedding attribution separates correct from wrong answers (**AUC 0.7925**; attention only **0.588**; correct answers rely more on `noun.location`, +0.085 share).
- **H-C Causality (not supported)**: class-aligned SAE features are not the causal carrier — feature ablation ≈ random (flip 30.2% vs. 28.3%), steering collapses to a generic token, residual patching flips 92–98% at L0–16 entity position, SAE active-union flips 66%, but target-class subset flips **0/50**; cross-class donor-class subset **0/18**.
- **Table completion**: contextual WSD classifier on Qwen3 hidden states reaches held-out top-1 **0.523** / top-5 **0.794**, fills 88 OOV words, and raises grounding enrichment to **2.78 vs. 0.99** shuffled (2.84×).

## Results

| Hypothesis | Verdict | Key evidence |
|---|---|---|
| H-A Grounding | Supported | Pythia L3 8.95 vs 1.15 (7.8×); L4 7.29 vs 1.15 (6.3×); Qwen3 L14 2.71 vs 1.02 (2.65×); v4 2.78 vs 0.99 (2.84×) |
| H-B Attribution | Supported (gradient) | 91 factual Qs; gradient AUC 0.7925 vs attention 0.588 vs rollout 0.480 |
| H-C Causality | Not supported | class ablation 30.2% ≈ random 28.3%; L14 SAE subset patch: all 66%, class 0/50; cross-class donor class 0/18 |
| Table quality | Improved | multi-sense 26,578/39,121; WSD top1 0.523/top5 0.794; +88 OOV; LLM few-shot failed (agreement 0.05) |

## Repository layout

```
sae-decision-explanation/
├── paper/
│   ├── PAPER.md                 # full paper (Markdown)
│   └── figures/                 # fig1–fig6 (.svg/.png) + make_figures.py
├── preprint/
│   ├── PAPER.pdf                # compiled preprint (16 pp)
│   ├── make_pdf.py              # Markdown -> PDF renderer
│   └── arxiv_metadata.md        # title / abstract / categories for arXiv
├── code/                        # alignment, grounding, attribution, patching, WSD scripts
├── results/
│   ├── artifacts/               # raw JSON results (grounding, H-B, H-C, WSD)
│   └── examples/                # 5 prompt-internals traces (for visualization)
├── docs/
│   ├── records/                 # EX01–EX06 lab records
│   └── visualizations/          # interactive HTML visualizations
├── CITATION.cff
└── LICENSE
```

## Reproduce

```bash
# Environment: Python 3.13, torch 2.9.1+cu128, transformers 5.23.0, sae-lens 6.57.1, nltk, numpy
# Models: Qwen/Qwen3-1.7B-Base + Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50 (layer14, TopK k=50)
#         EleutherAI/pythia-70m-deduped + pythia-70m-deduped-res-sm (layers 3/4)

python code/align_semantics_qwen.py        # build WordNet whole-word + FUNC alignment table
python code/ground_qwen.py                 # H-A grounding on Qwen3 layer 14 (enrichment vs shuffled)
python code/h_b_factual_qwen.py            # H-B attention / rollout attribution on 91 factual Qs
python code/h_b_factual_grad_qwen.py       # H-B gradient x embedding attribution
python code/h_c_steer_qwen.py              # H-C semantic-direction steering
python code/h_c_ablate_active_qwen.py      # H-C active SAE feature ablation
python code/h_c_patching_qwen.py           # H-C residual sweep + SAE subset patching
python code/h_c_patching_crossclass.py     # H-C cross-class pair patching
python code/wsd_qwen3.py                   # multi-sense + contextual WSD + v4 table
```

Figures and PDF:

```bash
cd paper/figures && python make_figures.py
cd preprint && python make_pdf.py
```

## 中文速览

本论文研究「可读语义标签能否解释模型决策」。我们用 WordNet 47 类语义表（含 FUNC 功能词类）对齐 SAE 特征：
**H-A 接地通过**（SAE 特征显著富集于其语义类，Pythia 最高 7.8×，Qwen3 2.65–2.84×）；**H-B 归因通过**（梯度归因聚合到语义类可区分事实题答对/答错，AUC 0.79，注意力仅 0.59）；但 **H-C 因果不通过**（类对齐特征消融≈随机；残差/全量活跃特征 patching 能翻转答案，而按语义类筛选的特征子集翻转率 0/50、跨类 0/18）。结论：**语义类是描述特征的良好坐标，但不是决策的因果单元；决策解释需要跨类的分布式特征与残差轨迹。**

## Citation

```bibtex
@misc{haohanzz2026grounded,
  title={Grounded but Not Causal: WordNet Semantic Classes for SAE Feature Grounding and Decision Attribution in Qwen3-1.7B},
  author={HaohanZZ},
  year={2026},
  url={https://github.com/HaohanZZ/llm_labs}
}
```
