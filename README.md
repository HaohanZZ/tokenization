# Factorized Tokenization with Merge-Tree-Inherited Codebooks

[![Preprint PDF](https://img.shields.io/badge/preprint-PDF%20(18%20pp)-blue)](preprint/PAPER.pdf)
[![Paper source](https://img.shields.io/badge/paper-Markdown-lightgrey)](paper/PAPER.md)
[![Code](https://img.shields.io/badge/code-reproducible-green)](code/)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow)](LICENSE)

**Preprint (PDF):** [preprint/PAPER.pdf](preprint/PAPER.pdf) · **Paper source:** [paper/PAPER.md](paper/PAPER.md) · **Visual summary:** [docs/stage1-visualization.html](docs/stage1-visualization.html)

> A controlled empirical study of factorized token representations whose codebooks are inherited from BPE's merge tree, evaluated across seven variants (BPE / Tree / PQ / Random / semantic / semantic-random / mul) at 40.4M parameters and 500M tokens.
>
> This repository is the public preprint release (no arXiv mirror). Cite via [CITATION.cff](CITATION.cff).

## Papers in this repository

| Paper | PDF | Source |
|---|---|---|
| Factorized Tokenization with Merge-Tree-Inherited Codebooks (this folder) | [preprint/PAPER.pdf](preprint/PAPER.pdf) | [paper/PAPER.md](paper/PAPER.md) |
| Grounded but Not Causal: WordNet Semantic Classes for SAE Feature Grounding and Decision Attribution in Qwen3-1.7B | [sae-decision-explanation/preprint/PAPER.pdf](sae-decision-explanation/preprint/PAPER.pdf) | [sae-decision-explanation/README.md](sae-decision-explanation/README.md) |
| Where Semantic Classes Fail: SAE Reconstruction Error, Data-Driven Causal Subsets, and a Mixture-of-Experts Test in Qwen3-1.7B and OLMoE-1B-7B | [sae-causal-localization/preprint/PAPER.pdf](sae-causal-localization/preprint/PAPER.pdf) | [sae-causal-localization/README.md](sae-causal-localization/README.md) |

## TL;DR

- **Structure matters (H4)**: Tree-Factor beats Random-Factor by **0.0764 BPB** and PQ-Factor by **0.1409 BPB**.
- **Semantic classes are steerable (H7)**: permuting the 44 WordNet-grounded semantic codes degrades BPB by **+1.5514**, **9.4×** more than permuting random codes (+0.1651).
- **No compositional-generalization win at this scale (H3)**: rare-morph token loss 4.8150 (Tree) vs. 4.7622 (BPE).
- **No BPB win over BPE (H1 weak pass)**: Tree +0.0264, semantic +0.0131, mul +0.0239 BPB relative to BPE 1.4081.

## Results (500M tokens, seed 0)

| Variant | Params | Val loss | Val BPB | ΔBPB vs BPE |
|---|---:|---:|---:|---:|
| **BPE** | 38.0M | 2.3875 | **1.4081** | — |
| semantic_random | 40.4M | 2.4080 | 1.4202 | +0.0121 |
| semantic | 40.4M | 2.4097 | 1.4212 | +0.0131 |
| mul (Hadamard) | 40.4M | 2.4280 | 1.4320 | +0.0239 |
| tree | 40.4M | 2.4323 | 1.4345 | +0.0264 |
| random | 40.4M | 2.5617 | 1.5109 | +0.1027 |
| pq | 40.4M | 2.6711 | 1.5754 | +0.1672 |

| Hypothesis | Verdict |
|---|---|
| H1 factorized BPB not worse | ⚠️ weak pass (+0.0264 ≤ 0.05 tolerance) |
| H2 codebooks semantically homogeneous | ✅ pass (stage 0) |
| H3 compositional generalization | ❌ not supported |
| H4 structure matters | ✅ supported |
| H5 semantic homogeneity | ✅ pass |
| H6 semantic generalization | ➖ not observed |
| H7 steerability | ✅ strongly supported |

## Repository layout

```
paper/
  PAPER.md                # full paper (Markdown)
  figures/                # fig1_arch, fig2_bpb, fig3_morph, fig4_swapc (.svg/.png)
code/
  tokenizers/             # FastBPE (merge tree), Tree-Factor v0.3, PQ, Random, semantic (WordNet)
  model/lm.py             # decoder LM + Factorized embedding/head (additive & Hadamard)
  train.py                # variant-aware training
  prepare_phase1.py       # BPE + tokenize + code maps
  build_extra_maps.py     # semantic / semantic-random / multi maps
  probe_morph.py          # H3 rare-morph probe
  probe_semantic.py       # H7 swap-C intervention
  probe_intervene.py      # per-codebook ablation
  summarize_results.py    # metrics -> markdown table
  cluster/                # gate.py (H1/H4 stop-loss), resume.sh, snapshot.sh
  configs/                # variant configs
results/
  metrics/                # per-variant metrics.json
  probes/                 # morph probes, swap-C, ablation
  logs/
  summary.md
docs/
  stage1-visualization.html   # milestone visualization (double-click to open)
  records/                    # EX01–EX07 lab records, decision log, result summary
```

## Reproduce

```bash
# 1) environment: Python 3.13, PyTorch 2.8+ (CUDA), numpy, pyarrow, nltk+WordNet
pip install -r requirements.txt
python -c "import nltk; nltk.download('wordnet')"

# 2) corpus: FineWeb sample-10BT shard 000_00000 -> text
python code/prepare_fineweb.py 000_00000.parquet --out data/en.txt --lang en

# 3) BPE + tokenization + code maps (tree/pq/random)
python code/prepare_phase1.py --text data/en.txt --vocab 8192 --out data/fmf --val-mb 20

# 4) train one variant (repeat for all 7; 500M tokens each)
python code/train.py --variant tree --data data/fmf --tokens 500000000 \
    --batch 16 --seq 512 --seed 0 --out runs/tree_s0

# 5) probes
python code/probe_morph.py --data data/fmf --text data/en.txt --ckpt runs/tree_s0 --variant tree --out runs/tree_s0/probe.json
python code/build_extra_maps.py --data data/fmf --text data/en.txt --out data/fmf
python code/probe_semantic.py --data data/fmf --ckpt-sem runs/semantic_s0 --ckpt-rand runs/semantic_random_s0 --out runs/swap_c.json
python code/probe_intervene.py --data data/fmf --ckpt runs/semantic_s0 --variant semantic --out runs/semantic_s0/intervene.json
```

## 中文速览

本仓库是一篇关于**因子化分词**的完整实验论文与代码：把 token 表示为「词根 / 形态 / 表记 /（可选）WordNet 语义类」码本的组合，码本结构直接从 BPE 的合并树继承。

结论一句话：**合并树结构有用（Tree 显著优于 Random/PQ），语义类码本是一个模型真正依赖、可干预的接口（swap-C 破坏性 9.4×）；但在 40M/500M 规模下，因子化分词没有超过 BPE 的 BPB（+0.0264），也没有出现组合泛化红利（稀有形态词 loss 反而略差）。** 价值应定位为「可解释/可干预的 token 表示」，而非「更省 token 的分词器」。

## Citation

```bibtex
@misc{haohanzz2026factorized,
  title={Factorized Tokenization with Merge-Tree-Inherited Codebooks: Structure Matters, Semantic Classes Are Steerable, but Compositional Generalization Does Not Emerge at Small Scale},
  author={HaohanZZ},
  year={2026},
  url={https://github.com/HaohanZZ/llm_labs}
}
```
