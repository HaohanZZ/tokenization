---
# arXiv submission metadata

- **Title:** Grounded but Not Causal: WordNet Semantic Classes for SAE Feature Grounding and Decision Attribution in Qwen3-1.7B
- **Authors:** HaohanZZ
- **Primary category:** cs.CL (Computation and Language)
- **Cross-list:** cs.LG (Machine Learning)
- **License:** CC BY 4.0 (recommended)
- **Comments:** Preprint. Code, artifacts, records and visualizations: https://github.com/HaohanZZ/llm_labs
- **Keywords:** sparse autoencoder, interpretability, semantic grounding, attribution, causal intervention, activation patching, WordNet, Qwen3

## Abstract

Sparse autoencoders (SAEs) decompose language-model residual streams into thousands of interpretable features, but connecting these features to human-readable concepts—and from concepts to decision explanations—remains open. We test whether a human-readable semantic class table derived from WordNet can serve as a grounding coordinate system for SAE features, attribution, and causal intervention. The same 47-class table (including a FUNC class for function words) is aligned to two model–SAE pairs: Pythia-70M-deduped (layers 3 and 4) and Qwen3-1.7B-Base (layer 14, TopK SAE with k=50). Across three pre-registered hypotheses we find a clear separation between readability and causality: H-A (supported) SAE features are strongly enriched on their grounded semantic class—7.8× over shuffled labels on Pythia-70M layer 3 and 2.65× on Qwen3-1.7B layer 14 (2.84× after contextual word-sense-disambiguation completion); H-B (supported with gradient attribution) semantic-class-level attribution distinguishes correct from wrong answers on 91 factual cloze questions (gradient × embedding attribution AUC 0.7925 vs. attention 0.588); but H-C (not supported) semantic-class-aligned SAE features are not the causal carrier of the answer. Feature ablation of class-aligned active features is no stronger than random active features (flip 30.2% vs. 28.3%), steering collapses to a generic token at large strength, and cross-prompt activation patching shows that while residual states and the full active-feature union transfer answers (residual 92% at layer 14 prelast; SAE union 66%), subsets selected by semantic class transfer essentially none (0/50 on same-class capital pairs; donor-class 0/18 on 35 cross-class pairs). A contextual WSD classifier built on Qwen3 hidden states improves the semantic table (held-out top-1 52.3%, top-5 79.4%, +88 OOV words) and raises grounding enrichment (2.78 vs. 0.99 shuffled, 2.84×), but does not change the causal verdict. All code, artifacts, and internal-visualization examples are released.

## Submission checklist

- [ ] User logs in to arXiv in the browser (or supplies credentials)
- [ ] If first-time cs.CL submitter: endorsement may be required by arXiv
- [ ] Upload preprint/PAPER.pdf (or source zip)
- [ ] Verify metadata (title/authors/abstract/categories/license)
- [ ] Claim authorship
- [ ] Submit

## Files

- preprint/PAPER.pdf — compiled paper (generated from paper/PAPER.md)
- paper/figures/*.png — figures used in the PDF
- paper/PAPER.md — Markdown source
- README.md — artifact overview
