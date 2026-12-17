---
# arXiv submission metadata

- **Title:** Where Semantic Classes Fail: SAE Reconstruction Error, Data-Driven Causal Subsets, and a Mixture-of-Experts Test in Qwen3-1.7B and OLMoE-1B-7B
- **Authors:** HaohanZZ
- **Primary category:** cs.CL (Computation and Language)
- **Cross-list:** cs.LG (Machine Learning)
- **License:** CC BY 4.0 (recommended)
- **Comments:** Preprint. Code, artifacts, records and visualizations: https://github.com/HaohanZZ/tokenization
- **Keywords:** sparse autoencoder, causal localization, activation patching, feature attribution, mixture-of-experts, OLMoE, DeepSeekMoE, Qwen3

## Abstract

Prior work showed that a human-readable WordNet semantic class table can ground sparse autoencoder (SAE) features and support gradient-based attribution of correct versus wrong factual decisions, yet class-aligned SAE feature subsets fail to causally transfer answers (0/50 on same-class capital questions, while full residual patching transfers 92% and the union of all active features transfers 66%). This paper asks where the causal signal actually lives. We run four dense-model studies on Qwen3-1.7B-Base and one mixture-of-experts (MoE) study on OLMoE-1B-7B-0924. First, decomposing the cross-prompt residual difference into an SAE-reconstructed part and a reconstruction-error part shows that the error term alone is not an independent carrier (0/50 flip), but it interacts with the SAE part: removing recipient reconstruction error raises SAE-part flips from 66% to 78%, and adding donor error raises 78% to 92%; the SAE part explains 33/46 ≈ 72% of full residual flips. Second, ranking active features by first-order donor-logit contribution recovers most of the effect with moderate sparsity: top-10 46%, top-20 62%, top-50 72% (above all-union 66%), versus random 0%, 6%, 36% and class-subset 2.5%; greedy forward selection reaches 56% at 10 features but remains below all-union. Greedy-selected features are cross-class (noun.location 40.6%, FUNC 37.0%, noun.person 12.8%), confirming that semantic classes are the wrong grouping. Third, multi-layer scanning (SAE layers 7, 14, 21) and a v4 semantic-table recheck show the conclusions are robust: grounding ratios 2.86×/2.65×/2.57× (v4 2.81×), layer-residual gradient attribution AUC 0.952/0.960/0.865 (embedding 0.793), and class-subset patching ≤2.3% at every layer and position while residual/all-union transfer 46–98% at causally valid positions; v4 changes 2.0% of feature classes and leaves H-B identical and H-C class-subset at 2.3%. Fourth, in OLMoE-1B-7B, router assignments carry real but coarse semantic/functional specialization (NMI 0.09–0.228 vs. 0.013 shuffled, peak layer 10; 99.8% pure FUNC experts), global residual SAE grounding is strong (5.78×), while per-expert SAE grounding is moderate on expert inputs (1.85–4.02×) and weak on expert outputs (1.03–1.96×). Residual patching localizes answers to entity positions in early/mid layers (L4 94%, L8 90%), but our compact layer-8 SAE has insufficient reconstruction fidelity for causal subset tests (all-union 1.5%, error part 93%) — an explicit fidelity gate for SAE causal claims. Finally, we provide a config-based architecture analysis of DeepSeek-V2-Lite (DeepSeekMoE: 16B total/2.4B active, 27 layers, 64 routed + 2 shared experts, top-6, fine-grained 1408 intermediate dimension, MLA) and derive testable hypotheses for future 4-bit/large-GPU validation. Code, data, records, and interactive visualizations are released.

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
