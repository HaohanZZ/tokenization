# Factorized Tokenization with Merge-Tree-Inherited Codebooks: Structure Matters, Semantic Classes Are Steerable, but Compositional Generalization Does Not Emerge at Small Scale

**HaohanZZ**  
*Independent Research*  
GitHub: [@HaohanZZ](https://github.com/HaohanZZ)

---

## Abstract

Byte-pair encoding (BPE) represents every token as an atomic vocabulary index, even when tokens such as *walk*, *walked*, and *Walk* share obvious morphological and orthographic structure. We study whether token identity can be factorized into interpretable codebooks—root, morph, surface, and (optionally) a WordNet-grounded semantic class—and whether the codebook structure can be inherited directly from BPE's merge tree. We introduce **Tree-Factor v0.3**, a merge-tree-inherited multi-codebook tokenization scheme, together with three controls: an unsupervised product-quantization factorizer (PQ-Factor), a randomly shuffled lower bound (Random-Factor), and semantic/semantic-random variants that add a 44-class WordNet lexname codebook. Across seven 40.4M-parameter decoder variants trained on 500M tokens under a strictly controlled protocol, we find that (i) the merge-tree structure carries real value—Tree-Factor outperforms Random-Factor by 0.0764 bits-per-byte (BPB) and PQ-Factor by 0.1409 BPB; (ii) semantic classes are causally used by the model—permuting the grounded semantic codes degrades BPB by 1.5514, 9.4× more than permuting random codes (0.1651); but (iii) factorized tokenization does not improve BPB over BPE (+0.0264 for Tree-Factor, +0.0131 for semantic), and (iv) no compositional-generalization advantage emerges on rare morphologically complex words (morph-token loss 4.8150 vs. BPE 4.7622). We release all code, tokenizer artifacts, probe scripts, and per-variant results.

**Keywords:** tokenization, BPE, merge tree, factorized embeddings, interpretability, steerability, WordNet, reproducible research

---

## 1 Introduction

Modern language models read text through a tokenizer. The dominant family—byte-pair encoding (BPE) and its byte-level variants—maps text to a sequence of atomic vocabulary IDs by greedily merging the most frequent adjacent symbol pairs. This design is simple, language-agnostic, and lossless with respect to the surface string, but it imposes a **discrete coordinate system** on language: *walk*, *walked*, and *Walk* become unrelated integers, and the model must learn from data alone that they share a root, a tense marker, and a casing pattern. The consequences are familiar: long-tail and morphologically rich languages are disadvantaged, vocabulary slots are spent on surface variants, and token meaning is buried in opaque embedding rows.

A natural hypothesis is that tokenization should instead expose **factorized structure**: a token is a tuple of interpretable codes, such as `walked → (root=walk, morph=ed, surface=NONE)`, and the token embedding is composed from per-codebook embeddings. Prior work has explored multi-codebook tokenization with unsupervised vector/product quantization (Factorizer; ASG), compositional vocabulary reshaping (Vocab Diet; CoBPE), and morphology-aware tokenizers (Morpheus; Functionalizer). However, three questions remain open:

1. **Where should the codebook structure come from?** Unsupervised quantizers partition an embedding space geometrically; the resulting codes are not guaranteed to align with linguistic roles. BPE training already produces a **merge tree** recording which substrings were merged—can we inherit this tree as the codebook structure instead?
2. **Does factorization help language modeling and compositional generalization?** Most prior work reports compression or parameter savings. A controlled comparison against BPE and against unstructured factorized baselines is missing.
3. **Is the tokenizer layer an interpretable/steerable interface?** Human-readable codebooks are appealing, but readability alone is not evidence that the model *uses* the codes in a causally meaningful way.

This paper addresses these questions with a controlled empirical study. Our contributions are:

- **Tree-Factor v0.3**: a merge-tree-inherited multi-codebook tokenizer with whole-word evidence for morphology and a surface codebook for orthographic variation (§3.2).
- **A seven-variant controlled comparison** at 40.4M parameters / 500M tokens: BPE, Tree-Factor, PQ-Factor, Random-Factor, semantic, semantic-random, and a Hadamard-composition variant (mul) (§3, §4).
- **A causal intervention protocol**—per-codebook ablation and swap-C—that turns “interpretability” into a measurable quantity (§3.6).
- **A nuanced empirical verdict**: structure matters (H4 supported), semantic classes are steerable (H7 strongly supported), but compositional generalization does not emerge at this scale (H3 not supported) and factorized tokenization does not beat BPE on BPB (H1 weak pass, +0.0264) (§5, §6).
- **Full reproducibility**: code, tokenizer artifacts, probe scripts, per-variant metrics, logs, and figures are released (§Appendix B).

---

## 2 Related Work

**Subword tokenization.** BPE (Sennrich et al., 2016) and UnigramLM (Kudo, 2018) remain the standard tokenizers. Byte-level BPE covers arbitrary Unicode at the cost of multi-byte fragmentation for non-Latin scripts. Recent work questions the subword assumption: SuperBPE (Liu et al., 2025) allows merges across whitespace to form superwords; Functionalizer (2026) decomposes casing, diacritics, and repetition into reversible opcodes; Morpheus (2026) learns morphology-aware segmentation for Turkish.

**Multi-codebook and factorized tokenization.** Factorizer (2023) uses a VQ-VAE to factorize subwords into discrete triplets and reports gains on morpho-syntactic tasks. ASG (2025) applies product quantization to token representations for extreme embedding compression. Vocab Diet (2026) composes surface forms from base forms and transformation vectors; CoBPE (2026) represents phrases as a lexical base plus reusable surface modifiers. None of these studies (a) inherit BPE's merge tree as the codebook structure, (b) evaluate with a from-scratch generative decoder under a matched-budget protocol, or (c) test whether codebooks are causally used.

**Tokenization-free models.** H-Net (2026) replaces tokenization with learnable dynamic chunking in a hierarchical byte-level model; Bolmo (2025) converts subword models into byte-level models; FlexiTokens (2026) learns adaptive token boundaries. Our study does not argue for removing tokenization; rather, it asks whether token identity itself can be structured.

**Evaluating tokenizers.** Tokenizer Myths (2026) shows that BPB is not tokenizer-agnostic and that lower BPB does not imply better downstream performance; Fewer Tokens Are Not Enough (2026) finds that token-count compression does not predict model quality; Stop Taking Tokenizers for Granted (2026) argues tokenization is a core modeling decision. Our protocol therefore reports BPB alongside a targeted probe and causal interventions rather than compression alone.

**Interpretability and steering.** Sparse autoencoders decompose residual-stream activations into interpretable features; CLVQ-VAE (2025) discovers discrete concept vectors across layers; CODA (2026) uses codebook-orthogonal directions for safety steering. All of these operate *inside* the model. Our semantic codebook operates at the **tokenizer layer**: each token receives a human-readable WordNet lexname, and we test its causal use via swap-C.

---

## 3 Method

### 3.1 Preliminaries: BPE and its merge tree

Byte-level BPE starts from the 256 byte symbols and repeatedly merges the most frequent adjacent pair until the vocabulary reaches size *V*. We retain the full merge history: `merges = [(a, b, new_id)]` and `children[new_id] = (a, b)`, which form a binary **merge tree** over the vocabulary. Each final token is a node in this tree. For example, in a vocabulary containing `walk` and `walked`, the final merge that created `walked` may be `(walk, ked)`—a reminder that the right child of the last merge is not necessarily a linguistic affix.

### 3.2 Tree-Factor v0.3

Tree-Factor builds three codebooks—root (R), morph (M), and surface (S)—from the BPE vocabulary and merge tree:

1. **Surface code S.** Tokens that differ only in casing, diacritics, or normalization are grouped; the canonical form is the all-lowercase/diacritic-free variant (or the shortest member). Each token receives a surface pattern in `{NONE, CAP, UPPER, DIAC, CAP+DIAC, UPPER+DIAC}`.
2. **Morph code M (whole-word evidence).** A candidate string is a morph if it is alphabetic, has length 2–5, and appears as a suffix of at least *N* = 50 **whole-word tokens** whose remaining prefix is also a whole-word token. Whole-word tokens are vocabulary entries produced by BPE that correspond to an entire whitespace-delimited word; their frequencies are recorded during BPE training.
3. **Root code R.** For each token we attempt to strip a suffix first, then a prefix, requiring that the remaining string be a whole-word token (the `whole_word_filter`). If stripping fails, the token is kept as its own root.
4. **Codebook size (main run):** R = 6,366; M = 5 (including a `NONE` slot); S = 4 (including `NONE`).

**Why the whole-word filter?** Early versions (v0.1–v0.2) used evidence from all vocabulary tokens, which caused rare-word fragments such as `ined → in+ed` and `inct → in+ct` to be mis-segmented and polluted the morph codebook with fragments (`ts, ct, te, ce, ns`). Filtering to whole-word heads removed these artifacts: the morph codebook became `{ed, ing, er, ly}` and the top roots became `the, and, of, in, …`. We document a structural limitation in §6: prefixes and derivational suffixes are rarely whole-word tokens at `V=8192`, so a merge-tree-inherited scheme cannot recover them.

### 3.3 Factorized representation

A token `t` is assigned codes `(r, m, s)` (and optionally a semantic class `c`). Let `E_R, E_M, E_S` (and `E_C`) be embedding tables, and `W_R, W_M, W_S` (`W_C`) linear output heads.

- **Additive (all main variants):**
  `e(t) = E_R[r] + E_M[m] + E_S[s] (+ E_C[c])`
- **Hadamard (mul variant):**
  `e(t) = E_R[r] ⊙ (1 + E_M[m]) ⊙ (1 + E_S[s])`, with the `NONE` embedding row zero-initialized so that a missing morph/surface acts approximately as identity.
- **Output logits:** `logits(v) = Σ_k W_k h[m_k(v)]`. We keep the output head additive for all variants because multiplicative logits amplify magnitudes and destabilize gradients.

The decoder is a Llama-style Transformer (RMSNorm, SwiGLU, causal scaled dot-product attention, learned positional embeddings). The BPE baseline ties input and output embeddings; factorized variants use the above compositions for both input and output.

### 3.4 Baselines: PQ-Factor and Random-Factor

To separate the effect of *semantic structure* from the effect of *factorizing at all*, we construct two shape-matched controls with identical codebook sizes:

- **PQ-Factor:** each token is represented by the mean of fixed random embeddings of its UTF-8 bytes; the vectors are split into three equal segments and clustered with k-means (15 Lloyd iterations), yielding three codebooks of the same sizes as Tree-Factor. This is an unsupervised geometric quantizer in the spirit of ASG.
- **Random-Factor:** take Tree-Factor's `(r, m, s)` assignments and shuffle them across tokens while preserving each codebook's marginal frequency distribution. Same shapes, same parameter count, no structure.

### 3.5 Semantic codebook

We ground the fourth codebook `C` in WordNet: for each whole-word token, we look up the first synset and take its **lexname** (e.g., `dog → noun.animal`, `happy → adj.all`, `walk → noun.act`). Non-whole-word tokens inherit the lexname of their Tree-Factor root; tokens without a WordNet entry map to a `NONE` class (index 0). The main run contains 44 classes. This yields a human-readable semantic axis that is *grounded* rather than learned by clustering.

**semantic-random control:** keep the same 44 classes and marginal distribution but permute the class assignment across tokens. Any difference between `semantic` and `semantic_random` isolates the value of grounded semantics from merely adding a fourth axis.

### 3.6 Causal intervention protocol

A readable codebook is not necessarily used by the model. We measure causal use in two ways:

1. **Codebook ablation:** zero the embedding table and output-head weights of one codebook, evaluate validation loss on a fixed set of batches, and report `ΔBPB`. Performed on the semantic model for R, M, S, and C.
2. **Swap-C:** permute the class map for all tokens (preserving class marginals) and re-evaluate. For a model trained with grounded C, permuting C should be far more destructive than for a model trained with random C. This is analogous to feature-swap interventions in mechanistic interpretability, applied at the tokenizer layer.

---

## 4 Experimental Setup

**Data.** We use FineWeb sample-10BT (English). From the first parquet shard (647,267 documents, 1.9 GB of UTF-8 text) we train byte-level BPE with `V = 8192` (7,936 merges) and encode the corpus into a uint32 token stream: **807.8M training tokens** and **8.5M validation tokens** (20.9 MB UTF-8) held out from the tail. Four variants share the same token stream; the factorized variants differ only in their code maps.

**Model.** A Llama-style decoder with d = 512, 8 layers, 8 heads, d_ff = 2048, context length 512. Parameter counts: BPE 38.0M; factorized variants 40.4M. The small difference is due to the BPE embedding table (8,192 × 512) versus the smaller factorized tables.

**Training.** AdamW (β = 0.9, 0.95), weight decay 0.1, learning rate 3 × 10⁻⁴, 5% linear warmup, cosine decay to 10%, batch size 16 × 512 = 8,192 tokens/step, gradient clipping 1.0, bf16 autocast, **500M tokens per variant**, seed 0. All variants were trained sequentially on one RTX A4000 16 GB GPU; wall-clock times were 99.8 min (BPE) and 201.7–227.2 min per factorized variant.

**Metrics.**

- **Val BPB** = (mean nats/token ÷ ln 2) ÷ (val UTF-8 bytes / val tokens) = nats/token / ln 2 / 2.4461.
- **Morph probe (H3):** from the held-out text, we select tokens belonging to "rare morph words"—words of length ≥ 5 ending in `ed/ing/er/ly` whose corpus frequency is < 20 in the first 200 MB—and compute mean token loss on those 13,496 tokens ("morph loss") versus all other tokens ("plain loss").
- **Intervention:** codebook ablation and swap-C as defined in §3.6.

**Pre-registered decision rules.** H1 is judged via a 0.05 BPB tolerance (`tree_bpb − bpe_bpb ≤ 0.05`); H4 requires `random_bpb − tree_bpb > 0.05`. A failed gate would have stopped the v1.0 semantic runs; the gate passed.

---

## 5 Results

### 5.1 Main results: BPB across seven variants

| Variant | Representation | Params | Val loss (nats) | Val BPB | ΔBPB vs. BPE | Train time |
|---|---|---:|---:|---:|---:|---:|
| **BPE** | single ID lookup | 38.0M | 2.3875 | **1.4081** | — | 99.8 min |
| semantic_random | R/M/S + permuted C | 40.4M | 2.4080 | 1.4202 | +0.0121 | 226.9 min |
| semantic | R/M/S + WordNet C | 40.4M | 2.4097 | 1.4212 | +0.0131 | 227.2 min |
| mul | R/M/S Hadamard | 40.4M | 2.4280 | 1.4320 | +0.0239 | 202.4 min |
| **tree** | R/M/S additive | 40.4M | 2.4323 | 1.4345 | +0.0264 | 201.7 min |
| **random** | R/M/S shuffled | 40.4M | 2.5617 | 1.5109 | +0.1027 | 202.0 min |
| **pq** | R/M/S product-quantized | 40.4M | 2.6711 | 1.5754 | +0.1672 | 201.8 min |

![BPB across variants](figures/fig2_bpb.png)

*Figure 2: Validation bits-per-byte for all seven variants (one seed, 500M tokens each). Lower is better. Δ values are relative to BPE (1.4081).*

**Observations.** (1) All factorized variants degrade BPB relative to BPE, with the best factorized variant (semantic) only +0.0131 BPB (0.9%) worse. (2) Among the three same-shape core variants, Tree-Factor clearly beats Random-Factor (Δ = 0.0764) and PQ-Factor (Δ = 0.1409). (3) Adding a fourth codebook (semantic or semantic-random) improves over Tree-Factor by ≈0.013 BPB, but grounded semantics adds no measurable BPB benefit (semantic 1.4212 vs. semantic_random 1.4202). (4) The Hadamard variant (mul) is statistically indistinguishable from Tree-Factor (1.4320 vs. 1.4345; single seed).

### 5.2 Morphological generalization probe (H3)

| Variant | Morph loss | Plain loss |
|---|---:|---:|
| BPE | **4.7622** | 2.4635 |
| tree | 4.8150 | 2.5114 |
| random | 5.0627 | 2.6350 |
| pq | 5.1808 | 2.7422 |

![Morph probe](figures/fig3_morph.png)

*Figure 3: Token-level cross-entropy on rare morph tokens (13,496) versus non-target tokens. Tree-Factor does not improve over BPE on rare morph tokens.*

Tree-Factor is **worse** than BPE on rare morph tokens (+0.0528 nats; +1.1%), and also slightly worse on non-target tokens (+0.0479; +1.9%). The relative degradation on morph tokens is not smaller than on other tokens. **H3 (compositional generalization) is not supported** at this scale.

### 5.3 Semantic codebook is causally used (H7)

**Swap-C intervention.** Permuting the class map globally:

| Model | Base loss | Swapped loss | Δloss | ΔBPB |
|---|---:|---:|---:|---:|
| semantic | 2.4164 | 5.0468 | +2.6305 | **+1.5514** |
| semantic_random | 2.4140 | 2.6940 | +0.2800 | +0.1651 |

The destructive effect of swapping C is **9.4× larger** when C was grounded in WordNet than when C was random. This is strong evidence that the model relies on the semantic structure of C, not merely on the existence of a fourth codebook.

**Codebook ablation (semantic model, base BPB 1.4251):**

| Codebook | Ablated loss | Δloss | ΔBPB |
|---|---:|---:|---:|
| R (root) | 11.5791 | +9.1628 | +5.4041 |
| C (semantic) | 3.3262 | +0.9099 | +0.5366 |
| M (morph) | 3.1186 | +0.7022 | +0.4142 |
| S (surface) | 3.0319 | +0.6156 | +0.3631 |

![Swap-C and ablation](figures/fig4_swapc.png)

*Figure 4: (a) Swap-C intervention: grounded semantic codes are 9.4× more sensitive to permutation than random codes. (b) Ablating each codebook shows the semantic class code carries information comparable to morph and surface codes.*

Root codes carry most of the information (as expected). The semantic class code C carries ΔBPB = 0.537, comparable to M (0.414) and S (0.363), despite C having only 44 classes. This establishes the semantic codebook as a **low-dimensional, human-readable, causally used control axis**.

### 5.4 Hypothesis summary

| Hypothesis | Verdict | Evidence |
|---|---|---|
| **H1** Factorized BPB not worse | ⚠️ Weak pass | tree +0.0264 BPB ≤ 0.05 tolerance, but 1.9% worse than BPE |
| **H2** Codebooks semantically homogeneous | ✅ Pass (stage 0) | M = {ed, ing, er, ly}; R top = the, and, of, in…; Random control fails |
| **H3** Compositional generalization | ❌ Not supported | tree morph loss 4.8150 > BPE 4.7622 |
| **H4** Structure matters | ✅ Supported | tree 1.4345 < random 1.5109 (Δ0.0764); tree < pq (Δ0.1409) |
| **H5** Semantic homogeneity | ✅ Pass | 44 WordNet lexnames, human-readable by construction |
| **H6** Semantic generalization | ➖ Not observed | semantic 1.4212 ≈ semantic_random 1.4202 |
| **H7** Steerability | ✅ Strongly supported | swap-C ΔBPB 1.5514 vs. 0.1651 (9.4×); C ablation +0.537 |

---

## 6 Discussion

**What the results mean.** The experiment separates three claims that are often conflated:

1. *“Factorized tokenization is a better tokenizer.”* Not supported at this scale: every factorized variant is worse than BPE on BPB, and the gap is not explained away by parameter count (factorized variants have *fewer* embedding parameters than BPE). The best variant (semantic) is within 0.9% of BPE, so the representation is viable, but not superior for language-modeling efficiency.
2. *“The structure of the codebooks matters.”* Supported: Tree-Factor—whose codebooks are inherited from BPE's merge tree—beats both randomly shuffled assignments and unsupervised product quantization by large margins. This is the first controlled evidence that merge-tree inheritance is a meaningful inductive bias for factorized token representations.
3. *“Semantic codes make the tokenizer interpretable and steerable.”* The strongest positive result. Grounding the fourth codebook in WordNet lexnames produces a 44-class axis that is human-readable by construction, is relied upon by the model (ablation ΔBPB 0.537), and is causally sensitive to permutation (9.4× vs. random control). It also shows that BPB alone is blind to this: semantic and semantic_random have nearly identical BPB, yet behave very differently under intervention.

**Why no compositional generalization?** Several explanations are consistent with the data. (a) *Scale*: 40M parameters and 500M tokens may be too small for the model to exploit root-sharing; (b) *static assignment*: a context-independent `(root, morph)` decomposition cannot express polysemy or contextual re-segmentation; (c) *probe limitation*: our morph probe measures loss on rare morphological forms in held-out text, not a synthetic unseen-combination task. A stronger test—held-out `(root, affix)` combinations evaluated on a next-token task—is the natural next step. We note that H3's null result is a genuine finding under the pre-registered probe, and we caution against claiming compositional benefits without such an evaluation.

**Why do prefixes and derivational affixes fail?** The merge-tree-inherited scheme only decomposes tokens that BPE has already merged into whole words. At `V = 8192`, productive prefixes (`un-`, `re-`) and derivational affixes (`-ic`, `-ion`, `-al`) rarely appear as whole-word tokens at the required frequency, so their evidence falls below threshold. Covering them requires a supervised affix lexicon (Functionalizer/CoBPE-style) or unsupervised morphological segmentation (Morfessor-style); we leave this to future work.

**Relation to interpretability.** Mechanistic interpretability typically decomposes continuous activations (SAEs, CLVQ-VAE). We show a complementary, *discrete* interface: a tokenizer-level codebook whose axes correspond to linguistic properties, readable without any dictionary learning, and intervenable by editing a map of 8,192 integers. The swap-C result is, to our knowledge, the first causal evidence that a grounded semantic codebook at the tokenizer layer is depended upon by a from-scratch decoder.

**Limitations.** (1) **Single seed** per variant: all differences are reported without confidence intervals; the H1 margin (+0.0264) in particular needs multi-seed replication. (2) **Scale**: 40.4M parameters, 500M tokens, English only, context length 512; conclusions may change at larger scale or in multilingual settings. (3) **Proxy probe**: H3 uses rare-word loss rather than a synthetic compositional task. (4) **WordNet limitations**: first-synset lexnames are coarse (44 classes), English-only, and ambiguous for polysemous words. (5) **No downstream tasks or generation experiments**: we evaluate language-modeling likelihood and interventions, not generation quality or task accuracy. (6) **Static factorization**: one tuple per token, no contextual routing.

---

## 7 Conclusion

We presented a controlled empirical study of factorized token representations whose codebooks are inherited from BPE's merge tree. At 40.4M parameters and 500M tokens, three conclusions emerge: merge-tree-inherited codebooks are meaningfully better than unstructured factorized controls (H4); grounded WordNet semantic classes produce a low-dimensional, causally used, steerable tokenizer layer (H7); but factorized tokenization does not improve language-modeling efficiency over BPE (H1 weak pass) nor—under our probe—compositional generalization on rare morphological forms (H3 not supported). The practical implication is to treat semantic tokenizer codebooks as an **interpretability and control interface**, not as a replacement for BPE; the next steps are multi-seed replication, stronger compositional probes, and scaling to multilingual and larger models.

---

## References

1. Sennrich, R., Haddow, B., & Birch, A. (2016). Neural Machine Translation of Rare Words with Subword Units. *ACL 2016*.
2. Kudo, T. (2018). Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates. *ACL 2018*.
3. Liu, A., Hayase, J., Hofmann, V., Oh, S., Smith, N. A., & Choi, Y. (2025). SuperBPE: Space Travel for Language Models. *COLM 2025*. arXiv:2503.13423.
4. Factorizer: Tokenization with Factorized Subword Encoding. *Findings of ACL 2023*. arXiv:2306.07764.
5. Breaking Token Into Concepts: Exploring Extreme Compression in Token Representation via Compositional Shared Semantics (ASG). *Findings of EMNLP 2025*.
6. Vocab Diet: Reshaping the Vocabulary of LLMs via Vector Arithmetic. *Findings of ACL 2026*. arXiv:2510.17001.
7. More Than Words: Compositional Tokenization for Efficient Language Models (CoBPE). *COLM 2026*. arXiv:2610.05597.
8. The Functionalizer: Lossless Functional Decomposition for Subword Tokenization. arXiv:2609.15991.
9. Morpheus: A Morphology-Aware Neural Tokenizer and Word Embedder for Turkish. arXiv:2606.18717.
10. H-Net: Dynamic Chunking for End-to-End Hierarchical Sequence Modeling. *ICLR 2026*. arXiv:2507.07955.
11. Bolmo: Byteifying the Next Generation of Language Models. arXiv:2512.15586.
12. FlexiTokens: Flexible Tokenization for Evolving Language Models. *Findings of ACL 2026*. arXiv:2507.12720.
13. Tokenizer Myths and Where to Find Them. arXiv:2611.04215.
14. Fewer Tokens Are Not Enough: A Devanagari Tokenizer with Protected Letter Units. arXiv:2612.03368.
15. Stop Taking Tokenizers for Granted: They Are Core Design Decisions in Large Language Models. *EACL 2026*. arXiv:2601.13260.
16. SemToken: Semantic-Aware Tokenization for Efficient Long-Context Language Modeling. arXiv:2508.15190.
17. Universal Byte-Level Encoding: UTF-8/UTF-16 Routing to Reduce Cross-Script Token-Budget Disparities. *NeurIPS 2026*. arXiv:2610.01984.
18. Miller, G. A. (1995). WordNet: A Lexical Database for English. *Communications of the ACM*, 38(11), 39–41.
19. Pappas, N., Mulcaire, P., & Smith, N. A. (2020). Grounded Compositional Outputs for Adaptive Language Modeling (GroC). *EMNLP 2020*.
20. Towards Monosemanticity: Decomposing Language Models with Dictionary Learning. Anthropic, 2023.
21. CLVQ-VAE: Cross-Layer Discrete Concept Discovery for Interpreting Language Models. arXiv:2506.20040.
22. CODA: Mitigating Over-Refusal and Jailbreaks in Large Language Models via Codebook-Orthogonal Direction Alignment. *EMNLP 2026*.
23. Byte Patches versus BPE at Matched Data: A Matched-Twin Comparison at 350M Parameters. arXiv:2611.31790.
24. FineWeb: Sample-10BT. HuggingFaceFW. https://huggingface.co/datasets/HuggingFaceFW/fineweb

---

## Appendix A: Variant definitions

| Variant | Codebooks | Composition | Notes |
|---|---|---|---|
| `bpe` | single ID (V=8192) | lookup | tied input/output embeddings |
| `tree` | R(6366), M(5), S(4) | additive | Tree-Factor v0.3 |
| `pq` | same sizes | additive | byte-mean vectors + 3-segment k-means |
| `random` | same sizes | additive | Tree assignments shuffled across tokens |
| `semantic` | R, M, S, C(44) | additive | C from WordNet first-synset lexname |
| `semantic_random` | R, M, S, C(44) | additive | C permuted across tokens |
| `mul` | R, M, S | Hadamard | `E_R ⊙ (1+E_M) ⊙ (1+E_S)`, NONE zero-init; additive logits |

Codebook sizes include a `NONE` slot where applicable (M, S, C; P/F in the unused multi variant). The full `V = 8192` token stream is shared by all variants.

## Appendix B: Reproducibility

- **Environment**: Python 3.13, PyTorch 2.8.0+cu128, RTX A4000 16 GB, 72-core CPU, 61 GB RAM. Additional: `pyarrow`, `nltk` + WordNet corpus, `numpy`.
- **Data preparation**: `code/prepare_fineweb.py` extracts text from the FineWeb parquet shard; `code/prepare_phase1.py` trains FastBPE (`V=8192`), encodes train/val streams, and builds `maps_tree/pq/random.pt`.
- **Training**: `code/train.py --variant {bpe,tree,pq,random,semantic,semantic_random,mul} --data data/fmf --tokens 500000000 --batch 16 --seq 512 --seed 0 --out runs/<variant>_s0`.
- **v1.0 maps**: `code/build_extra_maps.py` (requires WordNet data) produces `maps_multi.pt`, `maps_semantic.pt`, `maps_semantic_random.pt`.
- **Probes**: `code/probe_morph.py`, `code/probe_semantic.py`, `code/probe_intervene.py`.
- **Gate / stop-loss**: `code/cluster/gate.py`, `code/cluster/resume.sh`, `code/cluster/snapshot.sh`.
- **Results**: `results/metrics/*.json` (7 variants), `results/probes/*.json` (morph probes, swap-C, ablation), `results/summary.md`, `results/gate.log`.
- **Figures**: `paper/figures/make_figures.py` regenerates all figures from the recorded values.

## Appendix C: Engineering notes

- A first run of PQ-Factor and Random-Factor failed with a device error caused by caching code-map tensors on CPU before `.to(cuda)`; fixed by resolving buffers dynamically at forward time.
- The Tree-Factor checkpoint from the first run used older parameter names (`emb_r`, `head_r`); a compatibility loader renames keys for probing.
- Persisting `runs/*/metrics.json` with a shell glob overwrote same-named files across variants; a 60-second snapshot script now saves per-variant names (`<variant>_metrics.json`).
- Early Tree-Factor v0.1–v0.2 artifacts (rare-word fragments in the morph codebook) were fixed by whole-word evidence (v0.3); details in the project's EX01/EX02/EX06 records.
- Total compute: 7 variants × 500M tokens on one RTX A4000; instance ran 27.9 h including queued scripts and timed auto-release reservation.

## Appendix D: Data files

- `results/metrics/{bpe,tree,pq,random,semantic,semantic_random,mul}_s0_metrics.json` — per-variant config, val loss, BPB, params, wall time.
- `results/probes/{bpe,tree,pq,random}_s0_probe.json` — H3 morph probe.
- `results/probes/swap_c.json` — H7 swap-C intervention.
- `results/probes/semantic_s0_intervene.json` — per-codebook ablation.
- `results/logs/` — training and orchestration logs.

---

*A reproducible artifact of this study is available at [github.com/HaohanZZ/factorized-tokenization](https://github.com/HaohanZZ/factorized-tokenization).*
