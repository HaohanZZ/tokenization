# arXiv submission metadata

- **Title:** Factorized Tokenization with Merge-Tree-Inherited Codebooks: Structure Matters, Semantic Classes Are Steerable, but Compositional Generalization Does Not Emerge at Small Scale
- **Authors:** HaohanZZ
- **Primary category:** cs.CL (Computation and Language)
- **Cross-list:** cs.LG (Machine Learning)
- **License:** CC BY 4.0 (recommended)
- **Comments:** Preprint. Code, tokenizer artifacts, probe scripts, and per-variant results: https://github.com/HaohanZZ/llm_labs
- **Keywords:** tokenization, BPE, merge tree, factorized embeddings, interpretability, steerability, WordNet

## Abstract

Byte-pair encoding (BPE) represents every token as an atomic vocabulary index, even when tokens such as walk, walked, and Walk share obvious morphological and orthographic structure. We study whether token identity can be factorized into interpretable codebooks—root, morph, surface, and (optionally) a WordNet-grounded semantic class—and whether the codebook structure can be inherited directly from BPE's merge tree. We introduce Tree-Factor v0.3, a merge-tree-inherited multi-codebook tokenization scheme, together with three controls: an unsupervised product-quantization factorizer (PQ-Factor), a randomly shuffled lower bound (Random-Factor), and semantic/semantic-random variants that add a 44-class WordNet lexname codebook. Across seven 40.4M-parameter decoder variants trained on 500M tokens under a strictly controlled protocol, we find that (i) the merge-tree structure carries real value—Tree-Factor outperforms Random-Factor by 0.0764 bits-per-byte (BPB) and PQ-Factor by 0.1409 BPB; (ii) semantic classes are causally used by the model—permuting the grounded semantic codes degrades BPB by 1.5514, 9.4× more than permuting random codes (0.1651); but (iii) factorized tokenization does not improve BPB over BPE (+0.0264 for Tree-Factor, +0.0131 for semantic), and (iv) no compositional-generalization advantage emerges on rare morphologically complex words (morph-token loss 4.8150 vs. BPE 4.7622). We release all code, tokenizer artifacts, probe scripts, and per-variant results.

## Submission checklist

- [ ] User logs in to arXiv in the browser (or supplies credentials)
- [ ] If first-time cs.CL submitter: endorsement may be required by arXiv
- [ ] Upload `preprint/PAPER.pdf` (or source zip)
- [ ] Verify metadata (title/authors/abstract/categories/license)
- [ ] Claim authorship
- [ ] Submit

## Files

- `preprint/PAPER.pdf` — compiled paper (generated from `paper/PAPER.md`)
- `paper/figures/*.png` — figures used in the PDF
- `paper/PAPER.md` — Markdown source
- `README.md` — artifact repository overview
