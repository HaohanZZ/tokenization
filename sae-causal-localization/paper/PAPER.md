# Where Semantic Classes Fail: SAE Reconstruction Error, Data-Driven Causal Subsets, and a Mixture-of-Experts Test in Qwen3-1.7B and OLMoE-1B-7B

**HaohanZZ**  
*Independent Research*  
GitHub: [@HaohanZZ](https://github.com/HaohanZZ)

---

## Abstract

Prior work showed that a human-readable WordNet semantic class table can ground sparse autoencoder (SAE) features and support gradient-based attribution of correct versus wrong factual decisions, yet class-aligned SAE feature subsets fail to causally transfer answers (0/50 on same-class capital questions, while full residual patching transfers 92% and the union of all active features transfers 66%). This paper asks **where the causal signal actually lives**. We run four dense-model studies on Qwen3-1.7B-Base and one mixture-of-experts (MoE) study on OLMoE-1B-7B-0924. First, decomposing the cross-prompt residual difference into an SAE-reconstructed part and a reconstruction-error part shows that the error term alone is not an independent carrier (0/50 flip), but it interacts with the SAE part: removing recipient reconstruction error raises SAE-part flips from 66% to 78%, and adding donor error raises 78% to 92%; the SAE part explains 33/46 ≈ 72% of full residual flips. Second, ranking active features by first-order donor-logit contribution (gradient × decoder direction × activation change) recovers most of the effect with moderate sparsity: top-10 46%, top-20 62%, top-50 72% (above all-union 66%), versus random 0%, 6%, 36% and class-subset 2.5%; greedy forward selection reaches 56% at 10 features but remains below all-union. Greedy-selected features are cross-class (noun.location 40.6%, FUNC 37.0%, noun.person 12.8%), confirming that semantic classes are the wrong grouping. Third, multi-layer scanning (SAE layers 7, 14, 21) and a v4 semantic-table recheck show the conclusions are robust: grounding ratios 2.86×/2.65×/2.57× (v4 2.81×), layer-residual gradient attribution AUC 0.952/0.960/0.865 (embedding 0.793), and class-subset patching ≤2.3% at every layer and position while residual/all-union transfer 46–98% at causally valid positions; v4 changes 2.0% of feature classes and leaves H-B identical and H-C class-subset at 2.3%. Fourth, in OLMoE-1B-7B, router assignments carry real but coarse semantic/functional specialization (NMI 0.09–0.228 vs. 0.013 shuffled, peak layer 10; 99.8% pure FUNC experts), global residual SAE grounding is strong (5.78×), while per-expert SAE grounding is moderate on expert inputs (1.85–4.02×) and weak on expert outputs (1.03–1.96×). Residual patching localizes answers to entity positions in early/mid layers (L4 94%, L8 90%), but our compact layer-8 SAE has insufficient reconstruction fidelity for causal subset tests (all-union 1.5%, error part 93%) — an explicit fidelity gate for SAE causal claims. Finally, we provide a config-based architecture analysis of DeepSeek-V2-Lite (DeepSeekMoE: 16B total/2.4B active, 27 layers, 64 routed + 2 shared experts, top-6, fine-grained 1408 intermediate dimension, MLA) and derive testable hypotheses for future 4-bit/large-GPU validation. Code, data, records, and interactive visualizations are released.

**Keywords:** sparse autoencoder, causal localization, activation patching, feature attribution, semantic grounding, mixture-of-experts, MoE routing, DeepSeekMoE, OLMoE, Qwen3, reproducibility

---

## 1 Introduction

The previous paper in this repository ("Grounded but Not Causal") established a sharp boundary: a WordNet semantic class table grounds SAE features above chance and semantic-class gradient attribution distinguishes correct from wrong factual answers, but **class-aligned SAE features are not the causal carrier of the answer**. In Qwen3-1.7B-Base with a layer-14 TopK SAE (k=50), on 50 correct country-capital questions:

- full residual activation patching flipped 46/50 (92%) answers to the donor's answer;
- the union of all active SAE features flipped 33/50 (66%);
- features grounded in the answer's semantic class flipped **0/50**;
- random subsets flipped 4%, FUNC subsets 12%.

That result left a central question open: **if semantic classes do not capture the causal unit, what does?**

This paper answers that question along five axes:

1. **SAE reconstruction error versus SAE features (EX01).** Is the 26-point gap between full residual (92%) and SAE part (66%) due to donor answer information carried by the part of the residual that the SAE fails to reconstruct?
2. **Data-driven causal subsets (EX02).** If we abandon semantic-class grouping and rank features by their first-order contribution to the donor answer logit, can a small set of features reproduce all-active-feature patching? Or is the causal signal irreducibly distributed?
3. **Multi-layer robustness and semantic-table robustness (EX03, EX04).** Do the conclusions depend on layer 14 or on the noisy first-sense WordNet labels? We scan Qwen3 SAE layers 7, 14, and 21 and re-run with a WSD-completed v4 semantic table.
4. **Mixture-of-Experts extension (EX05, EX06).** Does a sparse MoE model (OLMoE-1B-7B-0924) route semantic classes to specialized experts, and does per-expert granularity make semantic classes causal? We analyze router semantics, train global and per-expert SAEs, run residual and SAE-subset patching, and apply a reconstruction-fidelity diagnostic.
5. **DeepSeekMoE architecture analysis.** We analyze the open DeepSeek-V2-Lite config (DeepSeekMoE with fine-grained experts and shared-expert isolation) and derive testable hypotheses for future router/SAE experiments.

### Contributions

- **A decomposition of causal patching into SAE and error components**, showing that the error term is not an independent carrier (0/50) but interacts with the SAE part (+12pp from removing recipient error, +14pp from adding donor error); the SAE part explains ≈72% of full residual flips.
- **Data-driven causal localization**: first-order contribution ranking (gradient × decoder direction × Δactivation) recovers up to 46% flip at 10 features and 72% at 50 features (vs. 0% random at 10 and 2.5% class subset), while greedy selection reaches 56% at 10 features; the causal signal is moderately sparse (≈20–50 mixed-class features), not a 1–3 feature set.
- **Multi-layer and v4 robustness**: H-A, H-B, and H-C conclusions hold across SAE layers 7/14/21 and a WSD-completed v4 table; class-subset causal transfer stays ≤2.3% everywhere, while residual/all-union transfer localizes to entity positions early (L7/L14 prelast) and prediction positions late (L21 last).
- **A MoE extension** on OLMoE-1B-7B: router semantic specialization (NMI up to 0.228 vs. 0.013, 99.8% pure FUNC expert), strong global residual SAE grounding (5.78×), moderate per-expert input (1.85–4.02×) vs. weak output (1.03–1.96×) grounding, residual patching localization (L4/L8 prelast 90–94%), and a fidelity diagnostic showing error-part dominance (93% vs. 7% SAE-part) that invalidates naive causal subset conclusions at layer 8.
- **A DeepSeekMoE architecture analysis** with parameter accounting and three testable hypotheses (routed vs. shared expert semantic specialization, SAE grounding, and fidelity-gated causality) for future large-GPU work.
- **Full reproducibility**: code, raw result JSONs, experiment records, figures, and interactive milestone visualizations.

---

## 2 Related Work

**SAEs and feature interpretability.** SAEs decompose residual-stream activations into sparse features whose decoder directions can be semantically coherent. SAELens provides pretrained SAEs for open models; our prior work grounded these features with an external WordNet semantic class table (H-A) and showed class-level gradient attribution distinguishes correct from wrong factual answers (H-B), but class-aligned feature subsets did not transfer answers causally (H-C). The present work isolates where causal information resides.

**Causal localization and activation patching.** Activation patching exchanges hidden states between clean and corrupted runs to localize where a behaviour is computed. It is standard to observe that early-to-mid layers carry information at entity positions while prediction positions become causally effective in later layers. We replicate this profile in Qwen3-1.7B and OLMoE-1B-7B (Figure 5), and combine it with SAE feature-subset patching.

**Feature attribution and sparse causal subsets.** Gradient × input attribution is a classic local explanation; our H-B result used gradient × embedding norms aggregated to semantic classes (AUC 0.793). Here we repurpose the gradient of the donor answer logit with respect to the patched residual state to rank SAE features by first-order contribution in the residual-stream geometry, then evaluate actual forward-pass flip rates for top-k and greedy subsets. Prior interpretability work has debated whether causal mechanisms are sparse or distributed; our results sit in the middle: moderate sparsity over mixed-class features.

**MoE models and routing interpretability.** Sparse MoE layers route each token to a subset of experts. OLMoE-1B-7B uses 64 routed experts, top-8, no shared experts, 16 layers. DeepSeekMoE (DeepSeek-V2 technical report) introduces **fine-grained expert segmentation** and **shared expert isolation**: many smaller routed experts (64 × intermediate 1408 in V2-Lite) plus 2 always-active shared experts, with top-6 routed experts, enabling higher expert specialization and lower redundancy. Our MoE study applies semantic-class routing analysis, per-expert SAE grounding, and patching to OLMoE, and analyzes the DeepSeek-V2-Lite architecture to set up future tests.

**Semantic grounding and WordNet noise.** WordNet first-sense lexnames are coarse; polysemy and OOV words introduce label noise. In the previous paper, a contextual WSD classifier on Qwen3 layer-14 hidden states filled 88 OOV words and improved grounding from 2.65× to 2.81×. This paper tests whether that label improvement changes any attribution or causal conclusion (EX04: it does not).

---

## 3 Method

### 3.1 Models, data, and semantic tables

- **Dense model**: `Qwen/Qwen3-1.7B-Base` (28 layers, hidden 2048), with pretrained Qwen SAE `Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50` at layers 7, 14 and 21 (TopK k=50, d_in=2048, d_sae=32,768; mean L0=50). Layer 14 is the main layer from the previous paper; layers 7 and 21 were downloaded for EX03.
- **MoE model**: `allenai/OLMoE-1B-7B-0924` (16 layers, hidden 2048, 64 routed experts, top-8, ~6.9B total / 1.3B active). Router gates are captured with forward hooks on `layer.mlp.gate`.
- **Semantic tables**: 47 classes (45 WordNet lexnames + `NONE` + `FUNC`), whole-word alignment to each tokenizer with `FUNC` isolating function words. The Qwen3 v3 table covers 39,798 whole-word tokens; the WSD-completed v4 table covers 39,886 (WordNet 39,121 + FUNC 677 + contextual WSD classifier 88). The OLMoE table covers 28,869 of 50,280 tokenizer tokens (WordNet 28,243 + FUNC 626). A DeepSeek-V2-Lite table was prepared locally for future work (42,293 of 100,002 tokens; WordNet 41,628 + FUNC 665).
- **Data**: FineWeb English text for SAE grounding (Qwen3: 50,176 tokens from `en-50mb.txt`, 30,796 non-NONE semantic tokens under v3; OLMoE: first 50,000 tokens from `en-1.9gb.txt.gz`, 32,487 non-NONE semantic tokens). Factual QA: 91 cloze questions (71 capitals + 20 element symbols) for H-B; 50 correct capital questions (Qwen3) and 69 correct capital questions (OLMoE) for cross-prompt patching.

### 3.2 SAE reconstruction-error decomposition (EX01)

At a patched layer L (Qwen3 L14) and entity position (prelast, −2), let hA be the recipient residual and hB the donor residual. With TopK SAE activations `a = encode(h)` and reconstruction `hhat = (a @ W_dec + b_dec)` in normalized space, define

```
dh      = hB - hA
hhat_i  = decode(encode(h_i))         (i in {A,B})
e_i     = h_i - hhat_i
dh_sae  = hhatB - hhatA               (= sum_{f in union} (aB[f]-aA[f]) W_dec[f])
de      = eB - eA
```

Six patched states are evaluated: `full = hB`, `sae_part = hA + dh_sae` (identical to all-union feature patching), `err_part = hA + de`, `donor_recon = hhatB` (drop recipient error eA), `rec_recon = hhatA` (SAE round trip, no swap), and `random_dir = hA + v` with a random Gaussian direction scaled to ‖dh‖. Metrics: flip-to-donor rate, mean donor logit/probability, and vector norm/cosine diagnostics.

### 3.3 Data-driven feature ranking and greedy selection (EX02)

At layer 14 prelast, with `g = ∂ logit_donor / ∂ h_A` obtained by a leaf-gradient forward pass at the clean recipient state, we score every feature in the active union:

```
score_f = (act_B[f] - act_A[f]) · (W_dec[f] · g)
```

We sweep top-k for k ∈ {1,2,3,5,10,20,50} under five rankings: `grad_signed` (score descending), `grad_abs` (|score|), `delta_abs` (|Δact|; the previous top-diff criterion), `delta_norm` (|Δact|·‖W_dec‖), and `random`. The patched state for a subset S is `h' = hA + Σ_{f∈S} (act_B[f]-act_A[f]) W_dec[f]`. We also run **greedy forward selection**: starting from the empty set, at each of up to 10 steps we evaluate the top-6 remaining features by `grad_signed` with an actual forward pass and keep the one maximizing donor logit; each step's best state is recorded as the greedy subset of that size.

### 3.4 Multi-layer and v4 robustness (EX03, EX04)

**H-A grounding** across layers 7/14/21: for each feature, take the top-50 activating positions among non-NONE tokens, assign the dominant semantic class, and compute enrichment = dominant share / class prior; the control globally shuffles class labels across semantic tokens and recomputes the same statistics (seed 0).

**H-B layer-residual attribution**: for each of 91 factual questions, a clean forward determines the predicted token (correct = matches expected first token). A second forward with `inputs_embeds` as a leaf and forward hooks on layers 7/14/21 captures `∂ logit_pred / ∂ h_L` at every token position in one backward pass; per-token L2 norm of the layer gradient is aggregated by token semantic class (plus a `PROPER` class for capitalized OOV proper nouns) and compared between correct and wrong answers by JS divergence and 5-fold CV logistic AUC, using the same protocol as the previous paper (which reproduced embedding AUC 0.7925 exactly).

**H-C layer/position patching**: for layers 7/14/21 and positions prelast/last, 50 recipient–donor capital pairs are patched with residual, all-union, donor-class (`class_donor`), same-size random, and FUNC subsets. EX04 repeats grounding, H-B, and H-C at L14 with the v4 semantic table and its feature-class map.

### 3.5 MoE extension (EX05, EX06)

**Router semantic analysis.** On 50,000 tokens from `en-1.9gb.txt.gz` (32,487 non-NONE semantic tokens), hooks on every MoE layer's gate capture the top-1 expert per token (and top-8 indices/weights at layer 8). For each layer we compute `NMI(class, top-1 expert)` against a globally shuffled class-label control, 5-fold cross-validated accuracy of predicting the semantic class from the expert identity (expert → majority training class) against the majority-class baseline, and load/top-class statistics for the top-5 experts.

**SAE training and grounding.** We train compact custom TopK SAEs with input RMS normalization (`pre = x W_enc + b_enc`, top-k with ReLU, `x_hat = acts W_dec + b_dec`, MSE loss; Adam lr 1e-3, batch 1024, seed 0):
- global residual SAE at layer 8: d_sae=16,384, k=50, 1,500 steps, 50,000 tokens;
- per-expert SAEs (top-4 experts by routing load at layer 8: experts 5, 18, 11, 15): d_sae=8,192, k=32, 800 steps, trained separately on expert **input** vectors (post-attention-layernorm hidden states of tokens routed to the expert) and unweighted expert **output** vectors.

Grounding follows the Qwen3 protocol: top-50 activating positions among non-NONE tokens, dominant class share and enrichment against class prior within the same token set, with a global shuffled-class control.

**OLMoE causal patching and fidelity diagnostic (EX06).** For 68 donor–recipient pairs among the 69 correct capital questions (model top-1 equals expected answer), we patch residual hidden states at layers 4/8/12 and positions prelast/last. At L8 we also patch SAE subsets (residual, all-union, class-aligned, same-size random, FUNC) using the scaled feature deltas. Diagnostic on the first 14 pairs decomposes the prelast residual difference into `dh_sae` and `de` and patches full/sae_part/err_part/donor_recon/rec_recon as in EX01.

### 3.6 DeepSeekMoE architecture analysis

Because DeepSeek-V2-Lite is 31.4 GB in bf16 (exceeding the 16 GB A4000) and the rented instance's bandwidth to ModelScope was ~1.6 MB/s single-stream, we did not run inference on it in this round. Instead we analyze its public `config.json` and model card: parameter accounting per layer/active token, fine-grained expert segmentation, shared expert isolation, MLA attention configuration, and routing settings; we derive testable hypotheses for future work.

### 3.7 Decision rules

- **H3-1**: error part flip significantly above random/direction control would indicate the SAE misses an independent causal direction; error ≈ 0 indicates interaction rather than independent carrier.
- **H3-2**: a small top-k (k≤10) or greedy subset reaching a large fraction of all-union flip and clearly above random/class controls would indicate sparse causal localization; otherwise the signal is distributed.
- **H3-3**: if class-subset patching remains ≈0 across layers and tables while residual/all-union transfer, the class conclusion is robust and not an L14 or label-noise artifact.
- **H4-1**: NMI above shuffled control and expert→class accuracy above majority baseline.
- **H4-2**: SAE enrichment significantly above shuffled control; compare global vs per-expert input/output.
- **H4-3**: CAUTION — causal conclusions about SAE subsets require a reconstruction-fidelity gate (SAE part carrying a non-trivial fraction of residual swaps); if all-union fails to transfer residual effects, the test is inconclusive.

---

## 4 Experimental Setup Summary

| Experiment | Model / layers | Task / data | Key metric |
|---|---|---|---|
| EX01 | Qwen3-1.7B + SAE L14 | 50 capital pairs (prelast) | flip-to-donor of 6 decompositions |
| EX02 | Qwen3-1.7B + SAE L14 | 50 capital pairs (prelast) | top-k / greedy flip-to-donor |
| EX03 | Qwen3-1.7B + SAE L7/14/21 | 50k corpus; 91 factual Qs; 50 pairs | enrichment; AUC; flip-to-donor |
| EX04 | Qwen3-1.7B + SAE L14, v4 table | same as EX03 | enrichment; AUC; flip-to-donor |
| EX05 | OLMoE-1B-7B-0924 + custom SAEs L8 | 50k corpus; router (16 layers) | NMI/acc; enrichment ratio |
| EX06 | OLMoE-1B-7B-0924 + global SAE L8 | 68 capital pairs; 14-pair diagnostic | flip-to-donor; norm/cos diagnostics |
| DeepSeek | DeepSeek-V2-Lite config | — | parameter accounting / hypotheses |

Hardware: local RTX 4060 8 GB for EX01–EX04; rented Matpool RTX A4000 16 GB (≈¥1.35/h) for EX05–EX06. No model training on Qwen3/OLMoE; only small SAE training on cached activations.

---

## 5 Results

### 5.1 EX01: SAE reconstruction error is not an independent carrier (it interacts)

![Experiment overview](figures/fig1_overview.png)

*Figure 1: Overview of Experiment 3. Top row: dense-model causal localization on Qwen3-1.7B (EX01–EX04). Bottom row: OLMoE MoE extension (EX05–EX06) and DeepSeek-V2-Lite architecture analysis.*

![Dense causal localization](figures/fig2_dense_localization.png)

*Figure 2: Dense-model causal localization. (a) Residual difference decomposition: full 92%, SAE part 66%, donor reconstruction 78%, error part 0%, random 0%, SAE round-trip 0% (n=50). (b) Top-k feature-subset patching for gradient-signed, gradient-abs, delta-abs, random; dashed line all-union 66%; red dot class subset 2.5%. (c) Greedy forward selection reaches 56% at 10 steps vs static top-10 40–46% and all-union 66%. (d) Semantic classes of greedy-selected features (500 selections): noun.location 203 (40.6%), FUNC 185 (37.0%), noun.person 64 (12.8%), others small.*

Vector diagnostics across 50 pairs (means, medians in parentheses): ‖hA‖ = 204.5 (204.8); reconstruction error ratio ‖eA‖/‖hA‖ = 0.341 (0.339); SAE reconstruction MSE = 2.39 (2.37); ‖dh‖ = 122.1 (121.2); ‖dh_sae‖/‖dh‖ = 0.846 (0.843); ‖de‖/‖dh‖ = 0.581 (0.589); cos(dh_sae, dh) = 0.813 (0.808); cos(de, dh) = 0.530 (0.543). The SAE and error components are not orthogonal, so effects must be measured by patching rather than norm proportions.

| Patch | Definition | Flip / 50 | Flip rate | Mean donor logit | Mean donor prob |
|---|---|---:|---:|---:|---:|
| full_residual | hB | 46 | **0.92** | 30.18 | 0.2411 |
| sae_part | hA + dh_sae (= all_union) | 33 | **0.66** | 29.84 | 0.1854 |
| donor_recon | hhatB (remove recipient error eA) | 39 | **0.78** | 29.72 | 0.2035 |
| err_part | hA + de | 0 | **0.00** | 22.27 | 0.0007 |
| rec_recon | hhatA | 0 | 0.00 | 21.05 | 0.0002 |
| random_dir | hA + same-norm random vector | 0 | 0.00 | 21.80 | 0.0005 |

**Interpretation.** The error term alone carries no transferable answer signal (0/50, indistinguishable from the random direction). Yet it is not irrelevant: removing the recipient's reconstruction error eA (sae_part → donor_recon) raises flip rate from 66% to 78% (+12 pp, +6 pairs), and adding back the donor's error eB (donor_recon → full) raises 78% to 92% (+14 pp, +7 pairs). Thus donor error matters only when the donor SAE part is present, while recipient error interferes with the swap. Numerically, the SAE-reconstructed part explains 33/46 ≈ 72% of full residual flips; the remaining 28% requires SAE part × error interaction. H3-1 is best described as **interaction**, not independent error-carried causality.

### 5.2 EX02: Data-driven feature ranking recovers a moderately sparse, cross-class subset

Active union size per pair: mean 74.5 features (min 66, max 83). Flip-to-donor by ranking and k (n=50 pairs):

| Ranking | k=1 | k=2 | k=3 | k=5 | k=10 | k=20 | k=50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| grad_signed | 0.00 | 0.04 | 0.16 | 0.32 | 0.40 | 0.62 | 0.64 |
| grad_abs | 0.00 | 0.04 | 0.16 | 0.32 | **0.46** | 0.62 | **0.72** |
| delta_abs | 0.00 | 0.02 | 0.12 | 0.26 | 0.46 | 0.62 | 0.72 |
| delta_norm | 0.00 | 0.02 | 0.12 | 0.26 | 0.46 | 0.62 | 0.72 |
| random | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.06 | 0.36 |
| all_union (mean 74.5) | — | — | — | — | — | — | **0.66** |
| class_donor (n=40, mean 17.9) | — | — | — | — | — | — | **0.025 (1/40)** |

Greedy forward selection (top-6 remaining candidates by grad_signed, actual forward comparison):

| Step k | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| flip rate | 0.00 | 0.08 | 0.20 | 0.30 | 0.32 | 0.36 | 0.44 | 0.46 | 0.54 | **0.56** |
| mean donor logit | 23.96 | 26.32 | 27.57 | 28.18 | 28.59 | 28.86 | 29.07 | 29.23 | 29.33 | 29.41 |

**Findings.** (1) Data-driven rankings strongly outperform random and semantic-class subsets: at k=10 the best ranking reaches 46% vs. 0% random and 2.5% class; at k=20 all rankings reach 62%, approaching all-union 66%. (2) At k=50, `grad_abs`/`delta_abs`/`delta_norm` reach 72% (36/50), slightly **above** all-union 66% (33/50): dropping low-contribution features removes interference/noise. (3) The signal is not ultra-sparse: k=1 is 0%, k=3 at best 16%, k=5 32%. Greedy reaches 56% at 10 features, beating static top-10 (40–46%) via non-additive selection, yet still 10 pp below all-union. (4) Greedy-selected features are cross-class: noun.location 203/500 (40.6%), FUNC 185 (37.0%), noun.person 64 (12.8%), noun.group 15, noun.communication 7, etc. This directly explains why class-based grouping fails: the causal subset mixes semantic classes and functional features.

### 5.3 EX03: Multi-layer robustness (Qwen3 SAE L7 / L14 / L21)

![Multi-layer results](figures/fig3_multilayer.png)

*Figure 3: Multi-layer and v4 robustness. (a) Grounding enrichment across L7/L14/L21 and v4 table (2.86×/2.65×/2.57×/2.81×). (b) Layer-residual gradient attribution AUC: embedding 0.793, L7 0.952, L14 0.960, L21 0.865. (c) Class-subset patching ≤2.3% at all layers/positions while residual/all-union transfer at causally valid positions. (d) v4 recheck: grounding 2.81×; 2.0% features change class; H-C class subset remains ≈0.*

**H-A grounding across layers (50,176 tokens, top-50, eligible ≥20):**

| Layer | Semantic tokens | Eligible features | Mean enrichment (actual / shuffled) | Ratio | p90 |
|---|---:|---:|---:|---:|---:|
| L7 | 30,796 | 23,615 | 2.96 / 1.033 | **2.86×** | 5.41 / 1.27 |
| L14 | 30,796 | 21,937 | 2.71 / 1.024 | **2.65×** | 4.62 / 1.27 |
| L21 | 30,796 | 22,452 | 2.73 / 1.063 | **2.57×** | 3.85 / 1.27 |

**H-B layer-residual gradient attribution (91 factual questions, 62 correct / 29 wrong):**

| Attribution location | JS divergence | 5-fold CV AUC | Largest class diff (correct − wrong) |
|---|---:|---:|---|
| Embedding (prior protocol, reproduced) | 0.0197 | 0.7925 | noun.location +0.085; noun.substance −0.033 |
| L7 output | 0.0242 | **0.9522** | noun.location +0.113; FUNC −0.066 |
| L14 output | 0.0208 | **0.9596** | noun.location +0.094; FUNC −0.051 |
| L21 output | 0.0112 | **0.8653** | noun.location +0.044; FUNC −0.032 |

Mid-layer residual gradients are much more discriminative of correctness than input embeddings; direction is consistent (correct answers rely more on noun.location and less on FUNC). Note that layer-residual attribution is a different tensor from embedding attribution, so the AUC difference is not "better attribution" in a vacuum; it shows the correctness signal is strongest at intermediate layers.

**H-C layer/position patching (50 capital pairs, flip-to-donor):**

| Layer / position | residual | all_union | class_donor | random | FUNC |
|---|---:|---:|---:|---:|---:|
| L7 prelast | 0.98 | 0.88 | 0.023 (1/43) | 0.02 | 0.42 |
| L7 last | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| L14 prelast | 0.92 | 0.66 | 0.00 (0/44) | 0.00 | 0.12 |
| L14 last | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| L21 prelast | 0.00 | 0.00 | 0.00 (0/40) | 0.00 | 0.00 |
| L21 last | 0.84 | 0.46 | 0.00 (0/43) | 0.00 | 0.46 |

Localization shifts with depth: at L7/L14 the answer is swappable at the entity position (prelast), while last positions are 0%; by L21 the pattern reverses (prelast 0%, last 84%). This matches the layer sweep from the previous paper (L8 prelast 96%; L20 last 64%; L24 last 98%). Crucially, **class_donor is ≈0 at every layer and position** (≤2.3%, equal to random), while all-union reaches 88%/66%/46% at causally valid positions. At L21 last, the FUNC subset alone reaches 46% (23/50), equal to all-union 46% (23/50; mean features 58.2 vs. 65.6), showing that functional-class features carry much of the late prediction-position transfer signal—consistent with the cross-class mixed subset picture.

### 5.4 EX04: v4 semantic table robustness

Grounding on L14: v4 2.781 vs. 0.988 shuffled = **2.81×** (v3 2.65×); semantic tokens 31,290 vs. 30,796; eligible 21,974 vs. 21,937; p90 5.02 vs. 1.24. Among 21,937 features eligible in both tables, **439 (2.00%)** change dominant class (top transitions: FUNC→noun.person 86, FUNC→noun.communication 59, noun.act→noun.communication 20, FUNC→noun.artifact 16, FUNC→noun.location 15); v4 adds 37 newly eligible features.

H-B: v3 and v4 results are **numerically identical** for embedding and layers 7/14/21 because the 91 QA prompts' token class labels are unchanged by v4 (the 88 WSD-added OOV words do not appear in these prompts). H-C L14 prelast: residual 46/50 (0.92), all_union 33/50 (0.66) unchanged; class_donor v3 0/44 → v4 **1/44 (2.3%)**; FUNC 12% → 6%. The conclusion is unchanged: H-C failure is structural, not first-sense label noise.

### 5.5 EX05: OLMoE-1B-7B router semantics and SAE grounding

![MoE results](figures/fig4_moe.png)

*Figure 4: MoE extension on OLMoE-1B-7B-0924. (a) Router NMI between semantic class and top-1 expert rises from 0.09 to 0.228 (peak L10) while shuffled control stays ≈0.013. (b) SAE grounding ratios: global residual 5.78×, per-expert input 1.85–4.02×, per-expert output 1.03–1.96×. (c) Residual patching: L4/L8 prelast 94%/90%, L12 prelast/last 44%/29%. (d) At L8 prelast, residual 89.7% but all-union 1.5%, class 0/64; diagnostic shows error part 93% vs. SAE part 7%, indicating low SAE fidelity on prompt residuals.*

**H4-1 Router semantic analysis (50k tokens; 32,487 semantic tokens; 64 experts; top-8 routing):**

| Layer | NMI | NMI shuffled | Expert→class acc (5-fold) | Majority baseline |
|---|---:|---:|---:|---:|
| L0 | 0.0898 | 0.0123 | 0.407 | 0.404 |
| L2 | 0.1928 | 0.0131 | 0.456 | 0.404 |
| L3 | 0.1950 | 0.0128 | 0.464 | 0.404 |
| L8 | 0.1654 | 0.0127 | 0.449 | 0.404 |
| L9 | 0.2017 | 0.0128 | 0.469 | 0.404 |
| **L10** | **0.2276** | **0.0127** | **0.474** | 0.404 |
| L12 | 0.1826 | 0.0122 | 0.447 | 0.404 |
| L15 | 0.1407 | 0.0130 | 0.430 | 0.404 |

All 16 layers have NMI far above shuffled control (0.09–0.228 vs. 0.012–0.014), peaking at L10 (≈18×). Expert→class accuracy is 0.407–0.474 vs. 0.404 majority baseline (L10 +7.0 pp). Specialization is concentrated in **FUNC experts**: at L10, expert 60 has 99.8% FUNC among its routed tokens (load share 5.2%), expert 58 98.8%, expert 26 87.7%; by contrast noun/adj experts are less pure (expert 24 top class noun.communication 22.0%; expert 29 adj.all 18.4%). Thus router specialization is real but coarse—largely functional-word vs. content-word / POS-like, not fine-grained WordNet sense.

**H4-2 SAE grounding (L8, custom TopK SAEs; global shuffled control):**

| SAE | n samples | semantic | eligible | Enrichment (actual / shuffled) | Ratio | p90 |
|---|---:|---:|---:|---:|---:|---:|
| Global residual L8 (d_sae=16384, k=50) | 50,000 | 32,487 | 5,994 | 5.819 / 1.007 | **5.78×** | 14.04 / 1.26 |
| Expert 5 input | 13,590 | 8,513 | 2,672 | 4.215 / 1.048 | **4.02×** | — |
| Expert 11 input | 9,869 | 7,495 | 2,934 | 3.395 / 1.008 | **3.37×** | — |
| Expert 18 input | 11,426 | 6,357 | 2,299 | 1.873 / 0.999 | **1.87×** | — |
| Expert 15 input | 9,692 | 7,797 | 2,724 | 1.853 / 1.000 | **1.85×** | — |
| Expert 5 output | 13,590 | 8,513 | 2,985 | 2.012 / 1.027 | 1.96× | — |
| Expert 11 output | 9,869 | 7,495 | 3,165 | 1.527 / 1.007 | 1.52× | — |
| Expert 18 output | 11,426 | 6,357 | 2,488 | 1.114 / 1.000 | 1.11× | — |
| Expert 15 output | 9,692 | 7,797 | 3,400 | 1.032 / 0.9996 | 1.03× | — |

Global residual SAE features are interpretable (e.g., f4893 → noun.process, top tokens growth/growth/growth, enrichment 259.9; f14785 → adj.pert technical, 178.5; f15936 → verb.creation creating/create/created, 170.0; f10641 → noun.Tops food, 160.7). Per-expert input SAEs are moderately grounded, while per-expert output SAEs are weak; within each expert and identical SAE configuration, input grounding consistently exceeds output grounding (4.02 vs. 1.96; 3.37 vs. 1.52; 1.87 vs. 1.11; 1.85 vs. 1.03). Note the global SAE differs in d_sae/steps/sample size from per-expert SAEs (16,384/1,500/50k vs. 8,192/800/~10k), so the global-vs-expert comparison is confounded; the input-vs-output comparison is controlled. **H4-2 verdict**: strong grounding for global residual SAE, moderate for expert inputs, weak for expert outputs; no evidence that per-expert SAEs are more semantically pure than the global residual SAE.

### 5.6 EX06: OLMoE causal patching and fidelity diagnostic

The model answered 69/71 capital questions correctly; after removing pairs with identical answers, 68 pairs remain.

**Residual patching (n=68):**

| Layer / position | Flip / 68 | Flip rate |
|---|---:|---:|
| L4 prelast | 64 | **0.941** |
| L4 last | 0 | 0.000 |
| L8 prelast | 61 | **0.897** |
| L8 last | 0 | 0.000 |
| L12 prelast | 30 | 0.441 |
| L12 last | 20 | 0.294 |

**SAE subset patching at L8 prelast (n=68):** residual 61/68 (0.897); all_union 1/68 (0.015, mean 67.8 features); class_donor 0/64 (mean 10.8 features); random 0/68 (mean 10.8); FUNC 0/68 (mean 16.6). L8 last is 0 for all conditions (residual there is also 0).

**Fidelity diagnostic (first 14 pairs, L8 prelast):** mean ‖hA‖=1.5, ‖dh‖=0.9, ‖dh_sae‖=0.4, ‖de‖=0.9, ‖eA‖=1.0, cos(dh_sae, dh)=0.36, cos(de, dh)=0.88. Patch flips: full 14/14, donor_recon 7/14 (0.50), sae_part 1/14 (0.07), err_part **13/14 (0.93)**, rec_recon 0/14.

**Interpretation.** Residual patching localization replicates Qwen3: entity-position states carry swappable answer information in early/mid layers (L4/L8 ≈90–94%), with transfer beginning at the last position by L12. However, the layer-8 global SAE fails the reconstruction-fidelity gate on these short factual prompts: the SAE-reconstructed difference captures only ≈0.44 of ‖dh‖ and is weakly aligned (cos 0.36), while the error component is strongly aligned with dh (cos 0.88) and alone flips 93% of pairs. Global SAE enrichment on corpus residuals (5.78×) therefore does not guarantee reconstruction fidelity on specific prompt residuals (training corpus RMS scale 0.068 vs. prompt residual norm ~1.2–1.5). **H4-3 is inconclusive**: class_donor 0/64 cannot be interpreted as evidence that semantic classes are non-causal in MoE until a higher-fidelity MoE SAE is trained; the primary lesson is that SAE causal claims require a fidelity gate.

![Cross-model localization](figures/fig5_localization.png)

*Figure 5: Cross-model residual activation patching localization. Qwen3-1.7B (blue/orange) and OLMoE-1B-7B (green triangles) both show entity-position (prelast) transfer early-to-mid and prediction-position (last) transfer later; the layer index scales differ (Qwen3 28 layers vs. OLMoE 16 layers).*

### 5.7 DeepSeek-V2-Lite (DeepSeekMoE) architecture analysis

![DeepSeek architecture](figures/fig6_deepseek.png)

*Figure 6: DeepSeek-V2-Lite architecture and parameter budget from the public config. Left: 27 layers (layer 0 dense MLP, 26 MoE layers), each MoE layer has a softmax router (top-6 of 64), 64 fine-grained routed experts (intermediate 1,408), and 2 always-active shared experts (combined intermediate 2,816); 8 expert-equivalents (+ MLA attention branches) are active per token. Right: total 15.7B parameters vs. 2.4B active per token.*

| Property | OLMoE-1B-7B-0924 (measured) | DeepSeek-V2-Lite (config) |
|---|---|---|
| Total / active params | 6.9B / 1.3B | **15.7B / 2.4B** (claimed 16B/2.4B) |
| Layers | 16 | **27** (layer 0 dense + 26 MoE) |
| Routed experts / shared | 64 / 0 | **64 / 2** |
| Top-k routed per token | 8 | **6** |
| Expert intermediate size | 1,024 | **1,408** (dense MLP 10,944) |
| Attention | standard MHA (16 heads) | **MLA** (kv_lora_rank 512; qk_nope 128; qk_rope 64; v 128) |
| Vocabulary / max context | 50,304 / 4,096 | **102,400 / 163,840** (YaRN factor 40) |
| Routing | top-8 + load aux loss | softmax greedy top-6, `n_group=1`, `aux_loss_alpha=0.001`, `seq_aux=true` |
| Training tokens | — | 5.7T |

**Parameter accounting (from config).** A single routed expert has 3 matrices (gate/up/down) of size 2048×1408: 8.65M parameters. Per MoE layer: 64×8.65M = 553.6M routed + 2×1408 shared combined (3×2048×2816 = 17.3M) = **570.9M**; across 26 MoE layers = **14.84B**. With embeddings/LM head (2×102,400×2048 ≈ 0.42B) and MLA attention, the total is ~15.7B. Per token, 6 routed + 2 shared expert-equivalents activate 69.2M/layer × 26 ≈ 1.80B, plus attention/embedding ≈ 2.4B active. Routed expert activation is 6/64 = 9.4%; including shared experts, the active expert-parameter fraction is ≈ (6×8.65 + 17.3)/(66×8.65) = 12.1%.

**DeepSeekMoE design and hypotheses.** DeepSeekMoE's two central ideas are **fine-grained expert segmentation** (many smaller experts, larger combinatorial capacity per token) and **shared expert isolation** (always-on shared experts capture common knowledge, letting routed experts specialize). Combined with our findings:

- **S1 (routing granularity).** With shared experts absorbing general semantic knowledge, DeepSeek-V2-Lite routed experts may be even more functional/syntactic or language-specific than OLMoE's, so semantic-class NMI may not increase despite 27 layers and fine-grained experts; shared experts' representations may be more semantic than routed experts'. Test: router semantic analysis on 4-bit/bf16 DeepSeek-V2-Lite with hooks on `layer.mlp.gate` (outputs `router_logits, topk_weights, topk_indices`, top-6) and separate probes of shared expert outputs.
- **S2 (SAE grounding).** Fine-grained routed experts with small intermediate dimension may have weaker per-expert output semantic grounding than OLMoE's; shared experts may show stronger grounding. Test: train SAEs on shared vs. routed expert outputs/inputs with matched d_sae/steps and compare enrichment ratios.
- **S3 (fidelity-gated causality).** Before any class-subset patching, verify the EX01 decomposition gate on DeepSeek-V2-Lite residuals (target ‖dh_sae‖/‖dh‖ close to Qwen3's 0.85 and all-union flip ≥60% of residual). The 4-bit NF4 load keeps the router gate weights in original precision (router is a raw `nn.Parameter` + `F.linear`, not quantized by bitsandbytes), but hidden states are quantized approximations; confirm on 24–48GB bf16 hardware.

**Why no inference this round.** DeepSeek-V2-Lite weights are 31.4 GB in bf16, exceeding the rented A4000 16 GB; the instance's single-stream ModelScope bandwidth was ~1.6 MB/s (~5 h for 31 GB), which would exceed the round's compute budget. We therefore limit this round to config-based architecture analysis and record the exact prerequisites for the next round (pre-quantized weights or higher-bandwidth environment).

---

## 6 Discussion

**The causal unit is a mixed, moderately sparse feature subset, not a semantic class.** Across EX01/EX02/EX03/EX04, semantic classes remain excellent *descriptive* coordinates (grounding 2.6–2.9× across layers; gradient attribution AUC up to 0.96) but fail causally (class-subset flip ≤2.3% at every layer, position, and semantic table). Data-driven ranking by first-order donor-logit contribution recovers 46% at 10 features, 62% at 20, and 72% at 50 (above all-union 66%), and greedy reaches 56% at 10 features. The causal subset mixes `noun.location` (40.6%), `FUNC` (37.0%), `noun.person` (12.8%), and other classes. Thus the right abstraction is not a WordNet class but a **data-driven, cross-class set of features/activations**.

**Reconstruction error is a modulator, not an independent signal.** EX01 shows error alone flips 0/50, yet recipient error hurts (+12 pp when removed) and donor error helps (+14 pp when added on top of donor SAE reconstruction). Thus improving SAE fidelity is still valuable—removing recipient error moves us from 66% toward 92%—but the error vector itself is not a hidden causal feature that a better SAE would simply recover as a single direction. In OLMoE EX06, by contrast, the compact SAE's error component carries 93% of flip, demonstrating that SAE quality is a hard prerequisite for causal tests.

**Layer and attribution evidence.** H-A grounding is stable across layers (2.57–2.86×); layer-residual gradient attribution is strongest at middle layers (AUC 0.952 at L7, 0.960 at L14, 0.865 at L21); patching localizes the answer first to entity positions (prelast) and later to prediction positions (last). This same profile appears in OLMoE (L4/L8 prelast 94%/90%, L12 last 29%), indicating a general dense- and MoE-model phenomenon. Good attribution (AUC 0.96) coexists with zero class-level causal transfer, underscoring that attribution ≠ causality.

**MoE routing is semantically structured but coarse.** OLMoE's router NMI is 9–18× shuffled control, and some experts are almost pure FUNC (99.8%, 98.8%, 87.7%), yet expert→class accuracy improves only ~7 pp over majority baseline and noun/adj experts are mixed. This suggests router specialization mostly separates functional vs. content tokens and broad POS categories, not fine-grained WordNet classes. Per-expert SAE inputs are more semantically grounded than outputs, hinting that experts transform semantic input into more functional outputs; shared-expert architectures like DeepSeekMoE are a natural next test.

**What counts as a valid SAE causal experiment.** EX06 introduces a mandatory **fidelity gate**: before interpreting class-subset or any sparse subset patching, the SAE-reconstructed part should explain a substantial fraction of the residual swap (e.g., measure ‖dh_sae‖/‖dh‖, cos, and all-union vs. residual flip; EX01-style decomposition). Otherwise a null result may reflect SAE reconstruction failure rather than a property of the representation.

---

## 7 Limitations

1. **Single seed, small task sets.** 50 capital pairs for Qwen3 EX01/EX02, 68 pairs for OLMoE, 91 fact questions for H-B; no multi-seed or resampling error bars. Capital questions share template and answer class (`noun.location`), which limits generality even though EX02 cross-class features and prior cross-class pairs partially mitigate this.
2. **Single dense model and single SAE layer per causal test.** Qwen3 layers 7/14/21 and SAE L8 for OLMoE; other layers and model sizes may differ. Patching swaps a single position/layer; it is not a full circuit analysis.
3. **First-order gradient approximation.** The `grad_signed` ranking uses a local gradient at the clean recipient; its performance is good at small k but its k=50 flip (64%) trails absolute rankings (72%), showing non-linear deviations. Greedy restricts candidates to top-6 by grad_signed, not exhaustive search.
4. **Semantic table granularity.** WordNet lexnames are coarse; v4 improves coverage/grounding (2.81×) and 2.0% of feature classes, but does not change causal conclusions; soft multi-sense labels were not re-run through H-C.
5. **MoE SAE fidelity.** OLMoE global SAE trained for 1,500 steps on 50k tokens has strong corpus grounding (5.78×) but poor reconstruction on factual prompt residuals (error part 93%); per-expert SAEs use smaller d_sae/steps/sample and are not directly comparable in capacity to the global SAE. The H4-3 causal verdict is therefore inconclusive, not negative.
6. **DeepSeek-V2-Lite not run.** Only config/model-card analysis; all DeepSeek hypotheses (S1–S3) remain untested.
7. **Quantization if repeated.** Future 4-bit DeepSeek loading affects hidden states (router gate parameters stay unquantized in the native implementation, but expert/attention compute is quantized); results should be confirmed in bf16 on larger GPUs.

---

## 8 Conclusion

Semantic classes are a readable map of SAE features, not the causal territory of model decisions. In Qwen3-1.7B, the causal signal behind factual answer swaps is carried mainly (≈72%) by the SAE-reconstructed part of the residual difference, distributed over roughly 20–50 cross-class features (gradient/Δact rankings reach 46–72% flip vs. 0–2.5% for random/class subsets; greedy 56% at 10 features), while reconstruction error alone transfers nothing (0/50) but modulates the effect (+12/+14 pp). The conclusion is robust to layer choice (L7/L14/L21) and semantic table quality (v4), and residual patching localizes answer information to entity positions early and prediction positions late in both Qwen3 and OLMoE. In OLMoE, MoE routing has real but coarse semantic/functional specialization (NMI up to 0.228; 99.8% pure FUNC experts), global residual SAE grounding is strong (5.78×), and per-expert input grounding exceeds output grounding (1.85–4.02× vs. 1.03–1.96×), but a causal SAE test requires a reconstruction-fidelity gate that our compact layer-8 SAE fails (error part 93%; all-union 1.5%). DeepSeek-V2-Lite's DeepSeekMoE design (64 routed + 2 shared experts, top-6, fine-grained 1408 intermediate dimension, MLA) suggests a concrete next test: compare shared vs. routed expert semantics under matched, high-fidelity SAEs.

---

## Appendix A: Reproducibility

### A.1 Repository layout

```
sae-causal-localization/
├── paper/PAPER.md                 # this paper
├── paper/figures/                 # fig1–fig6 + make_figures.py
├── preprint/PAPER.pdf             # compiled PDF + make_pdf.py + arxiv_metadata.md
├── code/                          # all scripts (Qwen3 dense + OLMoE MoE + alignment)
├── results/artifacts/             # raw JSON results (grounding, attribution, patching, MoE, tables)
└── docs/
    ├── records/                   # EX01–EX06 records + DeepSeek-MoE analysis
    └── visualizations/            # interactive milestone HTML + static PNG/SVG panels
```

### A.2 Key scripts

| Script | Purpose |
|---|---|
| `align_semantics_olmoe.py`, `align_semantics_deepseek.py` | Build whole-word WordNet+FUNC semantic tables for OLMoE / DeepSeek-V2-Lite tokenizers |
| `h3_sae_decomposition.py` | EX01: SAE reconstruction-error vs residual patch decomposition |
| `h3_feature_selection.py` | EX02: gradient-score top-k and greedy feature-subset patching |
| `h3_ground_layer.py` | EX03/EX04: multi-layer grounding + feature-class maps (v3/v4) |
| `h3_attribution_layer.py` | EX03/EX04: layer-residual gradient attribution (emb/L7/L14/L21) |
| `h3_layer_patching.py` | EX03/EX04: H-C layer/position class-subset patching |
| `moe_router_analysis.py` | EX05: OLMoE router hooks, NMI/accuracy, activation extraction |
| `moe_sae_train.py` | EX05: TopK SAE training + grounding (global residual, expert input/output) |
| `moe_causal_patching.py` | EX06: OLMoE residual/SAE subset patching |
| `moe_decomp_check.py` | EX06: SAE fidelity diagnostic on OLMoE prompts |
| `deepseek_moe_router_analysis.py` | Prepared DeepSeek-V2-Lite 4-bit router analysis (not run; bandwidth-limited) |

### A.3 Environment and pitfalls

- Qwen3 experiments: `F:/sae_venv` (Python 3.13), torch 2.9.1+cu128, transformers 5.23, sae-lens 6.57.1, RTX 4060 8GB. SAE L7/L21 downloaded from ModelScope `Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50` to `F:/models/sae_qwen3_1.7b_L{7,21}` (~537MB each).
- MoE experiments: Matpool RTX A4000 16GB (Zone 1, ¥1.35/h), PyTorch 2.6.0+cu124, Python 3.12, transformers 5.27.1, accelerate, scikit-learn; OLMoE-1B-7B-0924 downloaded from ModelScope (3 shards ~13.8GB).
- **transformers 5.27 + torch 2.6 pitfalls:** (1) first forward triggers `kernels-community/rotary` hub kernel and fails offline; pass `use_kernels=False`. (2) MoE automatic experts dispatch accesses `torch._C._CudaDeviceProperties.memory_clock_rate`, absent in torch 2.6; set `model.config._experts_implementation="eager"` to use the original eager MoE forward.
- **Shuffled-control pitfall:** permuting classes *within* each feature's top-k entries preserves each feature's class composition and gives inflated shuffled enrichment (e.g., 4.58 on OLMoE global SAE); the correct control globally permutes semantic-token class labels (shuffled ≈1.0). All reported MoE grounding uses the corrected control.
- **Scale pitfall:** the custom OLMoE SAE normalized inputs by global corpus RMS (scale 0.068); prompt residual RMS is ~half the corpus average, contributing to poor reconstruction fidelity on factual prompts (see EX06). Future SAEs should use per-token RMS normalization or prompt-distribution training.

### A.4 Full result JSON index

| File | Content |
|---|---|
| `h3_sae_decomposition.json` | EX01 per-pair and aggregate decomposition results |
| `h3_feature_selection.json` | EX02 top-k rankings, greedy steps, selected classes |
| `grounding_qwen3_L{7,14,21}.json`, `_map.json` | EX03 multi-layer grounding + feature-class maps |
| `h3_layer_attribution_v3.json`, `_v4.json` | EX03/EX04 layer gradient attribution |
| `h3_layer_patching.json`, `_v4.json` | EX03/EX04 layer/position patching |
| `grounding_qwen3_v4_L14.json`, `_map.json` | EX04 v4 grounding |
| `moe_router_analysis.json` | EX05 OLMoE router NMI/accuracy/top experts |
| `moe_sae_grounding.json` | EX05 global + per-expert input/output SAE grounding |
| `moe_sae_dom_map.json` | EX05 global SAE feature dominant classes (L8) |
| `moe_causal_patching.json` | EX06 OLMoE residual/SAE patching |
| `moe_decomp_diagnostic.json` | EX06 14-pair fidelity diagnostic summary |
| `token_to_lex_olmoe.json`, `token_to_lex_deepseek_v2lite.json` | Semantic tables for MoE tokenizers |

---

## Appendix B: Visualization Tooling

Interactive milestone visualizations were built with the `milestone-viz` skill and include process animations, line-by-line code walkthroughs with concrete examples, result charts, and an embedded interactive model-internals viewer (layer-wise logit lens, attention heatmaps, SAE feature activations, causal patching curves for three real prompts). Static PNG/SVG panels with explanations accompany each milestone page:
- `docs/visualizations/2026-12-17-EX01-EX02-causal-localization.html` (+ static PNG)
- `docs/visualizations/2026-12-17-EX03-EX04-multilayer-v4.html` (+ static PNG)
- `docs/visualizations/2026-12-17-EX05-EX06-moe-extension.html` (+ static PNG)
