# Grounded but Not Causal: WordNet Semantic Classes for SAE Feature Grounding and Decision Attribution in Qwen3-1.7B

**HaohanZZ**  
*Independent Research*  
GitHub: [@HaohanZZ](https://github.com/HaohanZZ)

---

## Abstract

Sparse autoencoders (SAEs) decompose language-model residual streams into thousands of interpretable features, but connecting these features to human-readable concepts—and from concepts to *decision explanations*—remains open. We test whether a human-readable semantic class table derived from WordNet can serve as a grounding coordinate system for SAE features, attribution, and causal intervention. The same 47-class table (including a `FUNC` class for function words) is aligned to two model–SAE pairs: Pythia-70M-deduped (layers 3 and 4) and Qwen3-1.7B-Base (layer 14, TopK SAE with k=50). Across three pre-registered hypotheses we find a clear separation between readability and causality: **(H-A, supported)** SAE features are strongly enriched on their grounded semantic class—7.8× over shuffled labels on Pythia-70M layer 3 and 2.65× on Qwen3-1.7B layer 14 (2.84× after contextual word-sense-disambiguation completion); **(H-B, supported with gradient attribution)** semantic-class-level attribution distinguishes correct from wrong answers on 91 factual cloze questions (gradient × embedding attribution AUC 0.7925 vs. attention 0.588; correct answers rely more on `noun.location`, +0.085 class share); but **(H-C, not supported)** semantic-class-aligned SAE features are not the causal carrier of the answer. Feature ablation of class-aligned active features is no stronger than random active features (flip 30.2% vs. 28.3%), steering collapses to a generic token at large strength, and cross-prompt activation patching shows that while residual states and the full active-feature union transfer answers (residual 92% at layer 14 prelast; SAE union 66%), subsets selected by semantic class transfer essentially none (0/50 on same-class capital pairs; donor-class 0/18 on 35 cross-class pairs). A contextual WSD classifier built on Qwen3 hidden states improves the semantic table (held-out top-1 52.3%, top-5 79.4%, +88 OOV words) and raises grounding enrichment (2.78 vs. 0.99 shuffled, 2.84×), but does not change the causal verdict. We conclude that WordNet semantic classes are a useful **readable coordinate system** for grounding and attributing SAE features, but a semantic class is a distributed label, not the unit of a causal decision circuit. All code, artifacts, and internal-visualization examples are released.

**Keywords:** sparse autoencoder, interpretability, semantic grounding, attribution, causal intervention, activation patching, WordNet, Qwen3, reproducibility

---

## 1 Introduction

A language model's next-token decision is the end product of computation distributed across layers of a residual stream. Sparse autoencoders (SAEs) offer one decomposition of that stream into sparse, potentially interpretable features, and recent work has shown that features can be named by inspecting their top-activating tokens. However, three questions separate "readable features" from "explained decisions":

1. **Grounding:** Can a compact, human-readable semantic taxonomy—not a per-feature manual label—reliably name SAE features at scale? We call this hypothesis H-A.
2. **Attribution:** Do semantic-class-level attribution scores distinguish decisions the model gets right from decisions it gets wrong? We call this H-B.
3. **Causality:** Are the SAE features aligned with a semantic class the actual causal carriers of the model's decision? If we swap or remove them, does the decision change accordingly? We call this H-C.

Our starting point is the semantic codebook introduced in our earlier study of factorized tokenization: a whole-word WordNet lexname mapping with 44–47 classes. That codebook is a **tokenizer-level, human-readable dictionary** mapping words to coarse semantic classes (e.g., `France → noun.location`, `gold → noun.substance`). Because it is independent of any particular network, it can be lifted onto the hidden states of any model and used as an external coordinate system for SAE features, attribution, and interventions.

We run a controlled three-stage study on two model–SAE pairs. Stage A (grounding and attribution) aligns the class table with SAE features and tests whether class-level attribution separates correct and wrong factual answers. Stage B (causality) applies three intervention families: semantic-direction steering, SAE feature ablation, and the stronger cross-prompt activation patching from mechanistic interpretability. Stage C (table quality) tests whether the semantic table itself—known to be noisy because WordNet's first sense is crude—can be improved with multi-sense analysis and a contextual WSD classifier.

The result is deliberately mixed and, we argue, informative: **grounding works, gradient-based class attribution works, but class-level causality does not**. The gap is not an artifact of one weak intervention: it replicates across steering, feature ablation, same-class patching, and cross-class patching. The semantic class table is a good language for *describing* what features respond to, but the answer is carried by distributed residual directions and mixed feature sets, not by a single semantic-class bucket.

### Contributions

- **A grounded semantic coordinate system for SAE features**: 47-class WordNet table aligned to Pythia-70M and Qwen3-1.7B tokenizers, with whole-word filtering and a dedicated `FUNC` class; enrichment far above shuffled controls on both models (H-A supported).
- **A factual-QA attribution benchmark**: 91 cloze questions (71 capitals + 20 chemical elements) comparing attention, attention rollout, and gradient × embedding attribution at the semantic-class level; gradient attribution separates correct from wrong answers with AUC 0.7925 (H-B supported).
- **A multi-family causal test**: steering, SAE feature ablation, residual activation patching, SAE union/class/random subset patching, and cross-class pairs—all converge on H-C not supported despite strong layer/position localisation.
- **Semantic table completion**: polysemy analysis (26,578/39,121 WordNet tokens have multiple lexnames; 10,405 first-sense labels differ from the majority sense), contextual WSD classifier on Qwen3 hidden states (held-out top-1 0.523 / top-5 0.794), and an honest negative result for few-shot LLM annotation (parsed 20/60, agreement 0.05).
- **Model-internals case study and tooling**: five factual prompts illustrating layer-wise readout (logit lens), attention, SAE feature activations, and causal patching curves, with step-by-step reading guides for new practitioners.
- **Full reproducibility**: all scripts, raw result JSON files, records, figures, and the compiled preprint are released.

---

## 2 Related Work

**SAEs and feature interpretability.** Sparse autoencoders trained on residual-stream activations decompose a dense representation into sparse features whose decoder directions are often semantically coherent. Platforms such as SAELens have made pretrained SAEs available for open models (e.g., Pythia and Qwen). Yet naming a feature from its top activations is a manual, sample-dependent process. Our work studies whether an *external* WordNet-based class table can ground thousands of features automatically and, more importantly, whether that grounding predicts decision-level causality.

**Concept-based and class-level attributions.** Attention maps and gradient-based saliency assign token-level scores; aggregating tokens into human-readable classes turns these into "concept-level" explanations. Prior work has questioned whether attention weights are explanations (attention is not explanation; attention is not not explanation). Our H-B result is consistent with this debate: attention aggregation is weak (AUC 0.588), whereas gradient × embedding attribution is substantially better (AUC 0.7925).

**Causal interventions in interpretability.** Activation patching swaps hidden states between clean and corrupted runs to localise where a behaviour is computed; feature ablation and steering intervene on SAE features or directions. A recurring finding is that distributed representations can carry a behaviour though no single interpretable feature does. Our H-C results extend this to semantic classes: class-aligned features are readable but are not the causal unit, and the full active-feature union explains only a fraction of residual patching.

**Word sense disambiguation and label noise.** WordNet lexnames are coarse and first-sense labels are noisy for polysemous words. We quantify this directly on the tokenizer vocabulary and show that a contextual classifier—trained on the target model's own hidden states—improves both coverage and grounding, while few-shot prompting of the small base model fails due to formatting/parsing errors.

---

## 3 Method

### 3.1 Semantic class table

We use WordNet lexnames as semantic classes. The table maps a tokenizer token ID to one of 47 classes: 45 WordNet lexnames plus `NONE` (unlabeled) and `FUNC` (function words). Key design choices:

- **Whole-word alignment.** Only tokens that correspond to complete whitespace-delimited words receive a WordNet class; subword fragments and single-letter tokens are `NONE` (v2 onwards). Early versions labeled fragments such as `' B'` and `able`, producing spurious grounding; the whole-word restriction removes this artifact.
- **Function-word class.** `FUNC` isolates determiners, prepositions, auxiliaries and punctuation from noun/verb classes (626 tokens in the Pythia table; 677 in the Qwen3 v4 table), avoiding the mapping of e.g. `may`, `that`, `no` to arbitrary noun classes.
- **First sense vs. multi-sense.** The base table (v3) takes the first WordNet synset's lexname for each whole word. We later analyze multi-sense distributions and build v4 by adding OOV words filled by a contextual WSD classifier (§3.5).
- **Coverage.** On Qwen3-1.7B's tokenizer, v3 labels 39,798 whole-word tokens; v4 labels 39,886 (WordNet 39,121 + FUNC 677 + contextual classifier 88).

The table is tokenizer-specific but model-agnostic; the same WordNet classes are aligned to Pythia-70M and Qwen3-1.7B tokenizers via scripts `align_semantics*.py`.

### 3.2 SAE feature grounding (H-A)

Given a set of token positions from a corpus (en-50mb text, FineWeb sample), we run the model and encode the residual stream at a chosen layer into SAE features. For each feature *f*:

1. Take the top-K = 50 positions where *f* has the largest activation (restricted to positions whose token has a non-`NONE` class).
2. Compute the class distribution among those positions; the most frequent class is the feature's **dominant class** `c(f)`.
3. Compute **dominance share** = share of `c(f)` among the top-K positions.
4. Compute **enrichment** = dominance share / class prior in the corpus, where class prior is the fraction of non-`NONE` positions belonging to that class.
5. **Shuffled control:** randomly permute class labels across positions and recompute the same statistics; the ratio actual/shuffled enrichment measures grounding strength above chance.

A feature is **eligible** if its top-K contains at least 20 semantic tokens. We report mean enrichment, 90th-percentile enrichment, and the means over eligible features, each paired with its shuffled control. Note that enrichment is prior-normalized: very frequent classes (`FUNC`) naturally have lower enrichment, while rare noun classes can reach large ratios; we therefore also inspect top-activating tokens of example features.

### 3.3 Semantic-class attribution (H-B)

We construct a factual cloze benchmark of 91 questions: 71 country-capital prompts ("The capital of {country} is" → capital) and 20 element-symbol prompts ("The chemical symbol for {element} is" → symbol). A question is *correct* if the model's top-1 next token equals the first token of the expected answer. We compare three token-level attribution scores, each aggregated into a 47-class (+ `PROPER` for capitalized out-of-vocabulary proper nouns in the gradient variant) distribution:

- **Attention:** average attention weight over all layers and heads at the last query position, aggregated by the key token's class.
- **Attention rollout:** attention with residual connections across layers, taken at the last query, aggregated by class.
- **Gradient × embedding:** L2 norm of `∂ logit(predicted token) / ∂ input_embedding` for each token, normalized and aggregated by token class.

We quantify how well the class distribution separates correct from wrong answers using (i) Jensen–Shannon (JS) divergence between mean class distributions of the two groups, (ii) per-class share differences, and (iii) 5-fold cross-validated logistic regression AUC using the class distribution as features.

### 3.4 Causal interventions (H-C)

We use four complementary intervention families on Qwen3-1.7B + layer-14 TopK SAE:

1. **Semantic-direction steering.** At layer 14, last position, we add `α` times the difference between the class direction (mean decoder direction of features grounded in the answer's class) and a random/other-class direction, sweeping `α ∈ {50, 200, 1000}`, and measure Δlogit, Δprob, and flip rate of the predicted answer.
2. **SAE feature ablation.** At the entity token position, encode the layer-14 residual with the SAE; select active features whose grounded class equals the target answer class (11–15 features on average) and compare against the same number of random active features and `FUNC` active features. Ablate by subtracting `act_f · W_dec[f]` from the residual and re-running the remaining forward pass.
3. **Cross-prompt activation patching.** Using 50 correct capital questions as recipients and the next question as donor (cyclically), we replace the recipient's hidden state at layer `L ∈ {0, 4, 8, 12, 14, 16, 20, 24, 27}` and position `last` or `prelast` with the donor's state, and measure flip-to-donor rate.
4. **SAE feature-subset patching.** At layer 14 `prelast`, instead of replacing the full residual we replace only a subset of features:
   `h' = h_A + Σ_{f∈S} (act_B[f] − act_A[f]) · W_dec[f]`,
   where `S` is one of: the union of active features, features grounded in the answer's semantic class, the same number of random active features, or `FUNC` features. We also build 35 **cross-class pairs** (recipient = capital questions with `noun.location` answers; donor answers = color/animal/number/state/time adjectives etc.) and add a **top-diff** subset (the 20 features with the largest activation difference) and donor-class subsets.

The key causal quantity is whether a class-aligned feature subset transfers the donor's answer at a rate significantly above random subsets and close to the full residual or active-union patching.

### 3.5 Contextual WSD and semantic-table completion

To improve label quality we: (a) compute multi-sense WordNet lexname distributions for every labeled token; (b) train a 2-layer MLP on Qwen3-1.7B layer-14 hidden states (60k tokens from en-50mb) to predict the 47-class lexname, split by token ID into train/validation; (c) use the classifier with confidence ≥ 0.5 to label OOV whole words appearing in the corpus; (d) also test few-shot LLM annotation with the local Qwen3-1.7B-Base on 60 WordNet words. The resulting v4 table is re-evaluated with the H-A grounding protocol.

### 3.6 Models, SAEs and data

- **Pythia-70M-deduped** with SAELens SAE `pythia-70m-deduped-res-sm` at layers 3 and 4 (standard ReLU SAE, d_in=512, d_sae=32768; measured mean L0 = 83.9 at layer 3). Using the non-deduplicated `pythia-70m` is a mismatch and produces dense activations (mean L0 = 10,736); we corrected this.
- **Qwen3-1.7B-Base** (28 layers, d=2048) with Qwen SAE `Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50`, layer 14 (TopK SAE, k=50, d_in=2048, d_sae=32768; mean L0 = 50).
- **Corpus:** FineWeb sample `en-50mb.txt`; 100,352 tokens for Pythia grounding, 50,176 tokens for Qwen3 grounding, 60,000 tokens for WSD training.
- **Hardware:** one RTX 4060 8 GB GPU; inference-only except the small WSD MLP.

---

## 4 Experimental Protocol and Decision Rules

The three hypotheses are pre-registered with explicit falsification conditions:

| Hypothesis | Claim | Falsified if |
|---|---|---|
| **H-A Grounding** | Grounded semantic classes name SAE features: activation concentrated on the class above chance | Enrichment ≈ shuffled control |
| **H-B Attribution** | Class-level attribution separates correct vs. wrong decisions | Correct and wrong class distributions are indistinguishable (AUC ≈ 0.5, JS ≈ 0) |
| **H-C Causality** | Swapping/patching semantic-class features changes the decision specifically | Class-aligned interventions are no stronger than random/other-class controls |

We also record negative results and stop flags as they arise (e.g., the weak Pythia-70M knowledge forced a model switch to Qwen3; the failed LLM annotation was discarded rather than added to v4).

---

## 5 Results

### 5.1 H-A: Semantic grounding of SAE features (supported)

![H-A grounding enrichment](figures/fig2_grounding.png)

*Figure 2: H-A grounding. Mean enrichment (left) and 90th-percentile enrichment (right) of SAE features on their dominant WordNet class, compared with shuffled-label controls. Pythia v3 uses 47 classes with FUNC; Qwen3 v3/v4 at layer 14. All ratios are actual/shuffled.*

| Model / layer (table) | Tokens | Mean L0 | Eligible features | Mean enrichment (actual / shuffled) | Ratio | p90 enrichment (actual / shuffled) |
|---|---:|---:|---:|---:|---:|---:|
| Pythia-70M L3 (v2, 46 classes) | 100,352 | 83.9 | 7,241 | 8.36 / 2.85 | 2.9× | 16.16 / 3.73 |
| Pythia-70M L3 (v3, 47 classes) | 100,352 | 83.9 | 7,276 | **8.95 / 1.15** | **7.8×** | 20.53 / 1.38 |
| Pythia-70M L4 (v3) | 100,352 | 67.6 | 8,770 | **7.29 / 1.15** | **6.3×** | 17.20 / 1.38 |
| Qwen3-1.7B L14 (v3) | 50,176 | 50.0 | 21,937 | **2.71 / 1.02** | **2.65×** | 4.62 / 1.27 |
| Qwen3-1.7B L14 (v4) | 50,176 | 50.0 | 21,974 | **2.78 / 0.99** | **2.84×** | 5.02 / 1.24 |

**Pythia-70M.** Grounding is strong at layers 3 and 4. Under v3 (whole-word + FUNC), mean enrichment is 8.95 vs. 1.15 shuffled at layer 3 (7.8×) and 7.29 vs. 1.15 at layer 4 (6.3×). The v2 table (without FUNC, 46 classes) gave 8.36 vs. 2.85 (2.9×); the difference in shuffled baseline reflects the changed class set and alignment table, so absolute numbers are not directly comparable across table versions, but both are far above chance. Inspected example features are readable and consistent with their assigned class: `f16870 → noun.motive` (top tokens `why, why, why, why, why`), `f7477 → verb.consumption` (`worn, undertaken, used, consumed, uses`), `f575 → noun.process` (`gardening, Gap, economy, investment`); a counterexample `f5292 → verb.emotion` activates on `short, shorter, longer, prolonged` and shows the coarse-sense limitation of WordNet lexnames.

**Qwen3-1.7B layer 14.** Mean enrichment is 2.71 vs. 1.02 shuffled (2.65×) with 21,937 eligible features out of 32,768. Top features are interpretable: `f17921 → adj.pert` (`Commercial, panoramic, municipal, financial, Federal`), `f17843 → noun.animal` (`ant, deer, Dog`), `f3930 → noun.feeling` (`love, Love`), `f14279 → verb.emotion` (`interested, Serious, stuck, prepared, intoxicated`). Grounding is weaker in ratio than on Pythia-70M (2.65× vs. 6–8×), consistent with a richer model and a larger tokenizer vocabulary where many tokens are subwords or rare; nevertheless it is clearly above the shuffled control. The v4 table (with contextual WSD, §5.4) slightly improves the ratio to 2.84× (2.78 vs. 0.99).

**Verdict: H-A supported on both models.** A static WordNet class table can ground SAE features well above chance, though enrichment is model- and layer-dependent and some features receive noisy classes.

### 5.2 H-B: Semantic-class attribution separates correct and wrong answers (supported with gradient attribution)

![H-B attribution](figures/fig3_attribution.png)

*Figure 3: H-B attribution on 91 factual cloze questions. (a) 5-fold CV AUC of class-level attribution for predicting whether the model's answer is correct; attention (AUC 0.588) is weak, attention rollout degenerates (0.480), gradient × embedding attribution reaches 0.7925. (b) Per-class share differences (correct minus wrong) for the top classes under gradient attribution: correct answers rely more on `noun.location` (+0.085), wrong answers more on `noun.substance` and `FUNC`.*

| Attribution method | n (correct / wrong) | JS divergence | 5-fold CV AUC |
|---|---:|---:|---:|
| Attention (all layers/heads avg) | 91 (65 / 26) | 0.0036 | 0.588 |
| Attention rollout | 91 | ≈0 (9.4×10⁻⁹) | 0.480 (degenerate: ~100% FUNC) |
| **Gradient × embedding (+ PROPER class)** | 91 (62 / 29) | **0.0197** | **0.7925** |

Attention aggregation barely separates the two groups, and attention rollout collapses almost entirely to `FUNC` (AUC 0.480, below chance). Gradient × embedding attribution, aggregated to semantic classes, separates correct and wrong decisions with AUC 0.7925 and JS 0.0197. The largest class-level differences are semantically meaningful: correct answers have a higher `noun.location` share (0.224 vs. 0.139, +0.085), while wrong answers have higher `noun.substance` (0.060 vs. 0.093) and `FUNC` (0.482 vs. 0.506). Since 71 of the 91 questions are capital questions whose answer class is `noun.location`, this aligns with the task structure: when the model answers correctly, gradient attribution places more weight on the location-class entity tokens.

**Initial Pythia-70M attempt (negative).** Before moving to Qwen3 we tested Pythia-70M: on the 16-question factual probe the model's top-1 was always `' the'` (the model lacks the factual knowledge), and on a next-token correctness proxy (400 en-50mb prefixes) attention-based class attribution gave AUC 0.541 (and class-distribution JS 0.018). We therefore switched to a knowledge-capable model (Qwen3-1.7B-Base).

**Verdict: H-B supported, but only with gradient attribution.** Class-level attribution carries information about correctness; raw attention does not.

### 5.3 H-C: Semantic classes are not the causal unit of the decision (not supported)

![H-C causal interventions](figures/fig4_causal.png)

*Figure 4: H-C causal interventions on Qwen3-1.7B + SAE layer 14. (a) Residual activation patching: patching the prelast (entity) position flips the answer at 88–98% for layers 0–16, while patching the last position only flips at layers 20 (64%) and 24 (98%). (b) SAE feature-subset patching at L14 prelast: replacing the union of active features flips 66% of answers, FUNC 12%, random 4%, and the target-class (`noun.location`) subset 0/50. (c) Cross-class pairs (n=35): residual 40%, all active 34%, top-diff 29%, recipient-class 6%, donor-class 0/18, random 0%.*

**Residual activation patching (n=50 capital questions).**

| Layer | prelast flip rate | last flip rate |
|---:|---:|---:|
| 0 | 0.94 | 0.00 |
| 4 | **0.98** | 0.00 |
| 8 | 0.96 | 0.00 |
| 12 | 0.92 | 0.00 |
| 14 | 0.92 | 0.00 |
| 16 | 0.88 | 0.00 |
| 20 | 0.00 | 0.64 |
| 24 | 0.00 | **0.98** |
| 27 | 0.00 | 0.00 |

This localises the causal flow cleanly: the answer information is present and swappable at the **entity token position (prelast)** from early layers through layer 16, and it becomes swappable at the **prediction position (last)** only at layers 20–24. Thus a layer/position causal account is well-defined—yet the SAE class-level features do not recover it.

**SAE feature-subset patching at L14 prelast (n=50).**

| Feature subset | Flip / total | Flip rate |
|---|---:|---:|
| All active features (union) | 33 / 50 | **0.66** |
| FUNC-grounded active features | 6 / 50 | 0.12 |
| Random active features (same count) | 2 / 50 | 0.04 |
| **Target class (`noun.location`) features** | **0 / 50** | **0.00** |

The union of active features transfers about two-thirds of the full residual effect, but the subset selected by semantic class transfers **none**. This is the central negative result of the paper: even though features grounded in `noun.location` are readable and enriched (H-A), and even though semantic-class attribution predicts correctness (H-B), the class-aligned features are not the causal vehicles of the answer.

**Cross-class patching (n=35 pairs, L14 prelast).** To rule out the possibility that class-aligned features only fail because all capital questions share the same class (`noun.location`), we pair capital questions with donors from different semantic answer classes (color, animal, quantity, state, time):

| Subset | Flip / total | Flip rate |
|---|---:|---:|
| Residual | 14 / 35 | 0.40 |
| All active features (union) | 12 / 35 | 0.34 |
| Top-diff (20 features with largest activation difference) | 10 / 35 | 0.29 |
| Recipient class (`noun.location`) features | 2 / 35 | 0.06 |
| Donor answer-class features | 0 / 18 | 0.00 |
| Random features | 0 / 35 | 0.00 |

The top-diff features are dominated by `FUNC` (284 feature-instances) and `noun.location` (224), not by the donor's answer class; no semantic-class subset transfers the answer. The conclusion holds across both same-class and cross-class pairs.

**Steering and feature ablation.**

| Intervention | n | Mean Δlogit | Mean Δprob | Flip rate |
|---|---:|---:|---:|---:|
| SAE ablation: class-aligned active features | 53 | 0.295 | 0.083 | 0.302 |
| SAE ablation: random active features | 53 | 0.337 | 0.055 | 0.283 |
| SAE ablation: FUNC active features | 53 | 0.573 | 0.089 | 0.396 |

Ablating class-aligned active features is statistically indistinguishable from ablating random active features (flip 30.2% vs. 28.3%; paired class > random fraction 0.453). Steering shows the same pattern: at `α=50` effects are tiny for all directions; at `α=200` the class direction flips every answer (flip 1.00, Δlogit 3.89) but so does an *other-class* direction (flip 0.80, Δlogit 3.52), while the random direction flips only 0.28; inspection shows the output collapses to a generic token (`'is'`) rather than switching to the target class's answer. At `α=1000` all directions collapse (flip 1.00). These are not class-specific causal effects.

**Verdict: H-C not supported.** Across four intervention families, semantic-class-aligned features fail to show a class-specific causal role. The answer is carried by the residual state (and by the full active-feature union), i.e., by distributed, mixed-class features rather than a single semantic class.

### 5.4 Semantic table completion (WSD and LLM annotation)

![WSD and semantic table completion](figures/fig6_wsd.png)

*Figure 6: Semantic-table completion. (a) Contextual WSD classifier accuracy on held-out tokens: Qwen3-1.7B layer-14 hidden states (top-1 0.523, top-5 0.794) far outperform Pythia-70M (0.301 / 0.583). (b) Polysemy in the WordNet table: 26,578 of 39,121 labeled tokens have multiple lexnames and 10,405 have a majority sense different from the first sense. (c) H-A grounding enrichment on Qwen3 L14 before (v3) and after (v4) completion.*

**Polysemy analysis.** Of 39,121 WordNet-labeled whole-word tokens, 26,578 have more than one lexname and 10,405 have a majority sense different from the first sense. First-sense labels therefore inject substantial noise into the semantic table—directly explaining counterexamples such as `short → verb.emotion`.

**Contextual WSD classifier.** A classifier trained on Qwen3-1.7B layer-14 hidden states predicts the 47-class lexname with held-out top-1 accuracy 0.523 and top-5 accuracy 0.794 (Pythia-70M hidden states: 0.301 / 0.583; a static embedding MLP on Pythia: 0.289 / 0.557; a Pythia layer-3 residual MLP: 0.301 / 0.583). Applied to OOV whole words in the corpus with confidence ≥ 0.5, it fills 88 words. The earlier classifier attempts added zero words because of the confidence threshold.

**LLM few-shot annotation (negative).** Few-shot prompting of the local Qwen3-1.7B-Base with 46 class choices on 60 validation words yielded only 20/60 parseable outputs and agreement 0.05 with WordNet; it was discarded and not added to v4. A stronger model or constrained decoding would be required.

**v4 table and H-A re-check.** The v4 table covers 39,886 tokens (WordNet 39,121 + FUNC 677 + contextual classifier 88). On Qwen3 layer 14, semantic tokens rise from 30,796 to 31,290, eligible features from 21,937 to 21,974, and mean enrichment from 2.71 vs. 1.02 (2.65×) to **2.78 vs. 0.99 (2.84×)**.

### 5.5 Case study: reading model internals on factual prompts

To make the analysis tangible, we extracted internal traces for five prompts from Qwen3-1.7B-Base with layer-14 SAE (Figure 5; full interactive visualization in the repository).

![Model internals case study](figures/fig5_internals.png)

*Figure 5: Model-internals case study (Qwen3-1.7B-Base, SAE layer 14). (a) Logit-lens probability of the correct answer token by layer for five prompts; the same "readout" phenomenon appears around layers 21–25 with different final confidence. (b) Layer-14 attention (mean head) for "The capital of France is": the last token `is` attends most to `The` (70%) and `France` (12%). (c) Top SAE features at token `France`: `f9505` and `f20520` are grounded as `noun.location` with enrichments 6× and 28×.*

| Prompt → answer | First top-1 layer | Peak prob (layer) | Final P(answer) | Final top-1 | L14 attention of last token |
|---|---:|---:|---:|---|---|
| The capital of France is → Paris | L22 | 99.8% (L23) | 33.4% | Paris | The 70%, France 12% |
| The capital of Japan is → Tokyo | L22 | 99.9% (L23) | 35.6% | Tokyo (L26 wavered to `____` 30%) | The 68%, Japan 12% |
| The opposite of hot is → cold | L21 | 99.7% (L23) | 59.3% | cold | The 55%, hot 19% |
| The chemical symbol for gold is → Au | L25 | 57.1% (L25) | 54.4% | Au (L26 dipped to 17%) | The 62%, gold 17% |
| The capital of Australia is → Canberra | L23 | 48.7% (L23) | 12.7% | low-confidence token; Canberra 13%, Sydney 13% | The 68%, Australia 11% |

The traces illustrate the paper's main distinction. The *representational* story is readable: answers appear abruptly in mid-to-late layers (L21–L25), attention heads focus on the entity token, and SAE features at the entity token are strongly `noun.location`-grounded. But the answer probability continues to be revised in the last layers (e.g., Australia's Canberra peaks at 48.7% then loses to competing candidates), and as our patching results show, the causal signal is carried by the residual stream and distributed active features rather than by the class-grounded subset alone.

---

## 6 Discussion

**What works and why.** The semantic class table succeeds as a *grounding coordinate system* (H-A): across two models and four model–layer combinations, SAE features are far more enriched on their assigned class than shuffled controls. It also succeeds as an *attribution summary* (H-B): aggregating gradient × embedding scores into semantic classes separates correct from wrong answers with AUC 0.79, and the direction of the effect is interpretable (`noun.location` matters more for correct capital answers). WordNet classes are useful precisely because they are coarse and shared across models; they give practitioners a compact, human-readable vocabulary for organizing thousands of features.

**Why causality fails.** A semantic class is a many-to-one label over features and tokens, not a mechanism. Two observations make the failure intuitive: (i) class-subset patching at layer 14 transfers 0/50 same-class answers even though the full active-feature union transfers 66%; (ii) residual patching shows the answer is exchangeable at the entity token from layer 0 and at the prediction token by layer 24, so the causal information is distributed across a trajectory of residual states rather than concentrated in any single class's features. The active features that matter are mixed: in cross-class top-diff subsets, `FUNC` and recipient-class features dominate, and class-aligned subsets transfer no signal. Steering additionally shows that large interventions collapse to generic attractor tokens rather than producing class-specific swaps—a common pitfall of naive representation steering.

**Implications for interpretability.** The gap between H-A/H-B and H-C cautions against claiming "decision explanation" from feature naming or attribution alone. A grounded feature name licenses statements such as "this direction responds to location-class tokens" and "location-class gradient mass is higher on correct answers", but not "this class caused the answer". Causal claims require intervention evidence at the right granularity—e.g., subset patching that explains a meaningful fraction of the full residual effect—and the right subset may cut across semantic classes.

**Semantic table quality.** The polysemy analysis shows that first-sense WordNet labels are noisy for roughly a quarter of the vocabulary (10,405/39,121 tokens have a different majority sense). A model-internal WSD classifier improves coverage and enrichment but does not fix the causal gap, because the gap is structural (class granularity vs. distributed mechanism), not merely label noise.

---

## 7 Limitations

1. **Model scale and single model family.** Results are on Pythia-70M and Qwen3-1.7B-Base; larger models and other architectures (including MoE models) may have different feature/class structure. We have not tested Mixture-of-Experts routing or per-expert SAEs (this is future work and requires larger GPU memory than our local 8 GB GPU).
2. **Single layer for Qwen3.** Grounding and interventions mostly use layer 14; layer 5 of Pythia (SAE weights truncated during download) was not re-run. Other layers may show different class-feature alignment.
3. **Coarse labels.** WordNet lexnames are coarse (47 classes) and first-sense; multi-sense soft labels were not propagated into H-A/H-B/H-C re-runs (only v4 label completion was evaluated).
4. **Benchmark size.** The factual QA set has 91 cloze questions of two templates; AUC and class differences have correspondingly wide error bars and reflect this template structure (e.g., 71 capital questions).
5. **Attribution and patching scope.** Gradient attribution is a local linear approximation; patching swaps hidden states or feature subsets at single positions/layers; results are aggregated flip rates, not complete circuits.
6. **LLM annotation failure.** Few-shot LLM labeling with Qwen3-1.7B-Base was unusable (parse rate 20/60, agreement 0.05); stronger models/structured decoding are needed.
7. **Single seed / no statistical resampling reported.** We report exact counts and cross-validated AUC where applicable; no multi-seed training was involved (inference-only).

---

## 8 Conclusion

A human-readable WordNet semantic class table can ground SAE features far above chance on both Pythia-70M and Qwen3-1.7B, and class-level gradient attribution can distinguish correct from wrong factual answers. But four families of causal interventions—semantic steering, SAE feature ablation, cross-prompt activation patching with SAE subset replacement, and cross-class pairs—all show that semantic-class-aligned features are not the causal carriers of the answer. **Readable semantic coordinates are a useful map of what features represent; they are not the territory of how decisions are computed.** Causal decision explanation needs interventions over mixed, cross-class feature sets and residual trajectories, not just labels.

---

## Appendix A: Reproducibility

### A.1 Repository layout

```
sae-decision-explanation/
├── paper/PAPER.md                 # this paper
├── paper/figures/                 # figures + make_figures.py
├── preprint/PAPER.pdf             # compiled PDF + make_pdf.py + arxiv_metadata.md
├── code/                          # all experiment scripts (Python)
├── results/artifacts/             # grounding, WSD, H-B, H-C JSON results
├── results/examples/              # five internal-visualization example traces
└── docs/
    ├── records/                   # EX01–EX06 experimental records
    └── visualizations/            # interactive HTML visualizations
```

### A.2 Key scripts

| Script | Purpose |
|---|---|
| `code/align_semantics*.py` | Build whole-word WordNet lexname alignment tables (Pythia / Qwen3 / +FUNC) |
| `code/ground_sae_v2.py`, `code/ground_qwen.py` | H-A grounding: top-K feature-class enrichment + shuffled control |
| `code/h_b_factual_qwen.py`, `code/h_b_factual_grad_qwen.py` | H-B attention / rollout / gradient attribution on 91 factual questions |
| `code/h_c_intervention_qwen.py`, `code/h_c_steer_qwen.py`, `code/h_c_ablate_active_qwen.py` | H-C steering and SAE feature ablation |
| `code/h_c_patching_qwen.py`, `code/h_c_patching_crossclass.py` | H-C cross-prompt residual and SAE subset patching |
| `code/wsd_qwen3.py` | Multi-sense analysis, contextual WSD classifier, LLM annotation, v4 table |
| `code/h_b_attribution.py`, `code/h_b_attribution_v2.py` | Initial Pythia-70M H-B experiments (negative result) |

### A.3 Environment

- Python environment: `F:/sae_venv` (Python 3.13), torch 2.9.1+cu128, transformers 5.23.0, sae-lens 6.57.1, nltk, numpy; figures/PDF built with system Python 3.11 + matplotlib 3.11.2 + fpdf2 2.9.0.
- Models: `EleutherAI/pythia-70m-deduped` + SAELens `pythia-70m-deduped-res-sm` (layers 3/4); `Qwen/Qwen3-1.7B-Base` + Qwen SAE `Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50` layer 14 (TopK k=50).
- Data: FineWeb sample `en-50mb.txt`; WordNet via NLTK.

### A.4 Implementation pitfalls (important for reproduction)

1. **Model–SAE match matters:** using non-deduplicated `pythia-70m` with the deduped SAE yields mean L0 = 10,736 (dense, wrong) vs. 83.9 when matched.
2. **Whole-word alignment only:** labeling single letters/subword fragments produces spurious feature-class associations.
3. **TopK SAE configuration:** Qwen3 SAEs are TopK with `k=50`; the config must set `k` at the top level (otherwise defaults to 100).
4. **Attention implementation:** Qwen3 attention extraction requires `attn_implementation="eager"`.
5. **Final hidden state normalization:** in transformers 5.x, Qwen3's last `hidden_states` element is already final-normed; applying `model.norm` again corrupts last-layer logit-lens readouts. The extractor checks against `out.logits` to decide automatically.
6. **Position alignment across prompts:** patching uses offsets from the end (`last`, `prelast`) because donor/recipient prompts can have different lengths.

### A.5 Data availability

Raw result JSON files are in `results/artifacts/` (grounding maps, WSD, attribution, intervention, patching, and example traces). Interactive internal-visualization examples are in `docs/visualizations/`. All numbers in tables are taken directly from these files.

---

## Appendix B: Full Result JSON Index

| File | Content |
|---|---|
| `grounding_v2_L3.json` | Pythia-70M L3 grounding, v2 table |
| `grounding_v3_L3.json`, `grounding_v3_L4.json` | Pythia-70M L3/L4 grounding, v3 table (47 classes) |
| `grounding_qwen3_L14.json`, `grounding_qwen3_v4_L14.json` | Qwen3-1.7B L14 grounding, v3/v4 tables |
| `grounding_qwen3_L14_map.json` | Per-feature dominant class, enrichment, eligibility |
| `wsd_qwen3.json`, `wsd_probe.json` | Polysemy analysis, WSD classifier, v4 counts |
| `h_b_factual_qwen.json` | Attention / rollout attribution on 91 factual questions |
| `h_b_factual_grad_qwen.json` | Gradient × embedding attribution on 91 factual questions |
| `h_c_intervention_qwen.json`, `h_c_steer_qwen.json` | Steering summary and class-direction interventions |
| `h_c_ablate_active_qwen.json` | SAE active-feature ablation (class vs. random vs. FUNC) |
| `h_c_patching_qwen.json` | Residual sweep and SAE subset patching (50 capital pairs) |
| `h_c_patching_crossclass.json` | Cross-class pairs and top-diff feature class distribution |
| `internals_examples/*.json` | Five example traces for internal visualization |

---

## Appendix C: Visualization Tooling

The model-internals visualization suite (interactive HTML + static SVG/PNG panels) renders four linked views for any prompt: layer-wise logit-lens evolution, attention heatmaps by layer/head, SAE top features with semantic class and enrichment, and causal patching curves. Each panel includes a "what this shows / how to read it / key takeaway in this example" explanation, and five real prompts are included as a guided gallery. This tooling was used to produce Figure 5 and the interactive examples in `docs/visualizations/`.
