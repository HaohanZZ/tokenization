"""Generate paper figures from the recorded results (SVG + PNG)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).parent
ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "results" / "artifacts"
EX = ROOT / "results" / "examples"

plt.rcParams.update({
    "font.size": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
})

BLUE = "#257de0"
ORANGE = "#f47230"
GREEN = "#00b894"
PURPLE = "#8e6cd6"
GRAY = "#8a8f98"
RED = "#dc3c3d"


def load(name):
    return json.loads((ART / name).read_text(encoding="utf-8"))


def save(fig, name):
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


# ---------------- Fig 1: method & verdicts ----------------
def fig_method():
    fig, ax = plt.subplots(figsize=(14.5, 5.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    ax.axis("off")

    def box(x, y, w, h, title, lines, ec, badge=None, badge_color=None):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.2",
                                    fc="#ffffff", ec=ec, lw=1.6))
        ax.add_patch(FancyBboxPatch((x, y + h - 8.5), w, 8.5,
                                    boxstyle="round,pad=0.5,rounding_size=1.2",
                                    fc=ec, ec=ec, lw=1.2, alpha=0.12))
        ax.text(x + w / 2, y + h - 4.3, title, ha="center", va="center",
                fontsize=10.2, fontweight="bold", color="#1b1b1b")
        for i, t in enumerate(lines):
            ax.text(x + 1.8, y + h - 12.8 - i * 5.4, t, ha="left", va="center", fontsize=8.2, color="#333333")
        if badge:
            ax.add_patch(FancyBboxPatch((x + w / 2 - 11.5, y + 1.8), 23, 4.4,
                                        boxstyle="round,pad=0.25,rounding_size=1.0",
                                        fc=badge_color, ec="none", alpha=0.92))
            ax.text(x + w / 2, y + 4.0, badge, ha="center", va="center",
                    fontsize=8.5, fontweight="bold", color="#ffffff")

    box(1, 6, 22.5, 39, "Semantic class table", [
        "WordNet lexname / whole word",
        "47 classes (+FUNC, NONE)",
        "v4: + contextual WSD",
        "39,886 tokens covered",
    ], GRAY)
    box(26, 6, 22.5, 39, "H-A: SAE grounding", [
        "feature -> dominant class",
        "enrichment vs. shuffled",
        "Pythia L3/L4: 7.8x / 6.3x",
        "Qwen3 L14: 2.65x (v4 2.84x)",
    ], BLUE, "SUPPORTED", GREEN)
    box(51, 6, 22.5, 39, "H-B: class attribution", [
        "attention / gradient",
        "aggregate tokens to classes",
        "AUC 0.79 grad vs 0.59 attn",
        "location +0.085 (correct)",
    ], ORANGE, "SUPPORTED (grad)", GREEN)
    box(76, 6, 22.5, 39, "H-C: causal test", [
        "steering / SAE ablation",
        "residual patching",
        "class-subset SAE patching",
        "class subset: 0/50 flip",
    ], PURPLE, "NOT SUPPORTED", RED)

    for x1, x2 in [(23.9, 25.7), (48.9, 50.7), (73.9, 75.7)]:
        ax.add_patch(FancyArrowPatch((x1, 25.5), (x2, 25.5), arrowstyle="-|>",
                                     mutation_scale=14, lw=1.8, color="#666666"))

    ax.text(50, 1.8, "Readable semantic coordinates ground SAE features and predict attribution, "
                     "but a single semantic class is not the causal unit of the decision.",
            ha="center", va="center", fontsize=9.2, style="italic", color="#555555")
    save(fig, "fig1_method")


# ---------------- Fig 2: H-A grounding ----------------
def fig_grounding():
    rows = [
        ("Pythia-70M L3 (v3)", load("grounding_v3_L3.json")),
        ("Pythia-70M L4 (v3)", load("grounding_v3_L4.json")),
        ("Qwen3-1.7B L14 (v3)", load("grounding_qwen3_L14.json")),
        ("Qwen3-1.7B L14 (v4)", load("grounding_qwen3_v4_L14.json")),
    ]
    names = [r[0] for r in rows]
    actual = [r[1]["enrichment_mean"] for r in rows]
    shuf = [r[1]["enrichment_shuffled_mean"] for r in rows]
    p90a = [r[1]["enrichment_p90"] for r in rows]
    p90s = [r[1]["enrichment_shuffled_p90"] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    x = range(len(rows))
    for ax, a, s, ttl in [(axes[0], actual, shuf, "Mean enrichment (actual vs. shuffled)"),
                          (axes[1], p90a, p90s, "90th-percentile enrichment")]:
        ax.bar([i - 0.19 for i in x], a, width=0.38, color=BLUE, label="grounded class table")
        ax.bar([i + 0.19 for i in x], s, width=0.38, color=GRAY, label="shuffled labels")
        for i, (av, sv) in enumerate(zip(a, s)):
            ax.text(i - 0.19, av + max(a) * 0.02, f"{av:.2f}", ha="center", va="bottom", fontsize=8.3)
            ax.text(i + 0.19, sv + max(a) * 0.02, f"{sv:.2f}", ha="center", va="bottom", fontsize=8.3)
            ax.text(i, max(av, sv) + max(a) * 0.14, f"{av / sv:.1f}x", ha="center", va="bottom",
                    fontsize=8.8, fontweight="bold", color="#1b1b1b")
        ax.set_xticks(list(x)); ax.set_xticklabels(names, rotation=18, ha="right", fontsize=8.5)
        ax.set_title(ttl, fontsize=10.5, pad=8)
        ax.set_ylabel("enrichment")
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8, loc="upper right")
    fig.suptitle("H-A: SAE features are enriched on their grounded semantic class (far above shuffled control)",
                 fontsize=11, y=1.02)
    fig.tight_layout()
    save(fig, "fig2_grounding")


# ---------------- Fig 3: H-B attribution ----------------
def fig_attribution():
    attn = load("h_b_factual_qwen.json")
    grad = load("h_b_factual_grad_qwen.json")
    methods = ["attention\n(layers/heads avg)", "attention\nrollout", "gradient x emb\n(+PROPER class)"]
    aucs = [attn["methods"]["attn"]["auc"], attn["methods"]["rollout"]["auc"], grad["auc"]]
    js = [attn["methods"]["attn"]["js"], attn["methods"]["rollout"]["js"], grad["js"]]
    colors = [GRAY, GRAY, ORANGE]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1, 1.15]})
    ax = axes[0]
    ax.bar(range(3), aucs, color=colors, width=0.58)
    ax.axhline(0.5, color="#555555", ls="--", lw=1, label="chance (AUC = 0.5)")
    for i, (a, j) in enumerate(zip(aucs, js)):
        ax.text(i, a + 0.02, f"AUC {a:.3f}\nJS {j:.4f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(range(3)); ax.set_xticklabels(methods, fontsize=8.5)
    ax.set_ylim(0, 1.0); ax.set_ylabel("5-fold CV AUC (correct vs. wrong)")
    ax.set_title("Semantic-class attribution predicts correctness", fontsize=10.5)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    diffs = grad["top_class_diff"][:6]
    labels = [d["class"] for d in diffs][::-1]
    vals = [d["diff"] for d in diffs][::-1]
    ax.barh(range(len(vals)), vals, color=[GREEN if v > 0 else RED for v in vals], height=0.6)
    ax.axvline(0, color="#555555", lw=0.8)
    for i, v in enumerate(vals):
        ax.text(v + (0.004 if v >= 0 else -0.004), i, f"{v:+.3f}",
                va="center", ha="left" if v >= 0 else "right", fontsize=8.5)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("class share: correct minus wrong")
    ax.set_title("Gradient attribution: class differences (correct - wrong)", fontsize=10.5)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    save(fig, "fig3_attribution")


# ---------------- Fig 4: H-C causal ----------------
def fig_causal():
    patch = load("h_c_patching_qwen.json")
    cross = load("h_c_patching_crossclass.json")

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))
    # (a) residual sweep
    ax = axes[0]
    layers = [0, 4, 8, 12, 14, 16, 20, 24, 27]
    for pos, col, marker in [("prelast", BLUE, "o"), ("last", ORANGE, "s")]:
        vals = [patch["sweep"][f"L{l}_{pos}"]["flip_rate"] for l in layers]
        ax.plot(layers, vals, marker=marker, color=col, lw=2, ms=5, label=pos)
    ax.axvline(14, color=GRAY, ls="--", lw=1, alpha=0.7)
    ax.text(14.5, 0.45, "SAE layer 14", fontsize=8, color="#555555")
    ax.set_xlabel("layer patched"); ax.set_ylabel("flip-to-donor rate")
    ax.set_ylim(-0.03, 1.05); ax.set_title("(a) Residual patching (n=50)", fontsize=10.5)
    ax.legend(fontsize=8, loc="center left"); ax.grid(alpha=0.25)

    # (b) SAE subset patching
    ax = axes[1]
    sub = patch["feature_subset_patching"]
    names = ["all active\n(union)", "FUNC\nclass", "random\nsubset", "target class\n(noun.location)"]
    keys = ["all", "func", "random", "class"]
    vals = [sub[k]["flip_rate"] for k in keys]
    cols = [BLUE, GRAY, GRAY, RED]
    ax.bar(range(4), vals, color=cols, width=0.6)
    for i, (v, k) in enumerate(zip(vals, keys)):
        ax.text(i, v + 0.02, f"{v*100:.0f}%\n({sub[k]['flip']}/{sub[k]['total']})",
                ha="center", va="bottom", fontsize=8.3)
    ax.set_xticks(range(4)); ax.set_xticklabels(names, fontsize=8.2)
    ax.set_ylim(0, 1.0); ax.set_ylabel("flip rate at L14 prelast")
    ax.set_title("(b) SAE feature-subset patching (n=50)", fontsize=10.5)
    ax.grid(axis="y", alpha=0.25)

    # (c) cross-class pairs
    ax = axes[2]
    fr = cross["flip_rates"]
    order = [("residual", "residual"), ("all_union", "all active"), ("top_diff", "top-diff"),
             ("rec_cls", "recipient\nclass"), ("donor_cls", "donor\nclass"), ("random", "random")]
    labels = [o[1] for o in order]
    vals = [fr[o[0]]["rate"] for o in order]
    cols = [BLUE, BLUE, PURPLE, RED, RED, GRAY]
    ax.bar(range(len(vals)), vals, color=cols, width=0.6)
    for i, (o, v) in enumerate(zip(order, vals)):
        r = fr[o[0]]
        ax.text(i, v + 0.015, f"{v*100:.0f}%\n({r['flip']}/{r['total']})", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(range(len(vals))); ax.set_xticklabels(labels, fontsize=8.2)
    ax.set_ylim(0, 0.55); ax.set_ylabel("flip-to-donor rate")
    ax.set_title("(c) Cross-class pairs, L14 prelast (n=35)", fontsize=10.5)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    save(fig, "fig4_causal")


# ---------------- Fig 5: internals case study ----------------
def fig_internals():
    names = ["01_france", "02_japan", "03_opposite", "04_gold", "05_australia"]
    labels = ["France -> Paris", "Japan -> Tokyo", "hot -> cold", "gold -> Au", "Australia -> Canberra"]
    colors = [BLUE, ORANGE, GREEN, PURPLE, RED]
    fig = plt.figure(figsize=(17.5, 5.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 0.95, 1.25], wspace=0.85)
    # (a) logit-lens curves
    ax = fig.add_subplot(gs[0, 0])
    for nm, lab, col in zip(names, labels, colors):
        d = json.loads((EX / f"{nm}.json").read_text(encoding="utf-8"))
        ap = d["layerwise"]["answer_prob"]
        ax.plot([x["layer"] for x in ap], [x["prob"] for x in ap], lw=2, color=col, label=lab)
    ax.set_xlabel("layer"); ax.set_ylabel("P(answer token)")
    ax.set_title("(a) Logit-lens answer probability by layer", fontsize=10.5)
    ax.set_ylim(-0.03, 1.04); ax.grid(alpha=0.25)
    ax.legend(fontsize=7.6, loc="upper left")
    # (b) attention heatmap for France L14
    d = json.loads((EX / "01_france.json").read_text(encoding="utf-8"))
    lo = next(x for x in d["attention"]["layers"] if x["layer"] == 14)
    import numpy as np
    mat = np.array(lo["mean_head"])
    toks = [t["text"].strip() for t in d["tokens"]]
    ax = fig.add_subplot(gs[0, 1])
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(toks))); ax.set_xticklabels(toks, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(toks))); ax.set_yticklabels(toks, fontsize=8)
    ax.set_xlabel("key"); ax.set_ylabel("query")
    ax.set_title("(b) Attention L14 (mean head), France prompt", fontsize=10.5)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    # (c) SAE features for France token
    ax = fig.add_subplot(gs[0, 2])
    pt = next(x for x in d["sae_features"]["per_token"] if x["tok"] == 3)
    top = pt["top"][:10]
    ylabels = [f"f{f['feature']} {f['class']} x{f['enrich']:.0f}" for f in top][::-1]
    vals = [f["act"] for f in top][::-1]
    ax.barh(range(len(vals)), vals, color=PURPLE, height=0.62)
    ax.set_yticks(range(len(vals))); ax.set_yticklabels(ylabels, fontsize=7.4)
    ax.set_xlabel("SAE activation (layer 14)")
    ax.set_title("(c) Top SAE features at token 'France'", fontsize=10.5)
    ax.grid(axis="x", alpha=0.25)
    save(fig, "fig5_internals")


# ---------------- Fig 6: semantic table completion ----------------
def fig_wsd():
    wsd = load("wsd_qwen3.json")
    probe = load("wsd_probe.json")
    g3 = load("grounding_qwen3_L14.json")
    g4 = load("grounding_qwen3_v4_L14.json")

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    # (a) WSD classifier accuracy
    ax = axes[0]
    x = [0, 1]
    top1 = [probe["heldout_top1"], wsd["wsd_clf"]["heldout_top1"]]
    top5 = [probe["heldout_top5"], wsd["wsd_clf"]["heldout_top5"]]
    ax.bar([i - 0.18 for i in x], top1, width=0.36, color=BLUE, label="top-1")
    ax.bar([i + 0.18 for i in x], top5, width=0.36, color=PURPLE, label="top-5")
    for i in x:
        ax.text(i - 0.18, top1[i] + 0.02, f"{top1[i]:.2f}", ha="center", fontsize=8.5)
        ax.text(i + 0.18, top5[i] + 0.02, f"{top5[i]:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(["Pythia-70M", "Qwen3-1.7B L14"], fontsize=8.5)
    ax.set_ylim(0, 1.0); ax.set_ylabel("held-out accuracy")
    ax.set_title("(a) Contextual WSD classifier", fontsize=10.5)
    ax.legend(fontsize=8, loc="lower right"); ax.grid(axis="y", alpha=0.25)

    # (b) multi-sense counts
    ax = axes[1]
    ms = wsd["multi_sense"]
    vals = [ms["wordnet_tokens"], ms["multi"], ms["majority_diff"]]
    labs = ["WordNet tokens", "multi-lexname", "majority != 1st"]
    ax.bar(range(3), vals, color=[GRAY, ORANGE, RED], width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v + max(vals) * 0.015, f"{v:,}", ha="center", va="bottom", fontsize=8.4)
    ax.set_xticks(range(3)); ax.set_xticklabels(labs, fontsize=8.2)
    ax.set_ylabel("count of token types")
    ax.set_title("(b) Polysemy in WordNet table", fontsize=10.5)
    ax.grid(axis="y", alpha=0.25)

    # (c) v3 vs v4 grounding
    ax = axes[2]
    vals = [g3["enrichment_mean"], g3["enrichment_shuffled_mean"],
            g4["enrichment_mean"], g4["enrichment_shuffled_mean"]]
    labs = ["v3\nactual", "v3\nshuffled", "v4\nactual", "v4\nshuffled"]
    cols = [BLUE, GRAY, ORANGE, GRAY]
    ax.bar(range(4), vals, color=cols, width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=8.4)
    ax.set_xticks(range(4)); ax.set_xticklabels(labs, fontsize=8.2)
    ax.set_ylim(0, 3.5); ax.set_ylabel("mean enrichment (Qwen3 L14)")
    ax.set_title("(c) Grounding before/after v4", fontsize=10.5)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save(fig, "fig6_wsd")


if __name__ == "__main__":
    fig_method()
    fig_grounding()
    fig_attribution()
    fig_causal()
    fig_internals()
    fig_wsd()
    print("figures written to", OUT)
