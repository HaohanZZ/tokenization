"""Generate figures for the Experiment 3 paper (SVG + PNG)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

OUT = Path(__file__).parent
ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "results" / "artifacts"
EXP2_ART = ROOT.parent / "sae-decision-explanation" / "results" / "artifacts"

plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200})
BLUE, ORANGE, GREEN, PURPLE, GRAY, RED = "#257de0", "#f47230", "#00b894", "#8e6cd6", "#8a8f98", "#dc3c3d"


def load(name):
    return json.loads((ART / name).read_text(encoding="utf-8"))


def save(fig, name):
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


# ---------------- Fig 1: overview ----------------
def fig_overview():
    fig, ax = plt.subplots(figsize=(15, 8.4))
    ax.set_xlim(0, 100); ax.set_ylim(0, 66); ax.axis("off")

    def box(x, y, w, h, title, lines, ec, verdict, vcol):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.2",
                                    fc="#ffffff", ec=ec, lw=1.6))
        ax.add_patch(FancyBboxPatch((x, y + h - 8.2), w, 8.2,
                                    boxstyle="round,pad=0.5,rounding_size=1.2", fc=ec, ec=ec, alpha=0.12, lw=1.2))
        ax.text(x + w / 2, y + h - 4.1, title, ha="center", va="center", fontsize=9.6, fontweight="bold")
        for i, t in enumerate(lines):
            ax.text(x + 1.4, y + h - 12.0 - i * 4.8, t, ha="left", va="center", fontsize=8.0, color="#333333")
        ax.text(x + 1.4, y + 3.2, verdict, ha="left", va="center", fontsize=8.1, fontweight="bold", color=vcol)

    box(1, 35, 22.5, 28, "EX01 · SAE error decomposition", [
        "full 92 / SAE 66 / err 0 / recon 78%",
        "error alone is not a carrier (0/50)",
        "eA interference +12pp; eB +14pp",
    ], BLUE, "Verdict: error interacts with SAE part", "#c77700")
    box(26, 35, 22.5, 28, "EX02 · data-driven subsets", [
        "grad_abs top-10 46 / 20 62 / 50 72%",
        "greedy@10 56% vs all_union 66%",
        "selected: loc 41%, FUNC 37%, person 13%",
    ], BLUE, "Verdict: moderate sparsity, cross-class", GREEN)
    box(51, 35, 22.5, 28, "EX03 · layers L7/L14/L21", [
        "grounding 2.86x / 2.65x / 2.57x",
        "H-B AUC .95 / .96 / .87 (emb .79)",
        "class subset <=2.3% at all layers",
    ], BLUE, "Verdict: robust across layers", GREEN)
    box(76, 35, 22.5, 28, "EX04 · v4 semantic table", [
        "grounding 2.81x (v3 2.65x)",
        "2.0% of features change class",
        "H-B same; H-C class 2.3% ~ 0",
    ], BLUE, "Verdict: robust to label table", GREEN)

    box(1, 2, 30, 28, "EX05 · OLMoE MoE extension", [
        "router NMI .09-.228 vs .013; peak L10",
        "FUNC expert purity 99.8%; acc 47% vs 40%",
        "global SAE 5.78x; expert in 4.0-1.9x; out 2.0-1.0x",
    ], PURPLE, "Verdict: H4-1 supported; H4-2 partial", GREEN)
    box(34, 2, 30, 28, "EX06 · MoE causal + fidelity", [
        "residual patch L4/L8 prelast 90-94%",
        "L8 SAE all_union 1.5%; err part 93%",
        "SAE fidelity too low for H4-3",
    ], PURPLE, "Verdict: inconclusive (fidelity-limited)", "#c77700")
    box(67, 2, 31.5, 28, "DeepSeek-V2-Lite analysis", [
        "16B total / 2.4B active; 27 layers",
        "64 routed + 2 shared experts; top-6",
        "fine-grained experts + shared isolation; MLA",
    ], GRAY, "Architecture analysis (no GPU run this round)", GRAY)

    for x1, x2 in [(23.9, 25.6), (48.9, 50.6), (73.9, 75.6)]:
        ax.add_patch(FancyArrowPatch((x1, 49), (x2, 49), arrowstyle="-|>", mutation_scale=12, lw=1.6, color="#666666"))
    ax.text(50, 65.0, "Experiment 3: causal localization beyond semantic classes — summary of experiments EX01–EX06 and DeepSeekMoE analysis",
            ha="center", va="center", fontsize=11.5, fontweight="bold")
    save(fig, "fig1_overview")


# ---------------- Fig 2: EX01 + EX02 ----------------
def fig_dense_localization():
    D1 = load("h3_sae_decomposition.json")
    D2 = load("h3_feature_selection.json")
    dec = D1["methods"]; cond = D2["conditions"]
    KS = [1, 2, 3, 5, 10, 20, 50]
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6))

    ax = axes[0, 0]
    items = [("full\nresidual", dec["full_residual"]["flip_rate"], BLUE),
             ("SAE part\n(all_union)", dec["sae_part"]["flip_rate"], GREEN),
             ("donor\nrecon", dec["donor_recon"]["flip_rate"], PURPLE),
             ("err part\n(de)", dec["err_part"]["flip_rate"], RED),
             ("random\ndir", dec["random_dir"]["flip_rate"], GRAY),
             ("rec\nrecon", dec["rec_recon"]["flip_rate"], "#c2c2c2")]
    ax.bar(range(len(items)), [v for _, v, _ in items], color=[c for _, _, c in items], width=0.62)
    for i, (_, v, _) in enumerate(items):
        ax.text(i, v + 0.025, f"{v*100:.0f}%", ha="center", fontsize=8.5)
    ax.set_xticks(range(len(items))); ax.set_xticklabels([n for n, _, _ in items], fontsize=7.8)
    ax.set_ylim(0, 1.08); ax.set_ylabel("flip-to-donor"); ax.grid(axis="y", alpha=0.25)
    ax.set_title("(a) Residual difference decomposed: full vs SAE vs error (n=50)", fontsize=10)

    ax = axes[0, 1]
    ax.set_xscale("log")
    for name, col, ls in [("grad_signed", BLUE, "-"), ("grad_abs", GREEN, "-"), ("delta_abs", PURPLE, "--"), ("random", GRAY, "--")]:
        ax.plot(KS, [cond[f"{name}@k={k}"]["flip_rate"] for k in KS], marker="o", ms=4, lw=1.8, color=col, ls=ls, label=name)
    ax.axhline(cond["all_union"]["flip_rate"], color=ORANGE, ls="--", lw=1.3)
    ax.text(1.05, cond["all_union"]["flip_rate"] + 0.025, "all_union 66%", fontsize=7.8, color="#c85a1e")
    ax.scatter([20], [cond["class_donor"]["flip_rate"]], color=RED, s=30, zorder=5)
    ax.text(20, cond["class_donor"]["flip_rate"] + 0.07, "class subset 2.5%", fontsize=7.5, color=RED, ha="center")
    ax.set_xticks(KS); ax.set_xticklabels([str(k) for k in KS], fontsize=8)
    ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("top-k features patched (log)"); ax.set_ylabel("flip-to-donor")
    ax.set_ylim(-0.03, 1.02); ax.grid(alpha=0.25); ax.legend(fontsize=7.5, loc="upper left")
    ax.set_title("(b) Data-driven top-k feature subsets (n=50 pairs)", fontsize=10)

    ax = axes[1, 0]
    gv = [s["flip_rate"] for s in D2["greedy_steps"]]
    steps = list(range(1, len(gv) + 1))
    ax.plot(steps, gv, marker="o", color=ORANGE, lw=2, label="greedy")
    ax.axhline(cond["all_union"]["flip_rate"], color=ORANGE, ls="--", lw=1.1)
    ax.text(1.05, cond["all_union"]["flip_rate"] + 0.025, "all_union 66%", fontsize=7.8, color="#c85a1e")
    ax.scatter([10], [cond["grad_abs@k=10"]["flip_rate"]], color=GREEN, s=30, zorder=5)
    ax.scatter([10], [cond["grad_signed@k=10"]["flip_rate"]], color=BLUE, s=30, zorder=5)
    ax.text(9.8, cond["grad_abs@k=10"]["flip_rate"] + 0.06, "static top-10\n40-46%", fontsize=7.5, ha="right")
    ax.set_xticks(steps); ax.set_xlabel("greedy step (features selected)"); ax.set_ylabel("flip-to-donor")
    ax.set_ylim(-0.03, 1.02); ax.grid(alpha=0.25); ax.legend(fontsize=7.5, loc="upper left")
    ax.set_title("(c) Greedy forward selection (M=6, K=10)", fontsize=10)

    ax = axes[1, 1]
    cls = D2["greedy_selected_class_distribution"]
    top = list(cls.items())[:6]
    labels = [k for k, _ in top][::-1]; vals = [v for _, v in top][::-1]
    cols = [BLUE if k == "noun.location" else ORANGE if k == "FUNC" else PURPLE if k == "noun.person" else GRAY for k in labels]
    ax.barh(range(len(vals)), vals, color=cols, height=0.6)
    for i, v in enumerate(vals):
        ax.text(v + 4, i, f"{v} ({v/5:.1f}%)", va="center", fontsize=8)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlim(0, max(vals) * 1.32); ax.set_xlabel("greedy selections (50 pairs x 10 steps = 500)")
    ax.grid(axis="x", alpha=0.25)
    ax.set_title("(d) Semantic classes of greedy-selected features", fontsize=10)
    fig.tight_layout()
    save(fig, "fig2_dense_localization")


# ---------------- Fig 3: EX03 + EX04 ----------------
def fig_multilayer():
    G = {L: load(f"grounding_qwen3_L{L}.json") for L in (7, 14, 21)}
    G4 = load("grounding_qwen3_v4_L14.json")
    AT = load("h3_layer_attribution_v3.json")["stages"]
    PT = load("h3_layer_patching.json")["results"]
    PT4 = load("h3_layer_patching_v4.json")["results"]
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.8))

    ax = axes[0, 0]
    labels = ["L7", "L14", "L21", "L14 (v4)"]
    actual = [G[7]["enrichment_mean"], G[14]["enrichment_mean"], G[21]["enrichment_mean"], G4["enrichment_mean"]]
    shuf = [G[7]["enrichment_shuffled_mean"], G[14]["enrichment_shuffled_mean"], G[21]["enrichment_shuffled_mean"], G4["enrichment_shuffled_mean"]]
    x = range(4)
    ax.bar([i - 0.19 for i in x], actual, width=0.38, color=BLUE, label="grounded")
    ax.bar([i + 0.19 for i in x], shuf, width=0.38, color=GRAY, label="shuffled")
    for i, (a, s) in enumerate(zip(actual, shuf)):
        ax.text(i, max(a, s) + 0.12, f"{a/s:.2f}x", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(list(x)); ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 3.8); ax.set_ylabel("mean enrichment"); ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.5, loc="upper right")
    ax.set_title("(a) H-A grounding across layers and v4 table", fontsize=10)

    ax = axes[0, 1]
    names = ["emb", "L7", "L14", "L21"]
    aucs = [AT["emb"]["auc"], AT["L7"]["auc"], AT["L14"]["auc"], AT["L21"]["auc"]]
    ax.bar(range(4), aucs, color=[GRAY, BLUE, GREEN, PURPLE], width=0.58)
    ax.axhline(0.5, color="#555555", ls="--", lw=1)
    for i, v in enumerate(aucs):
        ax.text(i, v + 0.025, f"{v:.3f}", ha="center", fontsize=8.5)
    ax.set_xticks(range(4)); ax.set_xticklabels(names, fontsize=8.8)
    ax.set_ylim(0, 1.08); ax.set_ylabel("5-fold CV AUC (correct vs wrong)")
    ax.grid(axis="y", alpha=0.25); ax.set_title("(b) H-B gradient attribution by layer (91 factual Qs)", fontsize=10)

    ax = axes[1, 0]
    keys = ["L7_prelast", "L14_prelast", "L21_last"]
    labs = ["L7 prelast", "L14 prelast", "L21 last"]
    conds = [("residual", BLUE), ("all_union", GREEN), ("class_donor", RED), ("func", ORANGE)]
    bw = 0.19
    for j, (cname, col) in enumerate(conds):
        vals = [PT[k][cname]["flip_rate"] for k in keys]
        xs = [i + (j - 1.5) * bw for i in range(3)]
        ax.bar(xs, vals, width=bw * 0.9, color=col, label=cname)
    ax.set_xticks(range(3)); ax.set_xticklabels(labs, fontsize=8.6)
    ax.set_ylim(0, 1.1); ax.set_ylabel("flip-to-donor"); ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.0, ncol=2, loc="upper right")
    ax.set_title("(c) H-C patching: class subset ~0 at all layers/positions", fontsize=10)

    ax = axes[1, 1]
    v_labs = ["v3 actual", "v3 shuf", "v4 actual", "v4 shuf"]
    v_vals = [G[14]["enrichment_mean"], G[14]["enrichment_shuffled_mean"], G4["enrichment_mean"], G4["enrichment_shuffled_mean"]]
    ax.bar(range(4), v_vals, color=[BLUE, GRAY, ORANGE, GRAY], width=0.58)
    for i, v in enumerate(v_vals):
        ax.text(i, v + 0.08, f"{v:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(range(4)); ax.set_xticklabels(v_labs, fontsize=8.2)
    ax.set_ylim(0, 3.5); ax.set_ylabel("mean enrichment (L14)")
    ax.grid(axis="y", alpha=0.25)
    ax.text(2.5, 3.1, f"2.0% features change class\nH-C class: 0/44 -> 1/44", ha="center", fontsize=8, color="#444444")
    ax.set_title("(d) v4 semantic table recheck (EX04)", fontsize=10)
    fig.tight_layout()
    save(fig, "fig3_multilayer")


# ---------------- Fig 4: MoE OLMoE ----------------
def fig_moe():
    R = load("moe_router_analysis.json")
    G = load("moe_sae_grounding.json")
    C = load("moe_causal_patching.json")
    D = load("moe_decomp_diagnostic.json")
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.8))

    ax = axes[0, 0]
    layers = list(range(1, 16))  # MoE layers 1..15? router analysis has all layers incl dense? analysis read all gate hooks only >=1; NMI for layer 0 likely absent? check
    # Router json stored layers 0..15? Our script registered hooks for L in first_dense..n_layers => keys 1..15; adjust
    avail = sorted(int(k) for k in R["layers"].keys())
    nmi = [R["layers"][str(L)]["nmi"] for L in avail]
    nsh = [R["layers"][str(L)]["nmi_shuffled"] for L in avail]
    ax.plot(avail, nmi, marker="o", ms=4, color=BLUE, lw=1.8, label="NMI(class, top-1 expert)")
    ax.plot(avail, nsh, marker=".", color=GRAY, lw=1.2, ls="--", label="shuffled")
    ax.set_xlabel("layer"); ax.set_ylabel("NMI"); ax.set_ylim(0, 0.27); ax.grid(alpha=0.25); ax.legend(fontsize=7.5)
    ax.set_title("(a) OLMoE router semantic specialization (NMI by layer)", fontsize=10)

    ax = axes[0, 1]
    exids = [5, 18, 11, 15]
    labels = ["global residual"] + [f"ex{e} in" for e in exids] + [f"ex{e} out" for e in exids]
    vals = [G["global"]["ratio"]] + [G["experts_in"][str(e)]["ratio"] for e in exids] + [G["experts"][str(e)]["ratio"] for e in exids]
    cols = [BLUE] + [GREEN] * 4 + [ORANGE] * 4
    y = list(range(len(vals)))[::-1]
    ax.barh(y, vals, color=cols, height=0.62)
    for yi, v in zip(y, vals):
        ax.text(v + 0.08, yi, f"{v:.2f}x", va="center", fontsize=7.5)
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=7.6)
    ax.set_xlim(0, 6.7); ax.set_xlabel("enrichment ratio (actual/shuffled)"); ax.grid(axis="x", alpha=0.25)
    ax.set_title("(b) SAE semantic grounding: global vs per-expert (L8)", fontsize=10)

    ax = axes[1, 0]
    keys = ["L4_prelast", "L8_prelast", "L12_prelast", "L12_last"]
    labs = ["L4 prelast", "L8 prelast", "L12 prelast", "L12 last"]
    rv = [C["residual_sweep"][k]["flip_rate"] for k in keys]
    ax.bar(range(4), rv, color=[BLUE, BLUE, BLUE, PURPLE], width=0.58)
    for i, v in enumerate(rv):
        ax.text(i, v + 0.025, f"{v:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(range(4)); ax.set_xticklabels(labs, fontsize=8.5)
    ax.set_ylim(0, 1.08); ax.set_ylabel("flip-to-donor"); ax.grid(axis="y", alpha=0.25)
    ax.set_title("(c) OLMoE residual patching layer/position sweep (n=68 pairs)", fontsize=10)

    ax = axes[1, 1]
    pre = C["sae_subset_patching"]["L8_prelast"]
    dlabs = ["residual", "err_part", "donor_recon", "sae_part", "all_union", "class"]
    dvals = [C["residual_sweep"]["L8_prelast"]["flip_rate"], D["methods"]["err_part"]["rate"],
             D["methods"]["donor_recon"]["rate"], D["methods"]["sae_part"]["rate"],
             pre["all_union"]["flip_rate"], pre["class_donor"]["flip_rate"]]
    ax.bar(range(6), dvals, color=[BLUE, RED, PURPLE, GREEN, GREEN, RED], width=0.6)
    for i, v in enumerate(dvals):
        ax.text(i, v + 0.025, f"{v*100:.0f}%", ha="center", fontsize=7.8)
    ax.set_xticks(range(6)); ax.set_xticklabels(dlabs, fontsize=7.8)
    ax.set_ylim(0, 1.08); ax.set_ylabel("flip-to-donor"); ax.grid(axis="y", alpha=0.25)
    ax.text(3.5, 0.62, "diagnostic (n=14)\n||dh_sae||/||dh||=0.44\ncos(dh_sae,dh)=0.36", ha="center", fontsize=7.6, color="#444444")
    ax.set_title("(d) SAE subset patching + fidelity diagnostic", fontsize=10)
    fig.tight_layout()
    save(fig, "fig4_moe")


# ---------------- Fig 5: cross-model causal localization ----------------
def fig_localization():
    Q = json.loads((EXP2_ART / "h_c_patching_qwen.json").read_text(encoding="utf-8"))
    C = load("moe_causal_patching.json")
    fig, ax = plt.subplots(figsize=(8.8, 4.2))
    layers = [0, 4, 8, 12, 14, 16, 20, 24, 27]
    for pos, col, mk in [("prelast", BLUE, "o"), ("last", ORANGE, "s")]:
        vals = [Q["sweep"][f"L{l}_{pos}"]["flip_rate"] for l in layers]
        ax.plot(layers, vals, marker=mk, color=col, lw=2, ms=5, label=f"Qwen3 {pos}")
    # overlay OLMoE points
    for k, col, mk in [("L4_prelast", GREEN, "^"), ("L8_prelast", GREEN, "^"), ("L12_prelast", GREEN, "^"), ("L12_last", GREEN, "v")]:
        L = int(k.split("_")[0][1:]); v = C["residual_sweep"][k]["flip_rate"]
        ax.scatter([L], [v], color=GREEN, marker=mk, s=45, zorder=5)
    ax.scatter([], [], color=GREEN, marker="^", label="OLMoE prelast")
    ax.scatter([], [], color=GREEN, marker="v", label="OLMoE last")
    ax.set_xlabel("layer patched (layer index; Qwen3 28 layers, OLMoE 16 layers)")
    ax.set_ylabel("flip-to-donor rate"); ax.set_ylim(-0.03, 1.05)
    ax.grid(alpha=0.25); ax.legend(fontsize=8, loc="center left")
    ax.set_title("Residual activation patching localization: entity position early, prediction position late", fontsize=10.5)
    fig.tight_layout()
    save(fig, "fig5_localization")


# ---------------- Fig 6: DeepSeek-V2-Lite architecture ----------------
def fig_deepseek():
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.45, 1.0]})
    ax = axes[0]
    ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 62)

    def box(x, y, w, h, txt, fc, ec="#444444", fs=8.4, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.0", fc=fc, ec=ec, lw=1.3))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")

    box(1, 47, 21, 12, "Token + MLA\nattention (27 layers)", "#eef3fb", BLUE)
    box(27, 47, 24, 12, "Layer 0: dense MLP\n(intermediate 10944)", "#f4f4f4", GRAY)
    box(56, 47, 21, 12, "Layers 1-26\nMoE block x26", "#eaf7f3", GREEN, bold=True)
    box(55, 27, 23, 11, "Router: softmax\ntop-6 of 64 experts", "#fff4ea", ORANGE)
    box(27, 4, 24, 14, "64 routed experts\nintermediate 1408\n(6 selected per token)", "#ffffff", ORANGE)
    box(55, 4, 23, 14, "2 shared experts\n(always active)\nintermediate 2816", "#f3effb", PURPLE)
    box(81, 4, 18, 14, "8 active experts\n6 routed\n+ 2 shared", "#fff4ea", "#444444")
    box(81, 30, 18, 17, "Residual +\noutput\n15.7B total\n2.4B active", "#eef3fb", BLUE, bold=False)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11, lw=1.3, color="#555555"))

    arrow(22.3, 53, 26.7, 53)
    arrow(51.3, 53, 55.7, 53)
    arrow(66.5, 46.7, 66.5, 38.5)
    arrow(55.0, 31, 45.0, 18.5)
    arrow(66.5, 26.8, 66.5, 18.5)
    arrow(78.3, 11, 80.7, 11)
    arrow(90.0, 18.3, 90.0, 29.7)
    ax.text(50, 0.5, "DeepSeekMoE: fine-grained expert segmentation (64 x 1408) + shared expert isolation (2 always-on)",
            ha="center", fontsize=8.6, style="italic", color="#555555")

    ax = axes[1]
    vals = [15.7, 2.4]
    ax.bar([0, 1], vals, color=[BLUE, ORANGE], width=0.5)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.35, f"{v:.1f}B", ha="center", fontsize=10, fontweight="bold")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Total params", "Active / token"], fontsize=9)
    ax.set_ylim(0, 20); ax.set_ylabel("parameters (billions)"); ax.grid(axis="y", alpha=0.25)
    ax.text(1.0, 11.0, "Routed experts: 64 x 8.65M/layer\nShared experts: 2 x 2816-dim\nMoE layers: 26 (layer 0 dense)\nTop-6 routed + 2 shared active",
            ha="center", va="center", fontsize=8.2, color="#333333",
            bbox=dict(boxstyle="round,pad=0.4", fc="#f4f4f4", ec="#cccccc"))
    ax.set_title("DeepSeek-V2-Lite parameter budget (from config)", fontsize=10.5)
    fig.tight_layout()
    save(fig, "fig6_deepseek")


if __name__ == "__main__":
    fig_overview()
    fig_dense_localization()
    fig_multilayer()
    fig_moe()
    fig_localization()
    fig_deepseek()
    print("figures written")
