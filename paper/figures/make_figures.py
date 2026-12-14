"""Generate paper figures from the recorded results (SVG + PNG)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).parent

plt.rcParams.update({
    "font.size": 11,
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


def save(fig, name):
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


# ---------------- Fig 1: architecture ----------------
def fig_arch():
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 58)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#f4f6f8", ec="#c2c8d0", fs=10, bold=False):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                           fc=fc, ec=ec, lw=1.2)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, fontweight="bold" if bold else "normal")

    def arrow(x1, y1, x2, y2, color="#666666"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=12, lw=1.3, color=color))

    # input token + factors
    box(2, 38, 14, 8, "token\n“walked”", fc="#eef3fb", ec=BLUE, fs=11, bold=True)
    factors = [
        ("root  walk\n(WordNet: noun.act)", 22, 48),
        ("morph  ed", 22, 38),
        ("surface  NONE", 22, 28),
        ("semantic  noun.act", 22, 18),
    ]
    for text, x, y in factors:
        box(x, y, 23, 7.5, text, fc="#ffffff", ec="#c2c8d0", fs=9.5)
        arrow(16.5, 42, x - 0.5, y + 3.75)

    # embeddings
    emb = ["E_R[r]", "E_M[m]", "E_S[s]", "E_C[c]"]
    colors = [BLUE, ORANGE, GREEN, PURPLE]
    for (_, _, y), label, c in zip(factors, emb, colors):
        box(50, y, 11, 7.5, label, fc="#ffffff", ec=c, fs=10.5, bold=True)
        arrow(45.5, y + 3.75, 49.6, y + 3.75, color=c)

    # combine
    box(65, 28, 12, 22, "⊕\nadd / Hadamard", fc="#f4f6f8", fs=10, bold=True)
    for (_, _, y), c in zip(factors, colors):
        arrow(61.4, y + 3.75, 64.7, 39, color=c)

    box(81, 33, 16, 12, "Transformer\n40.4M params", fc="#eef3fb", ec=BLUE, fs=10.5, bold=True)
    arrow(77.3, 39, 80.7, 39)
    box(81, 12, 16, 12, "logits(v)\nΣ W_k h[m_k]", fc="#ffffff", ec="#c2c8d0", fs=10)
    arrow(89, 32.7, 89, 24.4)

    ax.text(50, 5.5, "Tree-Factor: e(t) = E_R[r] + E_M[m] + E_S[s] + E_C[c]   |   "
                     "mul: e(t) = E_R ∘ (1+E_M) ∘ (1+E_S)",
            ha="center", fontsize=10.5, color="#444444")
    save(fig, "fig1_arch")


# ---------------- Fig 2: BPB ----------------
def fig_bpb():
    data = [
        ("BPE", 1.4081, GRAY),
        ("semantic_random", 1.4202, PURPLE),
        ("semantic", 1.4212, PURPLE),
        ("mul", 1.4320, ORANGE),
        ("tree", 1.4345, BLUE),
        ("random", 1.5109, RED),
        ("pq", 1.5754, RED),
    ]
    names = [d[0] for d in data]
    vals = [d[1] for d in data]
    colors = [d[2] for d in data]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    bars = ax.barh(range(len(data)), vals, color=colors, height=0.62)
    ax.set_yticks(range(len(data)))
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlim(1.38, 1.60)
    ax.set_xlabel("Validation bits-per-byte (lower is better)")
    ax.grid(axis="x", color="#e7e7e7", lw=0.8)
    ax.set_axisbelow(True)
    for i, (b, (_, v, _)) in enumerate(zip(bars, data)):
        delta = "" if names[i] == "BPE" else f"  ({v - 1.4081:+.4f})"
        ax.text(v + 0.002, i, f"{v:.4f}{delta}", va="center", fontsize=9.5)
    ax.axvline(1.4081, color=GRAY, ls="--", lw=1)
    save(fig, "fig2_bpb")


# ---------------- Fig 3: morph probe ----------------
def fig_morph():
    variants = ["BPE", "tree", "random", "pq"]
    morph = [4.7622, 4.8150, 5.0627, 5.1808]
    plain = [2.4635, 2.5114, 2.6350, 2.7422]
    x = range(len(variants))
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    w = 0.36
    b1 = ax.bar([i - w / 2 for i in x], morph, w, color=BLUE, label="rare morph tokens")
    b2 = ax.bar([i + w / 2 for i in x], plain, w, color=ORANGE, label="non-target tokens")
    ax.set_xticks(list(x))
    ax.set_xticklabels(variants)
    ax.set_ylabel("Token-level cross-entropy (nats, lower is better)")
    ax.set_ylim(0, 6.0)
    ax.legend(frameon=False)
    ax.grid(axis="y", color="#e7e7e7", lw=0.8)
    ax.set_axisbelow(True)
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.08,
                    f"{b.get_height():.3f}", ha="center", fontsize=8.5)
    save(fig, "fig3_morph")


# ---------------- Fig 4: swap-C and ablation ----------------
def fig_swap():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.0))

    # (a) swap-C
    labels = ["semantic", "semantic_random"]
    vals = [1.5514, 0.1651]
    bars = ax1.bar(labels, vals, color=[BLUE, GRAY], width=0.55)
    ax1.set_ylabel("Δ BPB after swapping C codes")
    ax1.set_title("(a) Swap-C intervention", fontsize=11)
    ax1.set_ylim(0, 1.9)
    ax1.grid(axis="y", color="#e7e7e7", lw=0.8)
    ax1.set_axisbelow(True)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.05, f"+{v:.3f}",
                 ha="center", fontsize=10, fontweight="bold")
    ax1.text(0.5, 1.72, "9.4× larger for grounded C", ha="center",
             fontsize=9.5, color="#444444")

    # (b) ablation
    tokens = ["R (root)", "C (semantic)", "M (morph)", "S (surface)"]
    vals = [5.404, 0.537, 0.414, 0.363]
    bars = ax2.barh(tokens, vals, color=[BLUE, PURPLE, ORANGE, GREEN], height=0.58)
    ax2.invert_yaxis()
    ax2.set_xlabel("Δ BPB after ablating codebook")
    ax2.set_title("(b) Codebook ablation (semantic model)", fontsize=11)
    ax2.set_xlim(0, 6.4)
    ax2.grid(axis="x", color="#e7e7e7", lw=0.8)
    ax2.set_axisbelow(True)
    for b, v in zip(bars, vals):
        ax2.text(v + 0.08, b.get_y() + b.get_height() / 2, f"+{v:.3f}",
                 va="center", fontsize=9.5)
    fig.tight_layout()
    save(fig, "fig4_swapc")


if __name__ == "__main__":
    fig_arch()
    fig_bpb()
    fig_morph()
    fig_swap()
    print("figures written to", OUT)
