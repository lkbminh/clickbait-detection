"""
Figure: the three feature-fusion models in Transformer-diagram style.

    .venv/bin/python src/plot_fusion.py

Output: figures/fusion_models.pdf (for LaTeX) and .png (preview).
Matches src/models/mlp_fusion.py, cross_attention_fusion.py and tfidf_vit_fusion.py.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures"

# colours in the spirit of the classic Transformer diagram
INPUT = "white"
FROZEN = "#e2e8f0"      # encoders (grey)
NORM = "#f9f1b5"        # LayerNorm (yellow)
ATTN = "#fbd9b0"        # attention (orange)
LINEAR = "#cfe3f5"      # linear / feed-forward (blue)
ACT = "#d4ead0"         # activations (green)
OUTPUT = "#e9e3f5"      # sigmoid / softmax (purple)
BLOCK = "#f4f6f9"       # the repeated cross-attention block
EDGE, TEXT, SUB, ARROW = "#718096", "#1a202c", "#4a5568", "#4a5568"

H = 0.28                # default box height (inches)


def box(ax, x, y, w, title, sub=None, color=LINEAR, h=H, fs=6.4):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.035",
                                facecolor=color, edgecolor=EDGE, linewidth=0.6, zorder=3))
    if sub:
        ax.text(x, y + 0.055, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=TEXT, zorder=4)
        ax.text(x, y - 0.075, sub, ha="center", va="center", fontsize=fs - 1, color=SUB, zorder=4)
    else:
        ax.text(x, y, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=TEXT, zorder=4)


def arrow(ax, x0, y0, x1, y1, lw=0.7):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=2,
                arrowprops=dict(arrowstyle="-|>", color=ARROW, lw=lw, mutation_scale=6, shrinkA=0, shrinkB=0))


def line(ax, xs, ys):
    ax.plot(xs, ys, color=ARROW, lw=0.7, zorder=2, solid_joinstyle="miter")


def add_node(ax, x, y, r=0.075):
    ax.add_patch(Circle((x, y), r, facecolor="white", edgecolor=EDGE, linewidth=0.6, zorder=3))
    ax.text(x, y - 0.005, "+", ha="center", va="center", fontsize=7, color=TEXT, zorder=4)


def residual(ax, x, x_out, y_from, y_to, r=0.075):
    """Skip connection: branch off at y_from, run outside the column, join the add node at y_to."""
    line(ax, [x, x_out, x_out], [y_from, y_from, y_to])
    arrow(ax, x_out, y_to, x + (r if x_out > x else -r), y_to)


def label(ax, x, y, s, ha="center", fs=5.4, color=SUB):
    ax.text(x, y, s, ha=ha, va="center", fontsize=fs, color=color, zorder=4)


def title(ax, x, name, params):
    ax.text(x, 7.62, name, ha="center", va="center", fontsize=8, fontweight="bold", color=TEXT)
    ax.text(x, 7.43, params, ha="center", va="center", fontsize=6.3, color=SUB, style="italic")


def stack(ax, x, rows, w):
    """Boxes stacked bottom to top, joined by arrows. rows: (y, title, sub, colour)."""
    for (y, t, s, c) in rows:
        box(ax, x, y, w, t, s, c)
    for (y0, *_), (y1, *_) in zip(rows, rows[1:]):
        arrow(ax, x, y0 + H / 2, x, y1 - H / 2)


# ---------------------------------------------------------------- panels

def panel_mlp(ax):
    cx, xl, xr, w, ww = 0.95, 0.55, 1.35, 0.72, 1.6
    title(ax, cx, "(a) MLP fusion", "0.4M trained parameters")
    for x, name, enc, out in ((xl, "Title", "RoBERTa", "first token"), (xr, "Thumbnail", "ViT", "CLS")):
        box(ax, x, 2.55, w, name, color=INPUT)
        box(ax, x, 3.05, w, enc, "frozen", FROZEN)
        box(ax, x, 3.75, w, "LayerNorm", color=NORM, fs=6)
        arrow(ax, x, 2.55 + H / 2, x, 3.05 - H / 2)
        arrow(ax, x, 3.05 + H / 2, x, 3.75 - H / 2)
        label(ax, x + 0.04, 3.40, f"{out}, 768", ha="left", fs=5)
        arrow(ax, x, 3.75 + H / 2, cx + (x - cx) * 0.6, 4.35 - H / 2)
    stack(ax, cx, [(4.35, "Concat", "768 + 768 = 1,536", INPUT),
                   (4.95, "Linear", r"1,536 $\rightarrow$ 256", LINEAR),
                   (5.50, "GELU + Dropout", None, ACT),
                   (6.05, "Linear", r"256 $\rightarrow$ 1", LINEAR),
                   (6.60, "Sigmoid", None, OUTPUT)], ww)
    arrow(ax, cx, 6.60 + H / 2, cx, 6.95)
    label(ax, cx, 7.05, r"$p(\mathrm{clickbait})$", fs=7, color=TEXT)


def panel_cross(ax):
    cx, xt, xi, w = 3.25, 2.78, 3.72, 0.84
    title(ax, cx, "(b) Cross-attention fusion", "57M trained parameters")

    # inputs and frozen encoders
    for x, name, enc in ((xt, "Title", "RoBERTa"), (xi, "Thumbnail", "ViT")):
        box(ax, x, 2.55, w, name, color=INPUT)
        box(ax, x, 3.05, w, enc, "frozen", FROZEN)
        arrow(ax, x, 2.55 + H / 2, x, 3.05 - H / 2)
    label(ax, xt - 0.05, 3.36, r"$T$: up to 64 $\times$ 768", ha="right", fs=5)
    label(ax, xi + 0.05, 3.36, r"$I$: 577 $\times$ 768", ha="left", fs=5)

    # the repeated block
    y0, y1 = 3.50, 6.05
    ax.add_patch(FancyBboxPatch((2.20, y0), 2.10, y1 - y0, boxstyle="round,pad=0,rounding_size=0.06",
                                facecolor=BLOCK, edgecolor=EDGE, linewidth=0.6, zorder=1))
    ax.text(2.08, (y0 + y1) / 2, r"4$\times$", ha="center", va="center", fontsize=8, fontweight="bold", color=TEXT)

    y_ln1, y_att, y_add1, y_ln2, y_ffn, y_add2 = 3.90, 4.45, 4.90, 5.20, 5.57, 5.90
    for x, sub, out in ((xt, "text reads image", 2.32), (xi, "image reads text", 4.18)):
        arrow(ax, x, 3.05 + H / 2, x, y_ln1 - H / 2)
        box(ax, x, y_ln1, w, "LayerNorm", color=NORM, fs=6)
        box(ax, x, y_att, w, "Attention", sub, ATTN, h=0.34, fs=6)
        add_node(ax, x, y_add1)
        box(ax, x, y_ln2, w, "LayerNorm", color=NORM, fs=6)
        box(ax, x, y_ffn, w, "FFN", r"768 $\rightarrow$ 3,072 $\rightarrow$ 768", LINEAR, fs=6)
        add_node(ax, x, y_add2)
        arrow(ax, x, y_att + 0.17, x, y_add1 - 0.075)
        arrow(ax, x, y_add1 + 0.075, x, y_ln2 - H / 2)
        arrow(ax, x, y_ln2 + H / 2, x, y_ffn - H / 2)
        arrow(ax, x, y_ffn + H / 2, x, y_add2 - 0.075)
        residual(ax, x, out, 3.64, y_add1)                    # skip connection around the attention
        residual(ax, x, out, y_add1 + 0.12, y_add2)           # skip connection around the FFN

    # queries come from the own stream, keys and values from the other stream
    top_ln = y_ln1 + H / 2
    bottom_att = y_att - 0.17
    arrow(ax, xt - 0.2, top_ln, xt - 0.2, bottom_att)
    arrow(ax, xi + 0.2, top_ln, xi + 0.2, bottom_att)
    arrow(ax, xt + 0.12, top_ln, xi - 0.2, bottom_att)
    arrow(ax, xi - 0.12, top_ln, xt + 0.2, bottom_att)
    label(ax, xt - 0.27, (top_ln + bottom_att) / 2, "Q", ha="right", fs=5)
    label(ax, xi + 0.27, (top_ln + bottom_att) / 2, "Q", ha="left", fs=5)
    ax.text(cx, (top_ln + bottom_att) / 2, "K, V", ha="center", va="center", fontsize=5, color=SUB, zorder=5,
            bbox=dict(boxstyle="round,pad=0.15", facecolor=BLOCK, edgecolor="none"))

    # head
    box(ax, cx, 6.50, 1.95, "LayerNorm + MLP + Sigmoid, as in (a)", "first text token + image CLS", OUTPUT, h=0.32,
        fs=6)
    for x in (xt, xi):
        arrow(ax, x, y_add2 + 0.075, x, 6.50 - 0.16)
    arrow(ax, cx, 6.50 + 0.16, cx, 6.95)
    label(ax, cx, 7.05, r"$p(\mathrm{clickbait})$", fs=7, color=TEXT)


def panel_tfidf(ax):
    cx, xl, xr, w, ww = 5.55, 5.15, 5.95, 0.72, 1.6
    title(ax, cx, "(c) TF-IDF + ViT", "5.6M trained parameters")
    for x, name, enc, sub, color, out in ((xl, "Title", "TF-IDF", "fit on train", INPUT, "10,000"),
                                          (xr, "Thumbnail", "ViT", "frozen", FROZEN, "CLS, 768")):
        box(ax, x, 2.55, w, name, color=INPUT)
        box(ax, x, 3.05, w, enc, sub, color, fs=6.2)
        arrow(ax, x, 2.55 + H / 2, x, 3.05 - H / 2)
        outer = x < cx
        label(ax, x - 0.06 if outer else x + 0.06, 3.38, out, ha="right" if outer else "left", fs=5)
        arrow(ax, x, 3.05 + H / 2, cx + (x - cx) * 0.6, 3.75 - H / 2)
    stack(ax, cx, [(3.75, "Concat", "10,000 + 768 = 10,768", INPUT),
                   (4.28, "Linear", r"10,768 $\rightarrow$ 512", LINEAR),
                   (4.78, "GELU + Dropout", None, ACT),
                   (5.28, "Linear", r"512 $\rightarrow$ 128", LINEAR),
                   (5.78, "GELU + Dropout", None, ACT),
                   (6.25, "Linear", r"128 $\rightarrow$ 2", LINEAR),
                   (6.65, "Softmax", None, OUTPUT)], ww)
    arrow(ax, cx, 6.65 + H / 2, cx, 6.95)
    label(ax, cx, 7.05, r"$p(\mathrm{clickbait})$", fs=7, color=TEXT)


def main():
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm"})
    fig = plt.figure(figsize=(6.5, 5.5))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 6.5)
    ax.set_ylim(2.3, 7.8)
    ax.axis("off")

    panel_mlp(ax)
    panel_cross(ax)
    panel_tfidf(ax)
    for x in (1.92, 4.58):
        line(ax, [x, x], [2.4, 7.7])
        ax.lines[-1].set_color("#e2e8f0")

    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "fusion_models.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / "fusion_models.png", dpi=250, bbox_inches="tight", pad_inches=0.02)
    print(f"saved to {OUT}")


if __name__ == "__main__":
    main()
