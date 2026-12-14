"""
Figure: overview of the project pipeline, for the report.

    .venv/bin/python src/plot_pipeline.py

Output: figures/pipeline.pdf (for LaTeX) and .png (preview).
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures"

GREY, BLUE, ORANGE, PURPLE, GREEN = "#edf2f7", "#dbeafe", "#fde7cf", "#e9e3f5", "#dcf2e3"
EDGE, TEXT, ARROW = "#718096", "#1a202c", "#4a5568"

W, H = 0.86, 0.62          # box size (inches)
X = [0.45, 1.56, 2.67, 3.78, 4.89, 6.0]   # column centres
TOP, MID, BOT = 1.42, 1.0, 0.58           # row centres


def box(ax, x, y, title, lines, color, h=H):
    ax.add_patch(FancyBboxPatch((x - W / 2, y - h / 2), W, h, boxstyle="round,pad=0,rounding_size=0.05",
                                facecolor=color, edgecolor=EDGE, linewidth=0.6))
    step = 0.115
    top = y + step * len(lines) / 2
    ax.text(x, top, title, ha="center", va="center", fontsize=7.5, fontweight="bold", color=TEXT)
    for i, line in enumerate(lines, start=1):
        ax.text(x, top - i * step, line, ha="center", va="center", fontsize=6.5, color=TEXT)
    return (x, y, h)


def arrow(ax, start, end):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", color=ARROW, lw=0.7, mutation_scale=7,
                                shrinkA=0, shrinkB=0))


def right(b, dy=0.0):
    return (b[0] + W / 2, b[1] + dy)


def left(b, dy=0.0):
    return (b[0] - W / 2, b[1] + dy)


def main():
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm"})
    fig = plt.figure(figsize=(6.5, 1.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 6.5)
    ax.set_ylim(0.2, 1.8)
    ax.axis("off")

    data = box(ax, X[0], MID, "Dataset", ["YTClickbait21K", "21,238 videos"], GREY)
    clean = box(ax, X[1], MID, "Cleaning", ["English only", "no duplicates", "18,616 videos"], GREY)
    split = box(ax, X[2], MID, "Split", ["5 folds", "by channel"], GREY)
    text = box(ax, X[3], TOP, "Text models", ["title", "NB, LR, LSTM,", "RoBERTa"], BLUE, h=0.66)
    image = box(ax, X[3], BOT, "Image model", ["thumbnail", "ViT"], ORANGE)
    fusion = box(ax, X[4], MID, "Fusion", ["averaging, MLP,", "cross-attention"], PURPLE,
                 h=0.66)
    evaluation = box(ax, X[5], TOP, "Evaluation", ["F1 on unseen", "channels"], GREEN)
    demo = box(ax, X[5], BOT, "Demo", ["YouTube link", r"$\rightarrow$ clickbait?"], GREEN)

    arrow(ax, right(data), left(clean))
    arrow(ax, right(clean), left(split))
    arrow(ax, right(split, 0.08), left(text))
    arrow(ax, right(split, -0.08), left(image))
    arrow(ax, right(text), left(fusion, 0.08))
    arrow(ax, right(image), left(fusion, -0.08))
    arrow(ax, right(fusion, 0.08), left(evaluation))
    arrow(ax, right(fusion, -0.08), left(demo))

    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "pipeline.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / "pipeline.png", dpi=250, bbox_inches="tight", pad_inches=0.02)
    print(f"saved to {OUT}")


if __name__ == "__main__":
    main()
