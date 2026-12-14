"""
Figure: clickbait share of every channel in data/dataset.csv.

Shows that most channels are one-sided (almost all clickbait or almost none),
which is why the data is split by channel.

    .venv/bin/python src/plot_channel_share.py

Output: figures/channel_clickbait_share.pdf (for LaTeX) and .png (preview).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures"
LOW, HIGH = 0.10, 0.90          # "one-sided" thresholds used in the report

ONE_SIDED = "#2b6cb0"           # blue
MIXED = "#dd6b20"               # orange
BAND = "#edf2f7"                # light grey shading for the one-sided zones
TEXT = "#4a5568"


def main():
    df = pd.read_csv(ROOT / "data" / "dataset.csv")
    ch = (df.groupby("channel_name")["final_label"]
            .agg(n="size", share="mean")
            .sort_values(["share", "n"]))
    overall = df["final_label"].mean()
    one_sided = (ch["share"] < LOW) | (ch["share"] > HIGH)

    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, ax = plt.subplots(figsize=(6.3, 6.4))

    # shaded zones: below 10% and above 90%
    ax.axvspan(0, LOW * 100, color=BAND, zorder=0)
    ax.axvspan(HIGH * 100, 100, color=BAND, zorder=0)

    y = range(len(ch))
    colors = [ONE_SIDED if s else MIXED for s in one_sided]
    ax.barh(y, ch["share"] * 100, color=colors, height=0.7, zorder=2)

    # overall clickbait share
    ax.axvline(overall * 100, color=TEXT, linestyle="--", linewidth=0.8, zorder=3)
    ax.text(overall * 100 + 1, len(ch) - 0.4, f"overall {overall:.1%}",
            color=TEXT, fontsize=8, va="bottom")

    # number of videos per channel, to the right of the plot
    for i, n in enumerate(ch["n"]):
        ax.text(101.5, i, f"{n:,}", va="center", ha="left", fontsize=7, color=TEXT)
    ax.text(101.5, len(ch) - 0.4, "videos", va="bottom", ha="left", fontsize=7, color=TEXT)

    ax.set_yticks(list(y), ch.index, fontsize=7.5)
    ax.set_ylim(-0.6, len(ch) - 0.4)
    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 10))
    ax.set_xlabel("Clickbait share of the channel's videos (%)")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#cbd5e0", linewidth=0.5, zorder=1)

    # legend
    from matplotlib.patches import Patch
    n_one, n_mixed = int(one_sided.sum()), int((~one_sided).sum())
    ax.legend(handles=[Patch(color=ONE_SIDED, label=f"one-sided: below 10% or above 90% ({n_one} channels)"),
                       Patch(color=MIXED, label=f"mixed ({n_mixed} channels)")],
              loc="lower right", fontsize=7.5, frameon=True, framealpha=1, edgecolor="#cbd5e0")

    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "channel_clickbait_share.pdf")
    fig.savefig(OUT / "channel_clickbait_share.png", dpi=200)
    print(f"{n_one} one-sided, {n_mixed} mixed; saved to {OUT}")


if __name__ == "__main__":
    main()
