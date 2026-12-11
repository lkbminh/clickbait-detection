"""Read-only comparison of the original mean/stack fusion and the new heads.

    python src/compare_fusion.py
    python src/compare_fusion.py --scheme random

No models are trained and no results are overwritten. Scores are only directly
comparable when dataset/splits and encoder provenance match; see docs/fusion_models.md.
"""

import argparse

import pandas as pd

from utils.paths import RESULTS
from utils.results import read_csv


def comparison(scheme="channel"):
    parts = []
    for filename in ("fusion", "mlp_fusion", "cross_attention_fusion", "tfidf_vit_fusion"):
        path = RESULTS / f"{filename}.csv"
        if not path.exists():
            continue
        frame = read_csv(path)
        frame = frame.loc[frame.scheme.eq(scheme)]
        if filename == "fusion":
            frame = frame.loc[frame.model.isin(["roberta+vit_mean", "roberta+vit_stack"])]
        if not frame.empty:
            parts.append(frame)
    if not parts:
        return pd.DataFrame()
    rows = pd.concat(parts, ignore_index=True)
    if "encoder_source" not in rows:
        rows["encoder_source"] = "legacy_finetuned"
    else:
        rows["encoder_source"] = rows.encoder_source.fillna("legacy_finetuned")
    return rows.groupby(["model", "encoder_source"]).agg(
        folds=("fold", "nunique"), f1_mean=("f1", "mean"), f1_std=("f1", "std"),
        precision=("precision", "mean"), recall=("recall", "mean"),
        accuracy=("accuracy", "mean"), roc_auc=("roc_auc", "mean"),
    ).sort_values("f1_mean", ascending=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scheme", choices=("channel", "random"), default="channel")
    args = parser.parse_args()
    table = comparison(args.scheme)
    print("No fusion scores yet." if table.empty else table.round(4).to_string())
    print("\nCompare the same dataset, folds and encoder weights. F1 is for clickbait (label 1), not macro-F1.")
