"""
Late fusion: combine the saved predictions of several models (text and/or image).

Nothing is retrained. Each member model has already written, for every round,
its test predictions (results/predictions/<model>__<scheme>.csv) and its
validation predictions (results/predictions/val/...). For round k:

    stacker  = logistic regression on the members' logit(p), fitted on round k's
               validation part (fold k+1, channels none of the round-k members trained on)
    test     = the stacker applied to round k's test part (fold k)

so the fusion follows the same rule as every model: chosen on val, scored on test.
"mean" (plain average of the members' p) is reported next to it as a baseline
that needs no fitting.

Caveat: the members also used the same validation part for their own choices
(early stopping, C, ...), so their validation predictions are slightly better
than truly unseen ones; the stacker may trust the members a little too much.

    .venv/Scripts/python.exe src/fusion.py                      # the default sets below
    .venv/Scripts/python.exe src/fusion.py --members roberta-base vit_b16 --name roberta+vit

Output: results/fusion.csv (one row per round, with the stacker weights w_<member>)
and results/predictions/<name>__<scheme>.csv, the same format as any model,
so a fusion can itself be a member of a later step.
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from utils.data import LABEL
from utils.evaluation import evaluate
from utils.results import PRED_COLUMNS, load_predictions, save_results, summarise

TEXT_MODELS = ["lr_tfidf", "mnb_tfidf", "dt_tfidf", "rf_tfidf", "linear_svm", "rbf_svm", "xgboost",
               "lstm_pretrained", "roberta-base"]
IMAGE_MODELS = ["vit_b16"]
DEFAULT_SETS = {   # name -> members; sets with an image model only for scheme channel
    "text_all": TEXT_MODELS,
    "roberta+vit": ["roberta-base", "vit_b16"],
    "lstm+vit": ["lstm_pretrained", "vit_b16"],
    "lr+vit": ["lr_tfidf", "vit_b16"],
    "text_all+vit": TEXT_MODELS + IMAGE_MODELS,
}
EPS = 1e-6


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def member_table(members, scheme, part):
    """One row per (video, round): the members' p side by side, plus the label."""
    table = None
    for m in members:
        pred = load_predictions(m, scheme, part).rename(columns={"prob": m})
        table = pred if table is None else table.merge(pred[["video_id", "fold", m]], on=["video_id", "fold"],
                                                       how="inner", validate="one_to_one")
    return table


def fuse(name, members, scheme="channel", save=True):
    test, val = member_table(members, scheme, "test"), member_table(members, scheme, "val")
    rows, preds = {"stack": [], "mean": []}, {"stack": [], "mean": []}
    for fold in sorted(test["fold"].unique()):
        te, va = test[test["fold"] == fold], val[val["fold"] == fold]
        stacker = LogisticRegression(C=1.0, max_iter=1000).fit(logit(va[members].to_numpy()), va[LABEL])
        probs = {"stack": stacker.predict_proba(logit(te[members].to_numpy()))[:, 1],
                 "mean": te[members].to_numpy().mean(axis=1)}
        weights = {f"w_{m}": round(float(w), 3) for m, w in zip(members, stacker.coef_[0])}
        for kind, prob in probs.items():
            run_name = f"{name}_{kind}"
            info = {**weights, "w_bias": round(float(stacker.intercept_[0]), 3)} if kind == "stack" else {}
            rows[kind].append({"model": run_name, "scheme": scheme, "fold": fold, "members": " ".join(members),
                               **info, "n_test": len(te), **evaluate(te[LABEL], prob)})
            preds[kind].append(pd.DataFrame({"video_id": te["video_id"].to_numpy(), "fold": fold,
                                             LABEL: te[LABEL].to_numpy(), "prob": prob})[PRED_COLUMNS])
    if save:
        for kind in rows:
            save_results(rows[kind], "fusion", pd.concat(preds[kind], ignore_index=True))
    return rows["stack"] + rows["mean"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--members", nargs="+", help="run names to fuse (default: the default sets)")
    p.add_argument("--name", help="name of the fusion, with --members")
    p.add_argument("--scheme", choices=["channel", "random"], default="channel")
    p.add_argument("--no-save", action="store_true")
    args = p.parse_args()

    if args.members:
        sets = {args.name or "+".join(args.members): args.members}
    else:
        sets = {n: m for n, m in DEFAULT_SETS.items()
                if args.scheme == "channel" or not set(m) & set(IMAGE_MODELS)}

    rows = []
    for name, members in sets.items():
        try:
            rows += fuse(name, members, args.scheme, save=not args.no_save)
        except FileNotFoundError as e:
            print(f"skipping {name}: {e}")
    if rows:
        print(summarise(rows).to_string())
        stack = pd.DataFrame([r for r in rows if r["model"].endswith("_stack")])
        w = stack.filter(like="w_").groupby(stack["model"]).mean().round(2)
        print("\nmean stacker weights (on logit p; members with larger |w| count more):")
        print(w.to_string())


if __name__ == "__main__":
    main()
