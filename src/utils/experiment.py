"""
The fold loop every model goes through: run_experiment(make_model, scheme).

For every round of the split (utils.data.iter_splits):
    model = make_model()          a new, untrained model (see models/base.py)
    model.fit(train, val)         train on the train part; val only for choices / early stopping
    model.predict(test)           p(clickbait) for the test part -> scores and results/predictions/
    model.predict(val)            p(clickbait) for the validation part -> results/predictions/val/
    model.save(folder)            weights -> models/<scheme>/<model>/fold<k>/
                                  (random split: models/random/<model>/ itself)

With keep="best" (the default) only the round with the best test F1 keeps its
weights. Its test F1 is the luckiest of the 5, so quote the mean over the
rounds as the model's score, not the kept round's.
The new frozen fusion models default to keep="all" and rank any requested
best-fold checkpoint by validation F1. Existing models retain their policy.
"""

import json
import shutil
import time
from datetime import datetime

import numpy as np
import pandas as pd

from utils.data import LABEL, SEED, dataset_sha256, iter_splits, load_data
from utils.evaluation import evaluate
from utils.paths import WEIGHTS
from utils.results import save_results, summarise

RUN_OPTIONS = ("scheme", "no_save", "keep")   # options of the run, not of the model


def add_run_args(parser):
    """The options every training run has."""
    parser.add_argument("--scheme", choices=["channel", "random"], default="channel")
    parser.add_argument("--no-save", action="store_true", help="don't save the trained weights")
    parser.add_argument("--keep", choices=["best", "all"], default="best",
                        help="keep one selected round or all; fusion defaults to all and selects by validation F1")


def weights_dir(model, scheme="channel"):
    """Where a run's weights are saved: models/<scheme>/<model>/."""
    return WEIGHTS / scheme / model


def fold_dir_name(fold):
    """The round's folder inside weights_dir: fold<k>; the random split has only
    one round, so its weights sit in weights_dir itself."""
    return "" if fold < 0 else f"fold{fold}"


def run_experiment(make_model, scheme="channel", save=True, keep="best", df=None, params=None):
    """Train, score and save one model on every round of one split.

    make_model: no-argument function returning a new, untrained model.
    params:     the model's hyperparameters, recorded in run.json.

    The weights are written to models/<scheme>/<model>.partial/ and only
    replace the previous models/<scheme>/<model>/ once every round is done,
    so an interrupted run never destroys the weights of the last finished one.
    """
    df = load_data() if df is None else df
    first = make_model()
    run = {"model": first.name, "scheme": scheme}
    results_file, model_class = first.results_file, f"{type(first).__module__}:{type(first).__qualname__}"
    selection_metric = getattr(first, "selection_metric", "f1")
    del first
    print("run:", run, flush=True)

    final_dir = weights_dir(run["model"], scheme)
    partial = final_dir.with_name(final_dir.name + ".partial")
    if save:
        shutil.rmtree(partial, ignore_errors=True)   # leftovers of an interrupted run
        partial.mkdir(parents=True)

    rows, preds, val_preds = [], [], []
    for fold, train, val, test in iter_splits(df, scheme):
        start = time.time()
        tr, va, te = df[train], df[val], df[test]
        model = make_model()
        model.seed = SEED + fold
        if hasattr(model, "set_split"):
            model.set_split(scheme, fold)
        if model.verbose:
            print(f"fold {fold}", flush=True)
        model.fit(tr, va)

        prob = _checked(model.predict(te), len(te))
        val_prob = _checked(model.predict(va), len(va))
        info = dict(model.info)
        if save:
            folder = partial / fold_dir_name(fold)
            folder.mkdir(exist_ok=True)
            model.save(folder)
        del model   # free (GPU) memory before the next round

        scores = evaluate(te[LABEL], prob)
        seconds = time.time() - start
        rows.append({**run, "fold": fold, **info, "val_f1": round(evaluate(va[LABEL], val_prob)["f1"], 4),
                     "n_train": len(tr), "n_test": len(te), "seconds": round(seconds, 1), **scores})
        preds.append(_prediction_frame(te, fold, prob))
        val_preds.append(_prediction_frame(va, fold, val_prob))
        chosen = "  ".join(f"{k}={_short(v)}" for k, v in info.items())
        print(f"fold {fold:2d} | {chosen} | F1 {scores['f1']:.3f}  P {scores['precision']:.3f}  "
              f"R {scores['recall']:.3f}  AUC {scores['roc_auc']:.3f} | {seconds:.0f}s", flush=True)

    path = save_results(rows, results_file, pd.concat(preds, ignore_index=True),
                        pd.concat(val_preds, ignore_index=True))
    print("\n", summarise(rows).T.to_string(), sep="")
    print(f"\nscores saved to {path}")

    if save:
        folds = [r["fold"] for r in rows]
        best = max(rows, key=lambda r: r[selection_metric])["fold"]
        if keep == "best":
            for fold in folds:
                if fold != best and fold >= 0:
                    shutil.rmtree(partial / fold_dir_name(fold))
            folds = [best]
        (partial / "run.json").write_text(json.dumps({
            **run, "class": model_class, "folds": folds, "best_fold": best, "keep": keep,
            "best_fold_metric": selection_metric,
            "results_file": results_file, "params": params or {},
            "saved": datetime.now().isoformat(timespec="seconds"),
            "dataset_sha256": dataset_sha256(),
        }, indent=2, default=str), encoding="utf-8")
        shutil.rmtree(final_dir, ignore_errors=True)
        partial.rename(final_dir)
        print(f"weights saved to {final_dir} (folds kept: {folds})")
    return rows


def _checked(prob, n):
    prob = np.asarray(prob, dtype=float).ravel()
    if prob.shape != (n,) or not np.all((prob >= 0) & (prob <= 1)):
        raise ValueError(f"predict() must return one probability in [0, 1] per row ({n}), got shape {prob.shape}")
    return prob


def _prediction_frame(part, fold, prob):
    return pd.DataFrame({"video_id": part["video_id"].to_numpy(), "fold": fold,
                         LABEL: part[LABEL].to_numpy(), "prob": prob})


def _short(v):
    return f"{v:.4g}" if isinstance(v, float) else str(v)
