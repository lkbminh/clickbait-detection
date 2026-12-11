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

Resuming (train.py --resume-folds): every finished round leaves a record (its scores and
predictions) in models/<scheme>/<model>.partial/_rounds/. A run with --resume-folds keeps the
.partial folder of an interrupted run and only trains the rounds that have no record, so a
crash costs the round it happened in, not the whole run. Rounds whose weights were saved by an
older version of this file (no record) are reloaded and predicted again. The rerun must use
the same model and settings; resume.json in the .partial folder checks that.
The new frozen fusion models default to keep="all" and rank any requested
best-fold checkpoint by validation F1. Existing models retain their policy.

The deployed model: run_final(make_model) (train.py --final) trains once on
every video of dataset.csv. With no validation part, its choices are fixed
beforehand from the model's channel-fold runs (final_recipe): the median of the
numbers chosen in the 5 rounds (C, alpha, best epoch), the most common value of
the others. Its score is the channel-fold score of that model: the final model
has no test part. Weights: models/final/<model>/ (+ run.json).
"""

import json
import os
import pickle
import shutil
import time
from datetime import datetime

import numpy as np
import pandas as pd

from utils.data import LABEL, SEED, dataset_sha256, iter_splits, load_data
from utils.evaluation import evaluate
from utils.paths import WEIGHTS
from utils.results import load_predictions, load_scores, save_results, summarise

RUN_OPTIONS = ("scheme", "no_save", "keep", "final", "resume_folds")   # options of the run, not of the model
# Columns of a results row that are not a choice of the model (see run_experiment).
NOT_CHOICES = {"model", "scheme", "fold", "val_f1", "n_train", "n_test", "seconds", "timestamp",
               "f1", "precision", "recall", "accuracy", "roc_auc", "val_loss", "vocab_size", "n_params"}


def add_run_args(parser):
    """The options every training run has."""
    parser.add_argument("--scheme", choices=["channel", "random"], default="channel")
    parser.add_argument("--no-save", action="store_true", help="don't save the trained weights")
    parser.add_argument("--keep", choices=["best", "all"], default="best",
                        help="keep one selected round or all; fusion defaults to all and selects by validation F1")
    parser.add_argument("--final", action="store_true",
                        help="train the deployed model on every video, with the settings its channel-fold "
                             "run chose (run that first); saved to models/final/<model>/")
    parser.add_argument("--resume-folds", action="store_true",
                        help="continue an interrupted run: keep the rounds already finished in "
                             "models/<scheme>/<model>.partial/ and train only the others (same settings)")


def weights_dir(model, scheme="channel"):
    """Where a run's weights are saved: models/<scheme>/<model>/."""
    return WEIGHTS / scheme / model


def fold_dir_name(fold):
    """The round's folder inside weights_dir: fold<k>; the random split has only
    one round, so its weights sit in weights_dir itself."""
    return "" if fold < 0 else f"fold{fold}"


def run_experiment(make_model, scheme="channel", save=True, keep="best", df=None, params=None,
                   resume=False):
    """Train, score and save one model on every round of one split.

    make_model: no-argument function returning a new, untrained model.
    params:     the model's hyperparameters, recorded in run.json.

    The weights are written to models/<scheme>/<model>.partial/ and only
    replace the previous models/<scheme>/<model>/ once every round is done,
    so an interrupted run never destroys the weights of the last finished one.
    resume:     keep the finished rounds of an interrupted run (see the module docstring).
    """
    df = load_data() if df is None else df
    first = make_model()
    model_type = type(first)
    run = {"model": first.name, "scheme": scheme}
    results_file, model_class = first.results_file, f"{type(first).__module__}:{type(first).__qualname__}"
    selection_metric = getattr(first, "selection_metric", "f1")
    del first
    print("run:", run, flush=True)

    final_dir = weights_dir(run["model"], scheme)
    partial = final_dir.with_name(final_dir.name + ".partial")
    # The fusion models' own --resume (continue from the last epoch checkpoint) gives the same
    # result as an uninterrupted round, so it may differ between the crashed run and its rerun.
    same_result = {k: v for k, v in (params or {}).items() if k != "resume"}
    identity = {**run, "class": model_class, "params": same_result, "dataset_sha256": dataset_sha256()}
    if resume and not save:
        raise ValueError("--resume-folds needs the saved rounds: don't combine it with --no-save")
    if save:
        if resume and partial.is_dir():
            _check_resume_identity(partial, identity)
            print(f"resuming: finished rounds in {partial} are kept", flush=True)
        else:
            shutil.rmtree(partial, ignore_errors=True)   # leftovers of an interrupted run
            partial.mkdir(parents=True)
        (partial / "resume.json").write_text(json.dumps(identity, indent=2, default=str), encoding="utf-8")

    rows, preds, val_preds = [], [], []
    for fold, train, val, test in iter_splits(df, scheme):
        start = time.time()
        tr, va, te = df[train], df[val], df[test]
        done = _finished_round(partial, fold, model_type, te, va) if resume else None
        if done is not None:
            row, pred, val_pred = done
            rows.append(row)
            preds.append(pred)
            val_preds.append(val_pred)
            print(f"fold {fold:2d} | resumed (already finished) | F1 {row['f1']:.3f}  P {row['precision']:.3f}  "
                  f"R {row['recall']:.3f}  AUC {row['roc_auc']:.3f}", flush=True)
            continue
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
        scores = evaluate(te[LABEL], prob)
        seconds = time.time() - start
        row = {**run, "fold": fold, **info, "val_f1": round(evaluate(va[LABEL], val_prob)["f1"], 4),
               "n_train": len(tr), "n_test": len(te), "seconds": round(seconds, 1), **scores}
        pred, val_pred = _prediction_frame(te, fold, prob), _prediction_frame(va, fold, val_prob)
        if save:
            folder = partial / fold_dir_name(fold)
            folder.mkdir(exist_ok=True)
            model.save(folder)
            _record_round(partial, fold, row, pred, val_pred)   # written last: marks the round as finished
        if hasattr(model, "release_cache"):
            model.release_cache()   # fusion models with --clear-cache: this round's features are done
        del model   # free (GPU) memory before the next round

        rows.append(row)
        preds.append(pred)
        val_preds.append(val_pred)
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
        shutil.rmtree(partial / "_rounds", ignore_errors=True)   # resume records: not needed once done
        (partial / "resume.json").unlink(missing_ok=True)
        shutil.rmtree(final_dir, ignore_errors=True)
        partial.rename(final_dir)
        print(f"weights saved to {final_dir} (folds kept: {folds})")
    return rows


def final_recipe(model):
    """The fixed choices of the final model, from its channel-fold run (results/<file>.csv):
    for each choice the model made per round, the median when it is a number (5 rounds:
    always a value that was actually chosen), else the most common value. best_epoch
    becomes epochs. For grid models the result is the grid entry with those values, so
    it keeps the grid's types (None, int, str)."""
    scores = load_scores(model.results_file)
    rows = scores[(scores["model"] == model.name) & (scores["scheme"] == "channel")]
    if rows.empty:
        raise ValueError(f"no channel-fold results for {model.name} in results/{model.results_file}.csv: "
                         f"run src/train.py on the channel folds first")
    chosen = {}
    for col in [c for c in rows.columns if c not in NOT_CHOICES]:
        values = rows[col]
        numeric = pd.to_numeric(values, errors="coerce")
        if numeric.notna().all():
            chosen[col] = float(np.median(numeric))
        else:
            chosen[col] = values.astype(object).where(values.notna(), None).mode(dropna=False).iloc[0]
    if "best_epoch" in chosen:
        return {"epochs": int(chosen.pop("best_epoch"))}, rows
    if hasattr(model, "grid"):
        matches = [g for g in model.grid() if all(_same(g.get(k), v) for k, v in chosen.items())]
        if len(matches) != 1:
            raise ValueError(f"{model.name}: the recipe {chosen} matches {len(matches)} grid entries")
        return matches[0], rows
    return chosen, rows


def _same(a, b):
    if a is None or (isinstance(a, float) and np.isnan(a)):
        return b is None or (isinstance(b, float) and np.isnan(b))
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return str(a) == str(b)


def run_final(make_model, df=None, params=None):
    """Train the deployed model once on every video (scheme "all") with its fixed recipe, and save it."""
    df = load_data() if df is None else df
    model = make_model()
    recipe, cv_rows = final_recipe(model)
    model.fixed, model.seed = recipe, SEED
    if hasattr(model, "set_split"):
        model.set_split("final", -1)   # fusion models: --encoder-source saved reads models/final/<encoder>/
    name, model_class = model.name, f"{type(model).__module__}:{type(model).__qualname__}"
    cv = {"fold_f1_mean": round(float(cv_rows["f1"].mean()), 4), "fold_f1_std": round(float(cv_rows["f1"].std()), 4)}
    try:
        pred = load_predictions(name, "channel")
        cv["pooled_f1"] = round(evaluate(pred[LABEL], pred["prob"])["f1"], 4)
    except FileNotFoundError:
        pass
    print(f"final model {name}: {len(df):,} videos, {df['channel_id'].nunique()} channels, "
          f"{df[LABEL].mean():.1%} clickbait; recipe {recipe}; channel-fold score {cv}", flush=True)

    (_, train, _, _), = iter_splits(df, "all")
    start = time.time()
    if model.verbose:
        print("training on all videos", flush=True)
    model.fit(df[train], None)
    seconds = time.time() - start

    final_dir = weights_dir(name, "final")
    partial = final_dir.with_name(final_dir.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    model.save(partial)
    (partial / "run.json").write_text(json.dumps({
        "model": name, "scheme": "final", "class": model_class, "folds": [-1], "best_fold": -1,
        "results_file": model.results_file, "params": params or {}, "recipe": recipe,
        "recipe_from": "median / most common choice of the channel-fold rounds (utils.experiment.final_recipe)",
        "cv_score": cv, "n_train": len(df), "seconds": round(seconds, 1),
        "saved": datetime.now().isoformat(timespec="seconds"), "dataset_sha256": dataset_sha256(),
    }, indent=2, default=str), encoding="utf-8")
    shutil.rmtree(final_dir, ignore_errors=True)
    partial.rename(final_dir)

    # Sanity check only: these are the training videos, so the score is in-sample, not a result.
    train_f1 = evaluate(df[LABEL], _checked(model.predict(df), len(df)))["f1"]
    print(f"saved to {final_dir} in {seconds:.0f}s; in-sample F1 {train_f1:.3f} (sanity check, not a score)")
    if hasattr(model, "release_cache"):
        model.release_cache()
    return model


def _checked(prob, n):
    prob = np.asarray(prob, dtype=float).ravel()
    if prob.shape != (n,) or not np.all((prob >= 0) & (prob <= 1)):
        raise ValueError(f"predict() must return one probability in [0, 1] per row ({n}), got shape {prob.shape}")
    return prob


def _round_record(partial, fold):
    return partial / "_rounds" / f"round{fold}.pkl"


def _record_round(partial, fold, row, pred, val_pred):
    """Save a finished round's scores and predictions, atomically, for --resume-folds."""
    path = _round_record(partial, fold)
    path.parent.mkdir(exist_ok=True)
    temp = path.with_suffix(".tmp")
    with open(temp, "wb") as f:
        pickle.dump({"row": row, "pred": pred, "val_pred": val_pred}, f)
    os.replace(temp, path)


def _check_resume_identity(partial, identity):
    """Refuse to mix rounds made with other settings or another dataset.csv."""
    saved = partial / "resume.json"
    if not saved.is_file():
        print(f"WARNING: {partial} was made before resume records existed; its settings cannot be "
              "checked, make sure this command matches the interrupted one", flush=True)
        return
    before = json.loads(saved.read_text(encoding="utf-8"))
    now = json.loads(json.dumps(identity, default=str))
    if before != now:
        changed = sorted(k for k in set(before) | set(now) if before.get(k) != now.get(k))
        raise ValueError(f"--resume-folds: {partial} was made with different {changed}; "
                         "rerun with the same settings, or without --resume-folds to start over")


def _finished_round(partial, fold, model_type, te, va):
    """(row, test predictions, val predictions) of a round already finished in partial, or None."""
    record = _round_record(partial, fold)
    if record.is_file():
        with open(record, "rb") as f:
            done = pickle.load(f)
        return done["row"], done["pred"], done["val_pred"]
    folder = partial / fold_dir_name(fold)
    if fold < 0 or not folder.is_dir() or not any(folder.iterdir()):
        return None
    # Weights saved by a run without resume records: reload them and predict again.
    try:
        model = model_type.load(folder)
        prob, val_prob = _checked(model.predict(te), len(te)), _checked(model.predict(va), len(va))
    except Exception as e:   # e.g. weights cut short by the crash: train this round again
        print(f"fold {fold:2d} | saved weights unusable ({type(e).__name__}: {e}); training it again", flush=True)
        shutil.rmtree(folder, ignore_errors=True)
        return None
    info = dict(getattr(model, "info", {}) or {})
    del model
    print(f"fold {fold:2d} | reloaded weights saved without a resume record; its choices "
          f"(best epoch, ...) are not known: {sorted(info) or 'none'}", flush=True)
    scores = evaluate(te[LABEL], prob)
    row = {"model": partial.name[:-len(".partial")], "scheme": partial.parent.name, "fold": fold, **info,
           "val_f1": round(evaluate(va[LABEL], val_prob)["f1"], 4), "n_test": len(te), **scores}
    pred, val_pred = _prediction_frame(te, fold, prob), _prediction_frame(va, fold, val_prob)
    _record_round(partial, fold, row, pred, val_pred)
    return row, pred, val_pred


def _prediction_frame(part, fold, prob):
    return pd.DataFrame({"video_id": part["video_id"].to_numpy(), "fold": fold,
                         LABEL: part[LABEL].to_numpy(), "prob": prob})


def _short(v):
    return f"{v:.4g}" if isinstance(v, float) else str(v)
