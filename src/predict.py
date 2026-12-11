"""
Use the saved models: score new titles or thumbnails, or check that a saved run
still reproduces its test predictions.

Every training run (src/train.py) keeps the weights of its best round:

    models/<scheme>/<model>/run.json          how the run was made (class, params, kept fold, dataset fingerprint)
    models/<scheme>/<model>/fold<k>/          the weights of round k (--scheme random: in the run folder itself)

Command line (from the project root):
    .venv/Scripts/python.exe src/predict.py lr_tfidf "I Spent 24 Hours In The WORLD'S Smallest Hotel!"
    .venv/Scripts/python.exe src/predict.py lr_tfidf --scheme final "Some title"   # the model trained on every video
    .venv/Scripts/python.exe src/predict.py roberta-base --url "https://www.youtube.com/watch?v=..."
    .venv/Scripts/python.exe src/predict.py vit_b16 path/to/thumbnail.jpg   # the image model takes image paths
    .venv/Scripts/python.exe src/predict.py lr_tfidf --check      # reload the kept round, re-score its test fold
    .venv/Scripts/python.exe src/predict.py --list                # what has been saved

Titles are cleaned the same way as `title_clean` before scoring.

From Python or a notebook (with src/ on sys.path):
    from predict import load_model, predict_titles
    m = load_model("lr_tfidf")            # the kept round's model, with the usual interface (models/base.py)
    m.predict(df)                         # df: rows of dataset.csv
    predict_titles("lr_tfidf", ["raw title", ...])
"""

import argparse
import json

import numpy as np

from models import class_from_path
from utils.data import LABEL, dataset_sha256, iter_splits, load_data
from utils.evaluation import evaluate
from utils.experiment import fold_dir_name, weights_dir
from utils.paths import WEIGHTS
from utils.results import load_predictions
from utils.text import clean_title, get_video


def run_info(model, scheme="channel"):
    path = weights_dir(model, scheme) / "run.json"
    if not path.exists():
        raise FileNotFoundError(f"no saved run {scheme}/{model}: train it first (saved runs: {saved_runs()})")
    return json.loads(path.read_text(encoding="utf-8"))


def saved_runs():
    return sorted(f"{p.parent.parent.name}/{p.parent.name}" for p in WEIGHTS.glob("*/*/run.json"))


def load_model(model, scheme="channel", fold=None):
    """The model trained in one round (default: the kept, best one), ready to predict()."""
    info = run_info(model, scheme)
    fold = info["best_fold"] if fold is None else fold
    if fold not in info["folds"]:
        raise ValueError(f"{scheme}/{model} has the weights of folds {info['folds']}, not {fold}")
    return class_from_path(info["class"]).load(weights_dir(model, scheme) / fold_dir_name(fold))


def predict_titles(model, inputs, scheme="channel", fold=None):
    """p(clickbait) for raw titles (cleaned like `title_clean`), or for image paths
    when the model reads images; the average over the saved folds (or one fold)."""
    info = run_info(model, scheme)
    folds = info["folds"] if fold is None else [fold]
    models = [load_model(model, scheme, f) for f in folds]
    if models[0].input_column == "title_clean":
        inputs = [clean_title(t) for t in inputs]
    return np.mean([m.predict(list(inputs)) for m in models], axis=0)


def check(model, scheme="channel"):
    """Reload every saved round, score its test fold again, and compare with the saved predictions."""
    info = run_info(model, scheme)
    if scheme == "final":
        print("a final model was trained on every video: there is no test part to re-score "
              f"(its channel-fold score: {info.get('cv_score')})")
        return
    if info.get("dataset_sha256") != dataset_sha256():
        print("WARNING: data/dataset.csv changed since these weights were saved; the folds may differ,\n"
              "         so a test fold can contain titles its model was trained on.")
    df = load_data()
    saved = load_predictions(model, scheme).set_index("video_id")["prob"]
    for fold, _, _, test in iter_splits(df, scheme):
        if fold not in info["folds"]:   # only the best round's weights are kept
            continue
        te = df[test]
        prob = load_model(model, scheme, fold).predict(te)
        diff = np.abs(prob - saved.reindex(te["video_id"]).to_numpy())
        scores = evaluate(te[LABEL], prob)
        print(f"fold {fold:2d} | F1 {scores['f1']:.3f}  AUC {scores['roc_auc']:.3f} | "
              f"max difference to the saved predictions: {np.nanmax(diff):.2g}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", nargs="?", help="run name, e.g. lr_tfidf, mnb_tfidf, lstm_pretrained, roberta-base, vit_b16")
    p.add_argument("inputs", nargs="*", help="titles to score (image paths for vit_b16)")
    p.add_argument("--scheme", choices=["channel", "random", "final"], default="channel")
    p.add_argument("--fold", type=int, default=None, help="use this saved fold instead of all saved folds")
    p.add_argument("--url", action="append", default=[], help="a YouTube link; its title is fetched (repeatable)")
    p.add_argument("--check", action="store_true", help="re-score the saved test folds")
    p.add_argument("--list", action="store_true", help="list the saved runs")
    args = p.parse_intermixed_args()   # allows options between the model name and the inputs

    if args.list or not args.model:
        print("saved runs:", ", ".join(saved_runs()) or "none yet")
        return
    if args.check:
        check(args.model, args.scheme)
        return

    inputs = list(args.inputs) + [get_video(u)["title"] for u in args.url]
    if not inputs:
        p.error("give at least one title (or image path) or --url")
    for text, prob in zip(inputs, predict_titles(args.model, inputs, args.scheme, args.fold)):
        print(f"{prob:.3f}  {'CLICKBAIT' if prob >= 0.5 else 'not clickbait':13s}  {text}")


if __name__ == "__main__":
    main()
