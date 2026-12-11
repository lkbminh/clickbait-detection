"""
data/dataset.csv (made by src/prepare.py) and its splits.

Every model reads its input from one column and its label from LABEL, and
nothing else, so no model can use the channel to cheat:
    text models   TEXT  = title_clean
    image models  IMAGE = thumbnail_path (relative to data/)
"""

import hashlib

import pandas as pd

from utils.paths import DATA

TEXT = "title_clean"
IMAGE = "thumbnail_path"
LABEL = "final_label"   # 1 = clickbait
SEED = 42


def load_data():
    """data/dataset.csv: one row per video, with its title, thumbnail, label, fold and random_split."""
    return pd.read_csv(DATA / "dataset.csv")


def iter_splits(df, scheme="channel"):
    """Yield (fold, train_mask, val_mask, test_mask) boolean masks over df.

    scheme="channel": 5 rounds. Round k tests on fold k, validates on fold
        (k+1) % 5 and trains on the other 3 folds. Every channel is in only
        one fold, so the model is always tested on channels it has never seen.
    scheme="random": 1 round (fold = -1) using the random train/val/test split.
        Channels overlap between train and test ("known channels").
    scheme="all": 1 round (fold = -1) for the deployed model (train.py --final): every
        video in train, val and test empty. Nothing is left to choose on, so the
        model's settings come from its channel-fold runs (utils.experiment.final_recipe).

    Rule for every model, so the comparison is fair: the final model is
    trained on the train part only. The validation part is only for choices
    (early stopping, C, ...) and the test part only for the final score.
    """
    if scheme == "channel":
        n_folds = df["fold"].nunique()
        for k in range(n_folds):
            test = df["fold"] == k
            val = df["fold"] == (k + 1) % n_folds
            yield k, ~(test | val), val, test
    elif scheme == "random":
        s = df["random_split"]
        yield -1, s == "train", s == "val", s == "test"
    elif scheme == "all":
        everything = pd.Series(True, index=df.index)
        yield -1, everything, ~everything, ~everything
    else:
        raise ValueError(f"unknown scheme {scheme!r}")


def dataset_sha256():
    """Fingerprint of data/dataset.csv, saved with the weights: if prepare.py is run
    again the folds may change, and a saved model's test fold may then include
    titles it was trained on."""
    return hashlib.sha256((DATA / "dataset.csv").read_bytes()).hexdigest()
