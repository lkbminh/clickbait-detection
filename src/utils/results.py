"""
Saving and loading what the experiments produce.

    results/<file>.csv                         one row per round: model, scheme, fold, choices, metrics
    results/predictions/<model>__<scheme>.csv  every test prediction:       video_id, fold, final_label, prob
    results/predictions/val/<model>__<scheme>.csv  every validation prediction, same columns

With scheme "channel" every video is in exactly one test fold, so a test
prediction file has one out-of-fold probability for every video. Any model
can replace any other in a later step (fusion, stacking) by reading its file
with load_predictions(model).
"""

from datetime import datetime

import pandas as pd

from utils.data import LABEL
from utils.evaluation import METRICS
from utils.paths import RESULTS

RUN_KEYS = ["model", "scheme"]                       # what identifies one experiment
PRED_COLUMNS = ["video_id", "fold", LABEL, "prob"]   # every prediction file, every model


def read_csv(path):
    """pd.read_csv that also accepts files whose columns were padded with spaces
    for viewing (e.g. a CSV editor's "align columns" saved into the file)."""
    df = pd.read_csv(path, skipinitialspace=True)
    df.columns = df.columns.str.strip()
    for col in df.columns[df.dtypes == object].tolist() + df.select_dtypes("string").columns.tolist():
        df[col] = df[col].str.strip()
    return df


def summarise(rows):
    """Mean and std of each metric over the folds of each run."""
    df = pd.DataFrame(rows)
    metrics = [m for m in METRICS if m in df]
    return df.groupby(RUN_KEYS)[metrics].agg(["mean", "std"]).round(3)


def save_results(rows, file_name, predictions=None, val_predictions=None):
    """Write the scores of a run to results/<file_name>.csv, its predictions under results/predictions/.

    Earlier rows of the same run (same RUN_KEYS) are replaced, so re-running
    an experiment updates its numbers instead of adding duplicates.
    """
    RESULTS.mkdir(exist_ok=True)
    new = pd.DataFrame(rows)
    new["timestamp"] = datetime.now().isoformat(timespec="seconds")
    path = RESULTS / f"{file_name}.csv"
    if path.exists():
        old = read_csv(path)
        runs = set(new[RUN_KEYS].astype(str).itertuples(index=False, name=None))
        same_run = old[RUN_KEYS].astype(str).apply(tuple, axis=1).isin(runs)
        new = pd.concat([old[~same_run], new], ignore_index=True)
    new.to_csv(path, index=False)

    name = "__".join(str(rows[0][k]) for k in RUN_KEYS)
    for frame, pred_dir in ((predictions, RESULTS / "predictions"), (val_predictions, RESULTS / "predictions" / "val")):
        if frame is not None:
            pred_dir.mkdir(parents=True, exist_ok=True)
            frame[PRED_COLUMNS].to_csv(pred_dir / f"{name}.csv", index=False)
    return path


def load_predictions(model, scheme="channel", part="test"):
    """One model's predictions (video_id, fold, final_label, prob).

    part="test": every round's test part (one out-of-fold prediction per video).
    part="val":  every round's validation part, predicted by that round's model.
    """
    folder = RESULTS / "predictions" / ("val" if part == "val" else "")
    return read_csv(folder / f"{model}__{scheme}.csv")


def load_scores(file_name):
    """results/<file_name>.csv: one row per round."""
    return read_csv(RESULTS / f"{file_name}.csv")
