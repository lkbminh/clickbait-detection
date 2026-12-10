"""The metrics every model is scored with, all for the clickbait class (label 1)."""

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

METRICS = ["f1", "precision", "recall", "accuracy", "roc_auc"]


def evaluate(y_true, prob, threshold=0.5):
    """f1, precision, recall, accuracy: with p(clickbait) >= threshold as clickbait.
    roc_auc: how well the probabilities rank clickbait above not-clickbait,
             independent of the threshold.
    """
    y_true = np.asarray(y_true)
    prob = np.asarray(prob)
    pred = (prob >= threshold).astype(int)
    return {
        "f1": f1_score(y_true, pred, zero_division=0),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "accuracy": accuracy_score(y_true, pred),
        "roc_auc": roc_auc_score(y_true, prob),
    }
