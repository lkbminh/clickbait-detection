"""
Base class of the scikit-learn-style models (LR, NB, DT, RF, the SVMs, XGBoost).

fit(train, val) does the same 3 steps for all of them:
    1. Learn the features from the training titles only (vocabulary, IDF, scaling).
    2. Train one classifier per setting of the model's grid on the train part.
       A classifier without predict_proba (an SVM) gets Platt scaling fitted on
       the validation part (PlattScaled).
    3. Keep the setting with the best F1 on the validation part.
The model is not refitted on train + validation, so every model, classic or
neural, is trained on exactly the same titles.

The final model (fit(train, None), train.py --final) has no validation part:
it trains the one setting in self.fixed on every title. An SVM's Platt scaling
is then fitted on out-of-fold scores of a channel-grouped 5-fold split of the
training data, so the probabilities are still calibrated for unseen channels.

The whole fitted model (features + classifier) is saved as model.joblib.
joblib files load only with the same scikit-learn version (pinned in the
project's .venv) and with src/ importable, since they refer to its classes.
"""

from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

from models.base import BaseModel
from utils.data import LABEL, TEXT
from utils.features import FEATURES, make_features


def grid_of(**options):
    """Every combination of the options: grid_of(a=[1, 2], b=[3]) -> [{a: 1, b: 3}, {a: 2, b: 3}]."""
    grid = [{}]
    for name, values in options.items():
        grid = [{**g, name: v} for g in grid for v in values]
    return grid


class PlattScaled:
    """p(clickbait) for a classifier that only gives scores (an SVM's decision_function).

    Platt scaling: a logistic regression with the score as its single input,
    p = 1 / (1 + exp(-(a * score + b))), fitted on the validation part. The
    validation channels are not in the training part, so the probabilities are
    calibrated for channels the model has not seen.
    """

    classes_ = np.array([0, 1])

    def __init__(self, clf):
        self.clf = clf

    def _score(self, X):
        return np.asarray(self.clf.decision_function(X), dtype=float).reshape(-1, 1)

    def fit(self, X_val, y_val):
        return self.fit_scores(self._score(X_val), y_val)

    def fit_scores(self, scores, y):
        self.platt = LogisticRegression(C=1e6).fit(np.asarray(scores, dtype=float).reshape(-1, 1), y)   # ~unregularised
        return self

    @classmethod
    def fit_grouped(cls, clf, X, y, groups, n_splits=5):
        """Fit clf on all of X, and Platt scaling on out-of-fold scores of a group k-fold
        (groups = channels): every score comes from a copy that never saw that channel."""
        scores = np.empty(len(y), dtype=float)
        for tr, ho in GroupKFold(n_splits=n_splits).split(X, y, groups):
            scores[ho] = clone(clf).fit(X[tr], y[tr]).decision_function(X[ho])
        return cls(clf.fit(X, y)).fit_scores(scores, y)

    def predict_proba(self, X):
        return self.platt.predict_proba(self._score(X))


class SklearnModel(BaseModel):
    """Features + a scikit-learn-style classifier, its settings chosen on validation.

    Subclasses define make_estimator(**params) and grid(); they may override
    make_features() (the RBF SVM and XGBoost use utils.features.dense_features).
    """

    def __init__(self, features="tfidf", vectors=None):
        super().__init__()
        self.features, self.vectors = features, vectors

    @staticmethod
    def add_feature_args(parser, choices=FEATURES):
        parser.add_argument("--features", choices=list(choices), default="tfidf")
        if "emb" in choices:
            parser.add_argument("--vectors", help="GloVe / fastText .txt or .vec file, for --features emb")

    def make_features(self):
        return make_features(self.features, self.vectors)

    def make_estimator(self, **params):
        raise NotImplementedError

    def grid(self):
        return [{}]

    def fit(self, train, val):
        if val is None:
            return self._fit_final(train)
        extractor = self.make_features().fit(train[TEXT])
        X_tr, X_va = extractor.transform(train[TEXT]), extractor.transform(val[TEXT])

        best_f1, best_params, best_clf = -1.0, None, None
        for params in self.grid():
            clf = self.make_estimator(**params).fit(X_tr, train[LABEL])
            if not hasattr(clf, "predict_proba"):
                clf = PlattScaled(clf).fit(X_va, val[LABEL])
            # p >= 0.5 as clickbait, the same threshold utils.evaluation.evaluate() uses
            f1 = f1_score(val[LABEL], (clf.predict_proba(X_va)[:, 1] >= 0.5).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1, best_params, best_clf = f1, params, clf

        assert list(best_clf.classes_) == [0, 1]
        self.extractor_, self.estimator_ = extractor, best_clf
        self.info = {**best_params}
        return self

    def _fit_final(self, train):
        """No validation part: the one setting in self.fixed, trained on every title."""
        if self.fixed is None:
            raise ValueError("fit(train, None) needs model.fixed: the setting to train (see utils.experiment.final_recipe)")
        extractor = self.make_features().fit(train[TEXT])
        X, y = extractor.transform(train[TEXT]), train[LABEL].to_numpy()
        clf = self.make_estimator(**self.fixed)
        if hasattr(clf, "predict_proba"):
            clf = clf.fit(X, y)
        else:
            clf = PlattScaled.fit_grouped(clf, X, y, train["channel_id"].to_numpy())
        assert list(clf.classes_) == [0, 1]
        self.extractor_, self.estimator_ = extractor, clf
        self.info = dict(self.fixed)
        return self

    def predict(self, data):
        return self.estimator_.predict_proba(self.extractor_.transform(self.inputs(data)))[:, 1]

    def save(self, folder):
        joblib.dump(self, Path(folder) / "model.joblib", compress=3)

    @classmethod
    def load(cls, folder):
        return joblib.load(Path(folder) / "model.joblib")
