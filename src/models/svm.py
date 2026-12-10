"""
The two SVMs from final_models/, with their own features (final_models/features.py).

LinearSVMModel
    title -> character 2-5-gram TF-IDF, lowercased (case_tfidf)
          -> LinearSVC(class_weight="balanced") -> score -> Platt scaling -> p(clickbait)

RbfSVMModel
    title -> dense features (dense_features), standardised:
                 char   character 2-5-gram TF-IDF, lowercased  -> 64 SVD components
                 case   the same with case kept                 -> 64 SVD components
                 style  16 writing statistics (length, caps ratio, "!", "?", digits, ...)
                 type   12 typography features (ALL-CAPS words, ending in "!", "!!!" runs, ...)
          -> SVC(kernel="rbf") -> score -> Platt scaling -> p(clickbait)
    An RBF kernel needs a few hundred dense features rather than a huge sparse
    vocabulary, hence the SVD compression.

An SVM gives a score (distance to its boundary), not a probability, so the
score is turned into one on the validation part (models.sklearn_model.PlattScaled).
The hyperparameters default to the values chosen in final_models/train.py;
give several (--C 0.01 0.03 0.1) to choose among them on the validation part.
"""

from sklearn.svm import SVC, LinearSVC

import utils.paths  # noqa: F401  (puts the project root, with final_models, on sys.path)
from final_models.features import case_tfidf, dense_features
from models.sklearn_model import SklearnModel, grid_of
from utils.data import SEED


class LinearSVMModel(SklearnModel):
    results_file = "linear_svm"
    name = "linear_svm"

    def __init__(self, C=(0.03,)):
        super().__init__(features="final_models.case_tfidf")
        self.C = list(C)

    @staticmethod
    def add_args(parser):
        parser.add_argument("--C", type=float, nargs="+", default=[0.03], help="smaller C = stronger regularisation")

    def make_features(self):
        return case_tfidf(False)

    def grid(self):
        return grid_of(C=self.C)

    def make_estimator(self, **params):
        return LinearSVC(class_weight="balanced", max_iter=20000, random_state=SEED, **params)


class RbfSVMModel(SklearnModel):
    results_file = "rbf_svm"
    name = "rbf_svm"
    BLOCKS = ("char", "case", "style", "type")

    def __init__(self, C=(3.0,), gamma=(0.0025,)):
        super().__init__(features="final_models.dense_features")
        self.C, self.gamma = list(C), list(gamma)

    @staticmethod
    def add_args(parser):
        parser.add_argument("--C", type=float, nargs="+", default=[3.0], help="smaller C = smoother boundary")
        parser.add_argument("--gamma", type=float, nargs="+", default=[0.0025], help="kernel width: smaller = smoother")

    def make_features(self):
        return dense_features(self.BLOCKS)

    def grid(self):
        return grid_of(C=self.C, gamma=self.gamma)

    def make_estimator(self, **params):
        return SVC(kernel="rbf", cache_size=500, **params)
