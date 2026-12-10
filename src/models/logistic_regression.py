"""
Logistic regression on title features.

    title -> features (tfidf / tfidf_char / emb, see utils/features.py) -> LogisticRegression -> p(clickbait)

C (inverse regularisation strength) is chosen on the validation part from
C_GRID, or fixed with C=... (--C). Run name: lr_<features>.
"""

from sklearn.linear_model import LogisticRegression

from models.sklearn_model import SklearnModel, grid_of

C_GRID = (0.25, 0.5, 1, 2, 4, 8, 16)   # smaller C = stronger regularisation


class LogisticRegressionModel(SklearnModel):
    results_file = "lr"

    def __init__(self, features="tfidf", vectors=None, C=None):
        super().__init__(features, vectors)
        self.C = C

    @property
    def name(self):
        return f"lr_{self.features}"

    @staticmethod
    def add_args(parser):
        SklearnModel.add_feature_args(parser)
        parser.add_argument("--C", type=float, default=None, help="fixed C instead of choosing it on validation")

    def grid(self):
        return grid_of(C=[self.C] if self.C is not None else C_GRID)

    def make_estimator(self, **params):
        return LogisticRegression(max_iter=3000, **params)
