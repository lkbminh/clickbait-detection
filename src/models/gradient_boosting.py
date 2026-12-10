"""
XGBoost (gradient-boosted trees) from final_models/, with its own features.

    title -> dense features (final_models.features.dense_features), standardised:
                 word   word 1-2-gram TF-IDF                    -> 96 SVD components
                 char   character 2-5-gram TF-IDF, lowercased  -> 64 SVD components
                 case   the same with case kept                 -> 64 SVD components
                 style  16 writing statistics (length, caps ratio, "!", "?", digits, ...)
                 type   12 typography features (ALL-CAPS words, ending in "!", "!!!" runs, ...)
          -> XGBClassifier -> p(clickbait)

Boosting adds small trees one after another, each correcting the errors of
the ones before. It gives probabilities itself, so no calibration step.
The hyperparameters default to the values chosen in final_models/train.py;
give several (--max-depth 3 4 6) to choose among them on the validation part.
(The module is not called xgboost.py so it can't shadow the xgboost package.)
"""

from xgboost import XGBClassifier

import utils.paths  # noqa: F401  (puts the project root, with final_models, on sys.path)
from final_models.features import dense_features
from models.sklearn_model import SklearnModel, grid_of
from utils.data import SEED


class XGBoostModel(SklearnModel):
    results_file = "xgboost"
    name = "xgboost"
    BLOCKS = ("word", "char", "style", "type", "case")

    def __init__(self, max_depth=(4,), n_estimators=(300,), learning_rate=(0.1,)):
        super().__init__(features="final_models.dense_features")
        self.max_depth, self.n_estimators, self.learning_rate = list(max_depth), list(n_estimators), list(learning_rate)

    @staticmethod
    def add_args(parser):
        parser.add_argument("--max-depth", type=int, nargs="+", default=[4])
        parser.add_argument("--n-estimators", type=int, nargs="+", default=[300], help="number of trees")
        parser.add_argument("--learning-rate", type=float, nargs="+", default=[0.1])

    def make_features(self):
        return dense_features(self.BLOCKS)

    def grid(self):
        return grid_of(max_depth=self.max_depth, n_estimators=self.n_estimators, learning_rate=self.learning_rate)

    def make_estimator(self, **params):
        return XGBClassifier(tree_method="hist", n_jobs=4, random_state=SEED, eval_metric="logloss", **params)
