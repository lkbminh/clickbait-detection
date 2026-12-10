"""
Random forest on title features.

    title -> features (tfidf / tfidf_char / emb) -> RandomForestClassifier -> p(clickbait)

Many decision trees, each trained on a bootstrap sample of the titles and
looking at a random subset of the features at every split; p(clickbait) is
the average of their votes. This removes most of the single tree's
overfitting.

max_features, min_samples_leaf and class_weight are chosen on the validation
part; the number of trees is fixed (--trees), since more trees only cost time.
Run name: rf_<features>.
"""

from sklearn.ensemble import RandomForestClassifier

from models.sklearn_model import SklearnModel, grid_of
from utils.data import SEED

GRID = grid_of(
    max_features=["sqrt", 0.05],                 # features tried at each split: sqrt(n) or 5% of n
    min_samples_leaf=[1, 2],
    class_weight=[None, "balanced_subsample"],   # balanced within each tree's bootstrap sample
)


class RandomForestModel(SklearnModel):
    results_file = "rf"

    def __init__(self, features="tfidf", vectors=None, trees=300):
        super().__init__(features, vectors)
        self.trees = trees

    @property
    def name(self):
        return f"rf_{self.features}"

    @staticmethod
    def add_args(parser):
        SklearnModel.add_feature_args(parser)
        parser.add_argument("--trees", type=int, default=300)

    def grid(self):
        return GRID

    def make_estimator(self, **params):
        return RandomForestClassifier(n_estimators=self.trees, n_jobs=-1, random_state=SEED, **params)
