"""
A single decision tree on title features.

    title -> features (tfidf / tfidf_char / emb) -> DecisionTreeClassifier -> p(clickbait)

A tree asks yes/no questions about single features ("is the TF-IDF of
'<caps>' above 0.1?"), so it is the most readable model here and also the one
that overfits most easily. Its probabilities are the clickbait share of the
training titles in the leaf a title lands in, so they are coarse (few
distinct values); ROC-AUC suffers from that more than F1.

max_depth, min_samples_leaf and class_weight are chosen on the validation part.
Run name: dt_<features>.
"""

from sklearn.tree import DecisionTreeClassifier

from models.sklearn_model import SklearnModel, grid_of
from utils.data import SEED

GRID = grid_of(
    max_depth=[30, 60, None],          # None = grow until the leaves are pure
    min_samples_leaf=[1, 2, 5],        # bigger leaves = smoother, less memorising
    class_weight=[None, "balanced"],   # "balanced" weighs both classes equally
)


class DecisionTreeModel(SklearnModel):
    results_file = "dt"

    @property
    def name(self):
        return f"dt_{self.features}"

    @staticmethod
    def add_args(parser):
        SklearnModel.add_feature_args(parser)

    def grid(self):
        return GRID

    def make_estimator(self, **params):
        return DecisionTreeClassifier(random_state=SEED, **params)
