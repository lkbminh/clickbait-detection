"""
Two support vector machines on title features.

LinearSVMModel
    title -> tfidf_char (utils/features.py): word 1-2-gram TF-IDF (utils.text.tokenize,
             with <caps>) + character 2-5-gram TF-IDF
          -> LinearSVC(class_weight="balanced") -> score -> Platt scaling -> p(clickbait)

RbfSVMModel
    title -> dense_features (utils/features.py), standardised:
                 char   character 2-5-gram TF-IDF, lowercased  -> 64 SVD components
                 case   the same with case kept                 -> 64 SVD components
                 style  16 writing statistics (length, caps ratio, "!", "?", digits, ...)
                 type   12 typography features (ALL-CAPS words, ending in "!", "!!!" runs, ...)
          -> SVC(kernel="rbf") -> score -> Platt scaling -> p(clickbait)
    An RBF kernel needs a few hundred dense features rather than a huge sparse
    vocabulary, hence the SVD compression.

An SVM gives a score (distance to its boundary), not a probability, so the
score is turned into one on the validation part (models.sklearn_model.PlattScaled).
C (and gamma) are chosen on the validation part from the grids below;
give one value (--C 0.1) to fix it.
"""

from sklearn.svm import SVC, LinearSVC

from models.sklearn_model import SklearnModel, grid_of
from utils.data import SEED
from utils.features import dense_features


class LinearSVMModel(SklearnModel):
    results_file = "linear_svm"
    name = "linear_svm"
    C_GRID = (0.01, 0.03, 0.1, 0.3, 1.0)

    def __init__(self, C=C_GRID):
        super().__init__(features="tfidf_char")
        self.C = list(C)

    @staticmethod
    def add_args(parser):
        parser.add_argument("--C", type=float, nargs="+", default=list(LinearSVMModel.C_GRID),
                            help="smaller C = stronger regularisation")

    def grid(self):
        return grid_of(C=self.C)

    def make_estimator(self, **params):
        return LinearSVC(class_weight="balanced", max_iter=20000, random_state=SEED, **params)


class RbfSVMModel(SklearnModel):
    results_file = "rbf_svm"
    name = "rbf_svm"
    BLOCKS = ("char", "case", "style", "type")
    C_GRID, GAMMA_GRID = (1.0, 3.0, 10.0), (0.0025,)

    def __init__(self, C=C_GRID, gamma=GAMMA_GRID):
        super().__init__(features="dense")
        self.C, self.gamma = list(C), list(gamma)

    @staticmethod
    def add_args(parser):
        parser.add_argument("--C", type=float, nargs="+", default=list(RbfSVMModel.C_GRID),
                            help="smaller C = smoother boundary")
        parser.add_argument("--gamma", type=float, nargs="+", default=list(RbfSVMModel.GAMMA_GRID),
                            help="kernel width: smaller = smoother")

    def make_features(self):
        return dense_features(self.BLOCKS)

    def grid(self):
        return grid_of(C=self.C, gamma=self.gamma)

    def make_estimator(self, **params):
        return SVC(kernel="rbf", cache_size=500, **params)
