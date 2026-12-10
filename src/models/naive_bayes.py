"""
Naive Bayes on title TF-IDF.

    title -> TF-IDF features (tfidf / tfidf_char) -> Naive Bayes -> p(clickbait)

Two kinds (--kind):
    multinomial  every token's weight adds evidence, so a token used twice counts
                 more (the usual choice for text).
    bernoulli    only whether each token is present or absent; absent tokens count
                 as evidence too.
Naive Bayes needs non-negative features (counts, TF-IDF), so it has no
embedding option: averaged word vectors have negative values.

alpha (add-alpha smoothing, so a token never seen with one class doesn't make
that class impossible) is chosen on the validation part.
Run name: mnb_<features> or bnb_<features>.
"""

from sklearn.naive_bayes import BernoulliNB, MultinomialNB

from models.sklearn_model import SklearnModel, grid_of

ALPHA_GRID = (0.05, 0.1, 0.3, 0.5, 1.0)
KINDS = {"multinomial": ("mnb", MultinomialNB), "bernoulli": ("bnb", BernoulliNB)}


class NaiveBayesModel(SklearnModel):
    results_file = "nb"

    def __init__(self, features="tfidf", kind="multinomial"):
        if features not in ("tfidf", "tfidf_char"):
            raise ValueError("naive Bayes needs non-negative features: tfidf or tfidf_char")
        super().__init__(features)
        self.kind = kind

    @property
    def name(self):
        return f"{KINDS[self.kind][0]}_{self.features}"

    @staticmethod
    def add_args(parser):
        SklearnModel.add_feature_args(parser, choices=("tfidf", "tfidf_char"))
        parser.add_argument("--kind", choices=list(KINDS), default="multinomial")

    def grid(self):
        return grid_of(alpha=ALPHA_GRID)

    def make_estimator(self, **params):
        return KINDS[self.kind][1](**params)
