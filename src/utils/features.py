"""
Title features for the classic models (make_features):

    tfidf       TF-IDF of tokens and pairs of neighbouring tokens (utils.text.tokenize,
                so ALL-CAPS words keep their <caps> marker).
    tfidf_char  the same plus TF-IDF of character 2-5-grams inside words. Helps with
                spelling variants and words not seen in training ("SHOCKING", "shockingly").
    emb         the average of pretrained word vectors (GloVe or fastText), standardised.
                Needs a vectors file. Loses word order and the <caps> marker.

and, for the RBF SVM and XGBoost, which need a few hundred dense features
rather than a huge sparse vocabulary (dense_features(blocks)):

    word   word 1-2-gram TF-IDF (utils.text.tokenize)  -> 96 SVD components
    char   character 2-5-gram TF-IDF, lowercased       -> 64 SVD components
    case   the same with case kept                      -> 64 SVD components
    style  16 writing statistics (length, caps ratio, "!", "?", digits, ...)
    type   12 typography features (ALL-CAPS words, ending in "!", "!!!" runs, ...)
    -> all standardised

Every extractor is fitted on the training titles only (vocabulary, IDF, SVD, scaling).
"""

import re
import unicodedata

import numpy as np
from scipy.sparse import hstack
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import StandardScaler

from utils.data import SEED
from utils.text import CAPS, dataset_vectors, tokenize

FEATURES = ("tfidf", "tfidf_char", "emb")


class TfidfFeatures:
    """Tokens and token pairs, optionally plus character n-grams, weighted by TF-IDF."""

    def __init__(self, chars=False):
        self.chars = chars

    def fit(self, texts):
        self.vecs = [TfidfVectorizer(
            tokenizer=tokenize, token_pattern=None,
            lowercase=False,       # tokenize() lowercases itself, after adding <caps>
            ngram_range=(1, 2),    # single tokens and pairs ("you won't", "! !")
            min_df=2,              # ignore tokens seen in only 1 training title
            sublinear_tf=True,     # 1 + log(count), so "!!!!!!" doesn't dominate
        ).fit(texts)]
        if self.chars:
            self.vecs.append(TfidfVectorizer(
                analyzer="char_wb", ngram_range=(2, 5),
                lowercase=False,   # keep case: "WOW" and "wow" are different signals
                min_df=3, sublinear_tf=True, max_features=100_000,
            ).fit(texts))
        return self

    def transform(self, texts):
        return hstack([v.transform(texts) for v in self.vecs]).tocsr()


class MeanEmbeddingFeatures:
    """Average of the pretrained vectors of a title's tokens.

    Tokens without a vector (including <caps>) are skipped. Since tokenize()
    lowercases words, this version loses the capitalisation signal that the
    TF-IDF version keeps through <caps>. Features are standardised because
    logistic regression's regularisation assumes features on similar scales
    (trees don't care either way).
    """

    def __init__(self, vectors):
        self.vectors = vectors
        self.dim = len(next(iter(vectors.values())))

    def _mean(self, text):
        vecs = [v for v in (self.vectors.get(tok) for tok in tokenize(text)) if v is not None]
        return np.mean(vecs, axis=0) if vecs else np.zeros(self.dim, dtype=np.float32)

    def _raw(self, texts):
        return np.vstack([self._mean(t) for t in texts])

    def fit(self, texts):
        self.scaler = StandardScaler().fit(self._raw(texts))
        return self

    def transform(self, texts):
        return self.scaler.transform(self._raw(texts))


def make_features(kind="tfidf", vectors=None):
    """A new, unfitted feature extractor (fit(texts) / transform(texts))."""
    if kind == "tfidf":
        return TfidfFeatures()
    if kind == "tfidf_char":
        return TfidfFeatures(chars=True)
    if kind == "emb":
        if not vectors:
            raise ValueError("features='emb' needs a vectors file (GloVe / fastText .txt or .vec)")
        return MeanEmbeddingFeatures(dataset_vectors(str(vectors)))
    raise ValueError(f"unknown features {kind!r}; choose from {FEATURES}")


# ---------------------------------------------------------------- dense features (RBF SVM, XGBoost)

def words(text):
    """The words of a title (tokenize() without punctuation and <caps> markers)."""
    return [t for t in tokenize(text) if t != CAPS and re.match(r"\w", t)]


class TitleStyleFeatures(TransformerMixin, BaseEstimator):
    """16 language-independent writing statistics of each title (nothing to fit)."""

    names = ["log_chars", "log_words", "uppercase_ratio", "digit_ratio",
             "exclamations", "questions", "dots", "brackets", "quotes",
             "currency", "unique_word_ratio", "log_mean_word_length",
             "number_word_ratio", "symbol_ratio", "has_ellipsis", "has_pipe"]

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for title in X:
            tokens = words(title)
            chars, n = max(len(title), 1), max(len(tokens), 1)
            cased = sum(ch.lower() != ch.upper() for ch in title)
            rows.append([
                np.log1p(len(title)), np.log1p(len(tokens)),
                sum(ch.isupper() for ch in title) / max(cased, 1),
                sum(ch.isdigit() for ch in title) / chars,
                min(title.count("!"), 10), min(title.count("?"), 10),
                min(title.count("."), 10), sum(title.count(ch) for ch in "()[]{}"),
                sum(title.count(ch) for ch in '"\u201c\u201d'),
                sum(unicodedata.category(ch) == "Sc" for ch in title),
                len(set(tokens)) / n,
                np.log1p(sum(map(len, tokens)) / n),
                sum(any(ch.isdigit() for ch in t) for t in tokens) / n,
                sum(unicodedata.category(ch).startswith("S") for ch in title) / chars,
                float("..." in title or "\u2026" in title), float("|" in title),
            ])
        return np.asarray(rows, dtype=np.float64)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.names, dtype=object)


class TypographyFeatures(TransformerMixin, BaseEstimator):
    """12 typography features: how words are capitalised, and emphatic punctuation."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for title in X:
            ws = [w for w in title.split() if any(c.isalpha() for c in w)]
            n = max(len(ws), 1)
            rows.append([
                sum(w.isupper() for w in ws) / n,
                sum(w.istitle() for w in ws) / n,
                sum(w.islower() for w in ws) / n,
                bool(ws and ws[0].isupper()), bool(ws and ws[-1].isupper()),
                title.rstrip().endswith(("!", "?")), title.count(":"), title.count("-"),
                title.count("#"), title.count("*"), title.count("|"),
                max((len(m[0]) for m in re.finditer(r"[!?]+", title)), default=0),
            ])
        return np.asarray(rows, dtype=np.float32)


def char_tfidf(keep_case=False):
    """TF-IDF of character 2-5-grams inside words (titles are already cleaned by prepare.py)."""
    return TfidfVectorizer(analyzer="char_wb", lowercase=not keep_case, ngram_range=(2, 5),
                           sublinear_tf=True, min_df=1, dtype=np.float32)


def word_tfidf():
    """TF-IDF of tokens and token pairs, with utils.text.tokenize (as in TfidfFeatures)."""
    return TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False, ngram_range=(1, 2),
                           min_df=2, sublinear_tf=True, dtype=np.float32)


DENSE_BLOCKS = ("word", "char", "case", "style", "type")


def dense_features(blocks=DENSE_BLOCKS):
    """A new, unfitted extractor: the chosen blocks side by side, standardised."""
    make = {
        "word": lambda: make_pipeline(word_tfidf(), TruncatedSVD(n_components=96, random_state=SEED)),
        "char": lambda: make_pipeline(char_tfidf(False), TruncatedSVD(n_components=64, random_state=SEED)),
        "case": lambda: make_pipeline(char_tfidf(True), TruncatedSVD(n_components=64, random_state=SEED)),
        "style": TitleStyleFeatures,
        "type": TypographyFeatures,
    }
    return make_pipeline(FeatureUnion([(b, make[b]()) for b in blocks]), StandardScaler())
