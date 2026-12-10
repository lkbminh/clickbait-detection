"""
Title features for the classic models (make_features):

    tfidf       TF-IDF of tokens and pairs of neighbouring tokens (utils.text.tokenize,
                so ALL-CAPS words keep their <caps> marker).
    tfidf_char  the same plus TF-IDF of character 2-5-grams inside words. Helps with
                spelling variants and words not seen in training ("SHOCKING", "shockingly").
    emb         the average of pretrained word vectors (GloVe or fastText), standardised.
                Needs a vectors file. Loses word order and the <caps> marker.

Every extractor is fitted on the training titles only (vocabulary, IDF, scaling).
"""

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from utils.text import dataset_vectors, tokenize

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
