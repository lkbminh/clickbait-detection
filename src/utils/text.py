"""
Title text: cleaning, tokenizing, and pretrained word vectors.

    normalise / clean_title   the character cleaning that makes `title_clean` (prepare.py step 1)
    tokenize                  words + punctuation, lowercased, with <caps> before ALL-CAPS words
    load_vectors              GloVe / fastText vectors for a set of words
    dataset_vectors           the vectors of every word in dataset.csv's titles, read once per process
"""

import re
import unicodedata
from functools import lru_cache

import numpy as np


# ---------------------------------------------------------------- cleaning (prepare.py step 1)

# Characters that look alike but are different code points.
CHAR_MAP = str.maketrans({
    "‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'",   # ‘ ’ ‚ ‛ ′
    "“": '"', "”": '"', "„": '"', "‟": '"', "″": '"',   # “ ” „ ‟ ″
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-",   # ‐ ‑ ‒ – —
    "―": "-", "−": "-",                                                # ― −
    "​": "", "‌": "", "﻿": "", "­": "",                      # invisible characters
    "️": "",   # "show as emoji" marker after some symbols; the emoji itself stays
})


def normalise(title):
    """Map look-alike characters to one plain form. Keeps case, punctuation, digits, emojis."""
    # NFKC turns compatibility characters into their plain form:
    # "…" -> "...", full-width "！" -> "!", bold/italic math letters -> normal letters.
    title = unicodedata.normalize("NFKC", title)
    title = title.translate(CHAR_MAP)
    return re.sub(r"\s+", " ", title).strip()



def clean_title(raw_title):
    """Clean a new title (e.g. from a YouTube URL) the same way as `title_clean`."""
    return normalise(raw_title)


def get_video(url):
    """Title and channel name of a YouTube video, from YouTube's oEmbed endpoint (no API key)."""
    import requests   # only needed for predictions, not for training
    r = requests.get("https://www.youtube.com/oembed", params={"url": url, "format": "json"}, timeout=10)
    r.raise_for_status()
    data = r.json()
    return {"title": data["title"], "channel_name": data["author_name"]}


# ---------------------------------------------------------------- tokenizer

CAPS = "<caps>"


def tokenize(text):
    """Split a title into lowercase words and punctuation, in order.

    A <caps> token is put before every ALL-CAPS word (2+ letters), because
    shouting is a clickbait signal and lowercasing would otherwise hide it.
    Punctuation, numbers and emojis are kept as tokens; stopwords are kept.

        "I CAN'T believe it!!" -> ['i', '<caps>', "can't", 'believe', 'it', '!', '!']

    Expects a title already passed through clean_title() (straight apostrophes).
    """
    out = []
    for t in re.findall(r"\w+(?:'\w+)*|[^\w\s]", text):
        if t.isupper() and t.replace("'", "").isalpha() and len(t) > 1:
            out.append(CAPS)
        out.append(t.lower() if re.match(r"\w", t) else t)
    return out


# ---------------------------------------------------------------- word vectors

def load_vectors(path, words):
    """Read a GloVe / fastText text file, keeping only the words in `words`.

    Each line is "word v1 v2 ... vD". fastText .vec files start with a
    "count dim" header line, which is skipped. Only the needed words are kept,
    so a several-GB file fits in memory. Our tokens are lowercase, so a cased
    file's "BBC" is stored as "bbc" when there is no lowercase entry.
    """
    vectors = {}
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            word, _, rest = line.rstrip().partition(" ")
            if not rest or " " not in rest:        # header line or empty line
                continue
            if word in words:
                vectors[word] = np.asarray(rest.split(" "), dtype=np.float32)
            elif word.lower() in words and word.lower() not in vectors:
                vectors[word.lower()] = np.asarray(rest.split(" "), dtype=np.float32)
    return vectors


@lru_cache(maxsize=2)
def dataset_vectors(path):
    """The vectors of every token in dataset.csv's titles, read once per process
    (a 5-fold run needs them 5 times). Only the titles are looked at, never a
    label, so nothing leaks."""
    from utils.data import TEXT, load_data
    titles = load_data()[TEXT]
    words = {tok for t in titles for tok in tokenize(t)}
    vectors = load_vectors(path, words)
    if not vectors:
        raise ValueError(f"no vectors for the dataset's words found in {path}")
    coverage = np.mean([tok in vectors for t in titles for tok in tokenize(t)])
    print(f"word vectors: {len(vectors)} of {len(words)} token types found, {coverage:.1%} of all tokens covered")
    return vectors
