"""
Build the one dataset file that every model uses, text and image alike.

Run from the project root:
    .venv/Scripts/python.exe src/prepare.py

Input
    data/data.csv       the raw annotated videos (title, thumbnail, 3 annotator votes, ...)

Output
    data/dataset.csv    one row per video:

        video_id, channel_id, channel_name
        title           the original title
        title_clean     the title for the text models (step 1)
        thumbnail_url   the thumbnail on YouTube
        thumbnail_path  the thumbnail on disk, relative to data/ (data/Thumbnail/<video_id>.jpg or .webp)
        final_label     1 = clickbait, by majority vote of the 3 annotators (step 2)
        fold            0-4, channel-grouped cross-validation fold (step 5)
        random_split    train / val / test, random split for comparison (step 6)

    Text models read `title_clean`, image models read `thumbnail_path`; both
    use the same rows, `final_label` and `fold`, so their scores are measured
    on the same videos and can later be combined.


WHAT THIS SCRIPT DOES, AND WHY
==============================

1. Normalise characters  -> `title_clean`
   YouTube titles mix several Unicode versions of the same character: curly
   vs straight apostrophes (’ vs '), dashes (– — vs -), "…" vs "...", and
   "fancy" letters (𝗕𝗢𝗟𝗗). To a tokenizer these are different symbols, so
   "don’t" and "don't" would become two unrelated words. We map them to one
   plain form. We do NOT lowercase or remove punctuation, numbers or emojis:
   capitals, "!", "?", "$" and numbers are strong clickbait signals.

2. Label by majority vote  -> `final_label`
   Each video was labelled by 3 annotators; it is clickbait when at least 2
   of them said so. Every example counts the same in training.

3. Keep English titles only
   The text models are English. Two checks on `title_clean`:
   - at least 90% of its letters are Latin, which drops the Russian (A4) and
     Bangla channels;
   - in the main title (before the first "|"), common non-English function
     words ("el", "que", "della", "und", "ve", ...) outnumber English ones.
     This catches the Spanish, Italian, Romanian, ... TEDx talks. A looser
     rule also caught English titles ("Las Vegas", "LA's", "El Paso"), so
     the rule is deliberately strict: a few short foreign titles slip through.

4. Drop repeated titles
   Clickbait channels copy each other's titles ("I Built 5 SECRET Rooms
   You'd Never Find!" appears on three channels). If one copy is in training
   and another in the test set, the test only checks memory. For every group
   of near-identical titles (same text once case, digits and punctuation are
   ignored) spread over several channels, we keep the copies from the channel
   with the most of them. Then exact repeats within a channel (compilation
   channels reuse titles) are dropped, keeping the first.

5. Channel-grouped, stratified 5-fold split  -> `fold` (0 to 4)
   Most channels are almost all one label (BBC News: 0.1% clickbait,
   LankyBox: 99%). With a random split every test channel is also in
   training, and guessing the label from the channel alone gets F1 0.91.
   So every channel goes entirely into ONE fold, and the folds are chosen so
   each has about the same share of clickbait (StratifiedGroupKFold). A model
   is then always tested on channels it has never seen, which is what happens
   when a user pastes any YouTube link.

   How to use the folds (same rule for every model):
       for k in range(5):
           test  = fold == k
           val   = fold == (k + 1) % 5      # for early stopping / choosing C
           train = everything else          # the other 3 folds
       report the mean and std of F1, precision and recall over the 5 rounds.

6. Random split for comparison  -> `random_split` (train / val / test)
   80/20 stratified, then 10% of the 80% as validation (random_state=42).
   It measures "channels the model already knows"; the gap to the channel
   folds shows how much a model relies on recognising channels.
"""

import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from utils.text import normalise   # step 1, shared with the models so new titles get the same cleaning

DATA = Path(__file__).resolve().parent.parent / "data"
SEED = 42
N_FOLDS = 5
MIN_LATIN_SHARE = 0.9


# ---------------------------------------------------------------- step 1

# normalise() and its character map live in utils/text.py (imported above),
# because the models clean new titles with the same function.


# ---------------------------------------------------------------- step 2

def majority_label(df):
    """1 when at least 2 of the 3 annotators said clickbait."""
    votes = df[["annotation_label_1", "annotation_label_2", "annotation_label_3"]].sum(axis=1)
    return (votes >= 2).astype(int)


# ---------------------------------------------------------------- step 3

# Frequent function words of the other languages in the data. Words that are
# also common in English titles ("a", "in", "on", "die", "son") are left out.
FOREIGN_WORDS = set("""
    el la los las del que una por para como y qué más nuestro nuestra su sus es lo al
    il di della delle dello nel nella che gli è sono per alla verso senza
    não uma um os das dos com você ao
    le les des du est et avec dans pour une sur
    der das und ist mit nicht ein eine für zu dem den
    ve bir bu için ile nasıl
    și să cum ce sau spre
    se když jak
    dan yang ke dengan untuk
""".split())
ENGLISH_WORDS = set("the a an of to and in is it you i my we for on with this that what how why your are was be at from"
                    .split())


def latin_share(title):
    """Share of the title's letters that are Latin. 1.0 when it has no letters (emoji-only titles)."""
    letters = [c for c in title if c.isalpha()]
    if not letters:
        return 1.0
    return sum("LATIN" in unicodedata.name(c, "") for c in letters) / len(letters)


def looks_foreign(title):
    """Main title (before the first "|") dominated by non-English function words."""
    main = title.split("|")[0]
    words = re.findall(r"[^\W\d_]+", main.casefold())
    n_foreign = sum(w in FOREIGN_WORDS for w in words)
    n_english = sum(w in ENGLISH_WORDS for w in words)
    accented = sum(1 for c in main if c.isalpha() and ord(c) > 127)
    return ((n_foreign >= 2 and n_foreign > n_english)
            or (n_english == 0 and accented >= 1 and n_foreign >= 1)
            or (n_english == 0 and accented >= 2))


def is_english(title):
    return latin_share(title) >= MIN_LATIN_SHARE and not looks_foreign(title)


# ---------------------------------------------------------------- step 4

def near_dup_key(title):
    """Same key for titles that differ only in case, digits or punctuation."""
    t = re.sub(r"\d+", "#", title.casefold())
    return re.sub(r"\W+", " ", t).strip()


def drop_repeated_titles(df):
    """Keep one channel's copies of titles shared across channels, then drop exact repeats within a channel."""
    keys = df["title_clean"].map(near_dup_key)
    drop = []
    for _, g in df.groupby(keys):
        if g["channel_id"].nunique() > 1:
            # keep the channel with the most copies (ties: the first one in the file)
            keep_channel = g["channel_id"].value_counts().index[0]
            drop.extend(g.index[g["channel_id"] != keep_channel])
    n_cross = len(drop)
    df = df.drop(index=drop)
    exact = df.duplicated(["channel_id", "title_clean"])
    return df[~exact], n_cross, int(exact.sum())


# ---------------------------------------------------------------- step 5

def channel_folds(df):
    """Stratified 5-fold split by channel. Tries many shuffles and keeps the most balanced one.

    "Balanced" means folds of similar size and similar clickbait share. Only
    sizes and label shares are compared, never model scores, so picking the
    shuffle this way does not tune anything to the test set.
    """
    best, best_cost = None, np.inf
    for seed in range(200):
        sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        fold = np.empty(len(df), dtype=int)
        for k, (_, test_idx) in enumerate(sgkf.split(df, df["final_label"], groups=df["channel_id"])):
            fold[test_idx] = k
        stats = pd.DataFrame({"fold": fold, "y": df["final_label"].to_numpy()}).groupby("fold")["y"]
        size_spread = stats.size().std() / stats.size().mean()   # relative spread of fold sizes
        share_spread = stats.mean().std()                          # spread of clickbait shares
        cost = size_spread + 2 * share_spread
        if cost < best_cost:
            best, best_cost = fold, cost
    return best


# ---------------------------------------------------------------- step 6

def random_split(df):
    """80/20 stratified, then 10% of the 80% as validation."""
    idx_train, idx_test = train_test_split(df.index, test_size=0.2, random_state=SEED, stratify=df["final_label"])
    idx_train, idx_val = train_test_split(idx_train, test_size=0.1, random_state=SEED,
                                          stratify=df.loc[idx_train, "final_label"])
    out = pd.Series("train", index=df.index)
    out[idx_val] = "val"
    out[idx_test] = "test"
    return out


# ---------------------------------------------------------------- thumbnails

def thumbnail_relpath(video_id):
    """The thumbnail's path relative to data/. Thumbnails are .jpg or .webp; when
    none is on disk (yet), assume .jpg."""
    for ext in (".jpg", ".webp"):
        if (DATA / "Thumbnail" / f"{video_id}{ext}").exists():
            return f"Thumbnail/{video_id}{ext}"
    return f"Thumbnail/{video_id}.jpg"


# ---------------------------------------------------------------- main

COLUMNS = ["video_id", "channel_id", "channel_name", "title", "title_clean",
           "thumbnail_url", "thumbnail_path", "final_label", "fold", "random_split"]


def main():
    raw = pd.read_csv(DATA / "data.csv")
    df = pd.DataFrame({
        "video_id": raw["video_id"],
        "channel_id": raw["channel_id"],
        "channel_name": raw["channel_name"],
        "title": raw["title"],
        "title_clean": raw["title"].map(normalise),                         # 1
        "thumbnail_url": raw["thumbnail"],
        "thumbnail_path": raw["video_id"].map(thumbnail_relpath),
        "final_label": majority_label(raw),                                 # 2
    })
    n_raw = len(df)
    n_label_diff = int((df["final_label"] != raw["final_label"]).sum())

    english = df["title_clean"].map(is_english)                              # 3
    dropped_lang = df.loc[~english, "channel_name"].value_counts()
    df = df[english]

    df, n_cross, n_exact = drop_repeated_titles(df)                          # 4
    df = df.reset_index(drop=True)

    df["fold"] = channel_folds(df)                                           # 5
    df["random_split"] = random_split(df)                                    # 6

    df[COLUMNS].to_csv(DATA / "dataset.csv", index=False)

    # ---- summary
    print(f"rows: {n_raw} in data.csv -> {len(df)} in dataset.csv")
    print(f"  non-English dropped: {int(dropped_lang.sum())} "
          f"({', '.join(f'{c} {n}' for c, n in dropped_lang.head(8).items())}, ...)")
    print(f"  cross-channel copies dropped: {n_cross}, exact repeats within a channel dropped: {n_exact}")
    print(f"labels differing from data.csv's final_label: {n_label_diff}")
    print(f"titles changed by normalising: {(df['title'] != df['title_clean']).sum()}")
    print(f"clickbait share: {df['final_label'].mean():.1%}, channels: {df['channel_id'].nunique()}")
    n_found = sum((DATA / p).exists() for p in df["thumbnail_path"])
    print(f"thumbnails found under data/: {n_found} of {len(df)}\n")

    print("channel folds:")
    for k, g in df.groupby("fold"):
        channels = g.groupby("channel_name").size().sort_values(ascending=False)
        print(f"  fold {k}: {len(g):5d} rows, {g['final_label'].mean():.1%} clickbait, {len(channels)} channels: "
              + ", ".join(channels.index))
    print("\nrandom split:", df["random_split"].value_counts().to_dict())


if __name__ == "__main__":
    main()
