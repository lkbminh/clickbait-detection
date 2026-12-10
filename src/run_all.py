"""
Train every model, one after another (src/train.py for each).

    .venv/Scripts/python.exe src/run_all.py                 # everything
    .venv/Scripts/python.exe src/run_all.py lr lstm         # only these models
    .venv/Scripts/python.exe src/run_all.py --channel-only  # skip the random-split runs
    .venv/Scripts/python.exe src/run_all.py --text-only     # skip the ViT

One configuration per model, one kind of input features each:

    key          run name         input / features
    lr           lr_tfidf         word TF-IDF
    nb           mnb_tfidf        word TF-IDF            (naive Bayes needs non-negative features)
    dt           dt_tfidf         word TF-IDF
    rf           rf_tfidf         word TF-IDF
    linear_svm   linear_svm       character TF-IDF       (final_models)
    rbf_svm      rbf_svm          char TF-IDF -> SVD + style features (final_models)
    xgboost      xgboost          word + char TF-IDF -> SVD + style features (final_models)
    lstm         lstm_pretrained  GloVe 300-d word embeddings, fine-tuned (needs VECTORS)
    transformer  roberta-base     its own pretrained subword embeddings
    vit          vit_b16          the thumbnail (channel folds only: it is the slow one)

Each runs on the channel folds (channels never seen in training, the main
result) and on the random split (known channels; shows how much channel
recognition inflates scores).
"""

import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
VECTORS = SRC.parent / "data" / "vectors" / "glove.6B.300d.txt"

MODELS = [
    ("lr", []), ("nb", []), ("dt", []), ("rf", []),
    ("linear_svm", []), ("rbf_svm", []), ("xgboost", []),
    ("lstm", ["--vectors", str(VECTORS)]),
    ("transformer", []),
    ("vit", []),
]
SCHEMES = [[], ["--scheme", "random"]]
CHANNEL_ONLY = {"vit"}


def main():
    args = sys.argv[1:]
    keys = [a for a in args if not a.startswith("--")]
    todo = [(key, margs + scheme) for key, margs in MODELS for scheme in SCHEMES
            if (not keys or key in keys)
            and not (scheme and ("--channel-only" in args or key in CHANNEL_ONLY))
            and not ("--text-only" in args and key == "vit")]
    if any(key == "lstm" for key, _ in todo) and not VECTORS.exists():
        sys.exit(f"missing {VECTORS}: download GloVe 6B (glove.6B.300d.txt) first, for the LSTM")

    failed = []
    for i, (key, model_args) in enumerate(todo, 1):
        print(f"\n=== [{i}/{len(todo)}] {key} {' '.join(model_args)}", flush=True)
        start = time.time()
        result = subprocess.run([sys.executable, str(SRC / "train.py"), key, *model_args], cwd=SRC.parent)
        print(f"=== done in {time.time() - start:.0f}s (exit code {result.returncode})", flush=True)
        if result.returncode != 0:
            failed.append(f"{key} {' '.join(model_args)}")
    print("\nall done." if not failed else "\nfailed:\n  " + "\n  ".join(failed))


if __name__ == "__main__":
    main()
