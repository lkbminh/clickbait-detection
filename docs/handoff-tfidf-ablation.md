# Handoff: train the controlled TF-IDF + ViT ablation

## Task

Train `tfidf_vit_fusion` with its **new default head** on the 5 channel folds and report the
scores. **The code is already done and tested. Do not change any code.** This is a training run
only.

## Background (for the report back)

The report uses TF-IDF + ViT as an ablation of `mlp_fusion`: "do RoBERTa features matter inside
fusion?" The original run, `tfidf_vit_fusion_saved` (F1 0.800 ± 0.097), used a different head
from `mlp_fusion` (F1 0.846 ± 0.080), so the comparison changed several things at once.
`src/models/tfidf_vit_fusion.py` now has a `--head` option:

| | `--head mlp` (new default) | `--head deep` (the original run) |
|---|---|---|
| Head | LayerNorm on the ViT CLS, concat, V + 768 → **256** → **1**, GELU, dropout 0.3, sigmoid | concat, V + 768 → 512 → 128 → 2, GELU, dropout 0.3, softmax |
| Trained parameters (V = 10,000) | 2,758,657 | 5,579,650 |

The `mlp` head is the `mlp_fusion` head with TF-IDF in place of RoBERTa. The only intended
difference is the text input. There is deliberately no LayerNorm on the TF-IDF vector: it is
already L2-normalised and almost all zeros. Old checkpoints without a `head` setting load as
`deep`, so the existing run and the demo notebook keep working.

## Before training

1. **Get the code.** Pull the commit that adds `--head` to `tfidf_vit_fusion`. Check that
   `.\.venv\Scripts\python.exe src/train.py tfidf_vit_fusion --help` lists `--head {mlp,deep}`.
   If it doesn't, stop and ask the user to push the change.
2. **Run the tests.** `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` must show
   13 tests, all passing.
3. **Check the ViT checkpoints.** `models/channel/vit_b16/fold0` … `fold4` must all exist, and
   they must be **the same ViT checkpoints** the original `tfidf_vit_fusion_saved` run used.
   **Do not retrain the ViT.** If any fold is missing, stop and ask the user.
4. **Match the original settings.** If `models/channel/tfidf_vit_fusion_saved/run.json` exists,
   check that its settings (`max_features` 10000, `min_df` 2, `ngram_max` 2, lr, epochs, patience,
   weight decay, batch size, dropout) match the defaults the command below uses. They should. If
   anything other than the head and `hidden_dim` differs, pass the original value explicitly.

## Train

Use the GPU machine where the earlier fusion runs were made. Expect about 14 minutes per fold,
so **about 70 minutes** in total. From the project root (PowerShell):

```powershell
.\.venv\Scripts\python.exe src/train.py tfidf_vit_fusion --head mlp --encoder-source saved --run-name saved_mlphead --cache-dir data/cache/fusion --checkpoint-dir data/cache/fusion_training
```

- The run is named `tfidf_vit_fusion_saved_mlphead`. Its rows are added to
  `results/tfidf_vit_fusion.csv` next to the old ones, and its predictions go to
  `results/predictions/tfidf_vit_fusion_saved_mlphead__channel.csv`.
- **Keep `--run-name saved_mlphead` exactly.** Using `--run-name saved` would overwrite the
  original run.
- If the run is interrupted, re-run **the same command** with `--resume` added.
- Don't re-run or overwrite any other run, and don't edit other rows of the results files.
- Ask the user before committing or pushing.

## Report back

1. **Per-fold F1, precision, recall, accuracy and ROC-AUC** for the new run, plus mean ± std,
   next to these reference F1 scores:

   | Fold | `mlp_fusion_saved` | `tfidf_vit_fusion_saved` (deep head) |
   |---|---|---|
   | 0 | 0.793 | 0.767 |
   | 1 | 0.984 | 0.965 |
   | 2 | 0.788 | 0.724 |
   | 3 | 0.839 | 0.739 |
   | 4 | 0.824 | 0.806 |
   | **Mean ± std** | **0.846 ± 0.080** | **0.800 ± 0.097** |

2. **Run details:** the number of folds where the new run scores below `mlp_fusion_saved`,
   plus `trainable_params` (expect 2,758,657), `tfidf_features` and `best_epoch` per fold.
3. **Interpretation:**
   - If the new run stays near 0.80, the gap to `mlp_fusion` comes from the text features:
     RoBERTa matters.
   - If it moves close to 0.846, the head explained much of the gap, and the report's ablation
     claim needs softening.
