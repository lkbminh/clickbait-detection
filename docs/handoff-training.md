# Handoff: training pipeline with outside data

## Goal

Make training as simple as possible while meeting the goals the user agreed on:

1. **Evaluate on channels the model never saw.** No channel is in both training and validation/test.
2. **One reportable number:** a single pooled confusion matrix and F1 over all 35 channels, with a
   channel-level 95% CI.
3. **Outside data only in training.** Each source is judged **with vs without** by a paired comparison,
   and kept only if it helps.
4. **Save only the final model** (no "best fold" weights), trained on (almost) all channels plus the
   kept outside data. The Colab notebook uses it.

### ViT: skip for now (user's decision)

**Don't train the ViT (`vit`) in this task:** no evaluation runs, no `--final`, no thumbnail outside data.
- Fusion uses the **existing** ViT predictions, `results/predictions/vit_b16__channel.csv` (5 folds,
  pooled F1 0.784). The mean fusion only needs predictions, so a new text run can be fused with them.
- The deployed ViT stays the existing `models/channel/vit_b16/` (fold 1). Final models are built for the
  text models only.
- Write the outside-data code generically (it selects rows by the model's input column), so the ViT can
  use thumbnail sources later. Just don't run it.

## The whole pipeline

```
1. train.py <model> [--extra SOURCES]   5 channel folds → predictions only (no weights saved)
2. compare.py <run A> <run B>          paired difference with a channel-bootstrap CI → keep or drop a source
3. fusion.py --members ...             mean of the chosen text model + the EXISTING ViT predictions
4. report.py <runs...>                 pooled confusion matrix, F1/P/R/accuracy, CI, baselines
5. train.py <model> --final [--extra]  train once on all channels + kept sources → models/final/<run>/
```

The same 5 channel folds serve both experiments (steps 1–3) and the report (step 4), so there's one
evaluation path. Fold models are never saved, and only step 5 writes weights.

## Data split

**Nothing is re-split.** The folds already exist as the `fold` column of `data/dataset.csv` (made by
`prepare.py: channel_folds()`). Every channel sits entirely in one fold, and the folds were chosen to have
similar sizes and clickbait shares:

| Fold | Videos | Channels | Clickbait |
|---|---|---|---|
| 0 | 3,917 | 6 | 40.1% |
| 1 | 3,444 | 8 | 39.6% |
| 2 | 3,501 | 7 | 41.3% |
| 3 | 3,560 | 6 | 40.6% |
| 4 | 4,194 | 8 | 41.5% |
| total | 18,616 | 35 | 40.6% |

### The outside data (`data/external.csv`)

The outside data is **not split**. It's a training-only pool: every row selected for a run is added to
the training part of **every** round, and of the final model. It never appears in val or test.

**Why this is safe:**
- val and test must measure YouTube channels the model has never seen;
- the outside rows contain none of the 40 channels in `data/data.csv`, and no near-duplicates of
  `dataset.csv` titles (filtered at install, checked again at load);
- so adding them to training can't leak any test channel, in any round.

**Which rows a run gets** (`load_external`, task 1):

| Filter | Default | Option |
|---|---|---|
| `source` | none; YTClickbait only | `--extra SRC [SRC ...]` |
| `label_kind` | `human` only | `--extra-kinds human weak synthetic` |
| Rows per source | all | `--extra-cap N` (random N per source, seed `SEED`) |
| Input | rows where the model's input column is filled: `title_clean` for text models | automatic |

**For the text models** (all of them for now; see "ViT: skip for now"):
- use sources whose `label_meaning` is `clickbait_headline`, `clickbait_tweet` or `clickbait_video`, e.g.
  `stop_clickbait`, `webis17`, `webis16`, `zannettou`, `ytc2021`, `bollybait`, `tactics_synth`
  (`synthetic` kind);
- thumbnail-label sources (`thumbnailtruth` = `misleading_thumbnail`, `checker` = `clickbait_thumbnail`)
  judge the image, not the title. Leave them out of text runs unless the user asks.

**Size balance.** YTClickbait gives ~11,000 training videos per round. Outside text sources can be
several times that (e.g. Webis-17 ~38k and Stop Clickbait ~32k before filtering), which could drown out
the YouTube rows.
- Start uncapped, one source at a time.
- If a large source hurts in `compare.py`, retry it with `--extra-cap` near the YouTube training size
  (e.g. `--extra-cap 11000`) before dropping it.

**Print the composition of every round** at the start of the round:
- YTClickbait train / val / test rows and their clickbait shares;
- outside rows per source, and their clickbait shares.

### Evaluation runs (`--scheme channel`, the default): 5 rounds

```
round:      fold 0   fold 1   fold 2   fold 3   fold 4     outside data (--extra)
  0         TEST     val      train    train    train      → train
  1         train    TEST     val      train    train      → train
  2         train    train    TEST     val      train      → train
  3         train    train    train    TEST     val        → train
  4         val      train    train    train    TEST       → train
```

| Part | Contents | Used for |
|---|---|---|
| train | 3 YTClickbait folds (~60% of videos, ~21 channels) **+ all selected outside rows** (the same rows every round) | Fitting the model: vocabulary, TF-IDF, embeddings, weights |
| val | 1 YTClickbait fold (~20%, ~7 channels), **no outside rows** | Choosing settings, early stopping, SVM calibration |
| test | 1 YTClickbait fold (~20%, ~7 channels), **no outside rows** | One prediction per video, saved; pooled over the 5 rounds for scores |

The val and test parts of a run **with** `--extra` are exactly those of the same run without it, so the
two runs can be compared video by video (`compare.py`). Every video gets exactly one test prediction,
from a model that never saw its channel.

### Final model (`--final`): 1 round

| Part | Contents | Used for |
|---|---|---|
| train | All YTClickbait channels except the val group (~90% of videos) **+ the outside rows kept by the experiments** (same `--extra`, `--extra-kinds`, `--extra-cap` as the winning evaluation run) | Fitting the deployed model |
| val | A fixed group of whole YTClickbait channels, ~10% of videos, clickbait share near 40.6%, chosen once by size and label share only. **No outside rows** | Choosing settings, early stopping, SVM calibration |
| test | none | Performance comes from the evaluation runs (the pooled CV score) |

### Kept as it is: `--scheme random`

The existing random video-level train/val/test split (`random_split` column, channels shared across
parts). It's used only in the report, as a contrast: on this split, a channel's majority label alone
scores F1 0.918. No new runs are needed on it.

### Decisions behind this design (don't re-open)

- **There is no separate "holdout" split.** An earlier handoff (`docs/handoff-holdout-split.md`, now
  deleted) planned one for experiments. It's dropped because:
  - one scheme means less code (no `prepare.py` change, no dataset-fingerprint problem);
  - comparisons pooled over 35 channels are more precise than over 7;
  - the 9 text models take about 16 min for all 5 folds.

  The ViT would be the slow one (~70 min for 5 folds), but it isn't trained in this task (see "ViT: skip
  for now").
- **The 5 fold models are measuring tools.** They produce one prediction per video, from a model that
  never saw that video's channel, and are then discarded.
- **The final model trains on all channels except a small fixed validation group** (~10% of videos,
  whole channels). That group is used for early stopping, choosing settings and SVM calibration, exactly
  as in the fold runs. This keeps every model's `fit(train, val)` unchanged.

  The alternative, training on 100% with settings copied from the folds, would need a "no validation"
  path in every model class. It's not worth it for ~10% of channels.
- **Fusion is the plain mean** of member probabilities. It needs no fitting and beat the learned stacker
  (RoBERTa+ViT: mean F1 0.840 vs stack 0.826). `fusion.py` already computes both; the report and the
  final model use the mean.
- **The `random` scheme stays as it is.** It's only used in the report, as a contrast showing how much
  knowing the channel inflates scores.
- **Simplest outside-data handling first:**
  - each source is added as-is, with hard labels (`final_label`);
  - only `label_kind=human` rows by default;
  - an optional cap on rows per source.

  No per-row loss weights and no soft labels unless an experiment shows they're needed.

## Data

- `data/dataset.csv` (from `src/prepare.py`, **unchanged**): 18,616 videos, 35 channels, 40.6% clickbait.
  The columns used are `title_clean`, `thumbnail_path` (relative to `data/`), `final_label`, `channel_id`
  and `fold` (0–4, whole channels).
- `data/external.csv` (from the data-install task, see `docs/handoff-install-data.md`): columns `source`,
  `item_id`, `video_id`, `channel_id`, `channel_name`, `group_id`, `title`, `title_clean`,
  `thumbnail_path` (relative to `data/`), `final_label`, `soft_label`, `label_kind`
  (`human`/`weak`/`synthetic`), `label_meaning`, `pair_id`, `year`.
  - **Check first:** this data was installed on the training machine. Confirm the file exists there and
    has these columns. If they differ, adapt the loader, not the data.
  - `data/external_unlabelled.csv` is **never** used for training here.

## Current code (what to build on)

- `src/utils/data.py: iter_splits(df, scheme)` yields `(fold, train_mask, val_mask, test_mask)`.
  - `"channel"`: round k tests on fold k, validates on fold (k+1) % 5, trains on the other 3.
  - `"random"`: one round, `fold = -1`.
- `src/utils/experiment.py: run_experiment(make_model, scheme, save, keep, ...)` is the fold loop:
  - each round builds a new model (`make_model()`, seed `SEED + fold`), then
    `fit(train, val)` → `predict(test)` and `predict(val)`;
  - it writes `results/<results_file>.csv` (one row per round),
    `results/predictions/<run>__<scheme>.csv` and `results/predictions/val/<run>__<scheme>.csv`;
  - with saving on, it keeps the weights of the round with the best test F1 (`--keep best`) in
    `models/<scheme>/<run>/` plus `run.json`.
  - `utils/results.py: save_results` **replaces** earlier rows with the same run name and scheme.
- Model interface (`src/models/base.py`): `fit(train, val)`, `predict(data)`, `save(folder)`,
  `load(folder)`, `name` (the run name), `input_column` (`title_clean`, or `thumbnail_path` for the ViT),
  `results_file`. The registry is in `src/models/__init__.py`: keys `lr nb dt rf linear_svm rbf_svm
  xgboost lstm transformer vit`.
- `src/fusion.py`: for each fold, mean and LR stack of members' predictions → `results/fusion.csv` and
  prediction files named `<name>_mean` / `<name>_stack`.
- `src/predict.py`: `load_model(run, scheme)` reads `run.json` and loads the kept round. The notebook
  `notebook/url_tester.ipynb` loads `channel` and `random` runs through it.
- **Existing results are the baselines.** `results/predictions/<model>__channel.csv` exist for all 10
  models and the fusions, e.g. `roberta+vit_mean` pooled F1 0.839, confusion matrix 9,889 / 1,162 /
  1,255 / 6,310 (TN / FP / FN / TP). Don't delete them.

## Tasks

### 1. Outside data in the fold loop

- `utils/data.py`: add `load_external(sources, column, kinds=("human",), cap=None)`. It returns
  `data/external.csv` rows where:
  - `source` is in `sources`;
  - `label_kind` is in `kinds`;
  - `column` (the model's `input_column`) is non-empty. So text sources never reach the ViT, and only
    rows with a thumbnail do.

  `cap` = at most that many rows per source, sampled with `SEED`. Rename `item_id` to `video_id` (or add
  it), so prediction frames stay uniform.

  **Leakage guard that fails loudly:** raise if any returned `channel_id` is in `data/data.csv`, or any
  `near_dup_key(title_clean)` (from `prepare.py`) matches a `dataset.csv` title.
- `run_experiment`: new arguments `extra=None, extra_kinds=("human",), extra_cap=None`. Each round's
  **training part** is `pd.concat([df[train], extra_rows])`. Validation and test stay `dataset.csv` rows
  only. Assert that every val/test `video_id` is in `dataset.csv`.
- **Run names record the outside data:** `<model name>+<source>+<source>` (sources sorted), plus
  `+cap<N>` / `+weak` / `+synthetic` when those options differ from the defaults. Use it for the results
  rows, prediction files and weights folder. Without the tag, `save_results` would overwrite the baseline.
- `train.py`: options `--extra SRC [SRC ...]`, `--extra-kinds`, `--extra-cap`. Add them to `RUN_OPTIONS`
  so they aren't passed to model constructors.
- **LSTM / embedding gotcha:** `utils/text.py: dataset_vectors()` loads GloVe vectors only for tokens in
  `dataset.csv` titles. Extend it to the external titles too (a second cached call, or a union).
  Otherwise outside words get random embeddings.

### 2. Fold runs save no weights

- With `scheme="channel"`, `run_experiment` saves predictions and scores only. Remove `--keep` and the
  best-fold logic, and drop `--no-save` (nothing to turn off any more).
- Existing folders in `models/channel/` and `models/random/` are **not** deleted. The current notebook
  still uses them until step 5 is done.
- The `random` scheme: same, no weights.

### 3. `src/compare.py`

`compare.py <run A> <run B> [--scheme channel]`:
- reads both test prediction files, inner-joins on `video_id`, adds `channel_id` from `dataset.csv`;
- prints for each run F1 / precision / recall / accuracy (threshold 0.5), and the F1 difference B − A
  with a 95% CI from a **channel bootstrap**: resample the 35 channels with replacement, 2,000 times,
  the same resample for both runs;
- also prints per-channel accuracy side by side and how many channels improved or got worse.

**Decision rule** (state it in the output): a change is kept only if the CI lower bound is above 0.

**Sanity check:** `compare.py roberta-base roberta-base` gives a difference of 0 with CI [0, 0].

### 4. `src/report.py`

`report.py <run> [<run> ...]` prints, for each run:
- the pooled confusion matrix;
- F1 / P / R / accuracy;
- a channel-bootstrap 95% CI for F1;
- fold mean ± std of F1.

Plus two baselines:
- "always clickbait" on the channel scheme (F1 0.578);
- for the random scheme if requested, "each channel's majority label from training" (F1 0.918).

It also writes `results/report.csv`.

**Check:** `report.py roberta+vit_mean` reproduces F1 0.839 and the confusion matrix above.

### 5. Final model: `train.py <model> --final [--extra ...]`

- `iter_splits(df, "final")`: one round, `fold = -1`.
  - **val** = a fixed group of whole channels, about 10% of videos, with a clickbait share close to
    40.6%. Choose it deterministically, like `prepare.py: channel_folds()` (try many seeds, lowest cost
    on size and label share), **never by model results**.
  - **train** = all other channels, plus the outside rows.
  - **test** = empty.
- `run_experiment` with an empty test part: skip test scoring and prediction files. Still save val
  predictions and a results row (with `val_f1`). Save the weights to `models/final/<run>/` (no fold
  subfolder) plus `run.json` with `best_fold: -1` and `folds: [-1]`, so `predict.load_model` works
  unchanged. Write to a `.partial` folder and swap it in at the end, as today.
- Only setups chosen in steps 1–3 go through this.

### 6. Notebook and Colab (ask the user before changing these)

- `notebook/url_tester.ipynb`: load the `final` text runs plus the **existing** ViT
  (`load_model("vit_b16", "channel")`, since there's no final ViT yet), and show each model plus the
  **mean** fusion. Drop the stacker refit and the channel/random side-by-side, or keep `random` as a
  second column if the user wants it.
- The Colab setup cell finds runs needing weights by looking for `models/*/*/` folders whose `run.json`
  is in git. So commit `models/final/<run>/run.json` (and tokenizer/config JSONs, as was done for
  `models/channel/`). The user uploads the weights to the Hugging Face repo `aoimiya/clickbait-models`
  under `final/<run>/`.

## Experiment plan (for the user, once tasks 1–4 work)

1. **Pipeline check:** `train.py lr` with no `--extra`. Fold F1s must equal those in `results/lr.csv`
   (LR is deterministic). This shows the refactor didn't change baseline behaviour.
2. **Text sources, one at a time, cheap models first:**
   - `train.py lr --extra stop_clickbait`, then `compare.py lr_tfidf lr_tfidf+stop_clickbait`;
   - the same for `nb`;
   - then add the next source on top of what was kept: `webis17`, `webis16`, `zannettou`, `ytc2021`,
     `bollybait`, and last `tactics_synth` (with `--extra-kinds human synthetic`);
   - only sources that were actually installed (check the manifest).

   Thumbnail-label sources (`thumbnailtruth`, `checker`) are left out of text runs unless the user asks
   (see "The outside data").
3. **RoBERTa** with the text sources that helped LR or NB, compared against the `roberta-base` baseline.
   ~1.5 min per fold on GPU.
4. **Fusion with the existing ViT predictions** (no ViT training):
   `fusion.py --members <best text run> vit_b16 --name best`, then `compare.py roberta+vit_mean best_mean`.
5. **Report:** `report.py` on the final fusion and its members (and the baseline runs, for context).
6. **Final:** `train.py <model> --final --extra <kept sources>` for the chosen **text** model(s) only,
   then task 6. The ViT stays the existing one.

**Always ask the user before** long GPU runs (RoBERTa) and before notebook or Hugging Face changes.

## Acceptance checks

- `train.py lr` (no extra) reproduces `results/lr.csv` fold F1s exactly. No new folders appear in
  `models/`.
- With `--extra`, the val/test `video_id`s in the prediction files equal those of the baseline run.
  `results/<file>.csv` gains rows under the tagged run name, and the baseline rows are unchanged.
- The leakage guard raises on a deliberately bad row (unit-test style check, then remove it).
- `compare.py` sanity check gives 0 / [0, 0]. `report.py roberta+vit_mean` gives 0.839 and
  9,889 / 1,162 / 1,255 / 6,310.
- `train.py lr --final` creates `models/final/lr_tfidf/` (`model.joblib`, `run.json`), and
  `predict.py lr_tfidf --scheme final "Some title"` prints a probability (add `final` to `--scheme`
  choices).
- The `final` validation group is printed: its channels, share of videos, and clickbait share.

## Environment and gotchas

- Use the project's venv Python: `.venv/Scripts/python.exe` on Windows, `.venv/bin/python` on
  macOS/Linux.
  - RoBERTa and the ViT need a CUDA GPU for reasonable times. The code uses `cuda` or `cpu`, not Apple
    `mps`.
- `requirements.txt` lacks `xgboost` and `torchvision`, though both are imported. Versions the saved
  models were made with: scikit-learn 1.9.1, xgboost 3.4.1, transformers 5.27.0, torch 2.15.0,
  torchvision 0.29.2.
- On macOS, xgboost and torch in one process can hang unless `OMP_NUM_THREADS=1`. Scripts run one model
  per process, so it rarely matters.
- `data/thumbnail/` is lowercase on disk while `prepare.py` looks for `data/Thumbnail/`. This only works
  on case-insensitive filesystems. Not an issue unless `prepare.py` is rerun (it shouldn't be).
- Only commit or push when the user asks.

## Later (not this task)

- Soft labels (Webis `truthMean`) and per-source loss weights, if hard labels plus caps aren't enough.
- `external_unlabelled.csv`:
  - choosing ~30 new channels for the user to label as an extra test set;
  - further pretraining RoBERTa on YouTube titles.
- Label check: WatchMojo (7% clickbait) vs BRIGHT SIDE (95%) have similar list-style titles. Unseen-
  channel accuracy is 29% and 30%.
