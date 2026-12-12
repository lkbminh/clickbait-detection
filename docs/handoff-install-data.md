# Handoff: install the outside datasets

## Goal

Download, check, filter and convert outside clickbait datasets into one common format, so later
training runs can add them to YTClickbait. **This task only installs data. It does not train or change
models or splits.** Training with this data is covered by `docs/handoff-training.md`.

The final outputs are:
- `data/external.csv`: labelled rows from every source, after filtering
- `data/external_unlabelled.csv`: unlabelled YouTube videos (kept apart, so they can never be used as
  labels by mistake)
- `data/external_manifest.json`: for each source, where it came from, its license or terms, the download
  date, and row counts before and after each filter
- raw files in `data/external/<source>/raw/`, and re-downloaded thumbnails in
  `data/external/<source>/thumbnails/<video_id>.jpg`

`data/` is git-ignored, so nothing here gets committed.

## Context (decided with the user, don't re-open)

- **Project:** YouTube clickbait detection on YTClickbait21K. After `src/prepare.py`, that's 18,616 English
  videos from 35 channels, 40.6% clickbait. Text models read the cleaned title (`title_clean`); the image
  model (ViT) reads the thumbnail.
- **Why outside data:** only 35 channels. Outside data adds variety to training.
  - Labelled YouTube videos may later also add **test** channels.
  - Headline and tweet data can only ever be training data.
- **English only:** apply the project's own `is_english()` from `src/prepare.py` to every source's titles
  or headlines, so outside data is filtered exactly like YTClickbait.
- **Labels differ between sources.** YTClickbait annotators judged title and thumbnail together. Keep
  each row's `source` and `label_kind` so later training can weight or remove sources individually.

## Rules for downloads

- **Untrusted data.** Each source gets its own new folder `data/external/<source>/raw/`. Write all
  conversion code in `src/get_external.py` (or `src/external/`), never inside a download folder. Run
  Python with `-I` when reading downloaded files. **Never run code from a downloaded repo, never
  `pickle.load` / `joblib.load` / `torch.load` downloaded files, never `pip install` from them.** Read
  only data files (csv, jsonl, txt, gz, images).
- **Network.** In an earlier session the web-fetch tool refused github.com, huggingface.co, webis.de and
  zenodo.org, and later DNS lookups failed too. Test first (e.g. `curl -sI <url>`). If a source can't be
  reached, **ask the user to download it manually** into `data/external/<source>/raw/`, telling them the
  exact URL and folder. Then continue from the files.
- **Accounts and requests are the user's.** Kaggle logins, Google Drive downloads that need sign-in, and
  the Zenodo access request for Zannettou must be done by the user. Never fill in forms or request access
  on their behalf.
- **Respect the terms.** Record each source's license or terms in the manifest. Restricted data
  (Zannettou) must not be uploaded or shared anywhere, e.g. not to the user's Hugging Face repo.
- **Thumbnails** are re-downloaded from `https://i.ytimg.com/vi/<video_id>/<size>.jpg`. Try
  `maxresdefault`, then `sddefault`, then `hqdefault`, as `notebook/url_tester.ipynb` does.
  - Treat files under 2 KB as missing; deleted videos return a placeholder.
  - Keep it polite: one request at a time with a short pause, and resume where you left off.
  - Record the size you got (training used `maxresdefault`, 1280×720).
  - Check free disk space first.

## Sources, in priority order

Status: **verified** = checked directly; **from search** = only seen in search summaries, so confirm the
files, fields, counts and license before writing a converter.

| # | `source` | Input | What it is | Access | Status |
|---|---|---|---|---|---|
| 1 | `stop_clickbait` | text | Chakraborty et al. 2016, ~32k news headlines, about half clickbait | GitHub `bhargaviparanjape/clickbait`: `dataset/clickbait_data.gz`, `dataset/non_clickbait_data.gz`, `dataset/README.txt`, `LICENSE` | File paths **verified**. Format and license unverified: read README.txt and LICENSE first. Label = which file a row is in. Kaggle's `amananandrai` clickbait set is a copy: **don't add both.** |
| 2 | `webis17` | text | Webis-Clickbait-17: 38,517 tweets from 27 US news publishers, 9,276 clickbait by majority, 5 annotators on a 4-point scale | Zenodo record 5530410 (webis.de/data/webis-clickbait-17) | From search. Expected `instances.jsonl` + `truth.jsonl` with `postText`, `truthClass`, `truthMean`. The test part may only be available via TIRA; take what's downloadable. Store `truthMean` as `soft_label`. |
| 3 | `webis16` | text | Webis-Clickbait-16: 2,992 tweets from top-20 news publishers (2014), 3 annotators, 767 clickbait | Zenodo record 3251557 (webis.de/data/webis-clickbait-16) | From search. Remove duplicates against `webis17`. |
| 4 | `checker` | text + image | CHECKER (ECML-PKDD 2021): 8,987 YouTube videos, **787 crowd-labelled** (clickbait thumbnail) | GitHub `XPandora/CHECKER`, `Data/` folder. Images are on Google Drive (link in README) | Repo **verified** by an earlier session (README, `model.py`, `loss.py`). The 787 → `label_kind=human`. The rest has Snorkel labels (`Data/unlabeled_data/train_generated_label.csv`) → `label_kind=weak`. Don't run its `label_generator.py`; just read the CSVs. |
| 5 | `thumbnailtruth` | text + image | ThumbnailTruth (2025): 2,843 videos from 8 countries; 1,359 misleading / 1,484 not | GitHub `wajihanaveed/ThumbnailTruth` (data, codebook, a subset of thumbnails) | From search. Label is "misleading thumbnail". Re-download the thumbnails not included. Many titles won't be English. |
| 6 | `zannettou` | text + image | Zannettou et al. 2018: **3,443 hand-labelled** videos, 17,648 labelled by channel, ~206k unlabelled records, classifier probabilities | Zenodo record 2546907, **restricted: the user requests access** | From search. The 3,443 → `human`. The 17,648 → `weak` (label from the channel). The 206k → `external_unlabelled.csv`. **Ignore the classifier probabilities.** If access isn't granted yet, skip it and note that in the manifest. |
| 7 | `ytc2021` | text + image | "Clickbait Detection in YouTube Videos" (arXiv 2107.12791): 8,219 videos, 3,919 clickbait / 4,300 not | Possibly service.tib.eu/ldmservice/dataset/youtube-clickbait-detection-dataset | From search; availability unknown. Find out whether labels are per video or per channel (per channel → `weak`). |
| 8 | `bollybait` | text + image | BollyBAIT (arXiv 2112.08611): 1,000 videos, 500 / 500, labelled from title, thumbnail and video | Unknown: check the paper | From search. Likely few English titles left after the filter. |
| 9 | `tactics_synth` | text | Real headlines plus LLM-written clickbait versions, tagged with tactics (arXiv 2509.10937) | GitHub `LLM-HITCS25S/ClickbaitTacticsDetection` | From search. `label_kind=synthetic`. Keep the pairing (original ↔ variant) in a `pair_id` column. |

**Unlabelled YouTube**, for `data/external_unlabelled.csv` only (later: choosing new channels for the
user to label, and further pretraining RoBERTa on YouTube titles):

| `source` | What | Access |
|---|---|---|
| `zannettou_unlabelled` | the ~206k records from #6 | with #6 |
| `trending_kaggle` | Kaggle "Trending YouTube Video Statistics" (`datasnaek/youtube-new`, 2017–18). US, GB, CA files only | Kaggle account (the user) |
| `trending_global` | Global YouTube Trending Dataset 2022–2025 (ICWSM), 104 countries; English-speaking countries' feeds only | Find the data link in the paper |

**Not installing** (decided): MVD (labels inferred, not human); azavalny's set (~200 videos); the Upworthy
archive (click-through A/B tests, a different task); the "Click it or Leave it" merged set (overlaps the
sources above); all non-English datasets (BaitBuster-Bangla, BanglaBait, RoCliCo, CLIC, etc.).

**Ask the user:** whether to add the 848 thumbnails of the 5 Bangla channels `prepare.py` drops (CTV
BANGLA, Nadir On The Go - Bangla, TV9 Bangla, আলোর পথ, খেলাযোগ). They're already on disk in
`data/thumbnail/`, and thumbnails have no language, but the user asked for English-only datasets.

## Output format

`data/external.csv`, one row per item:

| Column | Meaning |
|---|---|
| `source` | as in the tables above |
| `item_id` | unique, e.g. `webis17:<tweet id>`, `checker:<video id>` |
| `video_id`, `channel_id`, `channel_name` | for YouTube sources (empty otherwise) |
| `group_id` | channel id for YouTube; publisher if a text source has one; otherwise `source` |
| `title`, `title_clean` | `title_clean = utils.text.normalise(title)`, the same cleaning as `dataset.csv` |
| `thumbnail_path` | relative to `data/`, empty if none or not found |
| `final_label` | 0/1, clickbait = 1 |
| `soft_label` | 0–1 where the source has graded labels (Webis `truthMean`), else empty |
| `label_kind` | `human`, `weak`, or `synthetic` |
| `label_meaning` | short: `clickbait_video`, `clickbait_headline`, `clickbait_tweet`, `misleading_thumbnail`, `clickbait_thumbnail` |
| `pair_id` | for `tactics_synth`, empty otherwise |
| `year` | upload or publish year if known |

`data/external_unlabelled.csv` has the same columns without the label ones.

## Filters, in this order (count rows dropped by each, per source, into the manifest)

1. Empty or unparseable titles.
2. `is_english(title_clean)`, imported from `src/prepare.py` (don't copy it).
3. **Rows from the 35 YTClickbait channels.** Drop rows whose `channel_id` (or, if missing, channel name)
   matches one in `data/dataset.csv`, **and also** the 5 Bangla channels and every other channel in
   `data/data.csv`.
4. **Near-duplicates of YTClickbait titles.** Drop rows whose `near_dup_key(title_clean)` (from
   `src/prepare.py`) matches any title in `data/dataset.csv`.
5. **Duplicates across sources:** same `near_dup_key`. Keep the copy from the higher-priority source in
   the table above, and record what was removed.

## Acceptance checks (show these to the user)

- A table per source: rows downloaded, rows after each filter, clickbait share, `label_kind` counts, and
  thumbnails found / missing (YouTube sources).
- 10 random rows per source, printed, so the user can check the labels look right.
- No `channel_id` in `external.csv` or `external_unlabelled.csv` appears in `data/data.csv`. No
  `near_dup_key` matches `data/dataset.csv`.
- Rerunning `get_external.py` doesn't re-download what's already on disk and produces the same CSVs.
- `data/dataset.csv` and everything under `results/` and `models/` is unchanged.

## Environment notes

- `huggingface_hub` 2.6.0 and its `hf` CLI are installed. `requests` and `pandas` are available.
- `src/prepare.py` imports at module level only `re`, `unicodedata`, `pathlib`, `numpy`, `pandas`,
  `sklearn` and `utils.text`, so importing `is_english` and `near_dup_key` from it is cheap (run with
  `src/` on `sys.path`).
- Only commit or push if the user asks.
