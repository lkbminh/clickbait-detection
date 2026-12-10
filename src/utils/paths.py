"""Where everything lives, relative to the project root."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"          # dataset.csv, Thumbnail/, vectors/
RESULTS = ROOT / "results"    # scores (<file>.csv) and predictions/
WEIGHTS = ROOT / "models"     # trained models: <scheme>/<model>/ (not the code: that is src/models/)
