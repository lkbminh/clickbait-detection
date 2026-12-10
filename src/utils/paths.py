"""Where everything lives, relative to the project root."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"          # dataset.csv, Thumbnail/, vectors/
RESULTS = ROOT / "results"    # scores (<file>.csv) and predictions/
WEIGHTS = ROOT / "models"     # trained models: <scheme>/<model>/ (not the code: that is src/models/)

# The project root holds the final_models package, whose feature classes the
# SVM / XGBoost models use. Saved models refer to them by module name, so it
# must be importable wherever a model is trained or loaded.
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
