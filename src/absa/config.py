"""Central configuration for the aspect-based sentiment pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
MODEL_DIR = DATA_DIR / "model"
MODEL_PATH = MODEL_DIR / "absa_model.joblib"
REPORT_PATH = DATA_DIR / "training_report.json"
WEB_DIR = ROOT / "web"

SEED = 42

ASPECTS = [
    "battery",
    "screen",
    "camera",
    "price",
    "delivery",
    "packaging",
    "service",
    "app",
    "sound",
    "build",
]

SENTIMENTS = ["negative", "neutral", "positive"]
