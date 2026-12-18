"""Evaluation metrics and training report helpers."""
import json
from datetime import datetime, timezone
from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from .config import REPORT_PATH, SENTIMENTS


def evaluate_predictions(y_true: list[str], y_pred: list[str]) -> dict:
    """Return accuracy, macro F1, per-class scores and a confusion matrix."""
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "per_class": classification_report(
            y_true, y_pred, labels=SENTIMENTS, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=SENTIMENTS).tolist(),
        "labels": list(SENTIMENTS),
    }


def build_report(bundle: dict, holdout: dict | None = None) -> dict:
    """Assemble a JSON-serialisable training report."""
    return {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "selected_model": bundle["model_name"],
        "candidate_metrics": bundle["metrics"],
        "holdout": holdout or {},
        "n_train": bundle["n_train"],
        "labels": bundle["labels"],
    }


def write_report(report: dict, path: Path = REPORT_PATH) -> Path:
    """Save the training report as JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path
