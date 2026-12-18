"""Train the ABSA sentiment model and write the training report."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from absa.config import MODEL_PATH, REPORT_PATH  # noqa: E402
from absa.data import generate_clauses, save_json  # noqa: E402
from absa.evaluate import build_report, write_report  # noqa: E402
from absa.models import save_bundle, train_and_select  # noqa: E402


def main() -> int:
    clauses = generate_clauses(n=1800)
    save_json(clauses, ROOT / "data" / "clauses.json")

    bundle = train_and_select(clauses)
    save_bundle(bundle, MODEL_PATH)

    # Holdout scores come from the comparison split, before the refit on all rows.
    selected = bundle["model_name"]
    holdout = {
        "accuracy": bundle["metrics"][selected]["accuracy"],
        "macro_f1": bundle["metrics"][selected]["macro_f1"],
        "note": "stratified 20% holdout, before refit on all rows",
    }

    report = build_report(bundle, holdout)
    write_report(report, REPORT_PATH)
    print(json.dumps({
        "selected": bundle["selected"],
        "candidates": bundle["metrics"],
        "holdout": {"accuracy": holdout["accuracy"], "macro_f1": holdout["macro_f1"]},
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
