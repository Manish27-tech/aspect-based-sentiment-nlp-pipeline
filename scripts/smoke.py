"""Smoke test: analyze sample reviews and print a short summary."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from absa.pipeline import analyze_review  # noqa: E402

SAMPLES = [
    "The battery lasts all day, but the camera takes blurry photos. Delivery was very fast.",
    "The screen is bright and sharp. The price is too high. Customer service was very helpful.",
    "The app crashes all the time and the packaging was torn and open.",
]


def main() -> int:
    for text in SAMPLES:
        result = analyze_review(text, explain=True)
        print(json.dumps({
            "review": text,
            "aspect_sentiments": result["aspect_sentiments"],
            "overall_sentiment": result["overall_sentiment"],
        }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
