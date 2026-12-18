"""End-to-end review analysis: clause split -> aspects -> sentiment -> summary."""
from collections import Counter

from .aspects import find_aspects
from .config import MODEL_PATH, SENTIMENTS
from .data import generate_clauses
from .explain import top_terms
from .models import load_bundle, model_exists, save_bundle, train_and_select
from .preprocess import clean_text, split_clauses

_BUNDLE = None


def get_bundle() -> dict:
    """Load the trained bundle, or train and save one when it is missing."""
    global _BUNDLE
    if _BUNDLE is None:
        if model_exists(MODEL_PATH):
            _BUNDLE = load_bundle(MODEL_PATH)
        else:
            _BUNDLE = train_and_select(generate_clauses())
            save_bundle(_BUNDLE, MODEL_PATH)
    return _BUNDLE


def set_bundle(bundle: dict | None) -> None:
    """Override the cached bundle (used by tests)."""
    global _BUNDLE
    _BUNDLE = bundle


def predict_sentiment(texts: list[str], bundle: dict | None = None) -> list[dict]:
    """Predict sentiment and confidence for each clause text."""
    bundle = bundle or get_bundle()
    X = bundle["vectorizer"].transform(texts)
    model = bundle["model"]
    labels = model.predict(X)
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)
        conf = probs.max(axis=1)
    else:
        conf = [1.0] * len(texts)
    return [
        {"sentiment": str(label), "confidence": round(float(c), 4)}
        for label, c in zip(labels, conf)
    ]


def _overall(aspect_sentiments: dict[str, str]) -> str:
    """Majority vote over aspect sentiments, with a neutral tie-break."""
    if not aspect_sentiments:
        return "neutral"
    counts = Counter(aspect_sentiments.values())
    top = counts.most_common()
    if len(top) > 1 and top[0][1] == top[1][1]:
        return "neutral"
    return top[0][0]


def analyze_review(text: str, bundle: dict | None = None, explain: bool = False) -> dict:
    """Analyze one review and return clause, aspect and overall results."""
    bundle = bundle or get_bundle()
    clauses = split_clauses(text)
    if not clauses:
        return {
            "review": text,
            "clauses": [],
            "aspect_sentiments": {},
            "overall_sentiment": "neutral",
            "aspects": [],
        }

    preds = predict_sentiment(clauses, bundle)

    clause_rows = []
    aspect_sentiments: dict[str, str] = {}
    aspect_conf: dict[str, float] = {}
    for clause, pred in zip(clauses, preds):
        matches = find_aspects(clause)
        aspects = []
        for aspect, _keyword in matches:
            if aspect not in aspects:
                aspects.append(aspect)
            # Keep the most confident clause per aspect.
            if aspect not in aspect_conf or pred["confidence"] > aspect_conf[aspect]:
                aspect_sentiments[aspect] = pred["sentiment"]
                aspect_conf[aspect] = pred["confidence"]
        row = {
            "text": clause,
            "cleaned": clean_text(clause),
            "aspects": aspects,
            "sentiment": pred["sentiment"],
            "confidence": pred["confidence"],
        }
        if explain:
            row["evidence"] = top_terms(bundle, clause, pred["sentiment"])
        clause_rows.append(row)

    return {
        "review": text,
        "clauses": clause_rows,
        "aspect_sentiments": aspect_sentiments,
        "aspect_confidence": {k: round(v, 4) for k, v in aspect_conf.items()},
        "overall_sentiment": _overall(aspect_sentiments),
        "aspects": list(aspect_sentiments.keys()),
    }


def analyze_batch(texts: list[str], bundle: dict | None = None) -> list[dict]:
    """Analyze a list of reviews with one shared bundle."""
    bundle = bundle or get_bundle()
    return [analyze_review(text, bundle) for text in texts]


def model_info(bundle: dict | None = None) -> dict:
    """Return metadata about the active bundle."""
    bundle = bundle or get_bundle()
    return {
        "model_name": bundle["model_name"],
        "labels": bundle.get("labels", SENTIMENTS),
        "candidate_metrics": bundle.get("metrics", {}),
        "selected": bundle.get("selected", {}),
        "n_train": bundle.get("n_train"),
    }
