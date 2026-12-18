"""Model explanations for linear sentiment models."""
import numpy as np

from .preprocess import clean_text


def _linear_estimator(model):
    """Return (estimator, classes) for linear or calibrated linear models."""
    if hasattr(model, "coef_") and hasattr(model, "classes_"):
        return model, list(model.classes_)
    calibrated = getattr(model, "calibrated_classifiers_", None)
    if calibrated:
        first = calibrated[0]
        est = getattr(first, "estimator", None)
        if est is not None and hasattr(est, "coef_"):
            return est, list(getattr(first, "classes_", []))
    return None, []


def top_terms(bundle: dict, text: str, predicted: str, k: int = 5) -> list[dict]:
    """Return the k tokens that push a clause toward the predicted class."""
    model, classes = _linear_estimator(bundle["model"])
    if model is None or predicted not in classes:
        return []
    vectorizer = bundle["vectorizer"]
    X = vectorizer.transform([text])
    coef = np.asarray(model.coef_)
    if coef.ndim == 1:
        weights = coef if len(classes) == 2 and predicted == classes[1] else -coef
    else:
        weights = coef[classes.index(predicted)]
    contributions = X.multiply(weights).tocsr()
    row = np.asarray(contributions.tocsr()[0].todense()).ravel()
    names = vectorizer.get_feature_names_out()
    order = row.argsort()
    out = []
    for idx in order[::-1]:
        value = float(row[idx])
        if value <= 0:
            break
        out.append({"term": str(names[idx]), "weight": round(value, 4)})
        if len(out) >= k:
            break
    return out


def cleaned_tokens(text: str) -> list[str]:
    """Convenience helper used by the web UI debug view."""
    return clean_text(text).split()
