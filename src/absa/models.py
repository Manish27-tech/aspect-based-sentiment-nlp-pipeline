"""Train, compare, save and load sentiment classifiers."""
from pathlib import Path

import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from .config import MODEL_DIR, MODEL_PATH, SEED, SENTIMENTS
from .features import build_vectorizer


def candidate_models() -> dict:
    """Return the classifier zoo used for model comparison."""
    return {
        "logistic_regression": LogisticRegression(max_iter=1000, C=5.0, random_state=SEED),
        "multinomial_nb": MultinomialNB(alpha=0.3),
        "calibrated_linear_svc": CalibratedClassifierCV(LinearSVC(C=1.0, random_state=SEED), cv=3),
    }


def train_and_select(clauses: list[dict], test_size: float = 0.2) -> dict:
    """Compare candidates on a stratified split and fit the winner on all data."""
    texts = [row["text"] for row in clauses]
    labels = [row["sentiment"] for row in clauses]

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=test_size, random_state=SEED, stratify=labels
    )

    results = {}
    best_name, best_f1, best_params = None, -1.0, None
    for name, model in candidate_models().items():
        vectorizer = build_vectorizer()
        Xt = vectorizer.fit_transform(X_train)
        Xv = vectorizer.transform(X_test)
        model.fit(Xt, y_train)
        pred = model.predict(Xv)
        acc = float(accuracy_score(y_test, pred))
        f1 = float(f1_score(y_test, pred, average="macro"))
        results[name] = {"accuracy": round(acc, 4), "macro_f1": round(f1, 4)}
        if f1 > best_f1:
            best_name, best_f1, best_params = name, f1, model

    vectorizer = build_vectorizer()
    X_all = vectorizer.fit_transform(texts)
    best_params.fit(X_all, labels)

    return {
        "vectorizer": vectorizer,
        "model": best_params,
        "model_name": best_name,
        "labels": list(SENTIMENTS),
        "metrics": results,
        "selected": {"name": best_name, "holdout_macro_f1": round(best_f1, 4)},
        "n_train": int(len(texts)),
    }


def save_bundle(bundle: dict, path: Path = MODEL_PATH) -> Path:
    """Persist the trained bundle to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return path


def load_bundle(path: Path = MODEL_PATH) -> dict:
    """Load a trained bundle from disk."""
    return joblib.load(path)


def model_exists(path: Path = MODEL_PATH) -> bool:
    """Check whether a trained bundle is on disk."""
    return Path(path).exists()
