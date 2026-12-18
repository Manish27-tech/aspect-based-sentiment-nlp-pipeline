from absa.data import generate_clauses, generate_reviews
from absa.evaluate import evaluate_predictions
from absa.explain import top_terms


def test_generate_clauses_is_balanced_and_deterministic():
    a = generate_clauses(n=300, seed=7)
    b = generate_clauses(n=300, seed=7)
    assert a == b
    labels = {row["sentiment"] for row in a}
    assert labels == {"negative", "neutral", "positive"}


def test_generate_reviews_has_gold_aspects():
    reviews = generate_reviews(n=20, seed=1)
    assert len(reviews) == 20
    for review in reviews:
        assert review["text"]
        assert 1 <= len(review["aspects"]) <= 3


def test_trained_bundle_metrics(bundle):
    assert bundle["model_name"] in bundle["metrics"]
    assert bundle["selected"]["holdout_macro_f1"] > 0.75
    assert bundle["labels"] == ["negative", "neutral", "positive"]


def test_predictions_on_clear_clauses(bundle):
    texts = [
        "the battery lasts all day",
        "the battery dies within two hours",
        "the battery is 5000 mah",
    ]
    preds = bundle["model"].predict(bundle["vectorizer"].transform(texts))
    assert list(preds) == ["positive", "negative", "neutral"]


def test_evaluate_predictions_shape():
    report = evaluate_predictions(["positive", "negative"], ["positive", "neutral"])
    assert report["accuracy"] == 0.5
    assert len(report["confusion_matrix"]) == 3
    assert report["labels"] == ["negative", "neutral", "positive"]


def test_top_terms_returns_evidence(bundle):
    terms = top_terms(bundle, "the battery lasts all day", "positive", k=3)
    assert isinstance(terms, list)
    for item in terms:
        assert item["weight"] > 0
