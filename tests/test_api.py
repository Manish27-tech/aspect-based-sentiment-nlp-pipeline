from fastapi.testclient import TestClient

from absa.api import app

client = TestClient(app)


def test_health(bundle):
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_aspects_endpoint(bundle):
    res = client.get("/aspects")
    assert res.status_code == 200
    body = res.json()
    assert "battery" in body["aspects"]
    assert "camera" in body["keywords"]


def test_model_info_endpoint(bundle):
    res = client.get("/model-info")
    assert res.status_code == 200
    assert res.json()["model_name"] == bundle["model_name"]


def test_predict_endpoint(bundle):
    res = client.post("/predict", json={"text": "The battery lasts all day but the price is too high."})
    assert res.status_code == 200
    body = res.json()
    assert body["aspect_sentiments"]["battery"] == "positive"
    assert body["aspect_sentiments"]["price"] == "negative"


def test_predict_endpoint_with_explain(bundle):
    res = client.post("/predict", json={"text": "The screen is bright and sharp.", "explain": True})
    assert res.status_code == 200
    assert "evidence" in res.json()["clauses"][0]


def test_predict_rejects_blank(bundle):
    res = client.post("/predict", json={"text": "  "})
    assert res.status_code == 422


def test_predict_rejects_short_text(bundle):
    res = client.post("/predict", json={"text": "a"})
    assert res.status_code == 422


def test_predict_batch_endpoint(bundle):
    res = client.post("/predict/batch", json={"texts": ["Delivery was very fast.", "The app crashes all the time."]})
    assert res.status_code == 200
    body = res.json()
    assert body["count"] == 2
    assert body["results"][0]["aspect_sentiments"]["delivery"] == "positive"
    assert body["results"][1]["aspect_sentiments"]["app"] == "negative"


def test_predict_batch_rejects_blank_list(bundle):
    res = client.post("/predict/batch", json={"texts": ["  "]})
    assert res.status_code == 422


def test_index_page(bundle):
    res = client.get("/")
    assert res.status_code == 200
    assert "Aspect-Based Sentiment Analyzer" in res.text
