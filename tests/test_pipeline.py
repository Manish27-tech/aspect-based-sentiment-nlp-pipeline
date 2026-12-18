from absa.pipeline import analyze_batch, analyze_review, model_info, predict_sentiment


def test_analyze_review_finds_aspects_and_sentiment(bundle):
    text = "The battery lasts all day, but the camera takes blurry photos."
    result = analyze_review(text, bundle)
    assert result["aspect_sentiments"]["battery"] == "positive"
    assert result["aspect_sentiments"]["camera"] == "negative"
    assert result["overall_sentiment"] == "neutral"
    assert len(result["clauses"]) == 2


def test_analyze_review_with_explanations(bundle):
    result = analyze_review("The screen is bright and sharp.", bundle, explain=True)
    assert result["aspect_sentiments"] == {"screen": "positive"}
    assert "evidence" in result["clauses"][0]


def test_analyze_review_without_aspect(bundle):
    result = analyze_review("Hello there.", bundle)
    assert result["aspect_sentiments"] == {}
    assert result["overall_sentiment"] == "neutral"
    assert result["aspects"] == []


def test_analyze_empty_text(bundle):
    result = analyze_review("   ", bundle)
    assert result["clauses"] == []
    assert result["overall_sentiment"] == "neutral"


def test_analyze_batch(bundle):
    results = analyze_batch(["Delivery was very fast.", "The price is too high."], bundle)
    assert len(results) == 2
    assert results[0]["aspect_sentiments"]["delivery"] == "positive"
    assert results[1]["aspect_sentiments"]["price"] == "negative"


def test_predict_sentiment_confidence(bundle):
    preds = predict_sentiment(["the app crashes all the time"], bundle)
    assert preds[0]["sentiment"] == "negative"
    assert 0.0 <= preds[0]["confidence"] <= 1.0


def test_model_info(bundle):
    info = model_info(bundle)
    assert info["model_name"] == bundle["model_name"]
    assert info["n_train"] == bundle["n_train"]
