# Aspect-Based Sentiment NLP Pipeline

End-to-end NLP pipeline for **aspect-based sentiment analysis** of product reviews.

A review such as *"The battery lasts all day, but the camera takes blurry photos."* is split into clauses. The pipeline finds the aspect in each clause (battery, camera, price, delivery, ...) and predicts the sentiment for each aspect: `positive`, `neutral` or `negative`.

## Pipeline stages

```
raw review
   -> clean_text            lowercase, strip punctuation noise
   -> split_clauses         split on punctuation and contrast words (but, however, although)
   -> find_aspects          keyword lexicon over 10 product aspects
   -> TF-IDF (word 1-2 + char 3-5)
   -> sentiment classifier  best of LogisticRegression / MultinomialNB / calibrated LinearSVC
   -> per-aspect sentiment  + confidence + optional top-term evidence
   -> overall sentiment     majority vote over aspects
```

## Project layout

```
src/absa/          pipeline package (config, data, preprocess, aspects, features, models, evaluate, explain, pipeline, api, cli)
scripts/           train.py (train + report), smoke.py (quick demo)
web/               browser UI served by FastAPI
tests/             pytest suite (preprocess, aspects, models, pipeline, API)
docs/              architecture notes and model card
examples/          sample reviews for manual checks
data/              generated dataset and trained model (git-ignored)
```

## Quick start

```bash
python -m pip install -r requirements.txt
python scripts/train.py          # trains, compares 3 models, writes data/training_report.json
python scripts/smoke.py          # analyzes 3 sample reviews
python -m absa.cli predict "The battery lasts all day, but the price is too high." --explain
python -m absa.cli serve         # http://127.0.0.1:8000  (UI + API docs at /docs)
```

Set `PYTHONPATH=src` before `python -m absa.cli ...` on Windows: `set PYTHONPATH=src`.

## API

| Method | Path             | Body                              | Returns                                  |
|--------|------------------|-----------------------------------|------------------------------------------|
| GET    | `/health`        | -                                 | `{"status": "ok"}`                       |
| GET    | `/aspects`       | -                                 | aspect list and keyword lexicon          |
| GET    | `/model-info`    | -                                 | selected model, metrics, training size   |
| POST   | `/predict`       | `{"text": "...", "explain": false}` | clauses, aspect sentiments, overall    |
| POST   | `/predict/batch` | `{"texts": ["...", "..."]}`       | results for up to 50 reviews             |
| GET    | `/`              | -                                 | browser UI                               |

Example response for `/predict`:

```json
{
  "review": "The battery lasts all day, but the price is too high.",
  "clauses": [
    {"text": "The battery lasts all day", "aspects": ["battery"], "sentiment": "positive", "confidence": 0.97},
    {"text": "the price is too high", "aspects": ["price"], "sentiment": "negative", "confidence": 0.96}
  ],
  "aspect_sentiments": {"battery": "positive", "price": "negative"},
  "overall_sentiment": "neutral",
  "aspects": ["battery", "price"]
}
```

## Data

The dataset is **synthetic and deterministic** (seed 42). `src/absa/data.py` holds phrase banks for 10 aspects x 3 sentiments. `generate_clauses()` builds about 1,800 clause-level training rows. `generate_reviews()` builds review-level records with gold aspect sentiments. No download is needed.

## Tests

```bash
pytest -q
```

The suite covers text cleaning and clause splitting, aspect extraction, data generation, model training and metrics, explanations, the end-to-end pipeline and all API routes.

## Notes

- Metrics come from a synthetic template dataset. They show the pipeline works end to end. They do not show performance on real customer reviews.
- Aspect extraction is lexicon based. A new aspect needs new keywords in `src/absa/aspects.py` and new phrases in `src/absa/data.py`.
- The model is saved to `data/model/absa_model.joblib` and is not committed.
