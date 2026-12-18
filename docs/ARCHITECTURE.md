# Architecture

## Flow

```
                +-------------------+
 review text -> | preprocess.py     |  clean_text, split_clauses
                +-------------------+
                          |
                          v
                +-------------------+        +------------------+
                | aspects.py        |        | features.py      |
                | keyword lexicon   |        | word + char TFIDF|
                +-------------------+        +------------------+
                          |                          |
                          v                          v
                +-------------------------------------------+
                | models.py  (LogReg / NB / calibrated SVC) |
                +-------------------------------------------+
                          |
                          v
                +-------------------+
                | pipeline.py       |  per-clause sentiment, per-aspect sentiment,
                |                   |  confidence, overall vote, optional evidence
                +-------------------+
                     |            |
                     v            v
              api.py (FastAPI)  cli.py (argparse)
                     |
                     v
              web/ (browser UI)
```

## Modules

| Module        | Role |
|---------------|------|
| `config.py`   | Paths, aspect list, sentiment labels, seed |
| `preprocess.py` | Lowercasing, punctuation cleanup, clause splitting, tokenization |
| `aspects.py`  | Aspect keyword lexicon and `find_aspects` / `extract_aspects` |
| `data.py`     | Deterministic synthetic clause and review generator |
| `features.py` | `FeatureUnion` of word (1-2 gram) and char_wb (3-5 gram) TF-IDF |
| `models.py`   | Candidate classifiers, holdout comparison, bundle save/load |
| `evaluate.py` | Accuracy, macro F1, per-class report, confusion matrix, JSON report |
| `explain.py`  | Top positive-weight terms for the predicted class (linear models) |
| `pipeline.py` | End-to-end `analyze_review`, `analyze_batch`, `model_info` |
| `api.py`      | FastAPI routes and static UI mount |
| `cli.py`      | `train`, `predict`, `info`, `serve` commands |

## Design choices

- **Clause level first.** Sentiment is predicted per clause, not per review. A mixed review ("good battery, bad camera") keeps both signals.
- **Lexicon aspects.** Aspect detection is transparent and fast. Each match returns the keyword that fired.
- **Two views of text.** Word n-grams catch sentiment words. Character n-grams catch spelling variants and short forms.
- **Model comparison.** Three classifiers are scored on the same stratified holdout split. The best macro F1 wins and is refit on all rows.
- **Lazy model load.** `pipeline.get_bundle()` loads `data/model/absa_model.joblib`. If the file is missing, it trains and saves one, so the API works on a fresh clone.
