# Model Card: Aspect-Based Sentiment Classifier

## Overview

- **Task:** 3-class sentence sentiment (`negative`, `neutral`, `positive`) for product-review clauses.
- **Input:** one clause of text.
- **Output:** sentiment label and confidence.
- **Aspect detection:** separate keyword lexicon step (`src/absa/aspects.py`), 10 aspects.

## Training data

- Synthetic, deterministic (seed 42), built from phrase banks in `src/absa/data.py`.
- 10 aspects x 3 sentiments x 6 phrases, with optional prefixes. About 1,800 clause rows.
- No real customer data is used.

## Features and models

- Features: TF-IDF word 1-2 grams + character 3-5 grams (`char_wb`), sublinear TF.
- Candidates: LogisticRegression (C=5), MultinomialNB (alpha=0.3), calibrated LinearSVC (C=1).
- Selection: best macro F1 on a 20% stratified holdout split. The winner is refit on all rows.
- Exact scores are written to `data/training_report.json` by `scripts/train.py`.

## Intended use

- Teaching and demo of an end-to-end NLP pipeline.
- Prototype aspect-level review analytics.

## Limits

- Phrase banks are small and template-like. Scores on real reviews will be lower.
- Negation and sarcasm are only handled when they appear in the training phrases.
- Aspect detection is keyword based. Unknown aspects are not detected.
- Neutral clauses with no aspect keyword still get a clause sentiment, but they do not enter `aspect_sentiments`.

## Ethical notes

- No personal data is stored or sent to third parties.
- Do not use the output as the only basis for decisions about people or sellers.
