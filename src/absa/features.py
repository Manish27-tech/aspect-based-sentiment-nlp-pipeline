"""Feature extraction: word and character TF-IDF union."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

from .preprocess import clean_text


def build_vectorizer() -> FeatureUnion:
    """Word (1-2 gram) plus character (3-5 gram) TF-IDF features."""
    word = TfidfVectorizer(
        preprocessor=clean_text,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=1,
    )
    char = TfidfVectorizer(
        preprocessor=clean_text,
        analyzer="char_wb",
        ngram_range=(3, 5),
        sublinear_tf=True,
        min_df=1,
    )
    return FeatureUnion([("word", word), ("char", char)])
