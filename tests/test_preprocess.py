from absa.preprocess import clean_text, split_clauses, tokenize, word_count


def test_clean_text_lowercases_and_strips_punctuation():
    assert clean_text("The Battery is GREAT!!") == "the battery is great"


def test_split_clauses_on_punctuation_and_contrast_words():
    clauses = split_clauses("The battery lasts all day, but the camera takes blurry photos. Delivery was fast.")
    assert clauses == [
        "The battery lasts all day",
        "the camera takes blurry photos",
        "Delivery was fast",
    ]


def test_split_clauses_keeps_and_inside_phrase():
    clauses = split_clauses("The screen is bright and sharp.")
    assert clauses == ["The screen is bright and sharp"]


def test_split_clauses_handles_empty_input():
    assert split_clauses("") == []
    assert split_clauses("   ...  ") == []


def test_tokenize_and_word_count():
    assert tokenize("Great value, 25000 rupees!") == ["great", "value", "25000", "rupees"]
    assert word_count("one two three") == 3
