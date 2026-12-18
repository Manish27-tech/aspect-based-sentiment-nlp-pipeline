from absa.aspects import ASPECT_KEYWORDS, extract_aspects, find_aspects
from absa.config import ASPECTS


def test_every_aspect_has_keywords():
    assert sorted(ASPECT_KEYWORDS.keys()) == sorted(ASPECTS)
    for words in ASPECT_KEYWORDS.values():
        assert words


def test_extract_aspects_in_order():
    text = "The camera is good but the battery dies fast"
    assert extract_aspects(text) == ["camera", "battery"]


def test_extract_aspects_returns_unique_names():
    text = "The battery charges fast and the battery lasts long"
    assert extract_aspects(text) == ["battery"]


def test_find_aspects_returns_keyword():
    hits = find_aspects("The display is bright")
    assert hits == [("screen", "display")]


def test_extract_aspects_no_match():
    assert extract_aspects("This sentence has no product aspect") == []
