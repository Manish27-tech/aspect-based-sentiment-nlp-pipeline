"""Text cleaning, clause splitting and tokenization helpers."""
import re

_CLAUSE_SPLIT = re.compile(
    r"[.!?;]+|,|\bbut\b|\bhowever\b|\balthough\b|\bthough\b",
    flags=re.IGNORECASE,
)
_TOKEN = re.compile(r"[a-z0-9]+")
_SPACE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Lowercase, strip punctuation noise and collapse whitespace."""
    text = (text or "").lower()
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = text.replace("'", "")
    return _SPACE.sub(" ", text).strip()


def split_clauses(text: str) -> list[str]:
    """Split a review into short clauses on punctuation and contrast words."""
    parts = _CLAUSE_SPLIT.split(text or "")
    clauses = []
    for part in parts:
        part = part.strip(" -:\t\n")
        if part and _TOKEN.search(part.lower()):
            clauses.append(part)
    return clauses


def tokenize(text: str) -> list[str]:
    """Return lowercase word tokens."""
    return _TOKEN.findall((text or "").lower())


def word_count(text: str) -> int:
    """Count tokens in a text."""
    return len(tokenize(text))
