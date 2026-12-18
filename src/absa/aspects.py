"""Aspect lexicon and keyword-based aspect extraction."""
import re

from .config import ASPECTS

ASPECT_KEYWORDS: dict[str, list[str]] = {
    "battery": ["battery", "batteries", "charge", "charging", "backup"],
    "screen": ["screen", "display", "brightness"],
    "camera": ["camera", "photo", "photos", "video", "selfie", "selfies", "lens"],
    "price": ["price", "priced", "value", "worth", "money", "deal", "cost", "cheap", "expensive", "overpriced"],
    "delivery": ["delivery", "delivered", "parcel", "courier", "shipping", "shipped", "arrived"],
    "packaging": ["packaging", "package", "box"],
    "service": ["service", "support", "staff", "helpline", "care"],
    "app": ["app", "application", "software"],
    "sound": ["sound", "speaker", "speakers", "audio", "bass"],
    "build": ["build", "body", "materials", "frame", "finish", "sturdy", "flimsy"],
}

_PATTERNS = {
    aspect: re.compile(r"\b(" + "|".join(words) + r")\b", flags=re.IGNORECASE)
    for aspect, words in ASPECT_KEYWORDS.items()
}


def find_aspects(text: str) -> list[tuple[str, str]]:
    """Return (aspect, matched_keyword) pairs ordered by first position."""
    hits: list[tuple[int, str, str]] = []
    for aspect in ASPECTS:
        match = _PATTERNS[aspect].search(text or "")
        if match:
            hits.append((match.start(), aspect, match.group(1).lower()))
    hits.sort(key=lambda item: item[0])
    return [(aspect, keyword) for _, aspect, keyword in hits]


def extract_aspects(text: str) -> list[str]:
    """Return unique aspect names found in a text, in order of appearance."""
    seen: list[str] = []
    for aspect, _ in find_aspects(text):
        if aspect not in seen:
            seen.append(aspect)
    return seen
