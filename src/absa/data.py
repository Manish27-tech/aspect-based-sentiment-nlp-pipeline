"""Deterministic synthetic data for aspect-based sentiment analysis.

No external download is needed. Clauses are built from phrase banks per
aspect and sentiment, then reviews are assembled from 1-3 clauses.
"""
import json
import random
from pathlib import Path

from .config import ASPECTS, SEED, SENTIMENTS

PHRASES: dict[str, dict[str, list[str]]] = {
    "battery": {
        "positive": [
            "the battery lasts all day",
            "battery life is excellent",
            "the battery charges very fast",
            "i get two days of battery easily",
            "battery backup is impressive",
            "the battery holds charge well",
        ],
        "negative": [
            "the battery dies within two hours",
            "battery life is terrible",
            "the battery drains too fast",
            "i have to charge the battery twice a day",
            "battery backup is very poor",
            "the battery does not hold charge",
        ],
        "neutral": [
            "the battery is 5000 mah",
            "battery capacity is standard for this price",
            "the battery takes about an hour to charge",
            "the battery is removable",
            "battery specs match the listing",
            "the battery is average",
        ],
    },
    "screen": {
        "positive": [
            "the screen is bright and sharp",
            "display colours look vivid",
            "the screen is easy to read outdoors",
            "the display is smooth and responsive",
            "screen quality is great",
            "the screen looks fantastic",
        ],
        "negative": [
            "the screen is dim and washed out",
            "display colours look dull",
            "the screen is hard to read in sunlight",
            "the display flickers badly",
            "screen quality is poor",
            "the screen has dead pixels",
        ],
        "neutral": [
            "the screen is 6.5 inches",
            "display refresh rate is 90 hz",
            "the screen has a standard bezel",
            "the display is the usual size",
            "screen resolution is full hd",
            "the screen is glass",
        ],
    },
    "camera": {
        "positive": [
            "the camera takes sharp photos",
            "photos look clear in daylight",
            "the camera is great in low light",
            "video quality is excellent",
            "the camera captures fine detail",
            "selfies look natural",
        ],
        "negative": [
            "the camera takes blurry photos",
            "photos look grainy at night",
            "the camera is useless in low light",
            "video quality is terrible",
            "the camera misses fine detail",
            "selfies look noisy",
        ],
        "neutral": [
            "the camera is 50 megapixels",
            "the camera has two lenses",
            "the camera records 1080p video",
            "the camera has a standard flash",
            "camera specs are normal",
            "the camera sits at the back",
        ],
    },
    "price": {
        "positive": [
            "the price is very reasonable",
            "great value for the money",
            "the price is fair for these features",
            "worth every rupee",
            "the price is lower than expected",
            "good deal at this price",
        ],
        "negative": [
            "the price is too high",
            "not worth the money",
            "the price is unfair for these features",
            "overpriced for what you get",
            "the price is higher than expected",
            "bad deal at this price",
        ],
        "neutral": [
            "the price is 25000 rupees",
            "the price matches the listing",
            "the price is in the mid range",
            "the price is the same as other shops",
            "the price includes tax",
            "the price is standard",
        ],
    },
    "delivery": {
        "positive": [
            "delivery was very fast",
            "the parcel arrived early",
            "delivery was on time",
            "the courier was polite and quick",
            "shipping was smooth",
            "the parcel arrived a day early",
        ],
        "negative": [
            "delivery was very slow",
            "the parcel arrived late",
            "delivery was delayed by a week",
            "the courier was rude and careless",
            "shipping was a mess",
            "the parcel never arrived",
        ],
        "neutral": [
            "delivery took three days",
            "the parcel arrived on the stated date",
            "delivery was by standard courier",
            "shipping took the usual time",
            "the parcel arrived in one bag",
            "delivery is available in my city",
        ],
    },
    "packaging": {
        "positive": [
            "the packaging was safe and neat",
            "the box was well sealed",
            "packaging protected the item well",
            "the package looked clean and new",
            "packaging was strong",
            "the box arrived without damage",
        ],
        "negative": [
            "the packaging was torn and open",
            "the box was badly crushed",
            "packaging did not protect the item",
            "the package looked dirty and used",
            "packaging was flimsy",
            "the box arrived damaged",
        ],
        "neutral": [
            "the packaging was a plain box",
            "the box had a seal",
            "packaging included a manual",
            "the package was standard cardboard",
            "the box was medium sized",
            "packaging had a plastic wrap",
        ],
    },
    "service": {
        "positive": [
            "customer service was very helpful",
            "support solved my issue quickly",
            "the staff was polite and kind",
            "service was fast and friendly",
            "the helpline answered at once",
            "support gave clear answers",
        ],
        "negative": [
            "customer service was useless",
            "support ignored my issue",
            "the staff was rude and careless",
            "service was slow and unfriendly",
            "the helpline kept me waiting",
            "support gave wrong answers",
        ],
        "neutral": [
            "customer service is open on weekdays",
            "support replied by email",
            "the staff asked for my order number",
            "service is available in english",
            "the helpline works from nine to six",
            "support has a chat option",
        ],
    },
    "app": {
        "positive": [
            "the app is fast and easy to use",
            "the app works without crashes",
            "the app has a clean layout",
            "setup in the app was simple",
            "the app syncs data well",
            "the app is very responsive",
        ],
        "negative": [
            "the app crashes all the time",
            "the app is slow and buggy",
            "the app has a confusing layout",
            "setup in the app was painful",
            "the app loses my data",
            "the app freezes on login",
        ],
        "neutral": [
            "the app is available on android",
            "the app needs a login",
            "the app has a dark mode",
            "the app is about 80 mb",
            "the app shows order status",
            "the app has a settings page",
        ],
    },
    "sound": {
        "positive": [
            "the sound is loud and clear",
            "speakers sound rich and full",
            "the audio is crisp",
            "the sound is great for music",
            "speakers are surprisingly strong",
            "the audio has good bass",
        ],
        "negative": [
            "the sound is thin and tinny",
            "speakers sound muffled",
            "the audio is crackly",
            "the sound is too quiet for music",
            "speakers are weak",
            "the audio has no bass",
        ],
        "neutral": [
            "the sound comes from two speakers",
            "the audio has a 3.5 mm jack",
            "the sound is stereo",
            "the speakers sit at the bottom",
            "the audio supports bluetooth",
            "the sound is standard",
        ],
    },
    "build": {
        "positive": [
            "the build feels solid and premium",
            "the body is strong and sturdy",
            "the materials feel high quality",
            "the phone feels well made",
            "the finish looks premium",
            "the frame is tough",
        ],
        "negative": [
            "the build feels cheap and flimsy",
            "the body cracks easily",
            "the materials feel low quality",
            "the phone feels badly made",
            "the finish peels off",
            "the frame bends easily",
        ],
        "neutral": [
            "the build is plastic",
            "the body weighs 190 grams",
            "the materials are metal and glass",
            "the phone has a matte finish",
            "the frame is aluminium",
            "the build is the usual kind",
        ],
    },
}

PREFIXES = ["honestly", "in my experience", "after a week", "overall", "to be fair", "so far", "for me", "in daily use"]
CONNECTORS = [". ", " but ", " and ", " however, ", " although ", ", "]
SENTIMENT_WEIGHTS = {"positive": 0.45, "negative": 0.35, "neutral": 0.20}


def generate_clauses(n: int = 1800, seed: int = SEED) -> list[dict]:
    """Build a balanced clause-level dataset for the sentiment classifier."""
    rng = random.Random(seed)
    rows: list[dict] = []
    for aspect in ASPECTS:
        for sentiment in SENTIMENTS:
            for phrase in PHRASES[aspect][sentiment]:
                rows.append({"text": phrase, "aspect": aspect, "sentiment": sentiment})
                rows.append({"text": f"{rng.choice(PREFIXES)}, {phrase}", "aspect": aspect, "sentiment": sentiment})
    rng.shuffle(rows)
    if n < len(rows):
        rows = rows[:n]
    return rows


def generate_reviews(n: int = 300, seed: int = SEED) -> list[dict]:
    """Build review-level records with gold aspect sentiments."""
    rng = random.Random(seed)
    reviews: list[dict] = []
    for i in range(n):
        k = rng.choice([1, 2, 2, 3])
        chosen = rng.sample(ASPECTS, k)
        clauses = []
        gold = {}
        for aspect in chosen:
            sentiment = rng.choices(SENTIMENTS, weights=[SENTIMENT_WEIGHTS[s] for s in SENTIMENTS])[0]
            phrase = rng.choice(PHRASES[aspect][sentiment])
            if rng.random() < 0.35:
                phrase = f"{rng.choice(PREFIXES)}, {phrase}"
            clauses.append(phrase)
            gold[aspect] = sentiment
        text = clauses[0]
        for clause in clauses[1:]:
            text += rng.choice(CONNECTORS) + clause
        text = text[0].upper() + text[1:] + "."
        reviews.append({"id": i + 1, "text": text, "aspects": gold})
    return reviews


def save_json(rows: list[dict], path: Path) -> None:
    """Write rows to a JSON file, creating parent folders."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def load_json(path: Path) -> list[dict]:
    """Read rows from a JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
