"""Shared pytest fixtures."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from absa.data import generate_clauses  # noqa: E402
from absa.models import train_and_select  # noqa: E402
from absa.pipeline import set_bundle  # noqa: E402


@pytest.fixture(scope="session")
def bundle():
    trained = train_and_select(generate_clauses(n=900))
    set_bundle(trained)
    yield trained
    set_bundle(None)
