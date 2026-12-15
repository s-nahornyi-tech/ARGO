from pathlib import Path

import pytest

from argo import records

ROOT = Path(__file__).resolve().parents[1]
WIXQA_RECORDS = ROOT / "tests" / "data" / "wixqa"


@pytest.fixture
def baseline() -> dict:
    """The current baseline of the trimmed copy of WixQA-RAG's records, as the Judge reads it."""
    return records.read_baseline(WIXQA_RECORDS, "multi_article_gold_found", check=records.no_check)
