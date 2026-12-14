import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def baseline() -> dict:
    return json.loads((ROOT / "examples" / "baseline.example.json").read_text())
