"""Loads results/results.json for the Streamlit dashboard. Kept separate from
app.py so it's independently testable without importing streamlit."""

import json
from pathlib import Path

from adcausal.config import DEFAULT_RESULTS_PATH


def load_results(path: Path = DEFAULT_RESULTS_PATH) -> dict | None:
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)
