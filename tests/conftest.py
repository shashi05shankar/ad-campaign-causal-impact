import pandas as pd
import pytest

from adcausal.config import Config, load_config

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


@pytest.fixture
def base_config() -> Config:
    return load_config()


@pytest.fixture
def synthetic_raw_df() -> pd.DataFrame:
    """A small, deterministic dataset shaped like the real one, with a clear
    baked-in lift (ad group converts more than psa) so pipeline/segment tests
    have something non-trivial to detect."""
    rows = []
    uid = 1
    for i in range(400):
        rows.append(
            {
                "Unnamed: 0": i,
                "user id": uid,
                "test group": "ad",
                "converted": (i % 5 == 0),  # 20% conversion
                "total ads": 10 + (i % 50),
                "most ads day": DAYS[i % 7],
                "most ads hour": i % 24,
            }
        )
        uid += 1
    for i in range(100):
        rows.append(
            {
                "Unnamed: 0": 400 + i,
                "user id": uid,
                "test group": "psa",
                "converted": (i % 10 == 0),  # 10% conversion
                "total ads": 10 + (i % 50),
                "most ads day": DAYS[i % 7],
                "most ads hour": i % 24,
            }
        )
        uid += 1
    return pd.DataFrame(rows)


@pytest.fixture
def synthetic_csv(tmp_path, synthetic_raw_df):
    path = tmp_path / "synthetic_marketing_AB.csv"
    synthetic_raw_df.to_csv(path, index=False)
    return path
