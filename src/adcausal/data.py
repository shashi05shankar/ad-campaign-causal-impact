from pathlib import Path

import pandas as pd

from adcausal.config import DEFAULT_DATA_PATH

RAW_COLUMN_MAP = {
    "user id": "user_id",
    "test group": "test_group",
    "converted": "converted",
    "total ads": "total_ads",
    "most ads day": "most_ads_day",
    "most ads hour": "most_ads_hour",
}

REQUIRED_RAW_COLUMNS = set(RAW_COLUMN_MAP)
VALID_TEST_GROUPS = {"ad", "psa"}
VALID_DAYS = {
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
}


class SchemaError(ValueError):
    pass


def load_raw(path: Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run scripts/download_data.py or place "
            "marketing_AB.csv manually (Kaggle: faviovaz/marketing-ab-testing)."
        )
    df = pd.read_csv(path)
    unnamed = [c for c in df.columns if c.lower().startswith("unnamed")]
    df = df.drop(columns=unnamed)
    return df


def validate_schema(df: pd.DataFrame) -> None:
    missing = REQUIRED_RAW_COLUMNS - set(df.columns)
    if missing:
        raise SchemaError(f"Missing required columns: {sorted(missing)}")

    bad_groups = set(df["test group"].unique()) - VALID_TEST_GROUPS
    if bad_groups:
        raise SchemaError(f"Unexpected test group values: {sorted(bad_groups)}")

    bad_days = set(df["most ads day"].unique()) - VALID_DAYS
    if bad_days:
        raise SchemaError(f"Unexpected most ads day values: {sorted(bad_days)}")

    hours = df["most ads hour"]
    if not hours.between(0, 23).all():
        raise SchemaError("most ads hour values outside [0, 23] range")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns=RAW_COLUMN_MAP)
    df = df.drop_duplicates()
    df["converted"] = df["converted"].astype(bool)
    df["total_ads"] = df["total_ads"].astype(int)
    df["most_ads_hour"] = df["most_ads_hour"].astype(int)
    return df.reset_index(drop=True)


def load_clean(path: Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    df = load_raw(path)
    validate_schema(df)
    return clean(df)


def summarize(df: pd.DataFrame) -> dict:
    counts = df["test_group"].value_counts().to_dict()
    return {
        "n_rows": len(df),
        "group_counts": counts,
        "n_nulls": int(df.isnull().sum().sum()),
    }
