
import pandas as pd
import pytest

from adcausal.data import SchemaError, clean, load_raw, summarize, validate_schema


def test_load_raw_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_raw(tmp_path / "does_not_exist.csv")


def test_load_raw_drops_unnamed_index_column(synthetic_csv):
    df = load_raw(synthetic_csv)
    assert not any(c.lower().startswith("unnamed") for c in df.columns)


def test_validate_schema_passes_on_synthetic(synthetic_raw_df):
    df = synthetic_raw_df.drop(columns=["Unnamed: 0"])
    validate_schema(df)  # should not raise


def test_validate_schema_missing_column_raises(synthetic_raw_df):
    df = synthetic_raw_df.drop(columns=["Unnamed: 0", "converted"])
    with pytest.raises(SchemaError):
        validate_schema(df)


def test_validate_schema_bad_test_group_raises(synthetic_raw_df):
    df = synthetic_raw_df.drop(columns=["Unnamed: 0"]).copy()
    df.loc[0, "test group"] = "control_group_typo"
    with pytest.raises(SchemaError):
        validate_schema(df)


def test_validate_schema_bad_day_raises(synthetic_raw_df):
    df = synthetic_raw_df.drop(columns=["Unnamed: 0"]).copy()
    df.loc[0, "most ads day"] = "Notaday"
    with pytest.raises(SchemaError):
        validate_schema(df)


def test_validate_schema_bad_hour_raises(synthetic_raw_df):
    df = synthetic_raw_df.drop(columns=["Unnamed: 0"]).copy()
    df.loc[0, "most ads hour"] = 24
    with pytest.raises(SchemaError):
        validate_schema(df)


def test_clean_renames_columns(synthetic_raw_df):
    df = clean(synthetic_raw_df.drop(columns=["Unnamed: 0"]))
    assert set(df.columns) == {
        "user_id",
        "test_group",
        "converted",
        "total_ads",
        "most_ads_day",
        "most_ads_hour",
    }


def test_clean_drops_duplicates(synthetic_raw_df):
    df = synthetic_raw_df.drop(columns=["Unnamed: 0"])
    with_dupes = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    cleaned = clean(with_dupes)
    assert len(cleaned) == len(df)


def test_clean_converted_is_bool(synthetic_raw_df):
    df = clean(synthetic_raw_df.drop(columns=["Unnamed: 0"]))
    assert df["converted"].dtype == bool


def test_summarize_reports_group_counts(synthetic_raw_df):
    df = clean(synthetic_raw_df.drop(columns=["Unnamed: 0"]))
    summary = summarize(df)
    assert summary["n_rows"] == 500
    assert summary["group_counts"] == {"ad": 400, "psa": 100}
    assert summary["n_nulls"] == 0
