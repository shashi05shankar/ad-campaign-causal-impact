import pytest

from adcausal.data import clean
from adcausal.stats.segments import (
    DAY_COL,
    DAYPART_COL,
    TOTAL_ADS_COL,
    _hour_to_daypart,
    build_segments,
    interaction_lr_test,
    run_all_segment_tests,
    run_segment_tests,
)


@pytest.fixture
def clean_synthetic_df(synthetic_raw_df):
    return clean(synthetic_raw_df.drop(columns=["Unnamed: 0"]))


DAYPART_BINS = {
    "night": (0, 5),
    "morning": (6, 11),
    "afternoon": (12, 17),
    "evening": (18, 23),
}


@pytest.mark.parametrize(
    "hour,expected",
    [(0, "night"), (5, "night"), (6, "morning"), (11, "morning"), (12, "afternoon"),
     (17, "afternoon"), (18, "evening"), (23, "evening")],
)
def test_hour_to_daypart_boundaries(hour, expected):
    assert _hour_to_daypart(hour, DAYPART_BINS) == expected


def test_hour_to_daypart_out_of_range_raises():
    with pytest.raises(ValueError):
        _hour_to_daypart(24, DAYPART_BINS)


def test_build_segments_adds_expected_columns(clean_synthetic_df, base_config):
    df = build_segments(clean_synthetic_df, base_config.segments)
    assert TOTAL_ADS_COL in df.columns
    assert DAYPART_COL in df.columns
    assert df[DAYPART_COL].isin(["night", "morning", "afternoon", "evening"]).all()


def test_run_segment_tests_one_result_per_level(clean_synthetic_df, base_config):
    df = build_segments(clean_synthetic_df, base_config.segments)
    results = run_segment_tests(df, DAY_COL)
    assert len(results) == df[DAY_COL].nunique()
    assert {r.segment for r in results} == set(df[DAY_COL].unique())


def test_run_segment_tests_group_sizes_sum_to_total(clean_synthetic_df, base_config):
    df = build_segments(clean_synthetic_df, base_config.segments)
    results = run_segment_tests(df, DAY_COL)
    assert sum(r.n_ad for r in results) == (df["test_group"] == "ad").sum()
    assert sum(r.n_psa for r in results) == (df["test_group"] == "psa").sum()


def test_run_all_segment_tests_covers_three_dimensions(clean_synthetic_df, base_config):
    results = run_all_segment_tests(clean_synthetic_df, base_config.segments)
    dims = {r.dimension for r in results}
    assert dims == {TOTAL_ADS_COL, DAY_COL, DAYPART_COL}


def test_interaction_lr_test_runs_and_returns_valid_stat(clean_synthetic_df, base_config):
    df = build_segments(clean_synthetic_df, base_config.segments)
    result = interaction_lr_test(df, DAY_COL)
    assert result.lr_stat >= 0
    assert result.df_diff > 0
    assert 0.0 <= result.p_value <= 1.0
