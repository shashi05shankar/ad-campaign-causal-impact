"""Segment-level (heterogeneous treatment effect) analysis.

Builds three segmentation dimensions (total_ads quartile, day of week,
daypart) and runs a stratified two-proportion z-test for each segment level,
plus a likelihood-ratio interaction test per dimension as a robustness
cross-check on whether the treatment effect genuinely varies across it.
"""

from dataclasses import dataclass

import pandas as pd
import statsmodels.formula.api as smf

from adcausal.config import SegmentConfig
from adcausal.stats.proportion_test import cohens_h, newcombe_wilson_ci_diff, two_proportion_ztest

TOTAL_ADS_COL = "total_ads_bucket"
DAYPART_COL = "daypart"
DAY_COL = "most_ads_day"


@dataclass
class SegmentTestResult:
    dimension: str
    segment: str
    n_ad: int
    n_psa: int
    p_ad: float
    p_psa: float
    diff: float
    z_stat: float
    p_value: float
    ci_low: float
    ci_high: float
    cohens_h: float


def _hour_to_daypart(hour: int, bins: dict[str, tuple[int, int]]) -> str:
    for name, (lo, hi) in bins.items():
        if lo <= hour <= hi:
            return name
    raise ValueError(f"Hour {hour} not covered by daypart bins {bins}")


def build_segments(df: pd.DataFrame, config: SegmentConfig) -> pd.DataFrame:
    df = df.copy()
    df[TOTAL_ADS_COL] = pd.qcut(
        df["total_ads"], q=config.total_ads_buckets, duplicates="drop"
    ).astype(str)

    bins = {
        "night": tuple(config.daypart_bins.night),
        "morning": tuple(config.daypart_bins.morning),
        "afternoon": tuple(config.daypart_bins.afternoon),
        "evening": tuple(config.daypart_bins.evening),
    }
    df[DAYPART_COL] = df["most_ads_hour"].apply(lambda h: _hour_to_daypart(h, bins))
    return df


def _test_one_segment(df: pd.DataFrame, dimension: str, level) -> SegmentTestResult:
    sub = df[df[dimension] == level]
    ad = sub[sub["test_group"] == "ad"]
    psa = sub[sub["test_group"] == "psa"]
    c1, n1 = int(ad["converted"].sum()), len(ad)
    c2, n2 = int(psa["converted"].sum()), len(psa)
    res = two_proportion_ztest(c1, n1, c2, n2)
    ci_low, ci_high = newcombe_wilson_ci_diff(c1, n1, c2, n2)
    h = cohens_h(res.p1, res.p2)
    return SegmentTestResult(
        dimension=dimension,
        segment=str(level),
        n_ad=n1,
        n_psa=n2,
        p_ad=res.p1,
        p_psa=res.p2,
        diff=res.diff,
        z_stat=res.z_stat,
        p_value=res.p_value,
        ci_low=ci_low,
        ci_high=ci_high,
        cohens_h=h,
    )


def run_segment_tests(df: pd.DataFrame, dimension: str) -> list[SegmentTestResult]:
    return [_test_one_segment(df, dimension, level) for level in sorted(df[dimension].unique())]


def run_all_segment_tests(df: pd.DataFrame, config: SegmentConfig) -> list[SegmentTestResult]:
    df = build_segments(df, config)
    results: list[SegmentTestResult] = []
    for dimension in (TOTAL_ADS_COL, DAY_COL, DAYPART_COL):
        results.extend(run_segment_tests(df, dimension))
    return results


@dataclass
class InteractionTestResult:
    dimension: str
    lr_stat: float
    df_diff: int
    p_value: float


def interaction_lr_test(df: pd.DataFrame, dimension: str) -> InteractionTestResult:
    """Likelihood-ratio test: does adding a test_group x segment interaction
    term improve fit over an additive model? A robustness cross-check on the
    stratified per-segment tests above, using logistic regression."""
    data = df[["converted", "test_group", dimension]].copy()
    data["converted"] = data["converted"].astype(int)
    data = data.rename(columns={dimension: "segment"})

    additive = smf.logit("converted ~ C(test_group) + C(segment)", data=data).fit(disp=0)
    interaction = smf.logit(
        "converted ~ C(test_group) * C(segment)", data=data
    ).fit(disp=0)

    lr_stat = 2 * (interaction.llf - additive.llf)
    df_diff = int(interaction.df_model - additive.df_model)
    from scipy.stats import chi2

    p_value = float(chi2.sf(lr_stat, df_diff))
    return InteractionTestResult(
        dimension=dimension, lr_stat=float(lr_stat), df_diff=df_diff, p_value=p_value
    )
