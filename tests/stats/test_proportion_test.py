"""Correctness tests for the statistical test functions themselves, on a
small hand-checkable synthetic case -- independent of the real-data analysis.
"""

import math

import pytest

from adcausal.stats.proportion_test import (
    cohens_h,
    newcombe_wilson_ci_diff,
    two_proportion_ztest,
    wilson_score_interval,
)


def _hand_computed_pooled_z(c1, n1, c2, n2):
    """Textbook pooled two-proportion z-statistic, computed independently of
    statsmodels, as the ground truth for the hand-checkable case."""
    p1, p2 = c1 / n1, c2 / n2
    p_pool = (c1 + c2) / (n1 + n2)
    se = math.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
    return (p1 - p2) / se


def test_two_proportion_ztest_matches_hand_computed_formula():
    # group1: 40/200 = 20% conversion, group2: 20/200 = 10% conversion
    c1, n1, c2, n2 = 40, 200, 20, 200
    expected_z = _hand_computed_pooled_z(c1, n1, c2, n2)  # ~2.8006

    result = two_proportion_ztest(c1, n1, c2, n2)

    assert result.p1 == pytest.approx(0.20)
    assert result.p2 == pytest.approx(0.10)
    assert result.diff == pytest.approx(0.10)
    assert result.z_stat == pytest.approx(expected_z, abs=1e-6)
    assert result.z_stat == pytest.approx(2.8006, abs=1e-3)
    # two-sided p-value for |z|=2.8006 is ~0.0051
    assert result.p_value == pytest.approx(0.0051, abs=1e-3)


def test_two_proportion_ztest_identical_rates_gives_z_near_zero():
    result = two_proportion_ztest(50, 500, 50, 500)
    assert result.diff == 0.0
    assert result.z_stat == pytest.approx(0.0, abs=1e-9)
    assert result.p_value == pytest.approx(1.0, abs=1e-9)


def test_two_proportion_ztest_symmetry():
    """Swapping the groups should flip the sign of z and diff but not p_value."""
    a = two_proportion_ztest(40, 200, 20, 200)
    b = two_proportion_ztest(20, 200, 40, 200)
    assert a.z_stat == pytest.approx(-b.z_stat)
    assert a.diff == pytest.approx(-b.diff)
    assert a.p_value == pytest.approx(b.p_value)


def test_cohens_h_zero_when_equal_proportions():
    assert cohens_h(0.3, 0.3) == pytest.approx(0.0)


def test_cohens_h_known_value():
    # h = 2*asin(sqrt(0.5)) - 2*asin(sqrt(0.3)) computed by hand via math.asin
    expected = 2 * math.asin(math.sqrt(0.5)) - 2 * math.asin(math.sqrt(0.3))
    assert cohens_h(0.5, 0.3) == pytest.approx(expected)
    assert cohens_h(0.5, 0.3) > 0
    assert cohens_h(0.3, 0.5) < 0


def test_wilson_score_interval_contains_point_estimate():
    low, high = wilson_score_interval(40, 200, alpha=0.05)
    assert low < 0.20 < high


def test_wilson_score_interval_narrows_with_more_data():
    low_small, high_small = wilson_score_interval(4, 20, alpha=0.05)
    low_big, high_big = wilson_score_interval(400, 2000, alpha=0.05)
    assert (high_small - low_small) > (high_big - low_big)


def test_newcombe_wilson_ci_diff_straddles_zero_when_equal():
    low, high = newcombe_wilson_ci_diff(50, 500, 50, 500)
    assert low < 0 < high


def test_newcombe_wilson_ci_diff_contains_point_estimate():
    c1, n1, c2, n2 = 40, 200, 20, 200
    low, high = newcombe_wilson_ci_diff(c1, n1, c2, n2)
    point_diff = c1 / n1 - c2 / n2
    assert low < point_diff < high
