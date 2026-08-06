import pytest

from adcausal.stats.power import (
    achieved_power,
    mde_as_ad_conversion_rate,
    minimum_detectable_effect_h,
    run_power_analysis,
)
from adcausal.stats.proportion_test import cohens_h


def test_achieved_power_increases_with_effect_size():
    small = achieved_power(effect_size_h=0.01, n1=10000, n2=10000)
    large = achieved_power(effect_size_h=0.1, n1=10000, n2=10000)
    assert 0.0 <= small <= 1.0
    assert 0.0 <= large <= 1.0
    assert large > small


def test_achieved_power_increases_with_sample_size():
    small_n = achieved_power(effect_size_h=0.02, n1=500, n2=500)
    large_n = achieved_power(effect_size_h=0.02, n1=50000, n2=50000)
    assert large_n > small_n


def test_minimum_detectable_effect_shrinks_with_more_data():
    mde_small_n = minimum_detectable_effect_h(n1=500, n2=500)
    mde_large_n = minimum_detectable_effect_h(n1=500000, n2=500000)
    assert mde_large_n < mde_small_n


def test_mde_as_ad_conversion_rate_round_trips_to_same_h():
    control_rate = 0.02
    mde_h = minimum_detectable_effect_h(n1=100000, n2=5000)
    ad_rate = mde_as_ad_conversion_rate(mde_h, control_rate)
    recovered_h = cohens_h(ad_rate, control_rate)
    assert recovered_h == pytest.approx(mde_h, abs=1e-6)


def test_run_power_analysis_returns_consistent_result():
    result = run_power_analysis(
        effect_size_h=0.05, n1=500000, n2=20000, control_rate=0.02
    )
    assert 0.0 <= result.achieved_power <= 1.0
    assert result.mde_cohens_h > 0
    assert result.mde_ad_conversion_rate > 0.02  # detectable rate exceeds control
