import pytest

from adcausal.business import incremental_conversions, incremental_revenue_sensitivity
from adcausal.stats.proportion_test import two_proportion_ztest


def test_incremental_conversions_known_value():
    # diff = 0.10, nobs1 = 200 -> incremental conversions = 20.0
    primary = two_proportion_ztest(40, 200, 20, 200)
    assert incremental_conversions(primary) == pytest.approx(20.0)


def test_incremental_conversions_zero_when_no_lift():
    primary = two_proportion_ztest(20, 200, 20, 200)
    assert incremental_conversions(primary) == pytest.approx(0.0)


def test_incremental_revenue_sensitivity_scales_linearly_with_aov():
    primary = two_proportion_ztest(40, 200, 20, 200)
    aov_values = [10.0, 20.0, 40.0]
    impacts = incremental_revenue_sensitivity(primary, aov_values)

    assert len(impacts) == 3
    for impact, aov in zip(impacts, aov_values):
        assert impact.aov == aov
        assert impact.incremental_conversions == pytest.approx(20.0)
        assert impact.incremental_revenue == pytest.approx(20.0 * aov)

    # doubling AOV should double revenue
    assert impacts[1].incremental_revenue == pytest.approx(2 * impacts[0].incremental_revenue)
