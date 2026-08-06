"""Translate the statistical conversion-rate lift into a business dollar
figure. Requires an average-order-value (AOV) assumption since the dataset
has no price/revenue column -- reported as a sensitivity range rather than a
single arbitrary number, per the explicit user decision on this project."""

from dataclasses import dataclass

from adcausal.stats.proportion_test import ProportionTestResult


@dataclass
class BusinessImpact:
    incremental_conversions: float
    aov: float
    incremental_revenue: float


def incremental_conversions(primary: ProportionTestResult) -> float:
    """Additional conversions in the ad group vs. what it would have produced
    at the control (psa) conversion rate."""
    return primary.diff * primary.nobs1


def incremental_revenue_sensitivity(
    primary: ProportionTestResult, aov_values: list[float]
) -> list[BusinessImpact]:
    inc_conversions = incremental_conversions(primary)
    return [
        BusinessImpact(
            incremental_conversions=inc_conversions,
            aov=aov,
            incremental_revenue=inc_conversions * aov,
        )
        for aov in aov_values
    ]
