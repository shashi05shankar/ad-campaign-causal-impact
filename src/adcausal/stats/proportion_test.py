"""Two-proportion z-test, effect size, and confidence intervals.

All functions take raw counts (successes, trials) rather than a DataFrame so
they're independently testable against hand-computed reference values.
"""

import math
from dataclasses import dataclass

from statsmodels.stats.proportion import proportion_confint, proportions_ztest


@dataclass
class ProportionTestResult:
    count1: int
    nobs1: int
    count2: int
    nobs2: int
    p1: float
    p2: float
    diff: float
    z_stat: float
    p_value: float


def two_proportion_ztest(
    count1: int, nobs1: int, count2: int, nobs2: int
) -> ProportionTestResult:
    """Two-sided two-proportion z-test. Group 1 is the treatment/ad arm."""
    z_stat, p_value = proportions_ztest(
        count=[count1, count2], nobs=[nobs1, nobs2], alternative="two-sided"
    )
    p1 = count1 / nobs1
    p2 = count2 / nobs2
    return ProportionTestResult(
        count1=count1,
        nobs1=nobs1,
        count2=count2,
        nobs2=nobs2,
        p1=p1,
        p2=p2,
        diff=p1 - p2,
        z_stat=float(z_stat),
        p_value=float(p_value),
    )


def cohens_h(p1: float, p2: float) -> float:
    """Cohen's h effect size for a difference between two proportions."""
    return 2 * math.asin(math.sqrt(p1)) - 2 * math.asin(math.sqrt(p2))


def wilson_score_interval(count: int, nobs: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score CI for a single proportion."""
    low, high = proportion_confint(count, nobs, alpha=alpha, method="wilson")
    return float(low), float(high)


def newcombe_wilson_ci_diff(
    count1: int, nobs1: int, count2: int, nobs2: int, alpha: float = 0.05
) -> tuple[float, float]:
    """Newcombe's hybrid Wilson-score CI for the difference of two independent
    proportions (p1 - p2). More reliable than the plain normal-approximation
    CI when proportions are small, as they are here (~1-3% conversion)."""
    p1 = count1 / nobs1
    p2 = count2 / nobs2
    l1, u1 = wilson_score_interval(count1, nobs1, alpha)
    l2, u2 = wilson_score_interval(count2, nobs2, alpha)
    diff = p1 - p2
    lower = diff - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    upper = diff + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return lower, upper
