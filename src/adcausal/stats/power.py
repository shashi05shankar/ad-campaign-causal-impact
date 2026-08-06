"""Post-hoc power and minimum-detectable-effect (MDE) analysis for the
two-proportion z-test, accounting for the actual (imbalanced) group sizes."""

import math
from dataclasses import dataclass

from statsmodels.stats.power import NormalIndPower

_power_solver = NormalIndPower()


@dataclass
class PowerResult:
    achieved_power: float
    mde_cohens_h: float
    mde_ad_conversion_rate: float


def achieved_power(effect_size_h: float, n1: int, n2: int, alpha: float = 0.05) -> float:
    """Power actually achieved at the observed effect size and sample sizes.
    n1 = ad (treatment) group size, n2 = psa (control) group size."""
    ratio = n2 / n1
    return float(
        _power_solver.power(
            effect_size=abs(effect_size_h), nobs1=n1, alpha=alpha, ratio=ratio
        )
    )


def minimum_detectable_effect_h(
    n1: int, n2: int, alpha: float = 0.05, power: float = 0.80
) -> float:
    """Smallest Cohen's h detectable at the given power, for the actual
    sample sizes and group-size ratio (not a rebalanced hypothetical)."""
    ratio = n2 / n1
    return float(
        _power_solver.solve_power(
            effect_size=None, nobs1=n1, alpha=alpha, power=power, ratio=ratio
        )
    )


def mde_as_ad_conversion_rate(mde_h: float, control_rate: float) -> float:
    """Convert an MDE expressed in Cohen's h units back into an absolute ad-group
    conversion rate, given the observed control (psa) conversion rate as baseline.
    Inverts h = 2*asin(sqrt(p1)) - 2*asin(sqrt(p2)) for p1."""
    phi2 = math.asin(math.sqrt(control_rate))
    p1 = math.sin(mde_h / 2 + phi2) ** 2
    return p1


def run_power_analysis(
    effect_size_h: float,
    n1: int,
    n2: int,
    control_rate: float,
    alpha: float = 0.05,
    power_target: float = 0.80,
) -> PowerResult:
    power = achieved_power(effect_size_h, n1, n2, alpha)
    mde_h = minimum_detectable_effect_h(n1, n2, alpha, power_target)
    mde_rate = mde_as_ad_conversion_rate(mde_h, control_rate)
    return PowerResult(
        achieved_power=power, mde_cohens_h=mde_h, mde_ad_conversion_rate=mde_rate
    )
