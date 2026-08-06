"""Orchestrates the full causal-impact analysis: load data -> primary test ->
power analysis -> business translation -> segment tests -> multiple-comparison
correction -> targeting recommendation -> results/results.json.
"""

import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from adcausal.business import incremental_revenue_sensitivity
from adcausal.config import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_DATA_PATH,
    DEFAULT_RESULTS_PATH,
    load_config,
)
from adcausal.data import load_clean, summarize
from adcausal.stats.correction import apply_corrections, summarize_corrections
from adcausal.stats.power import run_power_analysis
from adcausal.stats.proportion_test import cohens_h, newcombe_wilson_ci_diff, two_proportion_ztest
from adcausal.stats.segments import (
    DAY_COL,
    DAYPART_COL,
    TOTAL_ADS_COL,
    build_segments,
    interaction_lr_test,
    run_all_segment_tests,
)

TOP_N_RECOMMENDATIONS = 5


def run_full_analysis(
    data_path: Path = DEFAULT_DATA_PATH, config_path: Path = DEFAULT_CONFIG_PATH
) -> dict:
    config = load_config(config_path)
    df = load_clean(data_path)
    data_summary = summarize(df)

    ad = df[df["test_group"] == "ad"]
    psa = df[df["test_group"] == "psa"]
    c1, n1 = int(ad["converted"].sum()), len(ad)
    c2, n2 = int(psa["converted"].sum()), len(psa)

    primary = two_proportion_ztest(c1, n1, c2, n2)
    ci_low, ci_high = newcombe_wilson_ci_diff(c1, n1, c2, n2)
    h = cohens_h(primary.p1, primary.p2)
    power_result = run_power_analysis(h, n1, n2, primary.p2, config.alpha, config.power_target)

    business_impacts = incremental_revenue_sensitivity(primary, config.business.aov_values)

    segment_results = run_all_segment_tests(df, config.segments)
    corrected = apply_corrections(segment_results, alpha=config.alpha)
    correction_summary = summarize_corrections(corrected)

    seg_df = build_segments(df, config.segments)
    interaction_results = [
        interaction_lr_test(seg_df, dim) for dim in (TOTAL_ADS_COL, DAY_COL, DAYPART_COL)
    ]

    recommended = sorted(
        (c for c in corrected if c.fdr_bh_significant and c.segment_result.diff > 0),
        key=lambda c: c.segment_result.diff,
        reverse=True,
    )[:TOP_N_RECOMMENDATIONS]

    results = {
        "generated_at": datetime.now(UTC).isoformat(),
        "data_summary": data_summary,
        "primary_test": {
            "n_ad": n1,
            "n_psa": n2,
            "p_ad": primary.p1,
            "p_psa": primary.p2,
            "diff": primary.diff,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "z_stat": primary.z_stat,
            "p_value": primary.p_value,
            "cohens_h": h,
        },
        "power_analysis": {
            "alpha": config.alpha,
            "power_target": config.power_target,
            "achieved_power": power_result.achieved_power,
            "mde_cohens_h": power_result.mde_cohens_h,
            "mde_ad_conversion_rate": power_result.mde_ad_conversion_rate,
        },
        "business_impact": [asdict(b) for b in business_impacts],
        "segments": [
            {
                **asdict(c.segment_result),
                "naive_significant": c.naive_significant,
                "bonferroni_significant": c.bonferroni_significant,
                "bonferroni_p": c.bonferroni_p,
                "fdr_bh_significant": c.fdr_bh_significant,
                "fdr_bh_p": c.fdr_bh_p,
            }
            for c in corrected
        ],
        "interaction_tests": [asdict(r) for r in interaction_results],
        "correction_summary": asdict(correction_summary),
        "targeting_recommendation": {
            "top_segments": [
                {
                    "dimension": c.segment_result.dimension,
                    "segment": c.segment_result.segment,
                    "diff": c.segment_result.diff,
                    "fdr_bh_p": c.fdr_bh_p,
                }
                for c in recommended
            ],
            "rationale": (
                "Ranked by conversion-rate lift among segments whose treatment "
                "effect survives Benjamini-Hochberg FDR correction across all "
                f"{correction_summary.n_segments} segment tests "
                f"(alpha={config.alpha})."
            ),
        },
    }
    return results


def save_results(results: dict, path: Path = DEFAULT_RESULTS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
