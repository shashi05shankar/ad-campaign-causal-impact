"""Multiple-comparison correction across the segment-level p-values."""

from dataclasses import dataclass

from statsmodels.stats.multitest import multipletests

from adcausal.stats.segments import SegmentTestResult


@dataclass
class CorrectedSegmentResult:
    segment_result: SegmentTestResult
    naive_significant: bool
    bonferroni_significant: bool
    bonferroni_p: float
    fdr_bh_significant: bool
    fdr_bh_p: float


def apply_corrections(
    segment_results: list[SegmentTestResult], alpha: float = 0.05
) -> list[CorrectedSegmentResult]:
    if not segment_results:
        return []

    p_values = [r.p_value for r in segment_results]

    bonf_reject, bonf_p, _, _ = multipletests(p_values, alpha=alpha, method="bonferroni")
    fdr_reject, fdr_p, _, _ = multipletests(p_values, alpha=alpha, method="fdr_bh")

    return [
        CorrectedSegmentResult(
            segment_result=r,
            naive_significant=r.p_value < alpha,
            bonferroni_significant=bool(bonf_reject[i]),
            bonferroni_p=float(bonf_p[i]),
            fdr_bh_significant=bool(fdr_reject[i]),
            fdr_bh_p=float(fdr_p[i]),
        )
        for i, r in enumerate(segment_results)
    ]


@dataclass
class CorrectionSummary:
    n_segments: int
    n_naive_significant: int
    n_bonferroni_significant: int
    n_fdr_bh_significant: int


def summarize_corrections(corrected: list[CorrectedSegmentResult]) -> CorrectionSummary:
    return CorrectionSummary(
        n_segments=len(corrected),
        n_naive_significant=sum(c.naive_significant for c in corrected),
        n_bonferroni_significant=sum(c.bonferroni_significant for c in corrected),
        n_fdr_bh_significant=sum(c.fdr_bh_significant for c in corrected),
    )
