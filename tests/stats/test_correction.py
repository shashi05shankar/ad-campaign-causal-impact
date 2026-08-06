
from adcausal.stats.correction import apply_corrections, summarize_corrections
from adcausal.stats.segments import SegmentTestResult


def _fake_segment(p_value: float, diff: float = 0.01, segment: str = "x") -> SegmentTestResult:
    return SegmentTestResult(
        dimension="dim",
        segment=segment,
        n_ad=1000,
        n_psa=1000,
        p_ad=0.02 + diff,
        p_psa=0.02,
        diff=diff,
        z_stat=0.0,
        p_value=p_value,
        ci_low=-0.01,
        ci_high=0.01,
        cohens_h=0.0,
    )


def test_apply_corrections_known_p_values():
    # Hand-checkable: 4 tests, alpha=0.05
    # Bonferroni threshold = 0.05/4 = 0.0125 -> only p=0.01 survives
    # BH: sort p=[0.01,0.03,0.04,0.5], thresholds=[0.0125,0.025,0.0375,0.05]
    #   largest p_i <= (i/m)*alpha: i=1 -> 0.01<=0.0125 True; i=2 -> 0.03<=0.025 False;
    #   i=3 -> 0.04<=0.0375 False; i=4 -> 0.5<=0.05 False
    #   BH rejects only the p=0.01 test (same as bonferroni here)
    p_values = [0.01, 0.03, 0.04, 0.5]
    segments = [_fake_segment(p) for p in p_values]

    corrected = apply_corrections(segments, alpha=0.05)

    bonf_sig = [c.bonferroni_significant for c in corrected]
    fdr_sig = [c.fdr_bh_significant for c in corrected]
    naive_sig = [c.naive_significant for c in corrected]

    assert naive_sig == [True, True, True, False]
    assert bonf_sig == [True, False, False, False]
    assert fdr_sig == [True, False, False, False]


def test_apply_corrections_fdr_less_conservative_than_bonferroni():
    # A case where several p-values cluster just under alpha -- FDR-BH should
    # retain at least as many rejections as Bonferroni.
    p_values = [0.001, 0.008, 0.012, 0.02, 0.03, 0.04]
    segments = [_fake_segment(p) for p in p_values]

    corrected = apply_corrections(segments, alpha=0.05)
    n_bonf = sum(c.bonferroni_significant for c in corrected)
    n_fdr = sum(c.fdr_bh_significant for c in corrected)

    assert n_fdr >= n_bonf


def test_summarize_corrections_counts():
    p_values = [0.001, 0.008, 0.012, 0.02, 0.03, 0.9]
    segments = [_fake_segment(p) for p in p_values]
    corrected = apply_corrections(segments, alpha=0.05)

    summary = summarize_corrections(corrected)
    assert summary.n_segments == 6
    assert summary.n_naive_significant == 5
    assert summary.n_bonferroni_significant <= summary.n_fdr_bh_significant
    assert summary.n_fdr_bh_significant <= summary.n_naive_significant


def test_apply_corrections_empty_list():
    corrected = apply_corrections([], alpha=0.05)
    assert corrected == []
    summary = summarize_corrections(corrected)
    assert summary.n_segments == 0
