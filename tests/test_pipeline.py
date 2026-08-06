import json

from adcausal.config import DEFAULT_CONFIG_PATH
from adcausal.pipeline import run_full_analysis, save_results


def test_run_full_analysis_on_synthetic_data_has_expected_keys(synthetic_csv):
    results = run_full_analysis(data_path=synthetic_csv, config_path=DEFAULT_CONFIG_PATH)

    for key in (
        "generated_at",
        "data_summary",
        "primary_test",
        "power_analysis",
        "business_impact",
        "segments",
        "interaction_tests",
        "correction_summary",
        "targeting_recommendation",
    ):
        assert key in results


def test_run_full_analysis_primary_test_detects_baked_in_lift(synthetic_csv):
    # synthetic_raw_df fixture bakes in ad=20% conversion vs psa=10%
    results = run_full_analysis(data_path=synthetic_csv, config_path=DEFAULT_CONFIG_PATH)
    primary = results["primary_test"]
    assert primary["p_ad"] > primary["p_psa"]
    assert primary["diff"] > 0


def test_run_full_analysis_segments_count_matches_correction_summary(synthetic_csv):
    results = run_full_analysis(data_path=synthetic_csv, config_path=DEFAULT_CONFIG_PATH)
    assert len(results["segments"]) == results["correction_summary"]["n_segments"]


def test_run_full_analysis_business_impact_uses_configured_aov_values(synthetic_csv, base_config):
    results = run_full_analysis(data_path=synthetic_csv, config_path=DEFAULT_CONFIG_PATH)
    aovs = [b["aov"] for b in results["business_impact"]]
    assert aovs == base_config.business.aov_values


def test_save_results_writes_valid_json(synthetic_csv, tmp_path):
    results = run_full_analysis(data_path=synthetic_csv, config_path=DEFAULT_CONFIG_PATH)
    out_path = tmp_path / "results.json"
    save_results(results, out_path)

    assert out_path.exists()
    with open(out_path) as f:
        loaded = json.load(f)
    assert loaded["primary_test"]["n_ad"] == results["primary_test"]["n_ad"]
