import json

import pytest
from fastapi.testclient import TestClient

from adcausal.api import main as main_module


@pytest.fixture
def sample_results() -> dict:
    return {
        "primary_test": {
            "n_ad": 1000,
            "n_psa": 500,
            "p_ad": 0.05,
            "p_psa": 0.03,
            "diff": 0.02,
            "ci_low": 0.005,
            "ci_high": 0.035,
            "z_stat": 2.5,
            "p_value": 0.01,
            "cohens_h": 0.1,
        },
        "power_analysis": {"achieved_power": 0.9, "mde_cohens_h": 0.05},
        "business_impact": [{"aov": 30.0, "incremental_conversions": 20.0, "incremental_revenue": 600.0}],
        "segments": [
            {
                "dimension": "most_ads_day",
                "segment": "Monday",
                "n_ad": 100,
                "n_psa": 50,
                "p_ad": 0.06,
                "p_psa": 0.02,
                "diff": 0.04,
                "p_value": 0.01,
                "naive_significant": True,
                "bonferroni_significant": True,
                "fdr_bh_significant": True,
            }
        ],
        "correction_summary": {
            "n_segments": 1,
            "n_naive_significant": 1,
            "n_bonferroni_significant": 1,
            "n_fdr_bh_significant": 1,
        },
        "targeting_recommendation": {
            "top_segments": [{"dimension": "most_ads_day", "segment": "Monday", "diff": 0.04}],
            "rationale": "test rationale",
        },
    }


@pytest.fixture
def client_with_results(tmp_path, monkeypatch, sample_results):
    results_path = tmp_path / "results.json"
    with open(results_path, "w") as f:
        json.dump(sample_results, f)
    monkeypatch.setenv("ADCAUSAL_RESULTS_PATH", str(results_path))
    with TestClient(main_module.app) as client:
        yield client


@pytest.fixture
def client_without_results(tmp_path, monkeypatch):
    monkeypatch.setenv("ADCAUSAL_RESULTS_PATH", str(tmp_path / "does_not_exist.json"))
    with TestClient(main_module.app) as client:
        yield client


def test_health_reports_results_loaded(client_with_results):
    resp = client_with_results.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "results_loaded": True}


def test_health_reports_results_not_loaded(client_without_results):
    resp = client_without_results.get("/health")
    assert resp.status_code == 200
    assert resp.json()["results_loaded"] is False


def test_primary_endpoint_returns_expected_fields(client_with_results, sample_results):
    resp = client_with_results.get("/results/primary")
    assert resp.status_code == 200
    assert resp.json() == sample_results["primary_test"]


def test_segments_endpoint_returns_segments_and_summary(client_with_results, sample_results):
    resp = client_with_results.get("/results/segments")
    assert resp.status_code == 200
    body = resp.json()
    assert body["segments"] == sample_results["segments"]
    assert body["correction_summary"] == sample_results["correction_summary"]


def test_recommendation_endpoint(client_with_results, sample_results):
    resp = client_with_results.get("/results/recommendation")
    assert resp.status_code == 200
    assert resp.json() == sample_results["targeting_recommendation"]


def test_business_endpoint(client_with_results, sample_results):
    resp = client_with_results.get("/results/business")
    assert resp.status_code == 200
    assert resp.json() == sample_results["business_impact"]


def test_endpoints_404_when_no_results_loaded(client_without_results):
    for endpoint in ("/results/primary", "/results/segments", "/results/recommendation"):
        resp = client_without_results.get(endpoint)
        assert resp.status_code == 404
