"""CLI entry point: run the full causal-impact analysis and write results/results.json."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from adcausal.config import DEFAULT_RESULTS_PATH
from adcausal.pipeline import run_full_analysis, save_results


def main() -> None:
    results = run_full_analysis()
    save_results(results)
    print(f"Wrote results to {DEFAULT_RESULTS_PATH}")
    print(f"Primary test: p_ad={results['primary_test']['p_ad']:.4f} "
          f"p_psa={results['primary_test']['p_psa']:.4f} "
          f"p_value={results['primary_test']['p_value']:.3e}")
    cs = results["correction_summary"]
    print(f"Segments: {cs['n_naive_significant']}/{cs['n_segments']} naive-significant, "
          f"{cs['n_bonferroni_significant']} survive Bonferroni, "
          f"{cs['n_fdr_bh_significant']} survive FDR-BH")


if __name__ == "__main__":
    main()
