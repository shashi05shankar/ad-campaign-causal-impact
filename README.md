# Marketing Campaign Causal Impact & Targeting Analysis

Causal-impact analysis and budget-targeting recommendation for a real, randomized
Facebook ad-campaign experiment — 588,101 users, ad vs. PSA (public service
announcement) control. Two-proportion z-test, power analysis, and
heterogeneous-treatment-effect segment testing with multiple-comparison
correction, served via FastAPI + Streamlit.

**Why a causal project:** predictive models (classification, forecasting) answer
"what will happen"; this project answers "did the campaign *cause* the lift, and
is it safe to say so statistically" — the question most correlation-heatmap
student projects never actually test.

## Business problem

> Is the ad campaign actually causing more conversions than a generic PSA/control,
> and is the spend justified? Which user segments (by ad frequency, day, hour)
> show the strongest causal lift, so budget could be targeted rather than spread
> evenly?

## Dataset

[Kaggle "Marketing A/B Testing"](https://www.kaggle.com/datasets/faviovaz/marketing-ab-testing)
(`faviovaz/marketing-ab-testing`) — a genuine randomized experiment: users were
randomly assigned to see a Facebook **ad** (treatment) or a **PSA** (control),
and their conversion was tracked.

| | |
|---|---|
| Rows | 588,101 |
| Ad group | 564,577 (96.0%) |
| PSA (control) group | 23,524 (4.0%) |
| Nulls / duplicates | 0 / 0 |
| Columns | `user_id`, `test_group` (ad/psa), `converted` (bool), `total_ads`, `most_ads_day`, `most_ads_hour` |

Because assignment was randomized, the simple difference in conversion rates
is an unbiased estimate of the causal effect — no confounder adjustment
required, which is what makes the causal claim below legitimate.

## Results (from an actual run on the full dataset — see `results/results.json`)

### 1. Primary causal test

| Ad conversion | PSA conversion | Lift | 95% CI (Wilson/Newcombe) | z | p-value |
|---|---|---|---|---|---|
| 2.555% | 1.785% | **+0.769 pp (43.1% relative)** | [0.587%, 0.936%] | 7.37 | 1.71e-13 |

Cohen's h = 0.0530 (small-to-moderate effect, but decisively non-zero at this
sample size).

### 2. Was the experiment well-powered?

| Achieved power (observed effect) | Minimum detectable effect (Cohen's h) | MDE as ad conversion rate |
|---|---|---|
| ~1.000 | 0.0186 | 2.041% |

The overall test is essentially fully powered — at 588K rows it could detect
an ad-group conversion rate as low as **2.04%** (vs. the observed PSA baseline
of 1.79%) at 80% power. This power margin does **not** carry uniformly down to
the segment level below: the control (PSA) arm is only 4% of the data, so some
segment cells have thin control counts and correspondingly weaker power — a
real limitation, not a footnote.

### 3. Business impact — AOV sensitivity range

The dataset has no price/revenue column, so any dollar figure requires an
**assumed average order value (AOV)**. Rather than pick one arbitrary number,
incremental revenue is reported across a sensitivity range; **$30 is the
reference value** used for the resume-facing headline number.

| Assumed AOV | Incremental conversions | Incremental revenue |
|---|---|---|
| $20 | 4,343 | $86,860 |
| **$30 (reference)** | **4,343** | **$130,289** |
| $50 | 4,343 | $217,149 |

*(Incremental conversions = observed lift × ad-group size; incremental revenue
= incremental conversions × assumed AOV. Full derivation in
[`src/adcausal/business.py`](src/adcausal/business.py).)*

### 4. Segment-level targeting analysis (heterogeneous treatment effects)

Three segmentation dimensions were stratified-tested: `total_ads` quartile
(4 buckets), `most_ads_day` (7 days), and `most_ads_hour` grouped into 4
dayparts (24 raw hours were too thin in the 23.5K-row control arm) — **15
segment tests** total, each cross-checked with a likelihood-ratio
interaction-term test (logistic regression) per dimension — all three
dimensions show a statistically significant interaction (p = 3.2e-5, 0.013,
0.013), i.e. the treatment effect genuinely does vary across all three.

| | Naive (uncorrected, α=0.05) | Bonferroni | Benjamini-Hochberg FDR |
|---|---|---|---|
| Segments "significant" | **10 / 15** | **7 / 15** | **10 / 15** |

**3 of the 10 naively-significant segments do not survive Bonferroni
correction** — a naive analysis would have overstated how many segments show
real lift. FDR-BH retains all 10 here because the surviving p-values are
strongly separated from the correction threshold at this sample size, not
because the correction was skipped.

### 5. Targeting recommendation

Top segments by lift, restricted to those surviving FDR-BH correction:

| Rank | Dimension | Segment | Lift |
|---|---|---|---|
| 1 | total_ads_bucket | 27–2065 ads seen | +2.99 pp |
| 2 | most_ads_day | Tuesday | +1.60 pp |
| 3 | daypart | night | +1.21 pp |
| 4 | most_ads_day | Monday | +1.07 pp |
| 5 | most_ads_day | Wednesday | +0.96 pp |

**Recommendation:** prioritize spend on high-frequency-exposure users
(top total_ads quartile) and Tuesday/Monday/Wednesday scheduling — these show
the largest corrected-significant lift, i.e. the strongest defensible case for
reallocating budget.

## Quick Start

```bash
git clone <your-repo-url> ad-campaign-causal-impact && cd ad-campaign-causal-impact
python -m venv .venv
.venv\Scripts\activate          # Windows;  source .venv/bin/activate  # Unix
pip install -e ".[dev,api,dashboard]"

# 1. Get the data (tries kagglehub, falls back to manual instructions)
python scripts/download_data.py

# 2. Run the full analysis -> results/results.json
python scripts/run_pipeline.py

# 3. Tests
pytest -q

# 4. API
uvicorn adcausal.api.main:app --reload
curl http://127.0.0.1:8000/results/primary

# 5. Dashboard
streamlit run src/adcausal/dashboard/app.py

# 6. Docker (both services)
docker compose up --build
```

## Architecture

```
data/raw/marketing_AB.csv
        |
        v
  adcausal.data        (load, validate, clean)
        |
        v
  adcausal.stats.*      two-proportion z-test, power, segments, correction
  adcausal.business      AOV sensitivity
        |
        v
  adcausal.pipeline      orchestrates -> results/results.json
        |
        +---------------------------+
        v                           v
  adcausal.api (FastAPI)     adcausal.dashboard (Streamlit)
```

## Project layout

```
src/adcausal/
  config.py           pydantic config loaded from configs/base.yaml
  data.py              load / validate / clean
  stats/
    proportion_test.py  two-proportion z-test, Cohen's h, Wilson/Newcombe CI
    power.py             achieved power, minimum detectable effect
    segments.py          stratified segment tests + interaction LR test
    correction.py         Bonferroni / FDR-BH multiple-comparison correction
  business.py           AOV sensitivity -> incremental revenue
  pipeline.py           orchestrator -> results/results.json
  api/main.py            FastAPI service
  dashboard/app.py       Streamlit dashboard
tests/                 mirrors src/adcausal/ 1:1, 58 tests
```

## Assumptions & limitations

- **AOV assumption**: no revenue/price column exists in the source data. All
  dollar figures depend on an assumed AOV, reported as a sensitivity range
  ($20 / $30 / $50), never presented as a single hidden-assumption number.
- **Segment power**: the control (PSA) arm is only 4% of the data. Segment-level
  tests, especially finer cuts, have less power than the primary test — this is
  exactly why the power analysis and multiple-comparison correction are load-bearing
  parts of this analysis rather than decoration.
- **Daypart binning**: `most_ads_hour` (0-23) was grouped into 4 dayparts rather
  than tested at raw hourly granularity, to avoid near-empty control-arm cells.
- **Scope**: this project deliberately stays within the classical-statistics
  toolkit (scipy/statsmodels) rather than adding EconML/DoWhy causal-ML tooling,
  since the randomized design already makes the simple estimator unbiased —
  a heavier package would add a resume keyword, not additional rigor, here.
- **Docker**: `Dockerfile` / `docker-compose.yml` are written and their referenced
  paths verified, but `docker compose up --build` has not been run in this
  development environment (no Docker daemon available) — verify on a machine
  with Docker installed before relying on it.

## Tests

```bash
pytest -q
```

58 tests, mirroring `src/adcausal/` 1:1. `tests/stats/test_proportion_test.py`
includes a hand-checkable synthetic case (40/200 vs 20/200) with the
two-proportion z-statistic computed independently via the textbook pooled-variance
formula, as ground truth for the test-statistic implementation — separate from
the real-data analysis above.
