import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from adcausal.config import DEFAULT_RESULTS_PATH
from adcausal.dashboard.data import load_results

st.set_page_config(page_title="Ad Campaign Causal Impact", layout="wide")

results_path = Path(os.environ.get("ADCAUSAL_RESULTS_PATH", DEFAULT_RESULTS_PATH))
results = load_results(results_path)

st.title("Marketing Campaign Causal Impact & Targeting Analysis")
st.caption(
    "Real randomized experiment (ad vs. PSA control), Kaggle "
    "'Marketing A/B Testing' dataset -- faviovaz/marketing-ab-testing"
)

if results is None:
    st.error(
        f"No results found at {results_path}. Run `python scripts/run_pipeline.py` first."
    )
    st.stop()

primary = results["primary_test"]
power = results["power_analysis"]
business = results["business_impact"]
segments = results["segments"]
correction = results["correction_summary"]
recommendation = results["targeting_recommendation"]
data_summary = results["data_summary"]

st.subheader("1. Is the ad campaign actually working?")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Ad conversion rate", f"{primary['p_ad']:.3%}")
c2.metric("PSA (control) conversion rate", f"{primary['p_psa']:.3%}")
c3.metric(
    "Lift",
    f"{primary['diff']:.3%}",
    delta=f"{primary['diff'] / primary['p_psa']:.1%} relative",
)
c4.metric("p-value", f"{primary['p_value']:.2e}")

st.markdown(
    f"95% CI on the difference (Wilson/Newcombe): "
    f"**[{primary['ci_low']:.3%}, {primary['ci_high']:.3%}]** &nbsp;|&nbsp; "
    f"Cohen's h = **{primary['cohens_h']:.4f}** &nbsp;|&nbsp; "
    f"z = **{primary['z_stat']:.2f}**"
)
st.caption(
    f"n(ad) = {primary['n_ad']:,} &nbsp;|&nbsp; n(psa) = {primary['n_psa']:,} "
    f"&nbsp;|&nbsp; total rows = {data_summary['n_rows']:,}"
)

st.subheader("2. Was the experiment well-powered?")
p1, p2, p3 = st.columns(3)
p1.metric("Achieved power (observed effect)", f"{power['achieved_power']:.3f}")
p2.metric("Minimum detectable effect (Cohen's h)", f"{power['mde_cohens_h']:.4f}")
p3.metric(
    "MDE as ad conversion rate",
    f"{power['mde_ad_conversion_rate']:.3%}",
    help="Smallest ad-group conversion rate this experiment could reliably "
    "detect at 80% power, given the actual (imbalanced) sample sizes.",
)
st.caption(
    "The overall experiment is very well-powered because of the large sample size. "
    "This is not uniformly true at the segment level below -- the control (PSA) arm "
    "is only 4% of the data, so some segments have thin control-arm counts."
)

st.subheader("3. What is this worth in revenue? (sensitivity range)")
st.info(
    "The dataset has no price/revenue column. Incremental revenue below is "
    "computed under an **assumed average order value (AOV)**, shown across a "
    "sensitivity range rather than a single number -- pick the row that matches "
    "your actual AOV.",
    icon="ℹ️",
)
biz_df = pd.DataFrame(business)
biz_df = biz_df.rename(
    columns={
        "aov": "Assumed AOV ($)",
        "incremental_conversions": "Incremental conversions",
        "incremental_revenue": "Incremental revenue ($)",
    }
)
st.dataframe(biz_df.style.format({"Incremental conversions": "{:.0f}", "Incremental revenue ($)": "${:,.0f}"}), hide_index=True)

st.subheader("4. Which segments show genuine (corrected) lift?")
s1, s2, s3 = st.columns(3)
s1.metric("Naive significant (uncorrected, α=0.05)", correction["n_naive_significant"], help=f"out of {correction['n_segments']} segment tests")
s2.metric("Survive Bonferroni", correction["n_bonferroni_significant"])
s3.metric("Survive FDR-BH", correction["n_fdr_bh_significant"])

seg_df = pd.DataFrame(segments)
seg_df["lift"] = seg_df["diff"]
fig = px.bar(
    seg_df.sort_values("lift"),
    x="lift",
    y="segment",
    color="fdr_bh_significant",
    facet_row="dimension" if seg_df["dimension"].nunique() <= 3 else None,
    orientation="h",
    labels={"lift": "Conversion-rate lift (ad - psa)", "fdr_bh_significant": "Survives FDR-BH"},
    title="Segment-level lift, colored by FDR-BH-corrected significance",
    height=700,
)
st.plotly_chart(fig, use_container_width=True)

display_cols = [
    "dimension", "segment", "n_ad", "n_psa", "p_ad", "p_psa", "diff", "p_value",
    "naive_significant", "bonferroni_significant", "fdr_bh_significant",
]
st.dataframe(
    seg_df[display_cols].sort_values(["dimension", "diff"], ascending=[True, False]),
    hide_index=True,
)

st.subheader("5. Targeting recommendation")
st.write(recommendation["rationale"])
rec_df = pd.DataFrame(recommendation["top_segments"])
if not rec_df.empty:
    st.dataframe(rec_df, hide_index=True)
else:
    st.warning("No segments survived correction -- no targeting call can be made with confidence.")
