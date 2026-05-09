"""
AutoEDA Pro — Streamlit UI
Production-grade frontend for the autonomous EDA system.
"""

import io
import json
import os
import sys
import time
from pathlib import Path

import streamlit as st

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.pipeline_runner import AutoEDAPipeline

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="AutoEDA Pro",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=DM+Sans:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}
.main-title {
    font-size: 2.5rem;
    font-weight: 700;
    background: linear-gradient(135deg, #00d4aa, #7c6ff7);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.metric-card {
    background: #161920;
    border: 1px solid #252830;
    border-radius: 12px;
    padding: 1.25rem;
    text-align: center;
}
.badge-success { color: #34d399; font-weight: 600; }
.badge-error { color: #f87171; font-weight: 600; }
.badge-warn { color: #fbbf24; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("## ⚙️ AutoEDA Pro")
    st.markdown("---")
    st.markdown("**Configuration**")

    groq_key = st.text_input(
        "Groq API Key",
        placeholder="gsk_...",
        type="password",
        help="Get your key at console.groq.com",
    )
    if groq_key:
        os.environ["GROQ_API_KEY"] = groq_key

    target_col = st.text_input(
        "Target Column (optional)",
        placeholder="e.g. churn, price, survived",
        help="Leave blank for auto-detection",
    )

    nl_query = st.text_area(
        "Natural Language Query",
        placeholder="e.g. Explain this dataset and tell me which features matter most",
        height=100,
    )

    st.markdown("---")
    st.markdown("**About**")
    st.caption("AutoEDA Pro v1.0.0 — Multi-agent autonomous EDA system powered by Groq LLMs")


# ---------------------------------------------------------------------------
# Main UI
# ---------------------------------------------------------------------------

st.markdown('<div class="main-title">🧠 AutoEDA Pro</div>', unsafe_allow_html=True)
st.markdown("**Autonomous Data Analysis System** — upload any dataset, get instant insights")
st.markdown("---")

uploaded_file = st.file_uploader(
    "Upload Dataset",
    type=["csv", "xlsx", "xls", "json", "tsv"],
    help="Supports CSV, Excel, JSON, TSV files up to 200MB",
)

col1, col2, col3 = st.columns([1, 1, 2])
with col1:
    run_btn = st.button("🚀 Run AutoEDA", type="primary", disabled=uploaded_file is None)
with col2:
    sample_mode = st.checkbox("Sample Mode (faster)", value=False)

if uploaded_file and run_btn:
    file_bytes = uploaded_file.read()

    # Progress UI
    progress_bar = st.progress(0)
    status_area = st.empty()
    log_area = st.empty()

    agents = [
        ("📋 Data Profiling", 0.15),
        ("🧹 Data Cleaning", 0.35),
        ("✅ Validation", 0.50),
        ("📊 Analysis", 0.75),
        ("📈 Visualization", 0.90),
        ("📝 Report Generation", 1.0),
    ]

    # Animate progress
    status_area.info("⚙️ Initializing pipeline...")
    progress_bar.progress(0.05)

    def update_progress(step_idx: int) -> None:
        label, frac = agents[step_idx]
        status_area.info(f"Running: {label}")
        progress_bar.progress(frac)
        time.sleep(0.1)

    try:
        pipeline = AutoEDAPipeline()

        with st.spinner("Running AutoEDA pipeline..."):
            result = pipeline.run(
                file_bytes=file_bytes,
                file_name=uploaded_file.name,
                target_column=target_col or None,
                natural_language_query=nl_query or None,
            )

        progress_bar.progress(1.0)
        status_area.success("✅ Pipeline complete!")

    except Exception as e:
        st.error(f"Pipeline failed: {e}")
        st.stop()

    # ---------------------------------------------------------------------------
    # Results
    # ---------------------------------------------------------------------------

    st.markdown("---")
    summary = result.get("summary", {})

    # Top metrics
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    with m1:
        raw = summary.get("raw_shape", [0, 0])
        st.metric("Raw Rows", f"{raw[0]:,}" if raw else "N/A")
    with m2:
        clean = summary.get("cleaned_shape", [0, 0])
        st.metric("Cleaned Rows", f"{clean[0]:,}" if clean else "N/A")
    with m3:
        st.metric("Quality Score", f"{summary.get('data_quality_score', 0):.3f}")
    with m4:
        st.metric("Plots", summary.get("plots_generated", 0))
    with m5:
        st.metric("Target", summary.get("target_column") or "None")
    with m6:
        st.metric("Duration", f"{result.get('duration_seconds', 0):.1f}s")

    # Tabs
    tab_insights, tab_schema, tab_validation, tab_plots, tab_lineage, tab_raw = st.tabs([
        "🧠 Insights", "📋 Schema", "✅ Validation", "📈 Plots", "🔄 Lineage", "📄 Raw JSON"
    ])

    with tab_insights:
        insights = result.get("insights", {})
        if "human_summary" in insights:
            st.markdown("### AI-Generated Summary")
            st.info(insights["human_summary"])

        bl = insights.get("baseline_model", {})
        if bl and "mean_score" in bl:
            st.markdown("### Baseline Model Performance")
            cols = st.columns(4)
            cols[0].metric("Task", bl.get("task", "").title())
            cols[1].metric("Model", bl.get("model", ""))
            cols[2].metric(f"CV {bl.get('scoring', '')}", f"{bl.get('mean_score', 0):.4f}")
            cols[3].metric("Std Dev", f"±{bl.get('std_score', 0):.4f}")

        fi = result.get("summary", {})
        fi_data = insights.get("feature_importance", {})
        if fi_data:
            st.markdown("### Feature Importance")
            import pandas as pd
            fi_df = pd.DataFrame(list(fi_data.items())[:15], columns=["Feature", "Importance"])
            st.bar_chart(fi_df.set_index("Feature"))

        # Correlation heatmap data
        corr = insights.get("correlations", {}).get("pearson", {}).get("top_pairs", [])
        if corr:
            st.markdown("### Top Correlations")
            import pandas as pd
            corr_df = pd.DataFrame(corr)
            st.dataframe(corr_df, use_container_width=True)

    with tab_schema:
        schema = result.get("schema", {})
        cols_data = schema.get("columns", {})
        if cols_data:
            import pandas as pd
            schema_rows = []
            for col, info in cols_data.items():
                schema_rows.append({
                    "Column": col,
                    "Type": info.get("dtype_inferred", ""),
                    "Missing %": f"{info.get('missing_pct', 0)*100:.1f}%",
                    "Unique": info.get("unique_count", 0),
                    "Cardinality": info.get("cardinality", ""),
                    "Quality": f"{info.get('quality_score', 0):.2f}",
                    "Issues": "; ".join(info.get("issues", [])[:2])[:60],
                })
            st.dataframe(pd.DataFrame(schema_rows), use_container_width=True)
        else:
            st.info("Schema not available")

    with tab_validation:
        vr = result.get("validation", {})
        if vr:
            qs = vr.get("quality_scores", {})
            v1, v2, v3 = st.columns(3)
            v1.metric("Raw Quality", f"{qs.get('raw', 0):.3f}")
            v2.metric("Cleaned Quality", f"{qs.get('cleaned', 0):.3f}")
            delta = qs.get('delta', 0)
            v3.metric("Δ Quality", f"{delta:+.3f}", delta=delta)

            flags = vr.get("flags", [])
            if flags:
                for flag in flags:
                    if "CRITICAL" in flag:
                        st.error(flag)
                    else:
                        st.warning(flag)
            else:
                st.success("✅ All validation checks passed")

            if "validation_summary" in vr:
                st.info(vr["validation_summary"])

    with tab_plots:
        plot_paths = result.get("plot_paths", [])
        if plot_paths:
            cols_per_row = 2
            for i in range(0, len(plot_paths), cols_per_row):
                row_cols = st.columns(cols_per_row)
                for j, path in enumerate(plot_paths[i:i+cols_per_row]):
                    try:
                        row_cols[j].image(path, caption=Path(path).stem)
                    except Exception:
                        row_cols[j].warning(f"Could not load: {path}")
        else:
            st.info("No plots available")

    with tab_lineage:
        lineage = result.get("transformation_log", [])
        if lineage:
            import pandas as pd
            df_lin = pd.DataFrame(lineage)
            st.dataframe(df_lin, use_container_width=True)
        else:
            st.info("No transformations recorded")

    with tab_raw:
        with st.expander("Full JSON Output", expanded=False):
            # Sanitize for display
            safe = {k: v for k, v in result.items() if k != "insights" or True}
            st.json(safe)

    # ---------------------------------------------------------------------------
    # Downloads
    # ---------------------------------------------------------------------------

    st.markdown("---")
    st.markdown("### 📥 Downloads")

    dl1, dl2 = st.columns(2)

    report_path = result.get("report_paths", {}).get("html")
    if report_path and Path(report_path).exists():
        with open(report_path, "rb") as f:
            dl1.download_button(
                "📊 Download HTML Report",
                data=f,
                file_name=f"autoeda_report_{result.get('run_id', 'run')}.html",
                mime="text/html",
            )

    cleaned_path = Path("data") / "cleaned_v1.csv"
    if cleaned_path.exists():
        with open(cleaned_path, "rb") as f:
            dl2.download_button(
                "💾 Download Cleaned Data",
                data=f,
                file_name="cleaned_data.csv",
                mime="text/csv",
            )

    # Natural Language Q&A
    if nl_query and result.get("insights"):
        st.markdown("---")
        st.markdown("### 💬 Your Query Answer")
        insights_text = result.get("insights", {}).get("human_summary", "")
        st.info(insights_text if insights_text else "Analysis complete — see insights tab above.")

elif not uploaded_file:
    st.markdown("""
    ### 👆 Upload a dataset to get started

    **What AutoEDA Pro does automatically:**
    - 🔍 **Profiles** your data — types, missing values, cardinality, quality score
    - 🧹 **Cleans** intelligently — KNN imputation, outlier removal, smart encoding
    - 📊 **Analyzes** deeply — correlations, VIF, feature importance, baseline ML model
    - 📈 **Visualizes** — 10+ chart types, saved as high-res images
    - ✅ **Validates** — before/after quality comparison
    - 📝 **Reports** — interactive HTML report + JSON insights

    **Supported formats:** CSV · Excel · JSON · TSV

    **Powered by:** Groq LLMs · Scikit-learn · Pandas · Seaborn · FastAPI
    """)
