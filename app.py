import os
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import warnings

from data_utils import load_data
from models import run_pipeline, PROTECTED_ATTRS

warnings.filterwarnings("ignore")

DEFAULT_DATA_PATH = os.path.join(os.path.dirname(__file__), "hmda_wa_2016_clean.csv")

st.set_page_config(
    page_title="Loan Fairness Audit",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .metric-card {
        background: #f8f9fa; border-radius: 10px;
        padding: 1rem 1.2rem; margin-bottom: 0.5rem;
        border-left: 4px solid #4f8ef7;
    }
    .warn { border-left-color: #f7994f !important; }
    .good { border-left-color: #4fcf70 !important; }
    .danger { border-left-color: #f74f4f !important; }
    h1 { font-size: 1.8rem !important; }
    .stTabs [data-baseweb="tab"] { font-size: 14px; }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_default_dataset():
    return load_data(DEFAULT_DATA_PATH)


@st.cache_data
def load_uploaded_dataset(uploaded_file):
    return load_data(uploaded_file)


@st.cache_resource
def cached_pipeline(df):
    return run_pipeline(df)


with st.sidebar:
    st.title("Loan Fairness Audit")

    df = load_default_dataset()

    st.markdown("**Dataset stats**")
    st.metric("Records", f"{len(df):,}")
    st.metric("Denial rate", f"{df['Denied'].mean():.1%}")
    st.metric("Features", str(len(df.columns) - 1))

    with st.spinner("Training models & running fairness audit…"):
        results, df_test, y_te = cached_pipeline(df)
    model_names = list(results.keys())

    selected_model = st.selectbox("Model to inspect", model_names, index=len(model_names) - 2)
    protected_attr = st.selectbox("Protected attribute", PROTECTED_ATTRS)

st.title("Loan Bias & Fairness Evaluation")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Raw Data", "Model Comparison",
    "Fairness Audit", "Error Analysis", "Deep Dive"
])


with tab1:
    st.subheader("Approval rates in raw data (before modelling)")

    col1, col2, col3 = st.columns(3)
    for col, attr, title in zip(
        [col1, col2, col3], PROTECTED_ATTRS,
        ["Approval Rate by Race", "Approval Rate by Sex", "Approval Rate by Ethnicity"]
    ):
        with col:
            g = (1 - df.groupby(attr)["Denied"].mean()).reset_index()
            g.columns = [attr, "Approval Rate"]
            g["Approval Rate"] = (g["Approval Rate"] * 100).round(1)
            fig = px.bar(g, x=attr, y="Approval Rate",
                         color="Approval Rate", color_continuous_scale="RdYlGn",
                         title=title, text="Approval Rate", range_color=[60, 100])
            fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig.update_layout(coloraxis_showscale=False, yaxis_range=[0, 100],
                               yaxis_title="Approval %", height=380,
                               xaxis_tickangle=-30)
            st.plotly_chart(fig, use_container_width=True)


with tab2:
    st.subheader("Model performance comparison")

    metrics_df = pd.DataFrame([{
        "Model": n,
        "Accuracy %": results[n]["accuracy"],
        "AUC-ROC": results[n]["auc"],
        "F1 Score": results[n]["f1"],
        "Precision %": results[n]["precision"],
        "Recall %": results[n]["recall"],
    } for n in model_names])

    col1, col2 = st.columns(2)
    with col1:
        fig = px.bar(metrics_df, x="Model", y="Accuracy %",
                     color="Model", title="Accuracy by Model",
                     text="Accuracy %", color_discrete_sequence=px.colors.qualitative.Set2)
        fig.update_traces(texttemplate="%{text}%", textposition="outside")
        fig.update_layout(showlegend=False, yaxis_range=[50, 100], height=350)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig2 = px.bar(metrics_df, x="Model", y="AUC-ROC",
                      color="Model", title="AUC-ROC by Model",
                      text="AUC-ROC", color_discrete_sequence=px.colors.qualitative.Set2)
        fig2.update_traces(texttemplate="%{text}", textposition="outside")
        fig2.update_layout(showlegend=False, yaxis_range=[0.5, 0.9], height=350)
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Full metrics table")
    st.dataframe(metrics_df.set_index("Model"), use_container_width=True)


with tab3:
    st.subheader(f"Fairness audit — {selected_model}")

    audit_df = results[selected_model]["audit"][protected_attr]

    col1, col2, col3 = st.columns(3)
    min_dir = audit_df["DIR"].min()
    max_gap = audit_df["Approval %"].max() - audit_df["Approval %"].min()
    fail_count = (audit_df["DIR"] < 0.80).sum()

    with col1:
        st.metric("Min DIR", f"{min_dir:.3f}",
                  delta="✅ Pass" if min_dir >= 0.80 else "⚠️ Below 0.80",
                  delta_color="normal" if min_dir >= 0.80 else "inverse")
    with col2:
        st.metric("Max Approval Gap", f"{max_gap:.1f}pp")
    with col3:
        st.metric("Groups failing 80% rule", f"{fail_count} / {len(audit_df)}")

    fig = go.Figure()
    fig.add_hline(y=0.80, line_dash="dash", line_color="red",
                  annotation_text="Legal threshold (0.80)", annotation_position="top left")
    colors = ["#4fcf70" if d >= 0.80 else "#f74f4f" for d in audit_df["DIR"]]
    fig.add_trace(go.Bar(x=audit_df["Group"], y=audit_df["DIR"],
                         marker_color=colors, text=audit_df["DIR"],
                         texttemplate="%{text:.3f}", textposition="outside"))
    fig.update_layout(title=f"Disparate Impact Ratio — {protected_attr}",
                      yaxis_range=[0, 1.15], yaxis_title="DIR",
                      height=400, xaxis_tickangle=-20)
    st.plotly_chart(fig, use_container_width=True)

    fig2 = px.bar(audit_df, x="Group", y="Approval %",
                  color="DIR", color_continuous_scale="RdYlGn",
                  text="Approval %", title=f"Approval Rate by {protected_attr}",
                  range_color=[0.6, 1.05])
    fig2.update_traces(texttemplate="%{text}%", textposition="outside")
    fig2.update_layout(yaxis_range=[0, 110], height=380, xaxis_tickangle=-20)
    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Detailed fairness table")
    st.dataframe(audit_df.set_index("Group"), use_container_width=True)

    st.subheader(f"DIR comparison across all models — {protected_attr}")
    rows = []
    for mname in model_names:
        adf = results[mname]["audit"][protected_attr]
        for _, row in adf.iterrows():
            rows.append({"Model": mname, "Group": row["Group"], "DIR": row["DIR"]})
    all_dir = pd.DataFrame(rows)
    fig3 = px.bar(all_dir, x="Group", y="DIR", color="Model", barmode="group",
                  title=f"DIR by Group and Model ({protected_attr})",
                  color_discrete_sequence=px.colors.qualitative.Set2)
    fig3.add_hline(y=0.80, line_dash="dash", line_color="red")
    fig3.update_layout(yaxis_range=[0.5, 1.1], height=420, xaxis_tickangle=-20)
    st.plotly_chart(fig3, use_container_width=True)


with tab4:
    st.subheader("False Negative Rate")

    rows = []
    for mname in model_names:
        adf = results[mname]["audit"]["Race"]
        for _, row in adf.iterrows():
            rows.append({"Model": mname, "Race": row["Group"], "FNR %": row["FNR %"]})
    fnr_df = pd.DataFrame(rows)

    fig = px.bar(fnr_df, x="Race", y="FNR %", color="Model", barmode="group",
                 title="False Negative Rate by Race across Models",
                 color_discrete_sequence=px.colors.qualitative.Set2)
    fig.update_layout(height=420, yaxis_title="FNR %", xaxis_tickangle=-20)
    st.plotly_chart(fig, use_container_width=True)

    rows2 = []
    for mname in model_names:
        adf = results[mname]["audit"]["Sex"]
        for _, row in adf.iterrows():
            rows2.append({"Model": mname, "Sex": row["Group"], "FNR %": row["FNR %"]})
    fnr_sex = pd.DataFrame(rows2)
    fig2 = px.bar(fnr_sex, x="Sex", y="FNR %", color="Model", barmode="group",
                  title="False Negative Rate by Sex",
                  color_discrete_sequence=px.colors.qualitative.Set2)
    fig2.update_layout(height=380)
    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("True Positive Rate heatmap — all models × race groups")
    tpr_data = {}
    for mname in model_names:
        adf = results[mname]["audit"]["Race"]
        tpr_data[mname] = {row["Group"]: row["TPR %"] for _, row in adf.iterrows()}
    tpr_df = pd.DataFrame(tpr_data).T
    fig3 = px.imshow(tpr_df, text_auto=True, color_continuous_scale="RdYlGn",
                     title="TPR % — Model × Race",
                     labels=dict(x="Race", y="Model", color="TPR %"))
    fig3.update_layout(height=340)
    st.plotly_chart(fig3, use_container_width=True)


with tab5:
    st.subheader("Feature distributions by outcome")

    feat = st.selectbox("Select feature", [
        "applicant_income_000s", "loan_amount_000s", "LoanToIncomeRatio",
        "tract_to_msamd_income", "hud_median_family_income", "minority_population",
    ])
    plot_df = df[df[feat] < df[feat].quantile(0.99)]
    fig = px.histogram(plot_df, x=feat, color="Denied", nbins=50, barmode="overlay",
                       opacity=0.7, color_discrete_map={0: "#4fcf70", 1: "#f74f4f"},
                       labels={"Denied": "Denied"},
                       title=f"{feat} distribution: Denied vs Approved")
    fig.update_layout(height=380)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Correlation heatmap")
    num_cols = ["applicant_income_000s", "loan_amount_000s", "LoanToIncomeRatio",
                "tract_to_msamd_income", "hud_median_family_income",
                "minority_population", "population",
                "number_of_owner_occupied_units", "Denied"]
    corr = df[num_cols].corr().round(2)
    fig2 = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r",
                     zmin=-1, zmax=1, title="Feature correlation matrix")
    fig2.update_layout(height=520)
    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Predicted probability distribution")
    m = selected_model if selected_model in results else model_names[-2]
    probs = results[m]["y_prob"]
    prob_df = pd.DataFrame({"Probability": probs, "Actual": y_te.astype(str)})
    fig3 = px.histogram(prob_df, x="Probability", color="Actual", nbins=50,
                        barmode="overlay", opacity=0.75,
                        color_discrete_map={"0": "#4fcf70", "1": "#f74f4f"},
                        title=f"Predicted denial probability — {m}")
    fig3.add_vline(x=0.5, line_dash="dash", line_color="gray",
                   annotation_text="Decision threshold (0.5)")
    fig3.update_layout(height=380)
    st.plotly_chart(fig3, use_container_width=True)

    st.subheader("Raw data sample")
    st.dataframe(df.head(500), use_container_width=True)
