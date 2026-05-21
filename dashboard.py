"""
Loan Bias & Fairness — Streamlit Dashboard
Run: streamlit run dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, roc_auc_score,
                              precision_score, recall_score,
                              f1_score, confusion_matrix)
from sklearn.utils import resample
import warnings
warnings.filterwarnings("ignore")

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Loan Fairness Audit",
    page_icon="⚖️",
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


# ── Helper functions ──────────────────────────────────────────────────────────
@st.cache_data
def load_data(path):
    df = pd.read_csv(path)
    df["AgeGroup"] = pd.cut(df["Age"], bins=[17,30,45,60,70],
                             labels=["18-30","31-45","46-60","60+"])
    return df


def tpr_fpr_fnr(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
    tpr = tp/(tp+fn) if (tp+fn) > 0 else 0
    fpr = fp/(fp+tn) if (fp+tn) > 0 else 0
    fnr = fn/(fn+tp) if (fn+tp) > 0 else 0
    return round(tpr,4), round(fpr,4), round(fnr,4)


def fairness_by_group(df_test, y_pred, y_true, group_col):
    rows = []
    vals = df_test[group_col].astype(str).values
    ref  = pd.Series(y_pred).groupby(vals).apply(lambda x:(x==0).mean()).idxmin()
    ref_rate = (y_pred[vals == ref] == 0).mean()
    for grp in sorted(set(vals)):
        mask = vals == grp
        yp, yt = y_pred[mask], y_true[mask]
        approval = (yp == 0).mean()
        tpr, fpr, fnr = tpr_fpr_fnr(yt, yp)
        dir_val = approval / ref_rate if ref_rate > 0 else 1.0
        rows.append({
            "Group": grp, "N": int(mask.sum()),
            "Approval %": round(approval*100, 1),
            "TPR %": round(tpr*100, 1),
            "FNR %": round(fnr*100, 1),
            "FPR %": round(fpr*100, 1),
            "DIR": round(dir_val, 3),
            "DIR Pass": "✅" if dir_val >= 0.80 else "⚠️",
        })
    return pd.DataFrame(rows)


@st.cache_resource
def run_pipeline(df):
    np.random.seed(42)

    # Preprocess
    df2 = df.copy()
    for col in ["HasMortgage","HasDependents","HasCoSigner"]:
        df2[col] = (df2[col] == "Yes").astype(int)
    df2 = pd.get_dummies(df2, columns=["LoanPurpose","LoanTerm"], drop_first=False)

    feat_cols = (
        ["CreditScore","Income","LoanAmount","MonthsEmployed",
         "NumCreditLines","InterestRate","DTIRatio",
         "HasMortgage","HasDependents","HasCoSigner"]
        + [c for c in df2.columns if c.startswith("LoanPurpose_") or c.startswith("LoanTerm_")]
    )

    X = StandardScaler().fit_transform(df2[feat_cols].values)
    y = df2["Default"].values

    X_tr, X_te, y_tr, y_te, idx_tr, idx_te = train_test_split(
        X, y, np.arange(len(df2)), test_size=0.20, random_state=42, stratify=y)

    df_test  = df2.iloc[idx_te].reset_index(drop=True)
    df_train = df2.iloc[idx_tr].reset_index(drop=True)

    # Balance
    X_maj, X_min = X_tr[y_tr==0], X_tr[y_tr==1]
    n_maj = int(len(X_min)/0.4 - len(X_min))
    X_down = resample(X_maj, replace=False, n_samples=n_maj, random_state=42)
    X_bal  = np.vstack([X_down, X_min])
    y_bal  = np.hstack([np.zeros(n_maj), np.ones(len(X_min))])
    idx    = np.random.permutation(len(X_bal))
    X_bal, y_bal = X_bal[idx], y_bal[idx]

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "Random Forest":       RandomForestClassifier(n_estimators=150, class_weight="balanced", random_state=42, n_jobs=-1),
        "Gradient Boosting":   GradientBoostingClassifier(n_estimators=100, random_state=42),
    }
    results = {}
    for name, m in models.items():
        m.fit(X_bal, y_bal)
        yp = m.predict(X_te)
        yprob = m.predict_proba(X_te)[:,1]
        results[name] = {
            "accuracy": round(accuracy_score(y_te, yp)*100,1),
            "auc":      round(roc_auc_score(y_te, yprob),3),
            "f1":       round(f1_score(y_te, yp, zero_division=0),3),
            "precision":round(precision_score(y_te, yp, zero_division=0)*100,1),
            "recall":   round(recall_score(y_te, yp, zero_division=0)*100,1),
            "y_pred": yp, "y_prob": yprob,
            "audit": {col: fairness_by_group(df_test, yp, y_te, col)
                      for col in ["AgeGroup","EmploymentType","MaritalStatus","Education"]},
        }

    # Post-processing
    gb_prob = results["Gradient Boosting"]["y_prob"]
    age_vals = df_test["AgeGroup"].astype(str).values
    target_denial = (gb_prob > 0.5).mean()
    y_post = np.zeros(len(gb_prob), dtype=int)
    for grp in np.unique(age_vals):
        mask = age_vals == grp
        probs = gb_prob[mask]
        n_deny = max(1, int(target_denial * mask.sum()))
        thr = np.sort(probs)[::-1][min(n_deny-1, len(probs)-1)]
        y_post[mask] = (probs >= thr).astype(int)

    results["Post-proc (GB)"] = {
        "accuracy": round(accuracy_score(y_te, y_post)*100,1),
        "auc":      round(roc_auc_score(y_te, gb_prob),3),
        "f1":       round(f1_score(y_te, y_post, zero_division=0),3),
        "precision":round(precision_score(y_te, y_post, zero_division=0)*100,1),
        "recall":   round(recall_score(y_te, y_post, zero_division=0)*100,1),
        "y_pred": y_post, "y_prob": gb_prob,
        "audit": {col: fairness_by_group(df_test, y_post, y_te, col)
                  for col in ["AgeGroup","EmploymentType","MaritalStatus","Education"]},
    }

    return results, df_test, y_te


# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚖️ Loan Fairness Audit")
    st.markdown("---")

    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded:
        df = load_data(uploaded)
        st.success(f"✅ Loaded {len(df):,} records")
    else:
        st.info("Upload your `Loan_default.csv` to begin.")
        st.stop()

    st.markdown("---")
    st.markdown("**Dataset stats**")
    st.metric("Records", f"{len(df):,}")
    st.metric("Default rate", f"{df['Default'].mean():.1%}")
    st.metric("Features", "17")

    st.markdown("---")
    selected_model = st.selectbox("Model to inspect",
        ["Logistic Regression", "Random Forest",
         "Gradient Boosting", "Post-proc (GB)"])
    protected_attr  = st.selectbox("Protected attribute",
        ["AgeGroup", "EmploymentType", "MaritalStatus", "Education"])

    st.markdown("---")
    st.caption("DIR ≥ 0.80 = legal threshold (80% rule)")


# ── RUN PIPELINE ─────────────────────────────────────────────────────────────
with st.spinner("Training models & running fairness audit… (~60 sec)"):
    results, df_test, y_te = run_pipeline(df)

st.title("Loan Bias & Fairness Evaluation")
st.caption(f"Dataset: {len(df):,} records · {df['Default'].mean():.1%} default rate · 5 models audited")
st.markdown("---")


# ── TABS ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Raw Data", "🤖 Model Comparison",
    "⚖️ Fairness Audit", "📉 Error Analysis", "🔍 Deep Dive"
])


# ═══════════════════════════════════════════════════════════════
# TAB 1 — RAW DATA
# ═══════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Approval rates in raw data (before modelling)")
    st.caption("Approval rate = 1 − default rate. This is the ground-truth disparity baked into the dataset.")

    col1, col2 = st.columns(2)
    with col1:
        age_approval = (1 - df.groupby("AgeGroup", observed=True)["Default"].mean()).reset_index()
        age_approval.columns = ["Age Group", "Approval Rate"]
        age_approval["Approval Rate"] = (age_approval["Approval Rate"]*100).round(1)
        fig = px.bar(age_approval, x="Age Group", y="Approval Rate",
                     color="Approval Rate", color_continuous_scale="RdYlGn",
                     title="Approval Rate by Age Group", text="Approval Rate",
                     range_color=[75, 100])
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig.update_layout(coloraxis_showscale=False, yaxis_range=[70,100],
                          yaxis_title="Approval %", height=350)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        emp_approval = (1 - df.groupby("EmploymentType")["Default"].mean()).reset_index()
        emp_approval.columns = ["Employment", "Approval Rate"]
        emp_approval["Approval Rate"] = (emp_approval["Approval Rate"]*100).round(1)
        fig2 = px.bar(emp_approval, x="Employment", y="Approval Rate",
                      color="Approval Rate", color_continuous_scale="RdYlGn",
                      title="Approval Rate by Employment Type", text="Approval Rate",
                      range_color=[75, 100])
        fig2.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig2.update_layout(coloraxis_showscale=False, yaxis_range=[70,100],
                           yaxis_title="Approval %", height=350)
        st.plotly_chart(fig2, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        mar_app = (1 - df.groupby("MaritalStatus")["Default"].mean()).reset_index()
        mar_app.columns = ["Marital Status", "Approval Rate"]
        mar_app["Approval Rate"] = (mar_app["Approval Rate"]*100).round(1)
        fig3 = px.bar(mar_app, x="Marital Status", y="Approval Rate",
                      color="Approval Rate", color_continuous_scale="RdYlGn",
                      title="Approval Rate by Marital Status", text="Approval Rate",
                      range_color=[75,100])
        fig3.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig3.update_layout(coloraxis_showscale=False, yaxis_range=[70,100],
                           yaxis_title="Approval %", height=320)
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        edu_app = (1 - df.groupby("Education")["Default"].mean()).reset_index()
        edu_app.columns = ["Education", "Approval Rate"]
        edu_app["Approval Rate"] = (edu_app["Approval Rate"]*100).round(1)
        fig4 = px.bar(edu_app, x="Education", y="Approval Rate",
                      color="Approval Rate", color_continuous_scale="RdYlGn",
                      title="Approval Rate by Education", text="Approval Rate",
                      range_color=[75,100])
        fig4.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig4.update_layout(coloraxis_showscale=False, yaxis_range=[70,100],
                           yaxis_title="Approval %", height=320)
        st.plotly_chart(fig4, use_container_width=True)

    st.subheader("Age vs Default Rate distribution")
    fig5 = px.histogram(df, x="Age", color="Default", nbins=40,
                        barmode="overlay", opacity=0.7,
                        color_discrete_map={0:"#4fcf70", 1:"#f74f4f"},
                        labels={"Default": "Defaulted"},
                        title="Age Distribution: Defaults vs Non-defaults")
    fig5.update_layout(height=350)
    st.plotly_chart(fig5, use_container_width=True)


# ═══════════════════════════════════════════════════════════════
# TAB 2 — MODEL COMPARISON
# ═══════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Model performance comparison")

    model_names = list(results.keys())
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
        fig.update_layout(showlegend=False, yaxis_range=[50,100], height=350)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig2 = px.bar(metrics_df, x="Model", y="AUC-ROC",
                      color="Model", title="AUC-ROC by Model",
                      text="AUC-ROC", color_discrete_sequence=px.colors.qualitative.Set2)
        fig2.update_traces(texttemplate="%{text}", textposition="outside")
        fig2.update_layout(showlegend=False, yaxis_range=[0.5,0.8], height=350)
        st.plotly_chart(fig2, use_container_width=True)

    # Radar chart
    st.subheader("Multi-metric radar comparison")
    categories = ["Accuracy %","AUC × 100","F1 × 100","Precision %","Recall %"]
    fig_radar = go.Figure()
    colors = ["#4f8ef7","#4fcf70","#f7994f","#f74f4f","#a64ff7"]
    for i, n in enumerate(model_names):
        r = results[n]
        vals = [r["accuracy"], r["auc"]*100, r["f1"]*100, r["precision"], r["recall"]]
        vals += [vals[0]]
        fig_radar.add_trace(go.Scatterpolar(
            r=vals, theta=categories+[categories[0]],
            fill="toself", name=n, line_color=colors[i], opacity=0.6))
    fig_radar.update_layout(polar=dict(radialaxis=dict(range=[0,100])),
                            height=420, title="Model comparison radar")
    st.plotly_chart(fig_radar, use_container_width=True)

    st.subheader("Full metrics table")
    st.dataframe(metrics_df.set_index("Model"), use_container_width=True)


# ═══════════════════════════════════════════════════════════════
# TAB 3 — FAIRNESS AUDIT
# ═══════════════════════════════════════════════════════════════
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

    # DIR bar chart
    fig = go.Figure()
    fig.add_hline(y=0.80, line_dash="dash", line_color="red",
                  annotation_text="Legal threshold (0.80)", annotation_position="top left")
    colors = ["#4fcf70" if d >= 0.80 else "#f74f4f" for d in audit_df["DIR"]]
    fig.add_trace(go.Bar(x=audit_df["Group"], y=audit_df["DIR"],
                         marker_color=colors, text=audit_df["DIR"],
                         texttemplate="%{text:.3f}", textposition="outside"))
    fig.update_layout(title=f"Disparate Impact Ratio — {protected_attr}",
                      yaxis_range=[0, 1.15], yaxis_title="DIR",
                      height=380)
    st.plotly_chart(fig, use_container_width=True)

    # Approval rate comparison
    fig2 = px.bar(audit_df, x="Group", y="Approval %",
                  color="DIR", color_continuous_scale="RdYlGn",
                  text="Approval %", title=f"Approval Rate by {protected_attr}",
                  range_color=[0.75, 1.05])
    fig2.update_traces(texttemplate="%{text}%", textposition="outside")
    fig2.update_layout(yaxis_range=[50,110], height=360)
    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Detailed fairness table")
    st.dataframe(audit_df.set_index("Group"), use_container_width=True)

    # All models DIR comparison
    st.subheader(f"DIR comparison across all models — {protected_attr}")
    rows = []
    for mname in results:
        adf = results[mname]["audit"][protected_attr]
        for _, row in adf.iterrows():
            rows.append({"Model": mname, "Group": row["Group"], "DIR": row["DIR"]})
    all_dir = pd.DataFrame(rows)
    fig3 = px.bar(all_dir, x="Group", y="DIR", color="Model", barmode="group",
                  title=f"DIR by Group and Model ({protected_attr})",
                  color_discrete_sequence=px.colors.qualitative.Set2)
    fig3.add_hline(y=0.80, line_dash="dash", line_color="red")
    fig3.update_layout(yaxis_range=[0.9, 1.05], height=400)
    st.plotly_chart(fig3, use_container_width=True)


# ═══════════════════════════════════════════════════════════════
# TAB 4 — ERROR ANALYSIS
# ═══════════════════════════════════════════════════════════════
with tab4:
    st.subheader("False Negative Rate — who gets wrongly denied?")
    st.caption("FNR = fraction of creditworthy applicants incorrectly denied. Higher = more harm to that group.")

    rows = []
    for mname in results:
        adf = results[mname]["audit"]["AgeGroup"]
        for _, row in adf.iterrows():
            rows.append({"Model": mname, "Age Group": row["Group"], "FNR %": row["FNR %"]})
    fnr_df = pd.DataFrame(rows)

    fig = px.bar(fnr_df, x="Age Group", y="FNR %", color="Model", barmode="group",
                 title="False Negative Rate by Age Group across Models",
                 color_discrete_sequence=px.colors.qualitative.Set2)
    fig.update_layout(height=400, yaxis_title="FNR %")
    st.plotly_chart(fig, use_container_width=True)

    # Employment FNR
    rows2 = []
    for mname in results:
        adf = results[mname]["audit"]["EmploymentType"]
        for _, row in adf.iterrows():
            rows2.append({"Model": mname, "Employment": row["Group"], "FNR %": row["FNR %"]})
    fnr_emp = pd.DataFrame(rows2)
    fig2 = px.bar(fnr_emp, x="Employment", y="FNR %", color="Model", barmode="group",
                  title="False Negative Rate by Employment Type",
                  color_discrete_sequence=px.colors.qualitative.Set2)
    fig2.update_layout(height=380)
    st.plotly_chart(fig2, use_container_width=True)

    # TPR heatmap
    st.subheader("True Positive Rate heatmap — all models × age groups")
    tpr_data = {}
    for mname in results:
        adf = results[mname]["audit"]["AgeGroup"]
        tpr_data[mname] = {row["Group"]: row["TPR %"] for _, row in adf.iterrows()}
    tpr_df = pd.DataFrame(tpr_data).T
    fig3 = px.imshow(tpr_df, text_auto=True, color_continuous_scale="RdYlGn",
                     title="TPR % — Model × Age Group",
                     labels=dict(x="Age Group", y="Model", color="TPR %"))
    fig3.update_layout(height=320)
    st.plotly_chart(fig3, use_container_width=True)


# ═══════════════════════════════════════════════════════════════
# TAB 5 — DEEP DIVE
# ═══════════════════════════════════════════════════════════════
with tab5:
    st.subheader("Feature distributions by default outcome")

    feat = st.selectbox("Select feature", ["CreditScore","Income","LoanAmount",
                                            "InterestRate","DTIRatio","MonthsEmployed","Age"])
    fig = px.histogram(df, x=feat, color="Default", nbins=50, barmode="overlay",
                       opacity=0.7, color_discrete_map={0:"#4fcf70",1:"#f74f4f"},
                       labels={"Default":"Defaulted"},
                       title=f"{feat} distribution: Default vs Non-default")
    fig.update_layout(height=380)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Correlation heatmap")
    num_cols = ["CreditScore","Income","LoanAmount","MonthsEmployed",
                "NumCreditLines","InterestRate","DTIRatio","Age","Default"]
    corr = df[num_cols].corr().round(2)
    fig2 = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r",
                     zmin=-1, zmax=1, title="Feature correlation matrix")
    fig2.update_layout(height=480)
    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Predicted probability distribution")
    m = selected_model if selected_model in results else "Gradient Boosting"
    probs = results[m]["y_prob"]
    prob_df = pd.DataFrame({"Probability": probs, "Actual": y_te.astype(str)})
    fig3 = px.histogram(prob_df, x="Probability", color="Actual", nbins=50,
                        barmode="overlay", opacity=0.75,
                        color_discrete_map={"0":"#4fcf70","1":"#f74f4f"},
                        title=f"Predicted default probability — {m}")
    fig3.add_vline(x=0.5, line_dash="dash", line_color="gray",
                   annotation_text="Decision threshold (0.5)")
    fig3.update_layout(height=380)
    st.plotly_chart(fig3, use_container_width=True)

    st.subheader("Raw data sample")
    st.dataframe(df.head(500), use_container_width=True)
