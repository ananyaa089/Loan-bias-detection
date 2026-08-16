"""
Model training pipeline for the Loan Bias & Fairness dashboard.

Trains three baseline classifiers plus one bias-mitigated variant, evaluates
each on held-out data, and runs a fairness audit (by age, employment type,
marital status, and education) on every model's predictions.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score, recall_score, f1_score
)
from sklearn.utils import resample

from data_utils import fairness_by_group

PROTECTED_ATTRS = ["AgeGroup", "EmploymentType", "MaritalStatus", "Education"]

# Target ratio of the minority class (Default == 1) after downsampling the
# majority class. The raw dataset is heavily imbalanced toward non-defaults;
# 0.4 was chosen empirically as high enough to stop models from trivially
# predicting "no default" for everyone, while not discarding so much
# majority-class data that the models underfit.
MINORITY_CLASS_TARGET_RATIO = 0.4


def _prepare_features(df):
    """One-hot encode categoricals and binarize Yes/No columns."""
    df2 = df.copy()
    for col in ["HasMortgage", "HasDependents", "HasCoSigner"]:
        df2[col] = (df2[col] == "Yes").astype(int)
    df2 = pd.get_dummies(df2, columns=["LoanPurpose", "LoanTerm"], drop_first=False)

    feat_cols = (
        ["CreditScore", "Income", "LoanAmount", "MonthsEmployed",
         "NumCreditLines", "InterestRate", "DTIRatio",
         "HasMortgage", "HasDependents", "HasCoSigner"]
        + [c for c in df2.columns if c.startswith("LoanPurpose_") or c.startswith("LoanTerm_")]
    )
    return df2, feat_cols


def _evaluate(y_te, y_pred, y_prob):
    return {
        "accuracy": round(accuracy_score(y_te, y_pred) * 100, 1),
        "auc": round(roc_auc_score(y_te, y_prob), 3),
        "f1": round(f1_score(y_te, y_pred, zero_division=0), 3),
        "precision": round(precision_score(y_te, y_pred, zero_division=0) * 100, 1),
        "recall": round(recall_score(y_te, y_pred, zero_division=0) * 100, 1),
    }


def _audit_all_attrs(df_test, y_pred, y_te):
    return {col: fairness_by_group(df_test, y_pred, y_te, col) for col in PROTECTED_ATTRS}


def run_pipeline(df):
    """
    Train Logistic Regression, Random Forest, and Gradient Boosting on a
    downsampled-balanced training set, then apply an age-based equalized-
    threshold post-processing step to the Gradient Boosting model's
    probabilities as a bias-mitigation comparison point.

    Returns (results, df_test, y_te) where `results` is keyed by model name.
    """
    np.random.seed(42)

    df2, feat_cols = _prepare_features(df)

    X = StandardScaler().fit_transform(df2[feat_cols].values)
    y = df2["Default"].values

    X_tr, X_te, y_tr, y_te, idx_tr, idx_te = train_test_split(
        X, y, np.arange(len(df2)), test_size=0.20, random_state=42, stratify=y
    )
    df_test = df2.iloc[idx_te].reset_index(drop=True)

    # Balance the training set via majority-class downsampling.
    X_maj, X_min = X_tr[y_tr == 0], X_tr[y_tr == 1]
    n_maj = int(len(X_min) / MINORITY_CLASS_TARGET_RATIO - len(X_min))
    X_down = resample(X_maj, replace=False, n_samples=n_maj, random_state=42)
    X_bal = np.vstack([X_down, X_min])
    y_bal = np.hstack([np.zeros(n_maj), np.ones(len(X_min))])
    perm = np.random.permutation(len(X_bal))
    X_bal, y_bal = X_bal[perm], y_bal[perm]

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=150, class_weight="balanced", random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
    }

    results = {}
    for name, m in models.items():
        m.fit(X_bal, y_bal)
        yp = m.predict(X_te)
        yprob = m.predict_proba(X_te)[:, 1]
        results[name] = {
            **_evaluate(y_te, yp, yprob),
            "y_pred": yp, "y_prob": yprob,
            "audit": _audit_all_attrs(df_test, yp, y_te),
        }

    # Bias-mitigation comparison: equalize the denial rate across age groups
    # by picking a per-group probability threshold instead of one global
    # threshold, using the Gradient Boosting model's probabilities.
    gb_prob = results["Gradient Boosting"]["y_prob"]
    age_vals = df_test["AgeGroup"].astype(str).values
    target_denial = (gb_prob > 0.5).mean()
    y_post = np.zeros(len(gb_prob), dtype=int)
    for grp in np.unique(age_vals):
        mask = age_vals == grp
        probs = gb_prob[mask]
        n_deny = max(1, int(target_denial * mask.sum()))
        thr = np.sort(probs)[::-1][min(n_deny - 1, len(probs) - 1)]
        y_post[mask] = (probs >= thr).astype(int)

    results["Post-proc (GB, age-equalized)"] = {
        **_evaluate(y_te, y_post, gb_prob),
        "y_pred": y_post, "y_prob": gb_prob,
        "audit": _audit_all_attrs(df_test, y_post, y_te),
    }

    return results, df_test, y_te
