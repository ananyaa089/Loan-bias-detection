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

PROTECTED_ATTRS = ["Race", "Sex", "Ethnicity"]

NUMERIC_FEATURES = [
    "applicant_income_000s", "loan_amount_000s", "LoanToIncomeRatio",
    "tract_to_msamd_income", "hud_median_family_income",
    "minority_population", "population", "number_of_owner_occupied_units",
]
CATEGORICAL_FEATURES = [
    "loan_purpose_name", "property_type_name", "owner_occupancy_name",
    "lien_status_name", "preapproval_name", "loan_type_name",
]
MINORITY_CLASS_TARGET_RATIO = 0.4


def _prepare_features(df):
    df2 = pd.get_dummies(df, columns=CATEGORICAL_FEATURES, drop_first=False)
    feat_cols = (
        NUMERIC_FEATURES
        + [c for c in df2.columns if any(c.startswith(f"{cat}_") for cat in CATEGORICAL_FEATURES)]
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
    np.random.seed(42)

    df2, feat_cols = _prepare_features(df)

    X = StandardScaler().fit_transform(df2[feat_cols].values)
    y = df2["Denied"].values

    X_tr, X_te, y_tr, y_te, idx_tr, idx_te = train_test_split(
        X, y, np.arange(len(df2)), test_size=0.20, random_state=42, stratify=y
    )
    df_test = df2.iloc[idx_te].reset_index(drop=True)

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

    gb_prob = results["Gradient Boosting"]["y_prob"]
    race_vals = df_test["Race"].astype(str).values
    target_denial = (gb_prob > 0.5).mean()
    y_post = np.zeros(len(gb_prob), dtype=int)
    for grp in np.unique(race_vals):
        mask = race_vals == grp
        probs = gb_prob[mask]
        n_deny = max(1, int(target_denial * mask.sum()))
        thr = np.sort(probs)[::-1][min(n_deny - 1, len(probs) - 1)]
        y_post[mask] = (probs >= thr).astype(int)

    results["Post-proc (GB, race-equalized)"] = {
        **_evaluate(y_te, y_post, gb_prob),
        "y_pred": y_post, "y_prob": gb_prob,
        "audit": _audit_all_attrs(df_test, y_post, y_te),
    }

    return results, df_test, y_te
