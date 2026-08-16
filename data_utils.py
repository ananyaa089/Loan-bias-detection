"""
Data loading and fairness-metric utilities for the Loan Bias & Fairness dashboard.

This module has no Streamlit or model-training dependencies, so it can be
imported and unit-tested independently of the app itself.
"""
import pandas as pd
from sklearn.metrics import confusion_matrix


def load_data(path_or_buffer):
    """Load the loan dataset and bucket applicants into age groups for fairness analysis."""
    df = pd.read_csv(path_or_buffer)
    df["AgeGroup"] = pd.cut(
        df["Age"], bins=[17, 30, 45, 60, 70],
        labels=["18-30", "31-45", "46-60", "60+"]
    )
    return df


def tpr_fpr_fnr(y_true, y_pred):
    """
    Compute the true positive, false positive, and false negative rates for a
    binary classifier's predictions.

    FNR is the key fairness signal here: it represents the fraction of
    creditworthy applicants (who would have repaid) that the model
    incorrectly denied.
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
    return round(tpr, 4), round(fpr, 4), round(fnr, 4)


def fairness_by_group(df_test, y_pred, y_true, group_col):
    """
    Audit approval rates and error rates across subgroups of a protected attribute.

    Reference group selection: the reference group for the Disparate Impact
    Ratio (DIR) is the subgroup with the LOWEST denial rate — i.e. the group
    the model currently treats most favorably. Every other group's approval
    rate is expressed as a ratio against this reference rate. Under the EEOC
    "80% rule," a DIR below 0.80 for any group is treated as evidence of
    adverse impact against that group.
    """
    rows = []
    vals = df_test[group_col].astype(str).values
    ref = pd.Series(y_pred).groupby(vals).apply(lambda x: (x == 0).mean()).idxmin()
    ref_rate = (y_pred[vals == ref] == 0).mean()

    for grp in sorted(set(vals)):
        mask = vals == grp
        yp, yt = y_pred[mask], y_true[mask]
        approval = (yp == 0).mean()
        tpr, fpr, fnr = tpr_fpr_fnr(yt, yp)
        dir_val = approval / ref_rate if ref_rate > 0 else 1.0
        rows.append({
            "Group": grp, "N": int(mask.sum()),
            "Approval %": round(approval * 100, 1),
            "TPR %": round(tpr * 100, 1),
            "FNR %": round(fnr * 100, 1),
            "FPR %": round(fpr * 100, 1),
            "DIR": round(dir_val, 3),
            "DIR Pass": "✅" if dir_val >= 0.80 else "⚠️",
        })
    return pd.DataFrame(rows)
