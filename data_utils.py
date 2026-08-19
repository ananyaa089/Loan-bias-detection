import pandas as pd
from sklearn.metrics import confusion_matrix


def load_data(path_or_buffer):
    df = pd.read_csv(path_or_buffer)

    df["LoanToIncomeRatio"] = (
        df["loan_amount_000s"] / df["applicant_income_000s"].replace(0, pd.NA)
    ).fillna(df["loan_amount_000s"].median())

    return df


def tpr_fpr_fnr(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
    return round(tpr, 4), round(fpr, 4), round(fnr, 4)


def fairness_by_group(df_test, y_pred, y_true, group_col):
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
