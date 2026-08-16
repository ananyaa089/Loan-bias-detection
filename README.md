# Loan Bias & Fairness Audit

An interactive dashboard that trains multiple loan-default classifiers and audits
each one for demographic bias using standard fairness metrics — built to explore
how "accurate" models can still systematically disadvantage protected groups.

**[Live demo →](#)** *(add your Streamlit Cloud link here after deploying)*

## Why this project

Most student ML projects stop at accuracy and AUC. This one goes a step further:
after training a model, it asks *who does this model get wrong, and does that
error fall disproportionately on any group?* That's the question real lenders
are legally required to answer under the Equal Credit Opportunity Act, and it's
the core idea behind this dashboard.

## What it does

- Trains **3 baseline classifiers** (Logistic Regression, Random Forest,
  Gradient Boosting) on a downsampled, class-balanced training set
- Adds a **4th, bias-mitigated model**: the same Gradient Boosting probabilities,
  but with per-age-group decision thresholds instead of one global threshold,
  to equalize denial rates across age groups
- Audits every model against **4 protected attributes** — age, employment type,
  marital status, and education — using:
  - **Disparate Impact Ratio (DIR)**, flagged against the legal 80% rule
  - **True/False Positive/Negative Rates per group**, to separate "the model
    is less accurate for this group" from "the model is biased against this group"
- Presents everything across 5 tabs: raw data exploration, model comparison,
  fairness audit, error analysis, and a feature-level deep dive

## Methodology notes

- **Reference group for DIR**: chosen as whichever subgroup has the lowest
  denial rate under the model. Every other group's approval rate is expressed
  as a ratio against that reference.
- **Class imbalance**: the raw dataset skews heavily toward non-defaults, so
  the majority class is downsampled to roughly a 40:60 minority:majority split
  before training, to stop models from trivially predicting "no default" for
  everyone.
- **Bias mitigation approach**: the post-processing model doesn't retrain
  anything — it re-thresholds the existing Gradient Boosting probabilities
  per age group so each group faces a similar overall denial rate. It's a
  simple approach chosen for interpretability, not the most sophisticated one
  (see Limitations below).

## Results

On the held-out test set (20% split, ~51k records):

| Model | Accuracy | AUC-ROC | F1 |
|---|---|---|---|
| Logistic Regression | 63.5% | 0.697 | 0.293 |
| Random Forest | 79.1% | 0.692 | 0.305 |
| Gradient Boosting | 78.7% | **0.704** | **0.314** |
| Post-proc (GB, age-equalized) | 78.6% | 0.704 | 0.314 |

Gradient Boosting has the best raw performance, but the fairness audit (see
the app's Fairness Audit tab) shows its False Negative Rate — creditworthy
applicants wrongly denied — is not evenly distributed across age groups. The
age-equalized post-processing variant trades a small amount of raw accuracy
for a materially smaller fairness gap.

## Dataset

[Loan Default Prediction Dataset](https://www.kaggle.com/datasets/nikhil1e9/loan-default)
— 255,347 records, 18 features, sourced from Kaggle. Included in this repo
(`Loan_default.csv`) for convenience so the app runs out of the box.

## Running locally

```bash
git clone https://github.com/ananyaa089/loan-bias-detection.git
cd loan-bias-detection
pip install -r requirements.txt
streamlit run app.py
```

The app auto-loads the bundled dataset — no manual upload needed. You can
optionally upload your own CSV (same schema) from the sidebar to audit
different data.

## Deploying (Streamlit Community Cloud)

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io), connect your GitHub,
   and point it at this repo with `app.py` as the entry point
3. Done — no config needed, `requirements.txt` handles the rest

## Project structure

```
.
├── app.py            # Streamlit UI — layout, charts, tabs
├── models.py          # Model training + fairness audit pipeline
├── data_utils.py       # Data loading + fairness metric functions
├── Loan_default.csv    # Dataset
└── requirements.txt
```

## Limitations & next steps

- The bias-mitigation step only targets age; extending it to jointly
  equalize across multiple protected attributes is a natural next step
- Threshold-based post-processing is simple but not the most rigorous
  fairness intervention — pre-processing (reweighting) or in-processing
  (fairness-constrained training, e.g. via `fairlearn`) would be worth
  comparing against
- No hyperparameter tuning was performed on any model; results reflect
  reasonable defaults, not optimized performance

## Stack

Python · pandas · scikit-learn · Streamlit · Plotly
