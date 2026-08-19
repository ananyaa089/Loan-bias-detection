# Loan Bias & Fairness Audit

An interactive dashboard that trains multiple mortgage-denial classifiers on
**real HMDA lending data** and audits each one for demographic bias using
standard fairness metrics — built to explore how "accurate" models can still
systematically disadvantage protected groups.

**[Live demo →](#)** *(add your Streamlit Cloud link here after deploying)*

## Why this project

Most student ML projects stop at accuracy and AUC. This one goes a step
further: after training a model, it asks *who does this model get wrong, and
does that error fall disproportionately on any group?* That's the question
real lenders are legally required to answer under the Equal Credit
Opportunity Act (ECOA), and it's the core idea behind this dashboard.

This version runs on real, publicly-reported 2016 HMDA mortgage-application
data for Washington State — so the protected attributes (race, sex,
ethnicity) are the actual fields lenders report to regulators, not a proxy
variable in a synthetic dataset.

## What it does

- Trains **3 baseline classifiers** (Logistic Regression, Random Forest,
  Gradient Boosting) on a downsampled, class-balanced training set, to
  predict whether a mortgage application is denied
- Adds a **4th, bias-mitigated model**: the same Gradient Boosting
  probabilities, but with per-race decision thresholds instead of one global
  threshold, to equalize denial rates across race groups
- Audits every model against **3 protected attributes** — race, sex, and
  ethnicity — using:
  - **Disparate Impact Ratio (DIR)**, flagged against the legal 80% rule
  - **True/False Positive/Negative Rates per group**, to separate "the model
    is less accurate for this group" from "the model is biased against this
    group"
- Presents everything across 5 tabs: raw data exploration, model comparison,
  fairness audit, error analysis, and a feature-level deep dive

## Methodology notes

- **Decision scope**: HMDA's `action_taken` field covers 8 outcomes (loan
  originated, denied, withdrawn, purchased by another institution, closed
  for incompleteness, etc.). Only "loan originated" and "denied by the
  financial institution" represent a clean, comparable same-institution
  credit decision, so the dataset is filtered down to those before anything
  else happens — see `clean_hmda.py`.
- **Reference group for DIR**: chosen as whichever subgroup has the lowest
  denial rate under the model. Every other group's approval rate is
  expressed as a ratio against that reference.
- **Class imbalance**: roughly 1 in 5 decisioned applications in the raw
  data are denied, so the majority class is downsampled to roughly a 40:60
  minority:majority split before training, to stop models from trivially
  predicting "approved" for everyone.
- **Bias mitigation approach**: the post-processing model doesn't retrain
  anything — it re-thresholds the existing Gradient Boosting probabilities
  per race group so each group faces a similar overall denial rate. It's a
  simple approach chosen for interpretability, not the most sophisticated
  one (see Limitations below).

## Results

On the held-out test set (20% split, ~52k records):

| Model | Accuracy | AUC-ROC | F1 |
|---|---|---|---|
| Logistic Regression | 63.7% | 0.721 | 0.436 |
| Random Forest | 73.7% | 0.722 | 0.434 |
| Gradient Boosting | 76.9% | **0.742** | **0.452** |
| Post-proc (GB, race-equalized) | 76.8% | 0.742 | 0.450 |

Gradient Boosting has the best raw performance. The fairness audit (see the
app's Fairness Audit tab) shows its False Negative Rate — creditworthy
applicants wrongly denied — varies noticeably by race and ethnicity even
though every group still clears the 80% DIR rule in this snapshot, which is
itself a useful finding: a model can pass the legal disparate-impact
threshold and still make systematically worse decisions for some groups.
The race-equalized post-processing variant trades a small amount of raw
accuracy for a smaller error-rate gap.

## Dataset

[Washington State HDMA 2016](https://www.kaggle.com/datasets/miker400/washington-state-hdma-2016)
— 466,566 raw mortgage applications, 47 fields, sourced from Kaggle
(original data published by the CFPB under the Home Mortgage Disclosure
Act). Cleaned down to 301,117 decisioned applications with complete data —
see `clean_hmda.py` for the exact filtering logic. The cleaned CSV
(`hmda_wa_2016_clean.csv`) is bundled in this repo so the app runs out of
the box; the raw 269MB download is not included.

## Running locally

```bash
git clone https://github.com/ananyaa089/loan-bias-detection.git
cd loan-bias-detection
pip install -r requirements.txt
streamlit run app.py
```

The app auto-loads the bundled dataset — no manual upload needed. You can
optionally upload your own CSV (same schema as `hmda_wa_2016_clean.csv`)
from the sidebar to audit different data.

## Deploying (Streamlit Community Cloud)

1. Push this repo to GitHub (use Git LFS for `hmda_wa_2016_clean.csv` if
   your host has a strict per-file size limit)
2. Go to [share.streamlit.io](https://share.streamlit.io), connect your
   GitHub, and point it at this repo with `app.py` as the entry point
3. Done — no config needed, `requirements.txt` handles the rest

## Project structure

```
.
├── app.py                     # Streamlit UI — layout, charts, tabs
├── models.py                  # Model training + fairness audit pipeline
├── data_utils.py               # Data loading + fairness metric functions
├── clean_hmda.py                # Raw HMDA download → bundled CSV (reproducible)
├── hmda_wa_2016_clean.csv        # Cleaned dataset (bundled)
└── requirements.txt
```

## Limitations & next steps

- The bias-mitigation step only targets race; extending it to jointly
  equalize across race, sex, and ethnicity together is a natural next step
- Threshold-based post-processing is simple but not the most rigorous
  fairness intervention — pre-processing (reweighting) or in-processing
  (fairness-constrained training, e.g. via `fairlearn`) would be worth
  comparing against
- No hyperparameter tuning was performed on any model; results reflect
  reasonable defaults, not optimized performance
- HMDA data doesn't include a credit score, so the model relies on income,
  loan amount, and tract-level indicators as underwriting proxies —
  weaker signal than a real underwriting model would use

## Stack

Python · pandas · scikit-learn · Streamlit · Plotly
