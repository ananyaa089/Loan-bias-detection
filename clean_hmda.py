import pandas as pd

RAW_PATH = "Washington_State_HDMA-2016.csv"
OUT_PATH = "hmda_wa_2016_clean.csv"

KEEP_COLS = [
    "action_taken_name", "applicant_income_000s", "loan_amount_000s",
    "tract_to_msamd_income", "hud_median_family_income", "minority_population",
    "population", "number_of_owner_occupied_units", "county_name",
    "loan_purpose_name", "property_type_name", "owner_occupancy_name",
    "lien_status_name", "preapproval_name", "loan_type_name",
    "applicant_race_name_1", "applicant_sex_name", "applicant_ethnicity_name",
]

DECISION_OUTCOMES = ["Loan originated", "Application denied by financial institution"]


def _shorten(series):
    return (
        series
        .str.replace("Information not provided by applicant in mail, Internet, or telephone application",
                     "Not provided", regex=False)
        .str.replace("American Indian or Alaska Native", "AI/AN", regex=False)
        .str.replace("Native Hawaiian or Other Pacific Islander", "NH/PI", regex=False)
        .str.replace("Black or African American", "Black", regex=False)
    )


def clean():
    df = pd.read_csv(RAW_PATH, usecols=KEEP_COLS)

    df = df[df["action_taken_name"].isin(DECISION_OUTCOMES)].copy()
    df["Denied"] = (df["action_taken_name"] == "Application denied by financial institution").astype(int)
    df.drop(columns=["action_taken_name"], inplace=True)

    essential = [
        "applicant_income_000s", "loan_amount_000s", "tract_to_msamd_income",
        "hud_median_family_income", "minority_population", "population",
        "number_of_owner_occupied_units", "county_name",
    ]
    df.dropna(subset=essential, inplace=True)

    df.rename(columns={
        "applicant_race_name_1": "Race",
        "applicant_sex_name": "Sex",
        "applicant_ethnicity_name": "Ethnicity",
    }, inplace=True)

    df["Race"] = _shorten(df["Race"])
    df["Sex"] = _shorten(df["Sex"])
    df["Ethnicity"] = _shorten(df["Ethnicity"])

    df = df[(df["Race"] != "Not applicable") & (df["Sex"] != "Not applicable") & (df["Ethnicity"] != "Not applicable")]

    df.to_csv(OUT_PATH, index=False)


if __name__ == "__main__":
    clean()
