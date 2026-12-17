"""The same input checks are used for historical data, forms and CSV uploads."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
NUMBERS = ["tenure", "MonthlyCharges", "TotalCharges"]
ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
          "StreamingTV", "StreamingMovies"]
CHOICES = {
    "Contract": ["Month-to-month", "One year", "Two year"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["No", "Yes", "No phone service"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": ["Electronic check", "Mailed check", "Bank transfer (automatic)",
                      "Credit card (automatic)"],
}
for name in ADDONS:
    CHOICES[name] = ["No", "Yes", "No internet service"]

FEATURES = NUMBERS + list(CHOICES)


def clean_inputs(frame):
    missing = [name for name in FEATURES if name not in frame]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    if frame.empty:
        raise ValueError("The CSV needs at least one customer row.")
    data = frame[FEATURES].copy()

    def check(mask, message):
        if mask.any():
            row = np.flatnonzero(mask)[0] + 1
            raise ValueError(f"Customer row {row}: {message}")

    for name in NUMBERS:
        original = data[name].astype("string").str.strip().fillna("")
        values = pd.to_numeric(original, errors="coerce").astype(float)
        blank_total = (original == "") & (name == "TotalCharges")
        check((~np.isfinite(values) & ~blank_total) | (values < 0),
              f"{name} must be a non-negative number.")
        data[name] = values
    check(data["tenure"] % 1 != 0, "tenure must be a whole number of months.")
    # New accounts in the IBM file have a blank total and zero completed months.
    new_account = data["tenure"].eq(0) & data["TotalCharges"].isna()
    data.loc[new_account, "TotalCharges"] = 0.0

    for name, options in CHOICES.items():
        data[name] = data[name].astype("string").str.strip()
        check(~data[name].isin(options), f"{name} must be one of {', '.join(options)}.")
    for name in ADDONS:
        check(data[name].eq("No internet service") != data["InternetService"].eq("No"),
              f"{name} must match InternetService.")
    check(data["MultipleLines"].eq("No phone service") != data["PhoneService"].eq("No"),
          "MultipleLines must match PhoneService.")
    return data


def load_data():
    raw = pd.read_csv(ROOT / "data/telco.csv")
    target = raw["Churn"].map({"Yes": 1, "No": 0})
    if target.isna().any() or raw["customerID"].duplicated().any():
        raise ValueError("Check the churn labels and duplicate customer IDs.")
    return clean_inputs(raw), target


def preprocessor(scale):
    steps = [SimpleImputer(strategy="median")]
    if scale:
        steps.append(StandardScaler())
    return ColumnTransformer([
        ("numeric", make_pipeline(*steps), NUMBERS),
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(CHOICES)),
    ])
