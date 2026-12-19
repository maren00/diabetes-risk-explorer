"""Loading, cleaning and splitting the diabetes prediction dataset."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = "diabetes"
LAB_FEATURES = ["HbA1c_level", "blood_glucose_level"]
BACKGROUND_FEATURES = ["age", "hypertension", "heart_disease", "bmi"]
FEATURES = BACKGROUND_FEATURES + LAB_FEATURES
COLUMNS = ["gender", "smoking_history", *FEATURES, TARGET]

LABELS = {
    "age": "Age",
    "hypertension": "Hypertension",
    "heart_disease": "Heart disease",
    "bmi": "BMI",
    "HbA1c_level": "HbA1c (%)",
    "blood_glucose_level": "Blood glucose (mg/dL)",
}

# Limits observed in this dataset, not clinical criteria: no negative record lies
# above the upper limits and no positive record lies below the lower ones.
HBA1C_LOW, HBA1C_HIGH = 5.7, 6.6
GLUCOSE_LOW, GLUCOSE_HIGH = 126, 200
ZONES = ["always negative", "mixed", "always positive"]

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "data" / "diabetes_prediction_dataset.csv"


def data_path():
    """Path of the CSV: the variable DIABETES_CSV, or the default in `data/`."""
    return Path(os.environ.get("DIABETES_CSV", DEFAULT_PATH))


def load_raw(path=None):
    """Read the original CSV and check its columns."""
    df = pd.read_csv(path or data_path())
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    return df


def clean(df, drop_duplicates=True):
    """Drop unknown smoking history, the 18 records of gender 'Other' and repeated rows."""
    df = df[(df["gender"] != "Other") & (df["smoking_history"] != "No Info")]
    if drop_duplicates:
        df = df.drop_duplicates()
    return df.reset_index(drop=True)


def split(df, test_size=0.2, seed=42):
    """Stratified split into X_train, X_test, y_train, y_test."""
    return train_test_split(
        df[FEATURES], df[TARGET], test_size=test_size, random_state=seed, stratify=df[TARGET]
    )


def zone(X):
    """Assign each record to one of ZONES from its two laboratory values."""
    hba1c, glucose = X["HbA1c_level"], X["blood_glucose_level"]
    positive = (hba1c > HBA1C_HIGH) | (glucose > GLUCOSE_HIGH)
    negative = (hba1c < HBA1C_LOW) | (glucose < GLUCOSE_LOW)
    return pd.Series(
        np.select([positive, negative], [ZONES[2], ZONES[0]], default=ZONES[1]), index=X.index
    )
