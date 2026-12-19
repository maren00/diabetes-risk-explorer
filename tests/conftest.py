"""Synthetic records with the same columns and the same lab-value structure as the dataset."""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="session")
def raw():
    rng = np.random.default_rng(0)
    n = 1500
    df = pd.DataFrame({
        "gender": rng.choice(["Female", "Male"], n),
        "age": rng.integers(1, 81, n).astype(float),
        "hypertension": rng.integers(0, 2, n),
        "heart_disease": rng.integers(0, 2, n),
        "smoking_history": rng.choice(["never", "former", "No Info"], n),
        "bmi": rng.normal(27, 5, n).round(2),
        "HbA1c_level": rng.choice([4.5, 5.7, 6.2, 6.6, 7.5], n),
        "blood_glucose_level": rng.choice([90, 126, 160, 200, 260], n),
    })
    high = (df.HbA1c_level > 6.6) | (df.blood_glucose_level > 200)
    mixed = (df.HbA1c_level >= 5.7) & (df.blood_glucose_level >= 126)
    df["diabetes"] = (high | (mixed & (df.age > 60))).astype(int)
    df.loc[0, "gender"] = "Other"
    return pd.concat([df, df.iloc[[5, 6]]], ignore_index=True)
