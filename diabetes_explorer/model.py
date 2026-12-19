"""Candidate models, evaluation and the final classifier."""

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from lightgbm import LGBMClassifier
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .data import GLUCOSE_HIGH, HBA1C_HIGH

N_JOBS = 4
# Best setting of the grid in scripts/run_experiments.py.
FINAL_PARAMS = {"max_depth": 2, "n_estimators": 300, "learning_rate": 0.1}


def lightgbm(**params):
    """LightGBM classifier with the shared settings."""
    return LGBMClassifier(random_state=42, n_jobs=N_JOBS, verbose=-1, **params)


def candidates():
    """The five classifiers compared, with default hyperparameters."""
    return {
        "Logistic regression": LogisticRegression(max_iter=1000),
        "Random forest": RandomForestClassifier(random_state=42, n_jobs=N_JOBS),
        "AdaBoost": AdaBoostClassifier(n_estimators=50, random_state=42),
        "XGBoost": XGBClassifier(random_state=42, n_jobs=N_JOBS),
        "LightGBM": lightgbm(),
    }


def make_pipeline(classifier, smote=False):
    """Scaling, optional SMOTE and classifier.

    Everything is fitted inside the pipeline, so validation folds never influence the
    scaler and never contain synthetic samples.
    """
    steps = [("scale", StandardScaler().set_output(transform="pandas"))]
    if smote:
        steps.append(("smote", SMOTE(random_state=42)))
    return Pipeline([*steps, ("classifier", classifier)])


def folds(n_splits=5):
    """Stratified folds shared by all comparisons."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)


def train_final(X, y):
    """Fit the final model. Trees need no scaling, so explanations stay in original units."""
    return lightgbm(**FINAL_PARAMS).fit(X, y)


def threshold_rule(X):
    """Baseline without learning: positive when either laboratory value is very high."""
    return (
        (X["HbA1c_level"] > HBA1C_HIGH) | (X["blood_glucose_level"] > GLUCOSE_HIGH)
    ).astype(int)


def evaluate(y, prediction, probability=None):
    """Metrics of the positive class, plus ranking metrics when probabilities are given."""
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    result = {
        "accuracy": accuracy_score(y, prediction),
        "precision": precision_score(y, prediction, zero_division=0),
        "recall": recall_score(y, prediction),
        "f1": f1_score(y, prediction),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }
    if probability is not None:
        result["pr_auc"] = average_precision_score(y, probability)
        result["roc_auc"] = roc_auc_score(y, probability)
        result["brier"] = brier_score_loss(y, probability)
    return result


def threshold_for_recall(y, probability, target):
    """Highest threshold whose recall is at least `target`."""
    _, recall, thresholds = precision_recall_curve(y, probability)
    return float(thresholds[np.flatnonzero(recall[:-1] >= target)[-1]])
