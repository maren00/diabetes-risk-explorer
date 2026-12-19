"""SHAP explanations of the tree model, in log-odds of the positive class."""

import pandas as pd
import shap


def shap_values(model, X):
    """Return the SHAP values as a DataFrame aligned with X, and the base value."""
    explanation = shap.TreeExplainer(model)(X)
    values, base = explanation.values, explanation.base_values
    if values.ndim == 3:  # one output per class in some versions of shap
        values, base = values[..., 1], base[..., 1]
    return pd.DataFrame(values, columns=X.columns, index=X.index), float(base.ravel()[0])


def importance(values):
    """Mean absolute SHAP value per feature, largest first."""
    return values.abs().mean().sort_values(ascending=False)
