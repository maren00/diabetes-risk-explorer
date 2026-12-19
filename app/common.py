"""Cached data and model shared by the pages."""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from diabetes_explorer import data, explain, model  # noqa: E402

BLUE, ORANGE, GREY = "#2b6ca3", "#d9772b", "#8a8f98"


@st.cache_data(show_spinner="Loading data")
def load():
    """Cleaned records."""
    return data.clean(data.load_raw())


@st.cache_resource(show_spinner="Training the model")
def fitted():
    """Final model fitted on the training part, with the held-out records."""
    X_train, X_test, y_train, y_test = data.split(load())
    classifier = model.train_final(X_train, y_train)
    return classifier, X_test, y_test, classifier.predict_proba(X_test)[:, 1]


@st.cache_data(show_spinner="Computing SHAP values")
def test_importance():
    """Mean absolute SHAP value of each feature on the held-out records."""
    classifier, X_test, _, _ = fitted()
    return explain.importance(explain.shap_values(classifier, X_test)[0])
