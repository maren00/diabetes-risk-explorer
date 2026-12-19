"""Held-out performance at an adjustable threshold."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import precision_recall_curve

from common import BLUE, data, fitted, model, test_importance

st.title("Model performance")
_, X_test, y_test, probability = fitted()
st.write(f"{len(X_test):,} held-out records, {y_test.mean():.1%} positive.")

threshold = st.slider("Decision threshold", 0.02, 0.98, 0.5, 0.01)
scores = model.evaluate(y_test, probability >= threshold, probability)
rule = model.evaluate(y_test, model.threshold_rule(X_test))
for column, (label, key) in zip(st.columns(4), [
        ("Precision", "precision"), ("Recall", "recall"), ("Accuracy", "accuracy"), ("PR-AUC", "pr_auc")]):
    column.metric(label, f"{scores[key]:.3f}")

left, right = st.columns(2)
with left:
    st.subheader("Precision and recall")
    precision, recall, _ = precision_recall_curve(y_test, probability)
    figure = go.Figure([
        go.Scatter(x=recall, y=precision, name="LightGBM", line_color=BLUE),
        go.Scatter(x=[scores["recall"]], y=[scores["precision"]], name="Selected threshold",
                   mode="markers", marker={"size": 12, "color": BLUE}),
        go.Scatter(x=[rule["recall"]], y=[rule["precision"]], name="Two-threshold rule", mode="markers",
                   marker={"size": 12, "color": "black", "symbol": "x"}),
    ])
    figure.update_layout(height=380, margin={"t": 10}, xaxis_title="Recall", yaxis_title="Precision",
                         yaxis_range=[0, 1.05], legend={"x": 0.02, "y": 0.05})
    st.plotly_chart(figure)
    st.caption("The rule marks a record as positive when HbA1c > 6.6 or glucose > 200, without any training.")
with right:
    st.subheader("Confusion matrix")
    st.table(pd.DataFrame(
        [[f"{scores['tn']:,}", f"{scores['fp']:,}"], [f"{scores['fn']:,}", f"{scores['tp']:,}"]],
        index=["No diabetes", "Diabetes"], columns=["Predicted no", "Predicted yes"]))
    st.subheader("Feature importance")
    ranking = test_importance()[::-1]
    figure = go.Figure(go.Bar(x=ranking, y=[data.LABELS[name] for name in ranking.index],
                              orientation="h", marker_color=BLUE))
    st.plotly_chart(figure.update_layout(height=240, margin={"t": 10}, xaxis_title="Mean |SHAP value| (log-odds)"))
