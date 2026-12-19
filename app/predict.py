"""Score one profile and explain the score."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import BLUE, ORANGE, data, explain, fitted

MESSAGES = {
    "always negative": "No record with laboratory values this low is positive in the dataset. "
                       "The other variables barely matter here.",
    "mixed": "The laboratory values do not settle the answer. The score depends on age, BMI and "
             "comorbidities, and the model is much less reliable here.",
    "always positive": "Every record with laboratory values this high is positive in the dataset. "
                       "The other variables barely matter here.",
}

st.title("Score a profile")
st.write("The score estimates the share of similar records labelled as diabetes **in this dataset**. "
         "It is not a person's risk.")
classifier, *_ = fitted()

form, result = st.columns([2, 3], gap="large")
with form:
    profile = {
        "age": st.slider("Age", 0, 80, 62),
        "bmi": st.slider("BMI", 10.0, 60.0, 31.0, 0.1),
        "hypertension": int(st.toggle("Hypertension", value=True)),
        "heart_disease": int(st.toggle("Heart disease")),
        "HbA1c_level": st.slider("HbA1c (%)", 3.5, 9.0, 6.2, 0.1),
        "blood_glucose_level": st.slider("Blood glucose (mg/dL)", 80, 300, 155),
    }
X = pd.DataFrame([profile])[data.FEATURES]  # the column order must match training

with result:
    score = classifier.predict_proba(X)[0, 1]
    st.metric("Model score", f"{score:.1%}")
    st.info(MESSAGES[data.zone(X).iloc[0]])

    values, base = explain.shap_values(classifier, X)
    contributions = values.iloc[0].sort_values(key=abs)
    names = [f"{data.LABELS[name]} = {X[name].iloc[0]:g}" for name in contributions.index]
    figure = go.Figure(go.Bar(
        x=contributions, y=names, orientation="h", text=[f"{value:+.2f}" for value in contributions],
        textposition="outside", cliponaxis=False,
        marker_color=[ORANGE if value > 0 else BLUE for value in contributions]))
    st.subheader("What moves the score")
    low, high = min(contributions.min(), 0), max(contributions.max(), 0)
    margin = 0.15 * (high - low)  # room for the value labels
    figure.update_layout(height=340, margin={"t": 10}, xaxis_title="SHAP value (log-odds)",
                         xaxis_range=[low - margin, high + margin])
    st.plotly_chart(figure)
    st.caption(f"Orange raises the score and blue lowers it, starting from {base:.2f} log-odds. "
               "These are contributions to the model output, not causes of the disease.")
