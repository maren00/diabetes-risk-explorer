"""Filters, group rates and the map of laboratory values."""

import pandas as pd
import plotly.express as px
import streamlit as st

from common import BLUE, GREY, ORANGE, data, load

GROUPS = {
    "Age": ("age", [0, 20, 30, 40, 50, 60, 70, 81]),
    "BMI": ("bmi", [0, 18.5, 25, 30, 35, 40, 100]),
    "Hypertension": ("hypertension", None),
    "Heart disease": ("heart_disease", None),
    "Gender": ("gender", None),
    "Smoking history": ("smoking_history", None),
}

st.title("Explore the data")
df = load()

left, middle, right = st.columns(3)
ages = left.slider("Age", 0, 80, (0, 80))
genders = middle.multiselect("Gender", sorted(df["gender"].unique()), default=sorted(df["gender"].unique()))
group = right.selectbox("Group by", list(GROUPS))
df = df[df["age"].between(*ages) & df["gender"].isin(genders)]
if df.empty:
    st.info("No records match these filters.")
    st.stop()

zones = data.zone(df)
for column, (label, value) in zip(st.columns(3), {
    "Records": f"{len(df):,}",
    "With diabetes": f"{df[data.TARGET].mean():.1%}",
    "Positives above the laboratory limits":
        f"{(zones[df[data.TARGET] == 1] == 'always positive').mean():.1%}",
}.items()):
    column.metric(label, value)

left, right = st.columns([3, 2])
with left:
    st.subheader("Diabetes by laboratory values")
    table = 100 * df.pivot_table(index="HbA1c_level", columns="blood_glucose_level", values=data.TARGET)
    table.index, table.columns = table.index.astype(str), table.columns.astype(str)
    figure = px.imshow(table, origin="lower", color_continuous_scale="Blues", zmin=0, zmax=100, aspect="auto",
                       labels={"x": "Blood glucose (mg/dL)", "y": "HbA1c (%)", "color": "% diabetes"})
    figure.update_xaxes(type="category")
    figure.update_yaxes(type="category")
    st.plotly_chart(figure.update_layout(height=430, margin={"t": 10, "b": 10}))
    st.caption("Above an HbA1c of 6.6 or a glucose of 200, every record is positive. "
               "Only the central block is uncertain. White cells have no records.")
with right:
    st.subheader(f"Diabetes by {group.lower() if group != 'BMI' else group}")
    column, bins = GROUPS[group]
    if bins:
        keys = pd.cut(df[column], bins, right=False)
        keys = keys.cat.rename_categories([f"{a:g} to <{b:g}" for a, b in zip(bins, bins[1:])])
    else:
        keys = df[column].map({0: "No", 1: "Yes"}) if column in data.FEATURES else df[column]
    rates = (100 * df.groupby(keys, observed=True)[data.TARGET].mean()).rename("rate").reset_index()
    figure = px.bar(rates, x=column, y="rate", color_discrete_sequence=[BLUE],
                    labels={column: group, "rate": "% with diabetes"})
    st.plotly_chart(figure.update_layout(height=430, margin={"t": 10, "b": 10}))

st.subheader("Distribution by diagnosis")
feature = st.selectbox("Variable", ["age", "bmi", *data.LAB_FEATURES], format_func=data.LABELS.get)
figure = px.histogram(
    df.assign(Diagnosis=df[data.TARGET].map({0: "No diabetes", 1: "Diabetes"})), x=feature, color="Diagnosis",
    histnorm="percent", barmode="overlay", nbins=50, opacity=0.6, labels={feature: data.LABELS[feature]},
    color_discrete_map={"No diabetes": GREY, "Diabetes": ORANGE})
st.plotly_chart(figure.update_layout(height=320, yaxis_title="% of group", margin={"t": 10}))
