"""Streamlit entry point. Run with: streamlit run app/main.py"""

import streamlit as st

from common import data

st.set_page_config(page_title="Diabetes Risk Explorer", layout="wide")

page = st.navigation([
    st.Page("explore.py", title="Explore the data", default=True),
    st.Page("predict.py", title="Score a profile"),
    st.Page("performance.py", title="Model performance"),
])
st.sidebar.caption(
    "Demonstration on a public dataset. Not a medical device: do not use it for "
    "diagnosis or for decisions about health."
)
if not data.data_path().exists():
    st.error("Dataset not found. See data/README.md, or set the variable DIABETES_CSV.")
    st.stop()
page.run()
