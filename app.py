"""4-tab Streamlit dashboard (skeleton - built after prepare/train)."""
import streamlit as st

st.set_page_config(page_title="OULAD Early Warning", layout="wide")
st.title("OULAD Early Warning - At-Risk Students")
t1, t2, t3, t4 = st.tabs(["Data Health", "EDA & Slicing", "Model & Decision Lab", "Live Scoring"])
for t in (t1, t2, t3, t4):
    t.info("Coming soon")
