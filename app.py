
import streamlit as st
import pandas as pd
import joblib

data = joblib.load("breast_cancer_model.pkl")

st.title("Breast Cancer Prediction App")
values = []
for f in data["features"]:
    lo, hi = float(data["minimum"][f]), float(data["maximum"][f])
    values.append(st.slider(f, lo, hi, float(data["average"][f]),
                            step=(hi - lo) / 1000, format="%.5f"))

row = pd.DataFrame([values], columns=data["features"])
if data["model"].predict(row)[0] == 0:
    st.error("Prediction: Malignant")
else:
    st.success("Prediction: Benign")
st.info("Educational use only. Not for medical diagnosis.")