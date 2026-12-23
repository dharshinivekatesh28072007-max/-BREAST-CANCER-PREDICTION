
import os
import streamlit as st
import pandas as pd
import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

@st.cache_resource
def load_model():
    d = load_breast_cancer()
    X = pd.DataFrame(d.data, columns=d.feature_names)
    Xtr, Xte, ytr, yte = train_test_split(
        X, d.target, test_size=0.2, random_state=42)
    m = DecisionTreeClassifier(random_state=42).fit(Xtr, ytr)
    path = os.path.join("/tmp", "model.pkl")
    joblib.dump(m, path)
    return joblib.load(path), X

model, X = load_model()

st.title("Breast Cancer Prediction App")
values = []
for f in X.columns:
    lo, hi = float(X[f].min()), float(X[f].max())
    values.append(st.slider(f, lo, hi, float(X[f].mean()),
                            step=(hi - lo) / 1000, format="%.5f"))

row = pd.DataFrame([values], columns=X.columns)
if model.predict(row)[0] == 0:
    st.error("Prediction: Malignant")
else:
    st.success("Prediction: Benign")
st.info("Educational use only. Not for medical diagnosis.")