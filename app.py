
import streamlit as st
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

@st.cache_resource
def train():
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    X_train, X_test, y_train, y_test = train_test_split(
        X, data.target, test_size=0.2, random_state=42)
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X_train, y_train)
    return model, X

model, X = train()

st.title("Breast Cancer Prediction App")
st.write("Decision Tree Machine Learning Model")

values = []
for f in X.columns:
    values.append(st.number_input(
        f, min_value=float(X[f].min()),
        max_value=float(X[f].max()),
        value=float(X[f].mean()), format="%.5f"))

if st.button("Predict"):
    row = pd.DataFrame([values], columns=X.columns)
    if model.predict(row)[0] == 0:
        st.error("Prediction: Malignant")
    else:
        st.success("Prediction: Benign")

st.info("Educational use only. Not for medical diagnosis.")