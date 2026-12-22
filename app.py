
import streamlit as st
import pandas as pd
import joblib

data = joblib.load('breast_cancer_model.pkl')
model = data['model']
features = data['features']

st.title("Breast Cancer Prediction App")
st.write("Decision Tree Machine Learning Model")

values = []

for feature in features:
    value = st.number_input(
        feature,
        min_value=float(data['minimum'][feature]),
        max_value=float(data['maximum'][feature]),
        value=float(data['average'][feature])
    )
    values.append(value)

if st.button("Predict"):
    input_data = pd.DataFrame([values], columns=features)
    prediction = model.predict(input_data)[0]

    if prediction == 0:
        st.error("Prediction: Malignant")
    else:
        st.success("Prediction: Benign")

    st.info("Educational use only. Not for medical diagnosis.")
