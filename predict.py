import pandas as pd
import joblib

# Load saved model
data = joblib.load("breast_cancer_model.pkl")

model = data["model"]
features = data["features"]

# Get feature values from user
print("Enter patient details:")

input_data = {}

for feature in features:
    value = float(input(f"{feature}: "))
    input_data[feature] = value

# Convert input into DataFrame
input_df = pd.DataFrame([input_data], columns=features)

# Make prediction
prediction = model.predict(input_df)

# Display result
if prediction[0] == 0:
    print("\nPrediction: Malignant")
else:
    print("\nPrediction: Benign")
