
import pandas as pd
import joblib

from sklearn.datasets import load_breast_cancer
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split

# Load breast cancer dataset
dataset = load_breast_cancer()

X = pd.DataFrame(
    dataset.data,
    columns=dataset.feature_names
)

# Convert labels: 0 = Malignant, 1 = Benign
y = 1 - dataset.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Train model
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# Save model and feature information
data = {
    "model": model,
    "features": list(X.columns),
    "minimum": X.min().to_dict(),
    "maximum": X.max().to_dict(),
    "average": X.mean().to_dict()
}

joblib.dump(data, "breast_cancer_model.pkl")

print("Model saved successfully!")
print("Accuracy:", model.score(X_test, y_test))
