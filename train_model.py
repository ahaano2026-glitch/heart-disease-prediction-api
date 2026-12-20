
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# -----------------------------------
# 1. Load dataset
# -----------------------------------

df = pd.read_csv("heart.csv")

# -----------------------------------
# 2. Define input features and target
# -----------------------------------

FEATURES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal"
]

TARGET = "target"

# Check required columns
required_columns = FEATURES + [TARGET]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns in dataset: {missing_columns}"
    )

# Select input and output
X = df[FEATURES]
y = df[TARGET]

# Check target values
if not set(y.unique()).issubset({0, 1}):
    raise ValueError("Target must contain only 0 and 1")

# -----------------------------------
# 3. Split dataset
# -----------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# -----------------------------------
# 4. Create ML Pipeline
# -----------------------------------

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

# -----------------------------------
# 5. Train model
# -----------------------------------

model.fit(X_train, y_train)

print("\nModel training completed!")

# -----------------------------------
# 6. Evaluate model
# -----------------------------------

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# -----------------------------------
# 7. Save trained model
# -----------------------------------

os.makedirs("model", exist_ok=True)

model_artifact = {
    "model": model,
    "features": FEATURES,
    "model_type": "Logistic Regression"
}

joblib.dump(
    model_artifact,
    "model/heart_model.joblib"
)

print("\nModel saved successfully!")
print("Location: model/heart_model.joblib")
