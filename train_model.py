
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ==========================================
# 1. LOAD THE REAL DATASET
# ==========================================

print("Loading real dataset...")

data = pd.read_csv("real_dataset.csv")
data.columns = data.columns.str.strip()

print("Dataset loaded successfully!")
print("Original dataset shape:", data.shape)

# ==========================================
# 2. CLEAN THE DATASET
# ==========================================

if "label" not in data.columns:
    raise ValueError("The dataset must contain a 'label' column.")

# Remove duplicate column names
data = data.loc[:, ~data.columns.duplicated()]

# Convert feature columns to numeric values
X = data.drop(columns=["label"])
X = X.apply(pd.to_numeric, errors="coerce")

# Convert labels to numeric values
y = pd.to_numeric(data["label"], errors="coerce")

# Replace infinity with missing values
X = X.replace([np.inf, -np.inf], np.nan)

# Remove rows containing missing feature values or labels
valid_rows = X.notna().all(axis=1) & y.notna()
X = X.loc[valid_rows].copy()
y = y.loc[valid_rows].astype(int)

# Keep only the expected classes
valid_labels = y.isin([0, 1])
X = X.loc[valid_labels].copy()
y = y.loc[valid_labels].copy()

if y.nunique() != 2:
    raise ValueError(
        "The dataset must contain both classes: "
        "0 = Benign and 1 = Ransomware."
    )

# Remove constant features
constant_columns = [
    column for column in X.columns
    if X[column].nunique() <= 1
]

if constant_columns:
    X = X.drop(columns=constant_columns)
    print("Constant features removed:", len(constant_columns))

print("\nCleaned dataset shape:", X.shape)
print("Number of features:", X.shape[1])
print("Total usable records:", len(X))

print("\nClass distribution:")
print(y.value_counts().rename(index={
    0: "Benign",
    1: "Ransomware"
}))

# ==========================================
# 3. SPLIT THE DATASET
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# ==========================================
# 4. CREATE AND TRAIN RANDOM FOREST
# ==========================================

print("\nTraining Random Forest model...")
print("Please wait...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Training completed!")

# ==========================================
# 5. MAKE TEST PREDICTIONS
# ==========================================

predictions = model.predict(X_test)

# ==========================================
# 6. EVALUATE THE MODEL
# ==========================================

accuracy = accuracy_score(y_test, predictions)

precision = precision_score(
    y_test, predictions, zero_division=0
)

recall = recall_score(
    y_test, predictions, zero_division=0
)

f1 = f1_score(
    y_test, predictions, zero_division=0
)

print("\n====================================")
print("         MODEL EVALUATION")
print("====================================")

print(f"Accuracy : {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall   : {recall * 100:.2f}%")
print(f"F1 Score : {f1 * 100:.2f}%")

print("\nConfusion Matrix:")
print("Rows = Actual, Columns = Predicted")
print("Class 0 = Benign, Class 1 = Ransomware")
print(confusion_matrix(y_test, predictions, labels=[0, 1]))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    labels=[0, 1],
    target_names=["Benign", "Ransomware"],
    zero_division=0
))

# ==========================================
# 7. CHECK BENIGN FALSE POSITIVES
# ==========================================

benign_mask = (y_test == 0)

actual_benign = int(benign_mask.sum())

false_positives = int(
    ((y_test == 0) & (predictions == 1)).sum()
)

print("\n====================================")
print("       BENIGN TRAFFIC CHECK")
print("====================================")

print("Actual benign test records:", actual_benign)
print("Benign records flagged as ransomware:", false_positives)

if actual_benign > 0:
    false_positive_rate = (
        false_positives / actual_benign
    ) * 100

    print(
        f"Benign false-positive rate: "
        f"{false_positive_rate:.2f}%"
    )

# ==========================================
# 8. SAVE MODEL AND FEATURE NAMES
# ==========================================

# Save the model together with its feature schema.
# The Flask application must load this same format.
model_package = {
    "model": model,
    "features": list(X.columns)
}

joblib.dump(model_package, "model.pkl")

print("\n====================================")
print("TRAINING AND EVALUATION COMPLETED")
print("====================================")
print("Model package saved as model.pkl")
print("Saved feature count:", len(X.columns))
