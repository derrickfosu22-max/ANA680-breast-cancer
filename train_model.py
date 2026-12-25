"""
Train a breast cancer classification model on the UCI Breast Cancer Wisconsin (Original) dataset.
Predicts Benign (0) vs Malignant (1).
Saves the trained pipeline as model.pkl
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

def main():
    # Column names for the UCI Breast Cancer Wisconsin (Original) dataset
    columns = [
        "id",
        "clump_thickness",
        "uniformity_cell_size",
        "uniformity_cell_shape",
        "marginal_adhesion",
        "single_epithelial_size",
        "bare_nuclei",
        "bland_chromatin",
        "normal_nucleoli",
        "mitoses",
        "class",
    ]

    df = pd.read_csv("Breast_Cancer_Data.csv", header=None, names=columns)

    # Drop id
    df = df.drop(columns=["id"])

    # Handle missing values (marked as '?')
    df = df.replace("?", np.nan)
    df = df.dropna()

    # Convert all columns to numeric
    for col in df.columns:
        df[col] = pd.to_numeric(df[col])

    # Map class: 2 -> 0 (benign), 4 -> 1 (malignant)
    df["class"] = df["class"].map({2: 0, 4: 1})

    feature_cols = [
        "clump_thickness",
        "uniformity_cell_size",
        "uniformity_cell_shape",
        "marginal_adhesion",
        "single_epithelial_size",
        "bare_nuclei",
        "bland_chromatin",
        "normal_nucleoli",
        "mitoses",
    ]

    X = df[feature_cols]
    y = df["class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", RandomForestClassifier(
                n_estimators=100,
                max_depth=8,
                random_state=42,
                n_jobs=-1,
            )),
        ]
    )

    print("Training model...")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"Test Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Benign", "Malignant"]))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    joblib.dump(model, "model.pkl")
    joblib.dump(feature_cols, "feature_cols.pkl")
    print("\nModel saved to model.pkl")

if __name__ == "__main__":
    main()
