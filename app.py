"""
Flask web application for Breast Cancer classification (Benign vs Malignant).
Uses the UCI Breast Cancer Wisconsin (Original) dataset model.
"""

from flask import Flask, render_template, request
import joblib
import pandas as pd
import os

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")
model = joblib.load(MODEL_PATH)

FEATURE_NAMES = [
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

FEATURE_LABELS = {
    "clump_thickness": "Clump Thickness (1–10)",
    "uniformity_cell_size": "Uniformity of Cell Size (1–10)",
    "uniformity_cell_shape": "Uniformity of Cell Shape (1–10)",
    "marginal_adhesion": "Marginal Adhesion (1–10)",
    "single_epithelial_size": "Single Epithelial Cell Size (1–10)",
    "bare_nuclei": "Bare Nuclei (1–10)",
    "bland_chromatin": "Bland Chromatin (1–10)",
    "normal_nucleoli": "Normal Nucleoli (1–10)",
    "mitoses": "Mitoses (1–10)",
}


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    probability = None
    error = None

    if request.method == "POST":
        try:
            values = {}
            for feat in FEATURE_NAMES:
                raw = request.form.get(feat)
                val = float(raw)
                if not (1 <= val <= 10):
                    raise ValueError(f"{FEATURE_LABELS[feat]} must be between 1 and 10.")
                values[feat] = val

            input_df = pd.DataFrame([values])
            pred = model.predict(input_df)[0]
            proba = model.predict_proba(input_df)[0]

            if pred == 1:
                prediction = "Malignant"
                probability = round(proba[1] * 100, 1)
            else:
                prediction = "Benign"
                probability = round(proba[0] * 100, 1)

        except Exception as e:
            error = str(e)

    return render_template(
        "index.html",
        prediction=prediction,
        probability=probability,
        error=error,
        feature_names=FEATURE_NAMES,
        feature_labels=FEATURE_LABELS,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
