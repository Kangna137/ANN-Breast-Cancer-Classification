
import gradio as gr
import numpy as np
import pandas as pd
import joblib
from pathlib import Path


# Expected feature names and order
FEATURE_NAMES = [
    "radius_mean", "texture_mean", "perimeter_mean", "area_mean",
    "smoothness_mean", "compactness_mean", "concavity_mean",
    "concave_points_mean", "symmetry_mean", "fractal_dimension_mean",
    "radius_se", "texture_se", "perimeter_se", "area_se",
    "smoothness_se", "compactness_se", "concavity_se",
    "concave_points_se", "symmetry_se", "fractal_dimension_se",
    "radius_worst", "texture_worst", "perimeter_worst", "area_worst",
    "smoothness_worst", "compactness_worst", "concavity_worst",
    "concave_points_worst", "symmetry_worst", "fractal_dimension_worst"
]


# Load trained model files relative to this script, not the terminal directory.
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
weights = np.load(MODEL_DIR / "weights.npz")

w1 = weights["w1"]
b1 = weights["b1"]
w2 = weights["w2"]
b2 = weights["b2"]

scaler = joblib.load(MODEL_DIR / "scaler.pkl")


def predict(file):

    if file is None:
        return pd.DataFrame(), "Please upload a CSV file."

    try:
        # Read CSV file
        data = pd.read_csv(file)

        # Check for empty CSV
        if data.empty:
            return pd.DataFrame(), "CSV file is empty."

        # Validate feature names and order
        if list(data.columns) != FEATURE_NAMES:
            return (
                pd.DataFrame(),
                "Invalid CSV columns. Please provide all 30 features "
                "with the correct names and order."
            )

        # Convert columns to numeric values
        data = data.apply(pd.to_numeric, errors="raise")

        # Check for missing values
        if data.isnull().values.any():
            return pd.DataFrame(), "CSV contains missing values."

        X = data.to_numpy(dtype=float)

        # Check for infinite or invalid values
        if not np.isfinite(X).all():
            return pd.DataFrame(), "CSV contains invalid numeric values."

        # Scale input data
        X = scaler.transform(X)

        # Forward propagation
        hidden = X @ w1 + b1
        hidden = np.maximum(0, hidden)

        output = hidden @ w2 + b2

        # Sigmoid activation
        output = np.clip(output, -500, 500)
        probability = 1 / (1 + np.exp(-output))

        # Classification
        predictions = (probability >= 0.5).astype(int).flatten()

        # Convert predictions into labels
        diagnosis = [
            "Malignant" if prediction == 1 else "Benign"
            for prediction in predictions
        ]

        # Create result table
        results = pd.DataFrame({
            "Prediction": diagnosis,
            "Malignant Probability (%)": (
                probability.flatten() * 100
            ).round(2)
        })

        return results, "Prediction completed successfully."

    except pd.errors.EmptyDataError:
        return pd.DataFrame(), "CSV file contains no readable data."

    except Exception as error:
        return pd.DataFrame(), f"Error: {error}"


# Gradio interface
demo = gr.Interface(
    fn=predict,
    inputs=gr.File(
        label="Upload CSV File",
        file_types=[".csv"],
        type="filepath"
    ),
    outputs=[
        gr.Dataframe(label="Prediction Results"),
        gr.Textbox(label="Status")
    ],
    title="ANN Breast Cancer Classification",
    description=(
        "Upload a CSV file containing the 30 WDBC numerical features "
        "with their correct column names and order."
    )
)


if __name__ == "__main__":
    demo.launch()
