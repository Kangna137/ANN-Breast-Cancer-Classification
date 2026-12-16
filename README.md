# ANN Breast Cancer Classification

![Python checks](https://github.com/Kangna137/ANN-Breast-Cancer-Classification/actions/workflows/python-checks.yml/badge.svg)

A small educational binary-classification application that uses a feedforward artificial neural network implemented with NumPy and exposes batch predictions through Gradio.

> **Medical safety:** This project is for learning and demonstration only. It is not a medical device and must not be used for diagnosis, screening, treatment, or clinical decisions.

## What it does

- Accepts a CSV file containing the 30 numerical features from the Wisconsin Diagnostic Breast Cancer (WDBC) dataset.
- Checks that the input columns are present in the expected order.
- Converts values to numeric data and rejects missing, non-finite, or malformed input.
- Applies a previously fitted scaler.
- Runs a forward pass through a one-hidden-layer network using ReLU and sigmoid.
- Returns a predicted label (Benign or Malignant) and the model's malignant-class score.

The score is a model output, not a clinically calibrated probability.

## Model flow

```text
CSV upload
   ↓
Validate 30 feature columns and numeric values
   ↓
Apply saved feature scaler
   ↓
Dense layer → ReLU
   ↓
Output layer → Sigmoid
   ↓
Threshold at 0.5
   ↓
Benign / Malignant prediction + score
```

## Expected input

The CSV must contain exactly these 30 columns, in this order:

```text
radius_mean, texture_mean, perimeter_mean, area_mean,
smoothness_mean, compactness_mean, concavity_mean,
concave_points_mean, symmetry_mean, fractal_dimension_mean,
radius_se, texture_se, perimeter_se, area_se,
smoothness_se, compactness_se, concavity_se,
concave_points_se, symmetry_se, fractal_dimension_se,
radius_worst, texture_worst, perimeter_worst, area_worst,
smoothness_worst, compactness_worst, concavity_worst,
concave_points_worst, symmetry_worst, fractal_dimension_worst
```

Each row represents one sample. Do not include the diagnosis/target column in the prediction CSV.

## Required model artifacts

The application loads these files relative to the project working directory:

- `model/weights.npz` containing `w1`, `b1`, `w2`, and `b2`.
- `model/scaler.pkl` containing the fitted feature scaler.

These trained artifacts are required to run inference. They must be produced by the matching training workflow and must not be replaced with arbitrary weights or a scaler fitted on prediction data. Do not upload sensitive data or untrusted pickle files.

## Run locally

1. Clone the repository and enter its directory.
2. Create and activate a Python virtual environment.
3. Install dependencies:

```bash
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

4. Ensure the two required artifacts are available under `model/`.
5. Launch the interface:

```bash
python app.py
```

Gradio prints the local address in the terminal.

## Dependencies

Python, NumPy, Pandas, scikit-learn, Gradio, Matplotlib, and Joblib.

## Current limitations

- The application only accepts the 30 WDBC input features in the exact expected order.
- The decision threshold is fixed at 0.5.
- The inference script does not calculate evaluation metrics; training and held-out evaluation must be documented separately to support performance claims.
- The app currently catches broad exceptions and displays the error message in the UI; production deployment should use controlled error messages and logging.
- The model's output should not be interpreted as a medical diagnosis or calibrated clinical risk.

## Reproducibility

For a complete reproducible project, include the training script, fixed train/validation/test split procedure, saved scaler and weights (or documented artifact-generation steps), random seeds, and held-out evaluation report. Report metrics only when they can be regenerated from that workflow.
