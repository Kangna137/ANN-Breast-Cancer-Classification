# Breast Cancer Classification Using an ANN

A binary classification project that predicts whether a breast tumour is **Benign** or **Malignant** using a small Artificial Neural Network (ANN) implemented from scratch with NumPy.

The project covers the full workflow: data preparation, feature scaling, forward propagation, binary cross-entropy, backpropagation, gradient descent, evaluation, and a Gradio prediction interface.

> **Educational use only:** This project is not a medical device and must not be used for diagnosis, screening, treatment, or clinical decision-making. Predictions and probability scores are experimental model outputs, not medical assessments.

## Project highlights

- ANN implemented from scratch with **NumPy** (not a pre-built neural-network framework).
- **30 input features → 8 hidden neurons → 1 output neuron**.
- ReLU hidden activation and sigmoid output activation.
- Binary cross-entropy loss and batch gradient descent.
- Stratified 80/20 train-test split.
- StandardScaler fitted on training data only.
- Interactive CSV prediction interface built with Gradio.

## Dataset

**Breast Cancer Wisconsin (Diagnostic) (WDBC)**

- 569 samples
- 30 numerical input features
- 2 target classes: Benign (B) and Malignant (M)
- The sample ID is removed before training.

The original dataset files are included as `wdbc.data` and `wdbc.names`.

## Model architecture and training

| Setting | Value |
|---|---|
| Input features | 30 |
| Hidden layer | 8 neurons |
| Output layer | 1 neuron |
| Hidden activation | ReLU |
| Output activation | Sigmoid |
| Loss | Binary Cross-Entropy |
| Optimizer | Gradient Descent |
| Epochs | 1,000 |
| Learning rate | 0.01 |

The network's weights and biases are stored in `model/weights.npz`. The fitted feature scaler is stored in `model/scaler.pkl`.

## Test-set results

The executed notebook reports **97.37% accuracy** on the held-out test set of 114 samples.

Confusion matrix (rows = actual class, columns = predicted class; order: Benign, Malignant):

|  | Predicted Benign | Predicted Malignant |
|---|---:|---:|
| Actual Benign | 71 | 1 |
| Actual Malignant | 2 | 40 |

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Benign | 0.97 | 0.99 | 0.98 |
| Malignant | 0.98 | 0.95 | 0.96 |

These are results from one train-test split, not a guarantee of performance on new data.

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/Kangna137/ANN-Breast-Cancer-Classification.git
cd ANN-Breast-Cancer-Classification
```

### 2. Install dependencies

It is recommended to use a virtual environment.

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install the required packages:

```bash
pip install -r requirements.txt
```

### 3. Launch the Gradio app

```bash
python app.py
```

Open the local URL printed in the terminal.

## Using the prediction interface

1. Prepare a CSV file with exactly **30 numerical feature columns**.
2. Use the WDBC feature names and the same order used by the model: the 10 mean features, followed by the 10 standard-error features, followed by the 10 worst features.
3. Do not include the sample ID or diagnosis/target column.
4. Upload the CSV in the Gradio interface.
5. The app returns a predicted class and the model's malignant-class probability score.

The app rejects files with missing values, non-numeric values, invalid numeric values, or incorrect column names/order.

## Repository structure

```text
ANN-Breast-Cancer-Classification/
├── model/
│   ├── scaler.pkl
│   └── weights.npz
├── screenshots/
├── practical_nn.ipynb
├── app.py
├── requirements.txt
├── readme.md
├── wdbc.data
├── wdbc.names
└── .gitignore
```

## Technologies

- Python
- NumPy
- Pandas
- Scikit-learn (data splitting, scaling, and evaluation)
- Matplotlib
- Joblib
- Gradio
- Jupyter Notebook

## Future improvements

- Add a repeatable training script that exports the scaler and model parameters.
- Add automated tests for CSV validation and prediction behaviour.
- Evaluate the model with cross-validation and report variation across splits.

## Disclaimer

This project is for learning and demonstration purposes only. It is not intended for medical diagnosis or clinical decision-making.
