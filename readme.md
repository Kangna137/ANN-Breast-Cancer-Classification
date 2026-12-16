# Breast Cancer Classification Using Artificial Neural Network (ANN)

## Overview

This project implements a binary classification model using an Artificial Neural Network (ANN) to classify breast cancer tumors as **Benign** or **Malignant**.

The neural network is implemented from scratch using NumPy. It demonstrates the fundamental concepts of deep learning, including forward propagation, activation functions, Binary Cross-Entropy loss, backpropagation, and gradient descent.

The project uses the Breast Cancer Wisconsin (Diagnostic) dataset.

## Project Objectives

- Build an ANN from scratch using NumPy.
- Understand forward and backward propagation.
- Implement activation and loss functions.
- Train the network using gradient descent.
- Evaluate model performance using classification metrics.
- Deploy an interactive prediction interface using Gradio.

## Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Gradio
- Joblib

## Dataset

**Breast Cancer Wisconsin (Diagnostic) Dataset**

- Total samples: 569
- Input features: 30 numerical features
- Target classes: Benign (B) and Malignant (M)

The dataset contains measurements computed from digitized images of breast mass samples.

## Neural Network Architecture

The project uses a feedforward neural network:

**30 Input Features → 8 Hidden Neurons → 1 Output Neuron**

- Hidden layer activation: ReLU
- Output activation: Sigmoid
- Loss function: Binary Cross-Entropy
- Optimization: Gradient Descent
- Training epochs: 1,000
- Learning rate: 0.01

## Model Evaluation

The model is evaluated using:

- Accuracy
- Confusion Matrix
- Precision
- Recall
- F1-score

The final test accuracy will be reported after verifying the notebook's executed results.

## Gradio Interface

The project includes an interactive Gradio application that allows users to:

- Upload a CSV file containing 30 numerical input features.
- Generate predictions using the trained ANN.
- View the predicted class.
- View the malignant probability.

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd ANN_PROJECT
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
python app.py
```

The application will provide a local Gradio interface in your browser.

## Project Structure

```text
ANN_PROJECT/
│
├── model/
│   ├── weights.npz
│   └── scaler.pkl
│
├── practical_nn.ipynb
├── app.py
├── requirements.txt
├── readme.md
├── wdbc.data
├── wdbc.names
└── .gitignore
```

## Disclaimer

This project is developed for educational and machine learning demonstration purposes only. It is not intended for medical diagnosis or clinical decision-making.
