# Diabetes Onset Prediction

A Flask web application that uses a soft-voting ensemble of logistic regression, random forest, and XGBoost classifiers to estimate diabetes risk from demographic and health measurements.

> **Medical disclaimer:** This project is for educational purposes only. Its predictions are not a diagnosis and must not replace professional medical advice, testing, or care.

## Requirements

- Python 3.10 or newer
- pip
- The dataset file `diabetes_prediction_dataset.csv` in the project root (included)

## Installation

Open a terminal in the project directory and create a virtual environment:

```powershell
python -m venv .venv
```

Activate it in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux, activate it with:

```bash
source .venv/bin/activate
```

Install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run the application

The app loads `preprocessor.pkl` and `voting_model.pkl` from the project directory. To create or refresh these artifacts, run the training script:

```bash
python train_model.py
```

Training also evaluates several models and writes `feature_importance.png`. When training completes, start the Flask app:

```bash
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser. Stop the development server with `Ctrl+C`.

If the model artifacts are already present, you can skip training and run `python app.py` directly.

## Input fields

The web form accepts:

- Gender and smoking history
- Age
- Hypertension and heart disease indicators
- BMI
- HbA1c level
- Blood glucose level

Inputs are validated by the application before being sent to the model. The displayed probability is the ensemble model's estimated probability for its positive class, not a clinically calibrated individual risk.

## Project files

| File | Purpose |
|---|---|
| `app.py` | Flask routes, input validation, and prediction |
| `train_model.py` | Preprocessing, model training/evaluation, and artifact generation |
| `diabetes_prediction_dataset.csv` | Dataset used by the training script |
| `preprocessor.pkl` | Fitted preprocessing pipeline used by the app |
| `voting_model.pkl` | Fitted soft-voting classifier used by the app |
| `feature_importance.png` | Feature-importance plot generated during training |
| `templates/index.html` | Prediction form and results page |
| `static/style.css` | Page styles |
| `requirements.txt` | Python package dependencies |

## Disclaimer

The model is an educational demonstration and may be inaccurate or inappropriate for an individual. A prediction cannot confirm or rule out diabetes. Consult a qualified healthcare professional for interpretation, diagnosis, or treatment.
