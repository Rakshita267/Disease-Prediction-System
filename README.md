# Disease Prediction System – Healthcare Analytics (Educational Demo)

A Flask + Python + scikit-learn mini project demonstrating a supervised machine-learning workflow:
data loading, preprocessing, model comparison, evaluation, and a simple prediction interface.

## Important health and dataset notice
The included `dataset/disease_dataset.csv` is **synthetic demonstration data generated for this project**. Its labels are illustrative symptom-pattern categories, not verified diseases or clinical diagnoses. Model accuracy/confidence is only a measure of fit to this artificial dataset. Do not use this application to diagnose, triage, treat, or make healthcare decisions. It does not replace a qualified healthcare professional.

## Features
- Patient-feature form with age, gender, selected symptoms, and sample health measurements.
- Compares Random Forest, Decision Tree, Logistic Regression, and Naive Bayes.
- Selects the best-performing model on a held-out test split.
- Reports accuracy and classification metrics.
- Saves a confusion-matrix image.
- Flask pages for home, prediction results, and dataset analytics.

## Project structure
```
Disease-Prediction-System/
├── app.py
├── train_model.py
├── preprocess.py
├── predict.py
├── requirements.txt
├── dataset/
│   └── disease_dataset.csv
├── models/                 # generated after training
├── notebooks/              # place your analysis notebook here
├── static/
│   └── css/style.css
└── templates/
    ├── index.html
    ├── result.html
    └── analytics.html
```

## Run on Windows PowerShell
1. Install Python 3.10 or newer.
2. Open this folder in VS Code.
3. Create and activate a virtual environment:
   ```powershell
   py -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
   If PowerShell blocks activation, use Command Prompt and run `venv\Scripts\activate.bat`.
4. Install packages:
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
5. Train and evaluate the models:
   ```powershell
   python train_model.py
   ```
6. Start the website:
   ```powershell
   python app.py
   ```
7. Open `http://127.0.0.1:5000` in your browser.

## Before an academic submission
Replace the synthetic data with a properly licensed, documented, ethically sourced dataset. Check the dataset's provenance, permissions, feature definitions, missing-value handling, class balance, and limitations. Do not collect identifiable patient information without appropriate institutional approval, consent, and safeguards. Evaluate on representative held-out data and discuss bias and clinical limitations.
