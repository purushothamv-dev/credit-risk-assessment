
Credit Risk Assessment Using Machine Learning

An end-to-end ML project estimating the probability of loan default from synthetic loan application data. It compares Logistic Regression and Random Forest using leakage-safe preprocessing and imbalanced-classification metrics.

> **Educational dataset:** All 3,500 records are synthetic. This project is not a credit decision product and must not be used to approve, reject, price, or rank real applicants.

## Features
- Stratified train/test split and reusable preprocessing pipelines.
- Median imputation, scaling, and one-hot encoding.
- Logistic Regression vs Random Forest model comparison.
- ROC-AUC, average precision, precision, recall, F1, and confusion matrix.
- Saved model and batch prediction command.
- Automated tests.

## Structure
```text
data/       synthetic training and sample scoring CSVs
src/        data validation, training, prediction
tests/      automated tests
models/     generated trained model
reports/    generated metrics and predictions
```

## Windows PowerShell setup
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.train
python -m src.predict --input data/sample_applications.csv --output reports/sample_predictions.csv
python -m pytest -q
```

## Features
Numeric: age, annual_income, employment_years, debt_to_income, credit_history_years, existing_loans, loan_amount, loan_term_months, interest_rate, savings_balance.

Categorical: home_ownership, education, loan_purpose.

Target: `defaulted` (1 = synthetic default, 0 = synthetic repaid).

## Outputs
Training creates `models/credit_risk_model.joblib`, `reports/model_comparison.csv`, and `reports/best_model_metrics.json`. Prediction appends `default_probability` and `predicted_default`.

## Responsible use
Synthetic metrics do not establish real-world performance. Real credit scoring requires lawful data use, independent validation, fairness and bias assessment, explainability, privacy/security controls, human oversight, and ongoing monitoring. Do not use this demonstration for real lending decisions.
