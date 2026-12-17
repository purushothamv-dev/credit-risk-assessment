from pathlib import Path
import pandas as pd

TARGET = "defaulted"
NUMERIC_FEATURES = ["age","annual_income","employment_years","debt_to_income","credit_history_years","existing_loans","loan_amount","loan_term_months","interest_rate","savings_balance"]
CATEGORICAL_FEATURES = ["home_ownership","education","loan_purpose"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

def load_dataset(path):
    df = pd.read_csv(Path(path))
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing: raise ValueError(f"Missing columns: {sorted(missing)}")
    if df[TARGET].isna().any() or not set(df[TARGET].unique()).issubset({0,1}):
        raise ValueError("defaulted must contain only non-null 0/1 values")
    if df[TARGET].nunique() != 2: raise ValueError("Both target classes are required")
    return df
