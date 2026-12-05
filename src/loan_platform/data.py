"""Dataset loading, validation, and deterministic synthetic loan dataset generation."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

CATEGORICAL_FEATURES = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "Property_Area",
]

NUMERIC_FEATURES = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History",
]

FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES
TARGET_COLUMN = "Loan_Status"
ID_COLUMN = "Loan_ID"
REQUIRED_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]

DEFAULT_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "loan_data.csv"


def generate_synthetic_loan_data(
    n_samples: int = 1200,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate a realistic loan application dataset with missing values.

    The generated dataset mirrors standard retail banking loan underwriting fields
    and includes realistic missingness in demographic and financial attributes so
    downstream imputation pipelines are exercised.
    """
    rng = np.random.default_rng(random_state)

    loan_ids = [f"LP{100001 + i}" for i in range(n_samples)]
    gender = rng.choice(["Male", "Female"], size=n_samples, p=[0.81, 0.19])
    married = rng.choice(["Yes", "No"], size=n_samples, p=[0.65, 0.35])
    dependents = rng.choice(["0", "1", "2", "3+"], size=n_samples, p=[0.57, 0.17, 0.17, 0.09])
    education = rng.choice(["Graduate", "Not Graduate"], size=n_samples, p=[0.78, 0.22])
    self_employed = rng.choice(["No", "Yes"], size=n_samples, p=[0.86, 0.14])
    property_area = rng.choice(["Semiurban", "Urban", "Rural"], size=n_samples, p=[0.38, 0.33, 0.29])

    # Log-normal income distribution typical of retail loan applicants
    applicant_income = np.round(rng.lognormal(mean=8.45, sigma=0.52, size=n_samples)).astype(int)
    applicant_income = np.clip(applicant_income, 1200, 35000)

    has_coapplicant = rng.random(n_samples) < 0.56
    coapplicant_raw = np.round(rng.lognormal(mean=7.65, sigma=0.55, size=n_samples))
    coapplicant_income = np.where(has_coapplicant, np.clip(coapplicant_raw, 400, 15000), 0.0)

    total_income = applicant_income + coapplicant_income
    loan_term = rng.choice(
        [360.0, 180.0, 480.0, 300.0, 240.0, 120.0],
        size=n_samples,
        p=[0.82, 0.08, 0.03, 0.03, 0.02, 0.02],
    )

    # LoanAmount in thousands correlated with total income + noise
    income_factor = (total_income / 1000.0) * rng.uniform(16.0, 32.0, size=n_samples)
    loan_amount = np.round(np.clip(income_factor + rng.normal(0, 22, size=n_samples), 25, 650), 1)

    credit_history = rng.choice([1.0, 0.0], size=n_samples, p=[0.84, 0.16])

    # Underwriting latent log-odds combining credit history, DTI burden, income, and area
    monthly_installment_proxy = (loan_amount * 1000.0) / np.maximum(loan_term, 60.0)
    dti_ratio = monthly_installment_proxy / np.maximum(total_income, 1.0)

    logits = (
        -2.10
        + 3.25 * (credit_history == 1.0)
        - 3.40 * dti_ratio
        + 0.45 * (education == "Graduate")
        + 0.40 * (married == "Yes")
        + 0.50 * (property_area == "Semiurban")
        + 0.15 * (property_area == "Urban")
        + 0.35 * np.log1p(total_income / 5000.0)
        - 0.25 * (self_employed == "Yes")
        + rng.normal(0, 0.55, size=n_samples)
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
    approved = rng.random(n_samples) < probs
    loan_status = np.where(approved, "Y", "N")

    df = pd.DataFrame(
        {
            ID_COLUMN: loan_ids,
            "Gender": gender,
            "Married": married,
            "Dependents": dependents,
            "Education": education,
            "Self_Employed": self_employed,
            "ApplicantIncome": applicant_income,
            "CoapplicantIncome": coapplicant_income,
            "LoanAmount": loan_amount,
            "Loan_Amount_Term": loan_term,
            "Credit_History": credit_history,
            "Property_Area": property_area,
            TARGET_COLUMN: loan_status,
        }
    )

    # Inject realistic missingness matching real-world loan datasets
    missing_rates = {
        "Gender": 0.025,
        "Married": 0.010,
        "Dependents": 0.025,
        "Self_Employed": 0.050,
        "LoanAmount": 0.040,
        "Loan_Amount_Term": 0.025,
        "Credit_History": 0.080,
    }
    for col, rate in missing_rates.items():
        mask = rng.random(n_samples) < rate
        df.loc[mask, col] = np.nan

    return df


def save_dataset(df: pd.DataFrame, path: Path | str = DEFAULT_DATA_PATH) -> Path:
    """Persist a loan dataset DataFrame to CSV."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


def load_dataset(path: Path | str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load and validate a loan application dataset from CSV."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {csv_path}")
    df = pd.read_csv(csv_path)
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")
    return df


def prepare_features_and_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Split a validated loan DataFrame into feature matrix X and binary target y."""
    X = df[FEATURE_COLUMNS].copy()
    y_raw = df[TARGET_COLUMN].astype(str).str.strip().str.upper()
    valid_values = {"Y", "N", "1", "0"}
    invalid = set(y_raw.unique()) - valid_values
    if invalid:
        raise ValueError(f"Unexpected target values in {TARGET_COLUMN}: {sorted(invalid)}")
    y = y_raw.map({"Y": 1, "1": 1, "N": 0, "0": 0}).astype(int)
    return X, y
