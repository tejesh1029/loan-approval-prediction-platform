"""Unit and integration tests for the Loan Approval Prediction Platform."""

from __future__ import annotations

import numpy as np
import pandas as pd

from loan_platform.data import (
    FEATURE_COLUMNS,
    generate_synthetic_loan_data,
    prepare_features_and_target,
)
from loan_platform.predict import predict_loan_approval
from loan_platform.preprocessing import build_preprocessor, summarize_missing_values
from loan_platform.train import train_and_evaluate


def test_synthetic_data_has_expected_schema_and_missing_values():
    df = generate_synthetic_loan_data(n_samples=300, random_state=7)
    assert len(df) == 300
    for col in FEATURE_COLUMNS + ["Loan_Status"]:
        assert col in df.columns
    missing_summary = summarize_missing_values(df)
    assert missing_summary["missing_count"].sum() > 0


def test_preprocessor_handles_missing_values_and_encodes_categories():
    df = generate_synthetic_loan_data(n_samples=250, random_state=11)
    X, y = prepare_features_and_target(df)
    assert set(y.unique()).issubset({0, 1})

    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(X)
    assert transformed.shape[0] == len(X)
    assert not np.isnan(transformed).any()


def test_train_evaluate_and_predict_all_models(tmp_path):
    data_path = tmp_path / "loan_data.csv"
    artifacts_dir = tmp_path / "artifacts"

    summary = train_and_evaluate(
        data_path=data_path,
        artifacts_dir=artifacts_dir,
        test_size=0.2,
        random_state=42,
        generate_if_missing=True,
    )

    assert data_path.exists()
    assert (artifacts_dir / "best_model.joblib").exists()
    assert (artifacts_dir / "evaluation_summary.json").exists()
    assert len(summary["models"]) == 3

    model_keys = {m["model_key"] for m in summary["models"]}
    assert model_keys == {"logistic_regression", "random_forest", "xgboost"}
    for model_metrics in summary["models"]:
        assert 0.5 <= model_metrics["accuracy"] <= 1.0
        assert (artifacts_dir / f"{model_metrics['model_key']}.joblib").exists()

    # Verify prediction works even when some applicant fields are missing (None)
    sample_applicant = {
        "Gender": "Male",
        "Married": "Yes",
        "Dependents": None,
        "Education": "Graduate",
        "Self_Employed": "No",
        "ApplicantIncome": 6500,
        "CoapplicantIncome": 1800,
        "LoanAmount": None,
        "Loan_Amount_Term": 360.0,
        "Credit_History": 1.0,
        "Property_Area": "Semiurban",
    }

    for key in ["best", "logistic_regression", "random_forest", "xgboost"]:
        prediction = predict_loan_approval(
            sample_applicant,
            model_key=key,
            artifacts_dir=artifacts_dir,
        )
        assert prediction["loan_status"] in {"Y", "N"}
        assert 0.0 <= prediction["approval_probability"] <= 1.0
        assert abs(prediction["approval_probability"] + prediction["rejection_probability"] - 1.0) < 1e-2
