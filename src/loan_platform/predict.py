"""Inference utilities for predicting loan approval using trained model artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping

import joblib
import pandas as pd

from loan_platform.data import FEATURE_COLUMNS
from loan_platform.models import MODEL_SPECS
from loan_platform.train import DEFAULT_ARTIFACTS_DIR


def load_evaluation_summary(artifacts_dir: Path | str = DEFAULT_ARTIFACTS_DIR) -> Dict[str, Any]:
    """Load saved evaluation summary JSON from disk."""
    summary_path = Path(artifacts_dir) / "evaluation_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(
            f"Evaluation summary not found at {summary_path}. Run training first."
        )
    return json.loads(summary_path.read_text(encoding="utf-8"))


def load_trained_model(
    model_key: str = "best",
    artifacts_dir: Path | str = DEFAULT_ARTIFACTS_DIR,
):
    """Load a persisted scikit-learn Pipeline artifact."""
    out_dir = Path(artifacts_dir)
    if model_key == "best":
        model_path = out_dir / "best_model.joblib"
    elif model_key in MODEL_SPECS:
        model_path = out_dir / f"{model_key}.joblib"
    else:
        raise ValueError(f"Unknown model key: {model_key!r}")

    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact not found at {model_path}. Run training first.")
    return joblib.load(model_path)


def predict_loan_approval(
    applicant: Mapping[str, Any],
    model_key: str = "best",
    artifacts_dir: Path | str = DEFAULT_ARTIFACTS_DIR,
) -> Dict[str, Any]:
    """Predict loan approval status and probability for a single applicant dictionary."""
    row = {col: applicant.get(col, None) for col in FEATURE_COLUMNS}
    input_df = pd.DataFrame([row], columns=FEATURE_COLUMNS)

    pipeline = load_trained_model(model_key=model_key, artifacts_dir=artifacts_dir)
    pred = int(pipeline.predict(input_df)[0])
    proba = pipeline.predict_proba(input_df)[0]

    rejection_prob = float(proba[0])
    approval_prob = float(proba[1])
    display_name = (
        "Best Model"
        if model_key == "best"
        else MODEL_SPECS[model_key].display_name
    )

    return {
        "approved": bool(pred == 1),
        "loan_status": "Y" if pred == 1 else "N",
        "decision": "Approved" if pred == 1 else "Rejected",
        "approval_probability": round(approval_prob, 4),
        "rejection_probability": round(rejection_prob, 4),
        "model_key": model_key,
        "model_name": display_name,
    }
