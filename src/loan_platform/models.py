"""Classification model builders for Logistic Regression, Random Forest, and XGBoost."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from loan_platform.preprocessing import build_preprocessor


@dataclass(frozen=True)
class ModelSpec:
    """Metadata and display configuration for a supported classification model."""

    key: str
    display_name: str


MODEL_SPECS: Dict[str, ModelSpec] = {
    "logistic_regression": ModelSpec(
        key="logistic_regression",
        display_name="Logistic Regression",
    ),
    "random_forest": ModelSpec(
        key="random_forest",
        display_name="Random Forest",
    ),
    "xgboost": ModelSpec(
        key="xgboost",
        display_name="XGBoost",
    ),
}


def build_classifier(model_key: str, random_state: int = 42):
    """Instantiate an estimator for the given model key."""
    if model_key == "logistic_regression":
        return LogisticRegression(max_iter=1000, random_state=random_state)
    if model_key == "random_forest":
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=3,
            random_state=random_state,
            n_jobs=-1,
        )
    if model_key == "xgboost":
        return XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
        )
    raise ValueError(f"Unsupported model key: {model_key!r}")


def build_model_pipeline(model_key: str, random_state: int = 42) -> Pipeline:
    """Build an end-to-end preprocessing + classification pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", build_classifier(model_key, random_state=random_state)),
        ]
    )


def build_all_pipelines(random_state: int = 42) -> Dict[str, Pipeline]:
    """Build end-to-end pipelines for all configured classification models."""
    return {
        key: build_model_pipeline(key, random_state=random_state)
        for key in MODEL_SPECS
    }
