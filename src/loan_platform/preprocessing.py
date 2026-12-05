"""Data preprocessing utilities: missing-value imputation and categorical encoding."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from loan_platform.data import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES


def build_preprocessor() -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer for numeric and categorical features.

    Numeric columns undergo median imputation and standard scaling.
    Categorical columns undergo most-frequent imputation and one-hot encoding.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def summarize_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Return a summary table of missing value counts and percentages per feature."""
    cols = [col for col in FEATURE_COLUMNS if col in df.columns]
    missing_counts = df[cols].isna().sum()
    missing_pct = (missing_counts / max(len(df), 1) * 100.0).round(2)
    summary = pd.DataFrame(
        {
            "feature": cols,
            "missing_count": missing_counts.values,
            "missing_pct": missing_pct.values,
            "dtype": [str(df[col].dtype) for col in cols],
        }
    )
    return summary.sort_values(by="missing_count", ascending=False).reset_index(drop=True)
