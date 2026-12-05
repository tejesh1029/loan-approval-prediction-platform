"""Training and evaluation pipeline using train-test split and accuracy score."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from loan_platform.data import (
    DEFAULT_DATA_PATH,
    generate_synthetic_loan_data,
    load_dataset,
    prepare_features_and_target,
    save_dataset,
)
from loan_platform.models import MODEL_SPECS, build_all_pipelines

DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parents[2] / "artifacts"


def _extract_feature_importance(pipeline: Pipeline, top_n: int = 12) -> List[Dict[str, Any]]:
    """Extract top feature importances or absolute logistic coefficients."""
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    feature_names = list(preprocessor.get_feature_names_out())

    if hasattr(classifier, "feature_importances_"):
        raw_scores = np.asarray(classifier.feature_importances_, dtype=float)
    elif hasattr(classifier, "coef_"):
        raw_scores = np.abs(np.asarray(classifier.coef_, dtype=float).ravel())
    else:
        return []

    total = raw_scores.sum()
    normalized = raw_scores / total if total > 0 else raw_scores
    order = np.argsort(normalized)[::-1][:top_n]
    return [
        {"feature": feature_names[idx], "importance": round(float(normalized[idx]), 4)}
        for idx in order
    ]


def train_and_evaluate(
    data_path: Path | str = DEFAULT_DATA_PATH,
    artifacts_dir: Path | str = DEFAULT_ARTIFACTS_DIR,
    test_size: float = 0.2,
    random_state: int = 42,
    generate_if_missing: bool = True,
) -> Dict[str, Any]:
    """Train Logistic Regression, Random Forest, and XGBoost and evaluate on a test split."""
    csv_path = Path(data_path)
    if not csv_path.exists():
        if not generate_if_missing:
            raise FileNotFoundError(f"Dataset not found at {csv_path}")
        df = generate_synthetic_loan_data(random_state=random_state)
        save_dataset(df, csv_path)
    else:
        df = load_dataset(csv_path)

    X, y = prepare_features_and_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pipelines = build_all_pipelines(random_state=random_state)
    results: List[Dict[str, Any]] = []
    trained_pipelines: Dict[str, Pipeline] = {}

    for key, pipeline in pipelines.items():
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]

        metrics = {
            "model_key": key,
            "model_name": MODEL_SPECS[key].display_name,
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
            "top_features": _extract_feature_importance(pipeline),
        }
        results.append(metrics)
        trained_pipelines[key] = pipeline
        joblib.dump(pipeline, out_dir / f"{key}.joblib")

    results.sort(key=lambda item: (item["accuracy"], item["roc_auc"]), reverse=True)
    best_model = results[0]
    joblib.dump(trained_pipelines[best_model["model_key"]], out_dir / "best_model.joblib")

    summary: Dict[str, Any] = {
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "test_size": float(test_size),
        "approval_rate": round(float(y.mean()), 4),
        "best_model_key": best_model["model_key"],
        "best_model_name": best_model["model_name"],
        "best_accuracy": best_model["accuracy"],
        "models": results,
    }

    (out_dir / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    """CLI entrypoint to train models and print evaluation scores."""
    parser = argparse.ArgumentParser(description="Train loan approval classification models.")
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    summary = train_and_evaluate(
        data_path=args.data_path,
        artifacts_dir=args.artifacts_dir,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    print(
        f"Evaluated on {summary['test_rows']} test samples "
        f"(train={summary['train_rows']}, approval_rate={summary['approval_rate']:.1%}):"
    )
    for m in summary["models"]:
        print(
            f"  - {m['model_name']:20s} | Accuracy: {m['accuracy']:.4f} | "
            f"F1: {m['f1_score']:.4f} | ROC-AUC: {m['roc_auc']:.4f}"
        )
    print(f"Best model: {summary['best_model_name']} (Accuracy={summary['best_accuracy']:.4f})")


if __name__ == "__main__":
    main()
