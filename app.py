"""Streamlit web application for the Loan Approval Prediction Platform."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from loan_platform.data import DEFAULT_DATA_PATH, load_dataset
from loan_platform.models import MODEL_SPECS
from loan_platform.predict import load_evaluation_summary, predict_loan_approval
from loan_platform.preprocessing import summarize_missing_values
from loan_platform.train import DEFAULT_ARTIFACTS_DIR, train_and_evaluate

st.set_page_config(
    page_title="Loan Approval Prediction Platform",
    page_icon="🏦",
    layout="wide",
)


@st.cache_resource
def ensure_artifacts_ready() -> dict:
    """Train models automatically if saved artifacts are missing."""
    summary_path = DEFAULT_ARTIFACTS_DIR / "evaluation_summary.json"
    if not summary_path.exists():
        return train_and_evaluate(
            data_path=DEFAULT_DATA_PATH,
            artifacts_dir=DEFAULT_ARTIFACTS_DIR,
        )
    return load_evaluation_summary(DEFAULT_ARTIFACTS_DIR)


def render_prediction_tab(summary: dict) -> None:
    """Interactive form for single-applicant loan approval prediction."""
    st.subheader("Applicant Underwriting Assessment")
    st.caption(
        "Enter applicant demographic and financial attributes to estimate approval "
        "probability using the trained preprocessing and classification pipeline."
    )

    model_options = {"best": f"Best Model ({summary['best_model_name']})"}
    for key, spec in MODEL_SPECS.items():
        model_options[key] = spec.display_name

    selected_model = st.selectbox(
        "Classification Model",
        options=list(model_options.keys()),
        format_func=lambda k: model_options[k],
    )

    with st.form("loan_application_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**Demographic Profile**")
            gender = st.selectbox("Gender", ["Male", "Female"])
            married = st.selectbox("Married", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
            education = st.selectbox("Education", ["Graduate", "Not Graduate"])

        with col2:
            st.markdown("**Employment & Property**")
            self_employed = st.selectbox("Self Employed", ["No", "Yes"])
            property_area = st.selectbox("Property Area", ["Semiurban", "Urban", "Rural"])
            credit_history = st.selectbox(
                "Credit History",
                options=[1.0, 0.0],
                format_func=lambda v: "1.0 — Meets Credit Guidelines" if v == 1.0 else "0.0 — Adverse / Unmet",
            )

        with col3:
            st.markdown("**Financial Details**")
            applicant_income = st.number_input(
                "Applicant Monthly Income ($)", min_value=500, max_value=100000, value=5400, step=250
            )
            coapplicant_income = st.number_input(
                "Co-applicant Monthly Income ($)", min_value=0, max_value=100000, value=1600, step=250
            )
            loan_amount = st.number_input(
                "Requested Loan Amount ($ thousands)", min_value=10, max_value=1000, value=140, step=5
            )
            loan_term = st.selectbox(
                "Loan Term (Months)", options=[360.0, 240.0, 180.0, 120.0, 480.0], index=0
            )

        submitted = st.form_submit_button("Predict Loan Approval", type="primary", use_container_width=True)

    if submitted:
        applicant = {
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
        }
        result = predict_loan_approval(applicant, model_key=selected_model)

        res_col1, res_col2, res_col3 = st.columns(3)
        if result["approved"]:
            res_col1.success(f"Decision: **{result['decision']}** (`Loan_Status = Y`)")
        else:
            res_col1.error(f"Decision: **{result['decision']}** (`Loan_Status = N`)")

        res_col2.metric("Approval Probability", f"{result['approval_probability']:.1%}")
        total_income = applicant_income + coapplicant_income
        monthly_installment = (loan_amount * 1000.0) / loan_term
        res_col3.metric(
            "Est. Monthly Payment / Total Income",
            f"{(monthly_installment / max(total_income, 1.0)):.1%}",
        )


def render_evaluation_tab(summary: dict) -> None:
    """Display train-test split model comparison, confusion matrices, and feature importances."""
    st.subheader("Model Evaluation (Train-Test Split & Accuracy Score)")

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric("Dataset Rows", summary["dataset_rows"])
    kpi2.metric("Train / Test Split", f"{summary['train_rows']} / {summary['test_rows']}")
    kpi3.metric("Top Model", summary["best_model_name"])
    kpi4.metric("Best Test Accuracy", f"{summary['best_accuracy']:.2%}")

    metrics_df = pd.DataFrame(
        [
            {
                "Model": m["model_name"],
                "Accuracy": m["accuracy"],
                "Precision": m["precision"],
                "Recall": m["recall"],
                "F1 Score": m["f1_score"],
                "ROC-AUC": m["roc_auc"],
            }
            for m in summary["models"]
        ]
    )
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    chart_col, cm_col = st.columns(2)
    with chart_col:
        st.markdown("**Test Accuracy Comparison**")
        fig, ax = plt.subplots(figsize=(6, 3.6))
        colors = ["#1f77b4", "#2ca02c", "#ff7f0e"]
        bars = ax.bar(metrics_df["Model"], metrics_df["Accuracy"], color=colors[: len(metrics_df)])
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Accuracy Score")
        for bar, val in zip(bars, metrics_df["Accuracy"]):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.02, f"{val:.3f}", ha="center", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with cm_col:
        chosen_name = st.selectbox(
            "Inspect Confusion Matrix & Top Features",
            options=[m["model_name"] for m in summary["models"]],
        )
        chosen = next(m for m in summary["models"] if m["model_name"] == chosen_name)
        cm = pd.DataFrame(
            chosen["confusion_matrix"],
            index=["Actual Rejected (N)", "Actual Approved (Y)"],
            columns=["Pred Rejected (N)", "Pred Approved (Y)"],
        )
        st.markdown("**Confusion Matrix**")
        st.dataframe(cm, use_container_width=True)

    st.markdown(f"**Top Predictive Features — {chosen_name}**")
    feat_df = pd.DataFrame(chosen["top_features"])
    if not feat_df.empty:
        fig_feat, ax_feat = plt.subplots(figsize=(8, 4))
        ordered = feat_df.iloc[::-1]
        ax_feat.barh(ordered["feature"], ordered["importance"], color="#3b82f6")
        ax_feat.set_xlabel("Normalized Importance / Coefficient Weight")
        plt.tight_layout()
        st.pyplot(fig_feat)
        plt.close(fig_feat)


def render_data_tab() -> None:
    """Display dataset preview and missing-value statistics before preprocessing."""
    st.subheader("Dataset Overview & Preprocessing Summary")
    df = load_dataset(DEFAULT_DATA_PATH)
    st.write(
        f"Loaded **{len(df):,}** loan applications across **{df.shape[1]}** columns. "
        "Numeric features are imputed with median values and scaled; categorical features are "
        "imputed with the most frequent category and one-hot encoded."
    )

    col_left, col_right = st.columns([1, 1.4])
    with col_left:
        st.markdown("**Missing Values Before Imputation**")
        st.dataframe(summarize_missing_values(df), use_container_width=True, hide_index=True)

    with col_right:
        st.markdown("**Sample Loan Applications**")
        st.dataframe(df.head(15), use_container_width=True, hide_index=True)


def main() -> None:
    st.title("🏦 Loan Approval Prediction Platform")
    st.write(
        "End-to-end machine learning workflow comparing **Logistic Regression**, "
        "**Random Forest**, and **XGBoost** on applicant financial and demographic data."
    )

    with st.sidebar:
        st.header("Pipeline Controls")
        st.write(
            "Models are trained using a stratified 80/20 train-test split with a "
            "leak-free preprocessing `ColumnTransformer`."
        )
        if st.button("Retrain All Models", use_container_width=True):
            st.cache_resource.clear()
            train_and_evaluate(
                data_path=DEFAULT_DATA_PATH,
                artifacts_dir=DEFAULT_ARTIFACTS_DIR,
            )
            st.success("Retrained all models successfully.")
            st.rerun()

    summary = ensure_artifacts_ready()

    tab1, tab2, tab3 = st.tabs(
        ["Predict Loan Approval", "Model Comparison & Evaluation", "Dataset & Preprocessing"]
    )
    with tab1:
        render_prediction_tab(summary)
    with tab2:
        render_evaluation_tab(summary)
    with tab3:
        render_data_tab()


if __name__ == "__main__":
    main()
