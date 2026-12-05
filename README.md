# Loan Approval Prediction Platform

A machine learning platform built with **Python**, **Pandas**, **Scikit-learn**, **XGBoost**, and **Streamlit** to predict loan approval outcomes from applicant financial and demographic data.

## Key Capabilities

- **Data Preprocessing (`ColumnTransformer` + `Pipeline`)**:
  - Missing-value imputation (`SimpleImputer`: median for numerical features, most frequent for categorical features).
  - Categorical feature encoding (`OneHotEncoder` with unknown-category handling) and feature scaling (`StandardScaler`).
  - Zero data leakage: preprocessing is fit exclusively on the training split inside each model pipeline.
- **Classification Models**:
  - **Logistic Regression**
  - **Random Forest**
  - **XGBoost**
- **Evaluation**:
  - Stratified `train_test_split` (80% train / 20% test).
  - Evaluated with `accuracy_score`, precision, recall, F1 score, ROC-AUC, and confusion matrices.
- **Interactive Web Platform**:
  - Streamlit application (`app.py`) for real-time applicant underwriting predictions, model comparison charts, confusion matrices, feature importances, and dataset/missing-value exploration.

## Project Structure

```text
loan-approval-prediction-platform/
├── app.py                        # Streamlit web application
├── pyproject.toml                # Package & pytest configuration
├── requirements.txt              # Python dependencies
├── data/
│   └── loan_data.csv             # Loan application dataset (generated/bundled)
├── artifacts/                    # Saved .joblib pipelines & evaluation_summary.json
├── src/
│   └── loan_platform/
│       ├── data.py               # Dataset generation, loading, and validation
│       ├── preprocessing.py      # Missing-value imputation & categorical encoding
│       ├── models.py             # Logistic Regression, Random Forest, XGBoost builders
│       ├── train.py              # Train-test split training & accuracy evaluation CLI
│       └── predict.py            # Inference helpers for saved model artifacts
└── tests/
    └── test_pipeline.py          # Pytest suite for preprocessing, training, and inference
```

## Quickstart

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Train and evaluate models**:
   ```bash
   PYTHONPATH=src python3 -m loan_platform.train
   ```

3. **Launch the Streamlit platform**:
   ```bash
   streamlit run app.py
   ```

4. **Run tests**:
   ```bash
   pytest
   ```
