# Bank Transaction Fraud Detection

## Project Overview

A machine learning project designed to identify potentially fraudulent bank transactions at the time of authorization using transaction behaviour, customer profiles, historical activity, and risk indicators.

The project focuses on imbalanced classification, business-oriented threshold optimization, financial risk identification, and model explainability.

**Project Status:** Model development completed; deployment in progress.

## Business Objective

Develop a fraud detection model that estimates the probability of a transaction being fraudulent and prioritizes suspicious transactions for further investigation.

The primary objectives are to:

- Identify potentially fraudulent transactions.
- Minimize unnecessary investigations of genuine transactions.
- Maximize the fraudulent transaction amount identified.
- Balance fraud detection performance with investigation workload.
- Provide interpretable predictions using SHAP.

## Dataset Overview

| Attribute | Description |
|---|---|
| Dataset type | Synthetic banking transaction data |
| Total transactions | 100,000 |
| Unique customers | 11,999 |
| Original features and columns | 20 |
| Genuine transactions | 99,032 |
| Fraudulent transactions | 968 |
| Fraud rate | 0.968% |
| Target variable | fraud_flag |
| Problem type | Binary classification |

## Project Workflow

1. Business problem understanding
2. Data quality and validation checks
3. Exploratory data analysis
4. Feature engineering
5. Stratified train-test splitting
6. Missing value treatment
7. Feature transformation and encoding
8. Model development and comparison
9. Hyperparameter optimization
10. Decision threshold optimization
11. Business-oriented model evaluation
12. SHAP explainability
13. Model serialization and version control

## Feature Engineering

| Feature | Business significance |
|---|---|
| Transaction hour | Identifies unusual transaction timing |
| Amount-to-average ratio | Measures deviation from typical spending behaviour |
| Amount-to-balance ratio | Measures transaction amount relative to available balance |
| Balance missing indicator | Preserves information about unavailable balance data |
| Distance missing indicator | Identifies unavailable location information |
| Zero balance flag | Identifies accounts with zero available balance |

## Data Preprocessing

- Custom missing value treatment using Scikit-learn transformers.
- Median imputation for selected numerical features.
- Unknown category treatment for missing categorical values.
- One-hot encoding for categorical variables.
- Log transformation and robust scaling for the Logistic Regression pipeline.
- Separate preprocessing pipeline for tree-based models.
- Pipeline-based preprocessing to reduce data leakage during cross-validation.

## Model Development

The following machine learning algorithms were explored:

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost
- LightGBM
- CatBoost

XGBoost was selected as the final model after evaluating predictive performance, financial fraud identification, and investigation workload.

### Validation Strategy

- Training dataset: 80,000 transactions
- Testing dataset: 20,000 transactions
- Stratified 80:20 train-test split
- Five-fold stratified cross-validation
- Optuna-based hyperparameter optimization
- Out-of-fold prediction-based threshold selection

## Final Model Performance

| Evaluation metric | Logistic Regression | XGBoost |
|---|---:|---:|
| ROC-AUC | 0.7605 | 0.7639 |
| Average Precision | 0.0765 | 0.0870 |
| Precision | 5.66% | 5.58% |
| Recall | 40.21% | 39.69% |
| F1-score | 0.0993 | 0.0979 |
| Brier Score | 0.0093 | 0.0092 |
| Log Loss | 0.0484 | 0.0479 |
| Fraud Amount Recall | 48.51% | 53.28% |

### Final XGBoost Configuration

- Decision threshold: 0.022985
- Fraud alerts generated: 1,379
- Investigation rate: approximately 6.90%
- Fraudulent transactions identified: 77
- Genuine transactions incorrectly flagged: 1,302

## Business Impact

| Business metric | Result |
|---|---:|
| Total fraudulent amount in test data | ₹12,11,794.09 |
| Fraudulent amount identified | ₹6,45,668.30 |
| Fraudulent amount missed | ₹5,66,125.79 |
| Fraud amount identification rate | 53.28% |
| Additional fraudulent amount identified over Logistic Regression | ₹57,858.43 |

XGBoost was selected because it identified approximately 9.84% more fraudulent transaction value than Logistic Regression while generating only two additional investigation alerts.

These results represent simulated fraud identification, not actual financial savings or recovered funds.

## Model Explainability

SHAP (SHapley Additive exPlanations) was used to understand the contribution of individual features to model predictions.

Key influential features included:

- New device flag
- Amount-to-average transaction ratio
- Failed transactions in the previous 24 hours
- New beneficiary flag
- International transaction indicator

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn, XGBoost |
| Hyperparameter optimization | Optuna |
| Explainability | SHAP |
| Visualization | Matplotlib, Seaborn |
| Model serialization | Joblib |
| Development environment | VS Code, Jupyter Notebook |
| Version control | Git, GitHub |

## Repository Structure

- `fraud_bank_trans.ipynb` — Machine learning development notebook
- `.gitignore` — Git tracking exclusion rules
- `README.md` — Project documentation

The dataset is maintained separately from the Git repository. The serialized model and deployment components will be added after independent verification.

## Project Limitations

- The model was developed using synthetic transaction data.
- Random stratified splitting does not simulate chronological production validation.
- The same held-out test set was used for final model comparison and selection.
- The selected investigation rate exceeds the initial 5% investigation capacity objective.
- Low precision creates a significant false-positive investigation workload.
- Real-world deployment requires additional validation, monitoring, security controls, and probability calibration assessment.
- Fraud alerts are intended for investigation rather than automatic transaction rejection.

## Future Enhancements

- Develop an interactive Streamlit application.
- Implement reusable preprocessing modules.
- Deploy the model to a cloud environment.
- Introduce automated testing and CI/CD.
- Implement experiment tracking and model versioning.
- Monitor data drift and model performance.
- Evaluate time-based validation and model retraining strategies.

## Version History

| Version | Description |
|---|---|
| v0.1.0 | Initial machine learning development milestone |

## Author

**Parth Jain**

Machine Learning | Data Science | Data Analytics