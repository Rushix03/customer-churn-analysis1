# Customer Churn Analysis | Python, Pandas, Scikit-learn

A portfolio project demonstrating customer churn exploration and a baseline logistic-regression classification workflow.

> **Dataset notice:** This repository uses a reproducible, synthetic telecom-style demo dataset containing 7,043 generated customer records. It is not a real company's customer data, and results must not be represented as real business findings.

## Project objectives
- Inspect and clean customer-level data.
- Explore churn patterns across contract, tenure, services, and payment methods.
- Build a logistic regression baseline using a preprocessing pipeline.
- Evaluate the model with accuracy, precision, recall, F1-score, and a confusion matrix.
- Save charts and model evaluation outputs for review.

## Repository structure
```text
customer-churn-analysis/
├── data/
│   └── telecom_customer_churn_7043.csv
├── notebooks/
│   └── customer_churn_analysis.ipynb
├── src/
│   └── analyze_churn.py
├── outputs/                 # generated charts and reports
├── README.md
├── requirements.txt
└── .gitignore
```

## Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/analyze_churn.py
```

To open the notebook:
```bash
jupyter notebook notebooks/customer_churn_analysis.ipynb
```

## Evaluation
The script uses a stratified train/test split and reports multiple classification metrics. Accuracy is calculated when the script runs; it is not guaranteed to be 80%. Compare recall and precision for the churn class as well as accuracy, because class balance can make accuracy misleading.

## Suggested dashboard / portfolio screenshots
1. Churn distribution.
2. Churn rate by contract type.
3. Churn rate by tenure group.
4. Confusion matrix and classification report.
5. Model feature coefficients (with interpretation cautions).

## Responsible interpretation
Associations in this synthetic dataset do not establish causation. Do not claim that a feature causes churn. The generated dataset is suitable for demonstrating workflow and code, not for operational business decisions.
