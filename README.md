# Bank Loan Approval Prediction 

## Overview
This project predicts historical bank loan approval (`Y` / `N`) from applicant attributes and groups applicants into clusters using unsupervised learning. It includes a clean Jupyter Notebook (`bank_loan.ipynb`) and an interactive Streamlit web app (`streamlit_app.py`).

## Dataset Source
- **Kaggle Loan Prediction Problem Dataset:** `https://www.kaggle.com/competitions/loan-prediction-problem-dataset/data`
- Local files: `train.csv` (614 labeled rows) and `test.csv` (367 unlabeled rows).

## Folder Structure
```text
ML Project/
├── bank_loan.ipynb
├── streamlit_app.py
├── requirements.txt
├── README.md
├── train.csv
├── test.csv
├── test_predictions.csv
└── loan_artifacts.pkl
```

## What Is Included
- **Exploratory Data Analysis (EDA):** Approval rates across features, skewness (`log1p`), and outliers in income and loan amount.
- **Leak-Free Preprocessing:** Train/validation split before fitting imputation (`median` / `most_frequent`), `log1p`, `OneHotEncoder`, and `StandardScaler`.
- **Classification Models & Evaluation:** Compares **Logistic Regression**, **Logistic Regression (Balanced)**, **Random Forest**, and **Decision Tree** against simple baselines using 5-fold stratified cross-validation and validation metrics (`Accuracy`, `Precision`, `Recall`, `F1-Score`, `Macro-F1`, `ROC-AUC`, `Balanced Accuracy`).
- **Imbalance, Error Analysis, Fairness & Limitations:** Examines class imbalance trade-offs, false positives/negatives, group fairness gaps, and practical limitations.
- **K-Means Clustering:** Segments applicants into `k = 5` clusters selected via the Elbow method.

## How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run all cells in `bank_loan.ipynb` to reproduce experiments and generate `loan_artifacts.pkl` and `test_predictions.csv`.
3. Launch the Streamlit app from inside the `ML Project` folder:
   ```bash
   streamlit run streamlit_app.py
   ```

## Dashboard Preview
![Bank Loan Approval Prediction Dashboard](screenshots/dashboard.png)
