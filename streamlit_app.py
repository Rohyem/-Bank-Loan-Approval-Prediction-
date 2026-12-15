import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Bank Loan Approval Prediction 🏦",
    page_icon="🏦",
    layout="wide",
)

APP_DIR = Path(__file__).resolve().parent
ARTIFACTS_PATH = APP_DIR / "loan_artifacts.pkl"

st.markdown(
    """
    <style>
    .top-right-circle-result {
        position: fixed;
        top: 4.6rem;
        right: 4.25rem;
        z-index: 999;
        width: 196px;
        height: 196px;
        border-radius: 999px;
        background: radial-gradient(circle at center, #131C31 0%, #0B1120 100%);
        box-shadow: 0 16px 36px rgba(2, 6, 23, 0.65);
        display: flex;
        align-items: center;
        justify-content: center;
        animation: circlePopIn 0.25s ease-out;
    }

    .top-right-circle-result svg {
        width: 196px;
        height: 196px;
        overflow: visible;
    }

    .circle-inner-text {
        position: absolute;
        inset: 0;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        text-align: center;
        padding: 1rem;
        pointer-events: none;
    }

    .circle-status {
        font-size: 0.85rem;
        font-weight: 700;
        letter-spacing: 0.03em;
        text-transform: uppercase;
        margin-bottom: 0.18rem;
    }

    .circle-status.approved {
        color: #10B981;
    }

    .circle-status.rejected {
        color: #F43F5E;
    }

    .circle-pct {
        font-size: 2rem;
        font-weight: 800;
        color: #F8FAFC;
        line-height: 1.1;
    }

    .circle-cluster {
        margin-top: 0.3rem;
        font-size: 0.78rem;
        font-weight: 600;
        color: #94A3B8;
        background: rgba(59, 130, 246, 0.14);
        border: 1px solid rgba(59, 130, 246, 0.3);
        border-radius: 999px;
        padding: 0.1rem 0.6rem;
    }

    @keyframes circlePopIn {
        from {
            opacity: 0;
            transform: scale(0.9) translateY(-8px);
        }
        to {
            opacity: 1;
            transform: scale(1) translateY(0);
        }
    }

    @media (max-width: 768px) {
        .top-right-circle-result {
            position: relative;
            top: auto;
            right: auto;
            margin: 1rem auto 0.5rem auto;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts():
    with open(ARTIFACTS_PATH, "rb") as f:
        return pickle.load(f)


def preprocess_input(df_input: pd.DataFrame, art: dict) -> tuple[np.ndarray, np.ndarray]:
    """Apply train-fitted imputation, log transform, encoding, and scaling to a new applicant."""
    row = df_input.copy()
    row[art["num_cols"]] = row[art["num_cols"]].fillna(art["num_medians"])
    row[art["bin_cols"]] = row[art["bin_cols"]].fillna(art["bin_modes"])
    row[art["cat_cols"]] = row[art["cat_cols"]].fillna(art["cat_modes"])

    row_log = row.copy()
    row_log[art["log_cols"]] = np.log1p(row_log[art["log_cols"]])

    num_part = art["scaler"].transform(row_log[art["num_cols"] + art["bin_cols"]])
    cat_part = art["encoder"].transform(row[art["cat_cols"]])
    row_ready = np.hstack([num_part, cat_part])

    row_cluster = art["cluster_scaler"].transform(row_log[art["cluster_cols"]])
    return row_ready, row_cluster


if not ARTIFACTS_PATH.exists():
    st.error("Artifacts file `loan_artifacts.pkl` was not found.")
    st.info("Please run all cells in `bank_loan.ipynb` first to generate `loan_artifacts.pkl`.")
    st.stop()

art = load_artifacts()
results_df: pd.DataFrame = art["results_df"]
best_model_name: str = art["best_model_name"]
trained_models: dict = art["trained_models"]
cluster_summary: pd.DataFrame = art["cluster_summary"]
test_predictions_df: pd.DataFrame = art["test_predictions_df"]
cv_results_df: pd.DataFrame = art["cv_results_df"]

st.title("Bank Loan Approval Prediction 🏦")
st.caption(
    "Results are loaded from notebook experiments in loan_artifacts.pkl. "
    "The model reflects historical loan approval decisions and is intended for study and decision support."
)

selected_row = results_df.loc[results_df["Model"] == best_model_name].iloc[0]
selected_cv = cv_results_df.loc[cv_results_df["Model"] == best_model_name].iloc[0]

with st.sidebar:
    st.header("Experiment Summary")
    st.metric("Selected Model", best_model_name)
    st.metric("5-Fold CV Accuracy", f"{selected_cv['CV_accuracy']:.2%}")
    st.metric("Validation Accuracy", f"{selected_row['Accuracy']:.2%}")
    st.metric("Validation ROC-AUC", f"{selected_row['ROC_AUC']:.3f}")
    st.divider()
    st.markdown(
        f"**Dataset Sizes:**\n"
        f"- Train split: {art['train_size']} rows\n"
        f"- Validation split: {art['val_size']} rows\n"
        f"- Unlabeled `test.csv`: {art['test_size']} rows"
    )

tab_predict, tab_compare, tab_insights, tab_test = st.tabs(
    [
        "Loan Prediction",
        "Model Comparison",
        "Insights (Imbalance, Errors & Fairness)",
        "Test Predictions & Clustering",
    ]
)

with tab_predict:
    st.subheader("Predict Loan Approval for a New Applicant")

    model_names = list(trained_models.keys())
    default_idx = model_names.index(best_model_name) if best_model_name in model_names else 0
    selected_model_name = st.selectbox("Select classification model", model_names, index=default_idx)

    with st.form("loan_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            gender = st.selectbox("Gender", ["Male", "Female"])
            married = st.selectbox("Married", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
            education = st.selectbox("Education", ["Graduate", "Not Graduate"])
        with col2:
            self_employed = st.selectbox("Self employed", ["No", "Yes"])
            property_area = st.selectbox("Property area", ["Semiurban", "Urban", "Rural"])
            credit_history = st.selectbox(
                "Credit history",
                options=[1.0, 0.0],
                format_func=lambda x: "1.0 (Good credit history)" if x == 1.0 else "0.0 (Poor/no history)",
            )
            loan_term = st.number_input("Loan amount term (months)", min_value=12.0, max_value=480.0, value=360.0, step=12.0)
        with col3:
            applicant_income = st.number_input("Applicant monthly income", min_value=0.0, max_value=100000.0, value=5000.0, step=250.0)
            coapplicant_income = st.number_input("Coapplicant monthly income", min_value=0.0, max_value=100000.0, value=1500.0, step=250.0)
            loan_amount = st.number_input("Loan amount (thousands)", min_value=1.0, max_value=1000.0, value=140.0, step=5.0)

        submitted = st.form_submit_button("Predict loan status", type="primary", icon=":material/analytics:")

    if submitted:
        input_df = pd.DataFrame(
            [
                {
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
            ]
        )

        row_ready, row_cluster = preprocess_input(input_df, art)
        model = trained_models[selected_model_name]
        pred = int(model.predict(row_ready)[0])
        prob_approved = float(model.predict_proba(row_ready)[0][1])
        clamped_prob = min(max(prob_approved, 0.0), 1.0)
        cluster_id = int(art["kmeans"].predict(row_cluster)[0])

        status_class = "approved" if pred == 1 else "rejected"
        status_text = "✓ Approved (Y)" if pred == 1 else "✕ Rejected (N)"
        ring_color = "#10B981" if pred == 1 else "#F43F5E"
        ring_glow = "rgba(16, 185, 129, 0.5)" if pred == 1 else "rgba(244, 63, 94, 0.5)"

        circumference = 2 * 3.14159265 * 78
        dash_offset = circumference * (1.0 - clamped_prob)

        st.markdown(
            f"""
            <div class="top-right-circle-result" role="status" aria-live="polite">
                <svg viewBox="0 0 196 196">
                    <circle
                        cx="98" cy="98" r="78"
                        fill="none"
                        stroke="#1E293B"
                        stroke-width="13"
                    />
                    <circle
                        cx="98" cy="98" r="78"
                        fill="none"
                        stroke="{ring_color}"
                        stroke-width="13"
                        stroke-linecap="round"
                        stroke-dasharray="{circumference:.2f}"
                        stroke-dashoffset="{dash_offset:.2f}"
                        transform="rotate(-90 98 98)"
                        style="filter: drop-shadow(0 0 8px {ring_glow});"
                    />
                </svg>
                <div class="circle-inner-text">
                    <span class="circle-status {status_class}">{status_text}</span>
                    <span class="circle-pct">{clamped_prob:.1%}</span>
                    <span class="circle-cluster">Cluster {cluster_id}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with tab_compare:
    st.subheader("Validation Split (123 rows)")
    st.dataframe(
        results_df.style.format(
            {
                "Accuracy": "{:.4f}",
                "Precision": "{:.4f}",
                "Recall": "{:.4f}",
                "F1_Score": "{:.4f}",
                "Macro_F1": "{:.4f}",
                "ROC_AUC": "{:.4f}",
            }
        ),
        width="stretch",
    )
    st.bar_chart(
        results_df.set_index("Model")[["Accuracy", "Macro_F1", "ROC_AUC"]],
        width="stretch",
    )

    st.subheader("5-Fold Cross-Validation on Training Split, with Baselines")
    cv_cols = ["Model"] + [c for c in cv_results_df.columns if c.startswith("CV_")]
    st.dataframe(cv_results_df[cv_cols].round(4), width="stretch")

with tab_insights:
    st.subheader("Permutation Importance (Selected Model, Validation Split)")
    importance_view = art["feature_importance_df"].set_index("Feature")[
        ["Accuracy_Drop", "Balanced_Accuracy_Drop"]
    ]
    st.bar_chart(importance_view, width="stretch")

    st.subheader("Class Imbalance: Default vs. Balanced Logistic Regression")
    st.dataframe(art["imbalance_df"].round(3), width="stretch")

    st.subheader("Error Breakdown by Credit_History (Out-of-Fold, 614 rows)")
    st.dataframe(art["error_by_credit"], width="stretch")

    st.subheader("Fairness Gaps Between Groups (Out-of-Fold Predictions)")
    st.dataframe(art["fairness_gaps_df"].round(3), width="stretch")
    with st.expander("Per-group fairness details"):
        st.dataframe(art["fairness_df"].round(3), width="stretch")

with tab_test:
    st.subheader("Predictions on Unlabeled test.csv (Selected Model)")
    counts = test_predictions_df["Predicted_Loan_Status"].value_counts()
    m1, m2 = st.columns(2)
    m1.metric("Predicted Approved (Y)", int(counts.get("Y", 0)))
    m2.metric("Predicted Rejected (N)", int(counts.get("N", 0)))
    st.dataframe(test_predictions_df, width="stretch")

    st.divider()
    st.subheader("K-Means Applicant Segments (Train Split, k = 5)")
    st.dataframe(cluster_summary, width="stretch")
    st.line_chart(art["k_scores_df"].set_index("k")["Inertia"], width="stretch")
