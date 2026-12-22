import streamlit as st
import pandas as pd
import joblib

from pathlib import Path


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Credit Loan Approval",
    page_icon="🏦",
    layout="wide"
)


# --------------------------------------------------
# 2. LOAD TRAINED MODEL
# --------------------------------------------------

MODEL_PATH = Path(__file__).resolve().parent / "random_forest_approval.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()


# --------------------------------------------------
# 3. PAGE TITLE
# --------------------------------------------------

st.title("🏦 Credit Loan Approval Prediction")

st.markdown("""
Enter the applicant's financial and credit information
to predict the loan decision using a trained Random Forest model.
""")

st.divider()


# --------------------------------------------------
# 4. APPLICANT INFORMATION
# --------------------------------------------------

st.subheader("👤 Applicant Information")

col1, col2, col3 = st.columns(3)

with col1:
    applicant_age = st.number_input(
        "Applicant Age",
        min_value=18,
        max_value=100,
        value=30
    )

with col2:
    employment_type = st.selectbox(
        "Employment Type",
        ["Salaried", "Self-employed", "Business"]
    )

with col3:
    banking_vintage_years = st.number_input(
        "Banking Vintage (Years)",
        min_value=0.0,
        max_value=100.0,
        value=5.0
    )


# --------------------------------------------------
# 5. INCOME AND FINANCIAL INFORMATION
# --------------------------------------------------

st.divider()

st.subheader("💰 Financial Information")

col1, col2, col3 = st.columns(3)

with col1:
    monthly_income_inr = st.number_input(
        "Monthly Income (₹)",
        min_value=0,
        value=50000,
        step=5000
    )

with col2:
    existing_monthly_emi_inr = st.number_input(
        "Existing Monthly EMI (₹)",
        min_value=0.0,
        value=10000.0,
        step=1000.0
    )

with col3:
    active_loans_count = st.number_input(
        "Active Loans Count",
        min_value=0,
        max_value=50,
        value=1
    )


# --------------------------------------------------
# 6. CREDIT INFORMATION
# --------------------------------------------------

st.divider()

st.subheader("📊 Credit Information")

col1, col2, col3 = st.columns(3)

with col1:
    cibil_score = st.number_input(
        "CIBIL Score",
        min_value=300,
        max_value=900,
        value=700
    )

with col2:
    credit_utilization_pct = st.number_input(
        "Credit Utilization (%)",
        min_value=0.0,
        max_value=100.0,
        value=30.0
    )

with col3:
    delinquencies_last_12m = st.number_input(
        "Delinquencies in Last 12 Months",
        min_value=0,
        max_value=50,
        value=0
    )

col1, col2 = st.columns(2)

with col1:
    inquiries_last_6m = st.number_input(
        "Credit Inquiries in Last 6 Months",
        min_value=0,
        value=1
    )


# --------------------------------------------------
# 7. LOAN INFORMATION
# --------------------------------------------------

st.divider()

st.subheader("📋 Loan Information")

col1, col2, col3 = st.columns(3)

with col1:
    loan_amount_inr = st.number_input(
        "Requested Loan Amount (₹)",
        min_value=0,
        value=200000,
        step=10000
    )

with col2:
    tenure_months = st.number_input(
        "Loan Tenure (Months)",
        min_value=1,
        max_value=360,
        value=24
    )

with col3:
    loan_purpose = st.selectbox(
        "Loan Purpose",
        [
            "Personal",
            "Education",
            "Medical",
            "Business",
            "Home",
            "Vehicle",
            "Other"
        ]
    )


# --------------------------------------------------
# 8. ADDITIONAL INFORMATION
# --------------------------------------------------

st.divider()

st.subheader("🔐 Additional Information")

collateral_flag = st.selectbox(
    "Collateral Available?",
    ["Yes", "No"]
)


# --------------------------------------------------
# 9. PREDICTION BUTTON
# --------------------------------------------------

st.divider()

if st.button(
    "🚀 Predict Loan Decision",
    use_container_width=True
):

    input_data = pd.DataFrame([{

        'applicant_age': applicant_age,

        'employment_type': employment_type,

        'monthly_income_inr': monthly_income_inr,

        'banking_vintage_years': banking_vintage_years,

        'active_loans_count': active_loans_count,

        'existing_monthly_emi_inr': existing_monthly_emi_inr,

        'credit_utilization_pct': credit_utilization_pct,

        'inquiries_last_6m': inquiries_last_6m,

        'delinquencies_last_12m': delinquencies_last_12m,

        'cibil_score': cibil_score,

        'loan_amount_inr': loan_amount_inr,

        'tenure_months': tenure_months,

        'loan_purpose': loan_purpose,

        'collateral_flag': collateral_flag

    }])


    # ----------------------------------------------
    # 10. MODEL PREDICTION
    # ----------------------------------------------

    prediction = model.predict(input_data)[0]

    probabilities = model.predict_proba(input_data)[0]

    classes = model.classes_


    # ----------------------------------------------
    # 11. DISPLAY PREDICTION
    # ----------------------------------------------

    st.subheader("🎯 Prediction Result")

    if prediction == "Auto-Approve":

        st.success("Loan Decision: AUTO-APPROVE")

    elif prediction == "Reject":

        st.error("Loan Decision: REJECT")

    else:

        st.warning("Loan Decision: MANUAL REVIEW")


    # ----------------------------------------------
    # 12. DISPLAY CLASS PROBABILITIES
    # ----------------------------------------------

    st.subheader("📈 Prediction Probabilities")

    probability_data = pd.DataFrame({

        "Decision": classes,

        "Probability (%)": probabilities * 100

    })

    st.dataframe(
        probability_data,
        use_container_width=True,
        hide_index=True
    )

    for label, probability in zip(classes, probabilities):

        st.write(f"**{label}: {probability:.2%}**")

        st.progress(float(probability))


    # ----------------------------------------------
    # 13. APPLICANT SUMMARY
    # ----------------------------------------------

    st.divider()

    st.subheader("Applicant Input Summary")

    st.dataframe(
        input_data,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "This is a machine-learning prediction based on "
        "synthetic rule-generated labels, not an actual "
        "financial institution's lending decision."
    )