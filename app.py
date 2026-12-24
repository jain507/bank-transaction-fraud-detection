import streamlit as st
import pandas as pd
import numpy as np
import joblib

from datetime import datetime, date, time
from pathlib import Path
from customer_lookup import get_customer_profile


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Bank Fraud Detection",
    page_icon="🏦",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent


# =====================================================
# 2. LOAD AND CACHE CUSTOMER DATA
# =====================================================

@st.cache_data
def load_customer_data():

    return pd.read_csv(
        BASE_DIR / "bank_transactions_100000.csv",
        parse_dates=["transaction_timestamp"]
    )


df = load_customer_data()


# =====================================================
# 3. LOAD AND CACHE TRAINED MODEL
# =====================================================

@st.cache_resource
def load_model():

    return joblib.load(
        BASE_DIR / "bank_fraud_detection_portable.pkl"
    )


artifact = load_model()

# Extract saved model components
pipeline = artifact["pipeline"]
threshold = artifact["threshold"]
input_features = artifact["input_features"]


# =====================================================
# 4. APPLICATION HEADER
# =====================================================

st.title("🏦 Bank Transaction Fraud Detection")

st.write(
    "Assess transaction fraud risk using Machine Learning."
)

st.caption(
    "Simulation application using historical and "
    "hypothetical customer data — not a live banking system."
)

st.caption(f"Active Model: {artifact['model_name']}")


# =====================================================
# 5. ASSESSMENT MODE
# =====================================================

mode = st.radio(
    "Select Assessment Mode",
    ["Existing Customer", "Guest Simulation"],
    horizontal=True
)

existing_customer = mode == "Existing Customer"


# =====================================================
# 6. CUSTOMER IDENTIFICATION
# =====================================================

if existing_customer:

    customer_id = st.selectbox(
        "Select Customer ID",
        options=sorted(df["customer_id"].unique()),
        index=None,
        placeholder="Search or select customer ID"
    )


# =====================================================
# 7. TRANSACTION TIMESTAMP
# =====================================================

col_date, col_time = st.columns(2)

with col_date:

    assessment_date = st.date_input(
        "Transaction Date",
        value=date(2025, 6, 16)
    )

with col_time:

    assessment_time = st.time_input(
        "Transaction Time",
        value=time(12, 0)
    )


# Combine date and time
assessment_timestamp = datetime.combine(
    assessment_date,
    assessment_time
)


# =====================================================
# 8. CUSTOMER PROFILE RETRIEVAL
# =====================================================

if existing_customer:

    if customer_id is None:

        st.info("Please select a customer ID.")
        st.stop()

    # Retrieve point-in-time historical customer profile
    customer_profile = get_customer_profile(
        df,
        customer_id,
        assessment_timestamp
    )

    if customer_profile is None:

        st.warning(
            "No historical records available before "
            "the selected transaction timestamp."
        )

        st.stop()

    st.success("Customer profile retrieved successfully.")

    st.caption(
        "Historical snapshot values are automatically "
        "populated and cannot be edited. The 24-hour "
        "features are not recalculated in real time."
    )

else:

    # Editable hypothetical guest profile
    customer_profile = {
        "customer_age": 35,
        "account_age_months": 60,
        "average_transaction_amount": 2000.0,
        "account_balance": 50000.0,
        "transactions_last_24h": 3,
        "amount_last_24h": 6000.0,
        "failed_transactions_24h": 0,
        "previous_confirmed_fraud_count": 0
    }

    st.info(
        "Guest Simulation: Review and edit the hypothetical "
        "customer information before assessment."
    )


# =====================================================
# 9. WIDGET STATE MANAGEMENT
# =====================================================

if existing_customer:

    profile_key = f"{customer_id}_{assessment_timestamp}"

else:

    profile_key = "guest"


# =====================================================
# 10. TRANSACTION INPUT FORM
# =====================================================

with st.form("transaction_form"):

    st.subheader("Transaction Details")

    col1, col2 = st.columns(2)

    with col1:

        transaction_amount = st.number_input(
            "Transaction Amount (₹)",
            min_value=1.0,
            value=5000.0
        )

        merchant_category = st.selectbox(
            "Merchant Category",
            ["Electronics", "Grocery", "Other", "Travel"]
        )

    with col2:

        channel = st.selectbox(
            "Transaction Channel",
            ["UPI", "ATM", "POS", "ONLINE"]
        )

        distance_from_home_km = st.number_input(
            "Distance from Home (km)",
            min_value=0.0,
            value=5.0
        )


    # -------------------------------------------------
    # TRANSACTION RISK INDICATORS
    # -------------------------------------------------

    st.subheader("Risk Indicators")

    col3, col4, col5, col6 = st.columns(4)

    with col3:

        new_device_flag = st.checkbox(
            "New Device"
        )

    with col4:

        new_beneficiary_flag = st.checkbox(
            "New Beneficiary"
        )

    with col5:

        international_transaction = st.checkbox(
            "International Transaction"
        )

    with col6:

        high_risk_country_flag = st.checkbox(
            "High-Risk Country"
        )


    # -------------------------------------------------
    # HISTORICAL CUSTOMER FEATURES
    # -------------------------------------------------

    with st.expander(
        "Historical Customer Information",
        expanded=True
    ):

        col7, col8 = st.columns(2)

        with col7:

            customer_age = st.number_input(
                "Customer Age",
                min_value=18,
                value=int(customer_profile["customer_age"]),
                disabled=existing_customer,
                key=f"age_{profile_key}"
            )

            account_age_months = st.number_input(
                "Account Age (Months)",
                min_value=0,
                value=int(
                    customer_profile["account_age_months"]
                ),
                disabled=existing_customer,
                key=f"account_age_{profile_key}"
            )

            average_transaction_amount = st.number_input(
                "Average Transaction Amount (₹)",
                min_value=1.0,
                value=float(
                    customer_profile["average_transaction_amount"]
                ),
                disabled=existing_customer,
                key=f"average_amount_{profile_key}"
            )

            balance = customer_profile["account_balance"]

            account_balance = st.number_input(
                "Account Balance (₹)",
                min_value=0.0,
                value=None if pd.isna(balance) else float(balance),
                disabled=existing_customer,
                key=f"balance_{profile_key}"
            )

        with col8:

            transactions_last_24h = st.number_input(
                "Transactions in Last 24 Hours",
                min_value=0,
                value=int(
                    customer_profile["transactions_last_24h"]
                ),
                disabled=existing_customer,
                key=f"transactions_{profile_key}"
            )

            amount_last_24h = st.number_input(
                "Amount in Last 24 Hours (₹)",
                min_value=0.0,
                value=float(
                    customer_profile["amount_last_24h"]
                ),
                disabled=existing_customer,
                key=f"amount_{profile_key}"
            )

            failed_transactions_24h = st.number_input(
                "Failed Transactions in Last 24 Hours",
                min_value=0,
                value=int(
                    customer_profile["failed_transactions_24h"]
                ),
                disabled=existing_customer,
                key=f"failed_{profile_key}"
            )

            previous_confirmed_fraud_count = st.number_input(
                "Previous Confirmed Fraud Count",
                min_value=0,
                value=int(
                    customer_profile[
                        "previous_confirmed_fraud_count"
                    ]
                ),
                disabled=existing_customer,
                key=f"fraud_count_{profile_key}"
            )


    # Explicit confirmation of hypothetical guest values
    if not existing_customer:

        guest_confirmed = st.checkbox(
            "I have reviewed the hypothetical customer information."
        )

    else:

        guest_confirmed = True


    submitted = st.form_submit_button(
        "Assess Fraud Risk",
        type="primary",
        use_container_width=True
    )


# =====================================================
# 11. MODEL INFERENCE
# =====================================================

if submitted:

    # -------------------------------------------------
    # INPUT VALIDATION
    # -------------------------------------------------

    if not guest_confirmed:

        st.warning(
            "Please review and confirm the guest customer information."
        )

        st.stop()

    if high_risk_country_flag and not international_transaction:

        st.error(
            "A high-risk country flag requires an "
            "international transaction."
        )

        st.stop()

    if account_age_months > customer_age * 12:

        st.error(
            "Account age cannot exceed customer age."
        )

        st.stop()


    # Use retrieved values directly for existing customers
    if existing_customer:

        customer_age = customer_profile["customer_age"]

        account_age_months = customer_profile[
            "account_age_months"
        ]

        average_transaction_amount = customer_profile[
            "average_transaction_amount"
        ]

        account_balance = customer_profile["account_balance"]

        transactions_last_24h = customer_profile[
            "transactions_last_24h"
        ]

        amount_last_24h = customer_profile["amount_last_24h"]

        failed_transactions_24h = customer_profile[
            "failed_transactions_24h"
        ]

        previous_confirmed_fraud_count = customer_profile[
            "previous_confirmed_fraud_count"
        ]


    # Preserve missing balance for saved preprocessing
    if pd.isna(account_balance):

        account_balance = np.nan


    # -------------------------------------------------
    # INFERENCE-TIME FEATURE ENGINEERING
    # -------------------------------------------------

    # Extract transaction hour from timestamp
    transaction_hour = assessment_timestamp.hour

    # Compare current amount with historical average
    amount_to_average_ratio = (
        transaction_amount / average_transaction_amount
    )

    # Calculate ratio safely for missing and zero balances
    if pd.isna(account_balance):

        amount_to_balance_ratio = np.nan

    else:

        amount_to_balance_ratio = (
            transaction_amount /
            (1 if account_balance == 0 else account_balance)
        )


    # -------------------------------------------------
    # CREATE MODEL INPUT DATAFRAME
    # -------------------------------------------------

    transaction_data = {

        "transaction_amount": transaction_amount,

        "channel": channel,

        "merchant_category": merchant_category,

        "customer_age": customer_age,

        "account_age_months": account_age_months,

        "average_transaction_amount":
            average_transaction_amount,

        "account_balance": account_balance,

        "transactions_last_24h": transactions_last_24h,

        "amount_last_24h": amount_last_24h,

        "failed_transactions_24h": failed_transactions_24h,

        "international_transaction":
            int(international_transaction),

        "new_device_flag": int(new_device_flag),

        "new_beneficiary_flag": int(new_beneficiary_flag),

        "distance_from_home_km": distance_from_home_km,

        "high_risk_country_flag": int(high_risk_country_flag),

        "previous_confirmed_fraud_count":
            previous_confirmed_fraud_count,

        "transaction_hour": transaction_hour,

        "amount_to_average_ratio": amount_to_average_ratio,

        "amount_to_balance_ratio": amount_to_balance_ratio
    }

    input_df = pd.DataFrame([transaction_data])


    # -------------------------------------------------
    # FEATURE SCHEMA VALIDATION
    # -------------------------------------------------

    missing_features = set(input_features) - set(input_df.columns)

    unexpected_features = set(input_df.columns) - set(input_features)

    if missing_features or unexpected_features:

        st.error("Model input schema mismatch.")

        st.write("Missing features:", missing_features)
        st.write("Unexpected features:", unexpected_features)

        st.stop()

    # Maintain exact training feature order
    input_df = input_df[input_features]


    # -------------------------------------------------
    # FRAUD PROBABILITY PREDICTION
    # -------------------------------------------------

    with st.spinner("Assessing transaction fraud risk..."):

        # Saved pipeline automatically performs preprocessing
        fraud_probability = float(
            pipeline.predict_proba(input_df)[0, 1]
        )

    # Validate model output
    if not np.isfinite(fraud_probability) or not (
        0 <= fraud_probability <= 1
    ):

        st.error("Model returned an invalid probability.")
        st.stop()


    # -------------------------------------------------
    # THRESHOLD-BASED CLASSIFICATION
    # -------------------------------------------------

    fraud_prediction = int(
        fraud_probability >= threshold
    )


    # =================================================
    # 12. DISPLAY PREDICTION RESULTS
    # =================================================

    st.divider()

    st.subheader("Fraud Risk Assessment Result")

    result_col1, result_col2, result_col3 = st.columns(3)

    with result_col1:

        st.metric(
            "Estimated Fraud Probability",
            f"{fraud_probability:.4%}"
        )

    with result_col2:

        st.metric(
            "Decision Threshold",
            f"{threshold:.4%}"
        )

    with result_col3:

        st.metric(
            "Transaction Amount",
            f"₹{transaction_amount:,.2f}"
        )


    # Display threshold-based decision
    if fraud_prediction == 1:

        st.error(
            "⚠️ Transaction flagged for fraud investigation."
        )

        st.write(
            "The estimated fraud probability meets or exceeds "
            "the configured decision threshold."
        )

    else:

        st.success(
            "Transaction below the fraud investigation threshold."
        )

        st.write(
            "The estimated fraud probability is below "
            "the configured decision threshold."
        )

    st.caption(
        "This is a model-based risk assessment, not confirmation "
        "of fraud or a guarantee that a transaction is genuine."
    )


    # -------------------------------------------------
    # MODEL INPUT TRANSPARENCY
    # -------------------------------------------------

    with st.expander("View Model Input Features"):

        st.dataframe(
            input_df.T.rename(columns={0: "Feature Value"})
        )

        st.caption(
            f"Total model input features: {len(input_features)}"
        )